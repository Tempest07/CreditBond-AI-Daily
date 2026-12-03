"""Frozen recent-fit forecast on the same previous-close input as the baseline."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .interbank_calendar import interbank_session_offset, interbank_trading_days
from .labels import LABEL_NAMES_CN
from .model import build_model
from .model_editions import EDITION_IDENTITIES
from .predict import read_previous_close_features, scaled_window_hash, validate_previous_close_checkpoint
from .previous_close import PREVIOUS_CLOSE_VERSION

MANIFEST_SHA256 = "aa626722b47ced6fe2e4e77b2dee967a38862cbc4fb54715987eaaf567e62e47"
PROBABILITIES = ["看空", "看多", "震荡"]
DATES = ["valuation_date", "signal_date", "evaluation_end_date"]
# Same tolerance used by the production CPU golden comparison across math libraries.
GOLDEN_ATOL = 2e-5


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _checked_asset(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if _sha(data) != expected:
        raise ValueError(f"近期拟合模型资源哈希不符：{path}")
    return data


def _manifest(bundle: Path) -> dict:
    content = (bundle / "manifest.json").read_text(encoding="utf8").encode("utf8")
    if _sha(content) != MANIFEST_SHA256:
        raise ValueError("近期拟合模型固定清单哈希不符")
    spec = json.loads(content)
    if spec["inference_spec"] != PREVIOUS_CLOSE_VERSION or spec["labels"] != PROBABILITIES:
        raise ValueError("近期拟合模型的输入或概率顺序不符")
    return spec


def _check_p(actual, expected, label: str, tolerance: float = GOLDEN_ATOL):
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    if a.shape != b.shape or not np.allclose(a, b, rtol=0, atol=tolerance):
        raise ValueError(f"{label}概率核验失败")


def _table(df: pd.DataFrame, required: list[str], rows: int) -> pd.DataFrame:
    if not df.columns.is_unique or not set(required).issubset(df.columns) or len(df) != rows:
        raise ValueError("基线模型输入表的字段或行数不符")
    out = df.copy()
    p = out[PROBABILITIES].to_numpy(dtype=float)
    if (not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
            or not np.allclose(p.sum(axis=1), 1., rtol=0, atol=1e-6)):
        raise ValueError("基线模型存在无效概率")
    return out


def _windows(content: bytes):
    # The baseline used its production CSV reader. The fixed annual fit used
    # round-trip parsing. The checked hashes describe the actual float32 tensors.
    baseline = read_previous_close_features(content).tail(60)
    days = baseline["date"].dt.date.tolist()
    if len(days) != 60 or days != interbank_trading_days(days[0], days[-1]):
        raise ValueError("近期拟合模型须读取连续60个银行间开市日")
    recent = pd.read_csv(io.BytesIO(content), encoding="utf-8-sig", float_precision="round_trip").tail(60)
    return {"baseline": baseline, "recent_fit": recent}, days[-1]


def _model_path(value, root: Path) -> str:
    path = Path(str(value).replace("\\", "/"))
    if path.is_absolute():
        path = path.relative_to(root)
    return path.as_posix()


def _asset_paths(root: Path, bundle: Path, role: str, member: dict):
    if role == "baseline":
        directory = root / member["model"]
        return directory / "model.pt", directory / "scaler.joblib"
    return bundle / member["path"], bundle / "scalers" / (member["scaler"] + ".joblib")


def _infer_member(model, scaler, columns, frame, target):
    missing = [col for col in columns if col not in frame]
    if missing:
        raise ValueError(f"{target} 缺少近期拟合模型输入字段：{missing}")
    x = frame[columns].to_numpy(dtype=np.float64)
    if x.shape != (60, 108) or not np.isfinite(x).all():
        raise ValueError(f"{target} 的60日窗口存在缺失或非有限数值")
    x = scaler.transform(x).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f"{target} 的缩放结果无效")
    with torch.inference_mode():
        p = model(torch.from_numpy(x[None])).softmax(1)[0].cpu().numpy().astype(float)
    if p.shape != (3,) or not np.isfinite(p).all() or abs(p.sum()-1) > 1e-6:
        raise ValueError(f"{target} 的成员输出无效")
    return p, scaled_window_hash(x)


def build_period_fit(features_csv: Path, mechanical_members: pd.DataFrame,
                     mechanical_predictions: pd.DataFrame, *, root: Path,
                     edition_keys=tuple(EDITION_IDENTITIES)) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Verify and run only the requested editions of the frozen annual ensembles."""
    root = Path(root).absolute()
    bundle = root / "models/period_fit"
    spec = _manifest(bundle)
    features_csv = Path(features_csv)
    if features_csv.name != "dm_features_latest.csv":
        raise ValueError("近期拟合模型须读取标准文件 dm_features_latest.csv")
    content = features_csv.read_bytes()
    digest = _sha(content)
    frames, valuation = _windows(content)
    dates = dict(zip(DATES, [valuation.isoformat(), interbank_session_offset(valuation, 1).isoformat(),
                              interbank_session_offset(valuation, 5).isoformat()]))
    gold_content = gzip.decompress((bundle / "golden_features.csv.gz").read_bytes())
    if _sha(gold_content) != spec["golden_window_sha256"]:
        raise ValueError("近期拟合模型金本输入哈希不符")
    same_input = digest in (spec["golden_feature_sha256"], spec["golden_window_sha256"])
    if digest == spec["golden_feature_sha256"]:
        lines = content.splitlines(keepends=True)
        if b"".join(lines[:1] + lines[-60:]) != gold_content:
            raise ValueError("近期拟合模型金本窗口与已封整表末60行不符")
    golden = frames if same_input else _windows(gold_content)[0]
    common = ["edition", "target", *DATES, *PROBABILITIES]
    selected = set(edition_keys)
    if not selected or not selected.issubset(EDITION_IDENTITIES):
        raise ValueError("近期拟合模型版本未知或为空")
    num_members = 12 * len(selected)
    members = _table(mechanical_members, common + ["model", "features_sha256", "scaled_window_sha256"], num_members)
    groups = _table(mechanical_predictions, common, 4 * len(selected))
    for table in (members, groups):
        if any(not table[k].astype(str).eq(v).all() for k, v in dates.items()):
            raise ValueError("基线模型与近期拟合模型的估值日、发报日或第五个交易日不符")
        if "features_sha256" in table and not table.features_sha256.eq(digest).all():
            raise ValueError("基线模型的实际标准输入哈希不符")
    name_map = {label: k for k, (label, _) in EDITION_IDENTITIES.items()}
    name_map.update({k: k for k in EDITION_IDENTITIES})
    groups["_edition"] = groups.edition.map(name_map)
    members["_edition"] = members.edition.map(name_map)
    members["_path"] = members.model.map(lambda name: _model_path(name, root))
    expected_paths = {m["model"] for m in spec["baseline_members"] if m["edition"] in selected}
    tenors = spec["tenor_contract"]
    needed = {(e, t["target"]) for e in selected for t in tenors.values()}
    if set(zip(groups._edition, groups.target)) != needed or set(members._path) != expected_paths:
        raise ValueError(f"基线模型的四期限或{num_members}个成员与固定清单不符")
    groups = groups.set_index(["_edition", "target"], drop=False)
    members = members.set_index("_path")
    supplied_gold = {(g["edition"], g["tenor"]): g for g in spec["golden_predictions"] if g["edition"] in selected}
    result_members = []
    # Each group has one baseline and three fixed annual ensembles of three members.
    yearly = {}
    for role, roster in [("baseline", spec["baseline_members"]), ("recent_fit", spec["annual_members"])]:
        for m in roster:
            if m["edition"] not in selected:
                continue
            key = m["edition"], m["tenor"]
            contract = tenors[m["tenor"]]
            target = contract["target"]
            group = groups.loc[(m["edition"], target)]
            year = m.get("nominal_year", 0)
            if year and m["validation_end"] >= dates["signal_date"]:
                raise ValueError("近期拟合模型验证期尚未结束")
            cp, sc = _asset_paths(root, bundle, role, m)
            ck = torch.load(io.BytesIO(_checked_asset(cp, m["checkpoint"])), map_location="cpu", weights_only=True)
            scaler = joblib.load(io.BytesIO(_checked_asset(sc, m["scaler"])))
            cols = ck["feature_cols"]
            if (ck["label_names_cn"] != LABEL_NAMES_CN or ck["target_col"] != target or ck["window"] != 60
                    or ck["horizon"] != 5 or len(cols) != 108 or len(set(cols)) != 108
                    or abs(float(ck["theta"])*100 - contract["theta_bp"]) > 1e-9):
                raise ValueError(f"{target} 的权重目标、类别、阈值或窗口不符")
            if role == "baseline":
                validate_previous_close_checkpoint(ck)
            elif (not {"AAA+信用利差_20年", "AAA+期限利差_20年减1年"}.issubset(cols)
                  or {target, "AAA信用利差_20年", "AAA期限利差_20年减1年"}.intersection(cols)):
                raise ValueError("近期拟合模型的同评级20年输入不符")
            net = build_model(ck["model_config"])
            net.load_state_dict(ck["state_dict"], strict=True)
            net.eval()
            golden_p, golden_hash = _infer_member(net, scaler, cols, golden[role], target)
            if golden_hash != m["golden_scaled"]:
                raise ValueError(f"{target} 的成员金本输入不符")
            _check_p(golden_p, m["golden_p"], "成员金本")
            p, scaled = (golden_p, golden_hash) if same_input else _infer_member(net, scaler, cols, frames[role], target)
            if role == "baseline":
                baseline = members.loc[m["model"]]
                if baseline["_edition"] != m["edition"] or baseline.target != target or baseline.scaled_window_sha256 != scaled:
                    raise ValueError(f"{target} 基线模型成员、字段顺序或实际缩放窗口哈希不符")
                if "theta_bp" in baseline and not np.isclose(float(baseline.theta_bp), contract["theta_bp"], rtol=0, atol=1e-9):
                    raise ValueError(f"{target} 基线模型成员阈值不符")
                _check_p(p, baseline[PROBABILITIES], "基线模型成员")
                p = baseline[PROBABILITIES].to_numpy(dtype=float)
            values = yearly.setdefault((key, year), {"live": [], "gold": []})
            values["live"].append(p)
            values["gold"].append(golden_p)
            result_members.append(dict(edition=group.edition, target=target, model=cp.parent.relative_to(root).as_posix()
                                       if role == "baseline" else cp.relative_to(root).as_posix(),
                                       **dates, **dict(zip(PROBABILITIES, p)), features_sha256=digest, scaled_window_sha256=scaled,
                                       role=role, nominal_year=year or None, weight=1/6 if role=="baseline" else 1/18,
                                       checkpoint_sha256=m["checkpoint"], scaler_sha256=m["scaler"], theta_bp=contract["theta_bp"]))
    result = []
    for key, recorded in supplied_gold.items():
        edition, tenor = key
        contract = tenors[tenor]
        group = groups.loc[(edition, contract["target"])]
        if "theta_bp" in group and not np.isclose(float(group.theta_bp), contract["theta_bp"], rtol=0, atol=1e-9):
            raise ValueError("基线模型阈值与近期拟合模型不一致")
        baseline = group[PROBABILITIES].to_numpy(dtype=float)
        _check_p(np.mean(yearly[key, 0]["live"], axis=0), baseline, "基线模型三个成员合成", 1e-12)
        outputs = {}
        for origin in ("live", "gold"):
            cohorts = []
            for year in (2024, 2025, 2026):
                group_p = yearly[key, year][origin]
                if len(group_p) != 3:
                    raise ValueError("近期拟合模型各期的三个成员不全")
                mean = np.mean(group_p, axis=0)
                cohorts.append(mean / mean.sum())
            outputs[origin] = np.mean(cohorts, axis=0)
        gold_base = np.mean(yearly[key, 0]["gold"], axis=0)
        _check_p(gold_base, recorded["baseline"], "基线模型金本")
        _check_p(outputs["gold"], recorded["annual_mean"], "近期拟合模型三期金本")
        _check_p((outputs["gold"] + gold_base)/2, recorded["recent_fit"], "近期拟合模型合成金本")
        p = (outputs["live"] + baseline) / 2
        result.append(dict(edition=group.edition, target=contract["target"], **dates, **dict(zip(PROBABILITIES, p)),
                           features_sha256=digest, theta_bp=contract["theta_bp"]))
    return pd.DataFrame(result_members), pd.DataFrame(result)
