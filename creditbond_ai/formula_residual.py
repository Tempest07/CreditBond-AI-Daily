"""Deploy the frozen 2026 four-tenor linear forecast with learned neural residuals."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
from datetime import date
from math import erfc, sqrt
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .interbank_calendar import interbank_session_offset, interbank_trading_days
from .model import build_model
from .period_fit import GOLDEN_ATOL, PROBABILITIES
from .predict import scaled_window_hash
from .previous_close import PREVIOUS_CLOSE_VERSION

DISPLAY_NAME = "公式估计＋模型纠错"
MANIFEST_SHA256 = "cec32d142efd063bd57dde0b124cd0d167d2d15eda187f29c3808c2594d6bc61"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _verified(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if _digest(data) != expected:
        raise ValueError(f"{DISPLAY_NAME}文件哈希不符：{path.name}")
    return data


def _window(content: bytes) -> tuple[pd.DataFrame, date]:
    table = pd.read_csv(io.BytesIO(content), encoding="utf-8-sig", float_precision="round_trip").tail(60)
    days = [date.fromisoformat(s) for s in table["date"]]
    if len(days) != 60 or days != interbank_trading_days(days[0], days[-1]):
        raise ValueError(f"{DISPLAY_NAME}需要连续60个银行间开市日")
    return table, days[-1]


def _linear_bp(table: pd.DataFrame, curve: dict) -> float:
    # Preserve the research quote tick (0.01 bp) before differences and median.
    rates = np.round(table[[curve["target"], curve["treasury"]]].to_numpy(dtype=float).T * 100, 2)
    if rates.shape != (2, 60) or not np.isfinite(rates).all():
        raise ValueError(f"{DISPLAY_NAME}的信用或国债曲线有缺失")
    spread = rates[0] - rates[1]
    values = [series[-1] - series[-1 - k] for series in rates for k in (1, 5, 20)]
    values.append(spread[-1] - np.median(spread))
    normalized = np.clip((np.asarray(values) - curve["mu"]) / curve["sd"], -8, 8)
    return float(np.r_[1., normalized] @ curve["beta"])


def _member_prediction(net, scaler, member, frame, anchor, threshold):
    inputs = frame[member["columns"]].to_numpy(dtype=np.float64)
    if inputs.shape != (60, 108) or not np.isfinite(inputs).all():
        raise ValueError(f"{DISPLAY_NAME}成员输入有缺失或形状不符")
    x = scaler.transform(inputs).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f"{DISPLAY_NAME}成员缩放窗口有非有限数值")
    with torch.inference_mode():
        residual = float(net(torch.from_numpy(x[None]))[0, 0]) * member["k_bp"]
    mu = anchor + residual
    if not np.isfinite(mu):
        raise ValueError(f"{DISPLAY_NAME}成员收益率变化估计无效")
    # Normal tails use erfc to retain small probabilities.
    width = sqrt(2) * member["sigma_bp"]
    up = .5 * erfc((threshold - mu) / width)
    down = .5 * erfc((threshold + mu) / width)
    p = np.array([up, down, 1 - up - down])
    if not np.isfinite(p).all() or (p < 0).any() or abs(p.sum() - 1) > 1e-12:
        raise ValueError(f"{DISPLAY_NAME}成员概率无效")
    return mu, p, scaled_window_hash(x)


def build_formula_residual(features_csv: Path, *, root: Path, signal_date: str) -> dict:
    """Compute the multi-model edition only and return verifiable live and golden provenance."""
    bundle = Path(root) / "models/formula_residual"
    spec = json.loads(_verified(bundle / "manifest.json", MANIFEST_SHA256))
    if spec["feature_spec"] != PREVIOUS_CLOSE_VERSION or spec["labels"] != PROBABILITIES:
        raise ValueError(f"{DISPLAY_NAME}输入版本或概率顺序不符")
    features_csv = Path(features_csv)
    if features_csv.name != "dm_features_latest.csv":
        raise ValueError(f"{DISPLAY_NAME}须读取标准文件 dm_features_latest.csv")
    data = features_csv.read_bytes()
    input_hash = _digest(data)
    live, valuation = _window(data)
    signal = interbank_session_offset(valuation, 1)
    if signal.isoformat() != signal_date or signal.year != spec["year"] or signal_date < spec["golden_signal"]:
        raise ValueError(f"{DISPLAY_NAME}发报日与前收盘或已登记模型适用日期不符")
    end = interbank_session_offset(valuation, 5).isoformat()
    gold_data = gzip.decompress((bundle / "golden_features.csv.gz").read_bytes())
    if _digest(gold_data) != spec["golden_window_hash"]:
        raise ValueError(f"{DISPLAY_NAME}金本输入哈希不符")
    golden, gold_date = _window(gold_data)
    if gold_date.isoformat() != spec["golden_valuation"]:
        raise ValueError(f"{DISPLAY_NAME}金本估值日不符")
    same_window = input_hash in {spec["golden_full_hash"], spec["golden_window_hash"]}
    tenors, members = {}, []
    for term, curve in spec["curves"].items():
        if curve["fit_last_E"] >= valuation.isoformat():
            raise ValueError(f"{DISPLAY_NAME}公式训练包含尚未成熟的五日行情")
        anchor_gold = _linear_bp(golden, curve)
        anchor_live = anchor_gold if same_window else _linear_bp(live, curve)
        roster = [m for m in spec["members"] if m["term"] == term]
        if {m["member"] for m in roster} != {"gru_seed42", "tcn_seed43", "transformer_seed44"} or len(roster) != 3:
            raise ValueError(f"{term}的三个纠错模型不全")
        p_gold, p_live = [], []
        for m in roster:
            ck = _verified(bundle / m["model"], m["weights_hash"])
            sc = _verified(bundle / "scalers" / (m["scaler_hash"] + ".joblib"), m["scaler_hash"])
            scaler = joblib.load(io.BytesIO(sc))
            net = build_model(m["config"])
            net.load_state_dict(torch.load(io.BytesIO(ck), map_location="cpu", weights_only=True), strict=True)
            net.eval()
            gm, gp, gc = _member_prediction(net, scaler, m, golden, anchor_gold, curve["theta_bp"])
            if (gc != m["golden_scaled"] or abs(anchor_gold - m["golden_linear_bp"]) > 1e-9
                    or not np.isclose(gm, m["golden_mu_bp"], rtol=0, atol=1e-4)
                    or not np.allclose(gp, m["golden_p"], rtol=0, atol=GOLDEN_ATOL)):
                raise ValueError(f"{term} {m['member']} {DISPLAY_NAME}金本推理核验失败")
            lm, lp, lc = (gm, gp, gc) if same_window else _member_prediction(net, scaler, m, live, anchor_live, curve["theta_bp"])
            p_gold.append(gp)
            p_live.append(lp)
            members.append({"tenor":term,"member":m["member"],"features_sha256":input_hash,
                            "scaled_window_sha256":lc,"checkpoint_sha256":m["weights_hash"],
                            "scaler_sha256":m["scaler_hash"],"linear_bp":anchor_live,"corrected_bp":lm,
                            "probabilities":dict(zip(PROBABILITIES,lp.tolist()))})
        if not np.allclose(np.mean(p_gold,axis=0),curve["golden"],rtol=0,atol=GOLDEN_ATOL):
            raise ValueError(f"{term} {DISPLAY_NAME}三成员平均概率与金本不符")
        p = np.mean(p_live,axis=0)
        tenors[term] = {"target_col":curve["target"],"probabilities":dict(zip(PROBABILITIES,p.tolist())),
                        "theta_bp":curve["theta_bp"],"direction":"收益率上行" if p[0] >= p[1] else "收益率下行"}
    return {"display_name":DISPLAY_NAME,"tenors":tenors,"members":members,"model_id":spec["model_id"],
            "features_sha256":input_hash,"manifest_sha256":MANIFEST_SHA256,
            "valuation_date":valuation.isoformat(),"signal_date":signal_date,"evaluation_end_date":end}
