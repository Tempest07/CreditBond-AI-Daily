"""Bind the requested forecast groups to the same verified input in each edition."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .forecast_groups import FORMULA_RESIDUAL, GROUP_NAMES
from .model_editions import EDITION_IDENTITIES, MULTI_MODEL_EDITION


PROBABILITIES = ("看空", "看多", "震荡")
DATE_FIELDS = ("valuation_date", "signal_date", "evaluation_end_date")


def attach_forecast_groups(reports: list[dict], features_csv: Path, *, root: Path) -> None:
    from .period_fit import build_period_fit
    from .formula_residual import build_formula_residual

    members = []
    ensembles = []
    term_meta = {}
    for report in reports:
        edition = report["model_edition"]["display_name"]
        dates = {key: report[key] for key in DATE_FIELDS}
        thresholds = {}
        for item in report["predictions"]:
            result = item["result"]
            target = result["target_col"]
            theta_bp = float(result["theta_yield_percentage_points"]) * 100
            if not np.isfinite(theta_bp) or theta_bp <= 0 or not np.isclose(
                thresholds.setdefault(target, theta_bp), theta_bp, rtol=0, atol=1e-9
            ):
                raise ValueError(f"{edition} {target} 的训练阈值不一致")
            members.append(dict(edition=edition, model=item["model_dir"].replace("\\", "/"), target=target,
                                **dates, **result["probabilities"], theta_bp=theta_bp,
                                scaled_window_sha256=result["scaled_window_sha256"],
                                features_sha256=result["features_sha256"]))
        for term in report["market_snapshot"]["tenors"]:
            target = term["credit_col"]
            term_meta[edition, target] = (term["label"], thresholds[target])
            ensembles.append(dict(edition=edition, target=target, **dates,
                                  **term["ensemble_prediction"]["probabilities"], theta_bp=thresholds[target]))
    by_edition = {r["model_edition"]["display_name"]: r for r in reports}
    keys = {r["model_edition"]["key"] for r in reports}
    if (keys not in ({MULTI_MODEL_EDITION}, set(EDITION_IDENTITIES)) or len(reports) != len(keys)
            or len(term_meta) != 4 * len(keys) or len(members) != 12 * len(keys)):
        raise ValueError("日报缺少指定版本的四个期限或基线成员")
    baseline = pd.DataFrame(ensembles)
    detail, recent = build_period_fit(features_csv, pd.DataFrame(members), baseline.copy(), root=root, edition_keys=keys)
    for key, frame in [("baseline", baseline), ("recent_fit", recent)]:
        if len(frame) != len(term_meta) or set(zip(frame.edition, frame.target)) != set(term_meta):
            raise ValueError(f"{GROUP_NAMES[key]}的期限或版本不完整")
        for edition, rows in frame.groupby("edition", sort=False):
            report = by_edition[edition]
            for name in DATE_FIELDS:
                if not rows[name].eq(report[name]).all():
                    raise ValueError(f"{edition} {GROUP_NAMES[key]} 的 {name} 未对齐")
            if key == "recent_fit" and not rows["features_sha256"].eq(report["features_sha256"]).all():
                raise ValueError("近期拟合模型使用的标准输入哈希不符")
            terms = {}
            for row in rows.to_dict("records"):
                target = row["target"]
                label, theta = term_meta[edition, target]
                probs = {p: float(row[p]) for p in PROBABILITIES}
                if (not all(0 <= v <= 1 for v in probs.values())
                        or not np.isclose(sum(probs.values()), 1, rtol=0, atol=1e-6)):
                    raise ValueError(f"{edition} {label} 的三类概率无效")
                terms[label] = dict(target_col=target, probabilities=probs, theta_bp=theta,
                                    direction="收益率上行" if probs["看空"] >= probs["看多"] else "收益率下行")
            group = dict(display_name=GROUP_NAMES[key], tenors=terms)
            if key == "recent_fit":
                audit = detail.loc[detail.edition.eq(edition)]
                if len(audit) != 48 or not audit["features_sha256"].eq(report["features_sha256"]).all():
                    raise ValueError(f"{edition} 缺少近期拟合的成员输入凭据")
                group["members"] = json.loads(audit.to_json(orient="records", double_precision=15))
            report.setdefault("forecast_groups", {})[key] = group
    multi = next(r for r in reports if r["model_edition"]["key"] == MULTI_MODEL_EDITION)
    formula = build_formula_residual(features_csv, root=root, signal_date=multi["signal_date"])
    if (formula["features_sha256"] != multi["features_sha256"]
            or formula["display_name"] != GROUP_NAMES[FORMULA_RESIDUAL]
            or set(formula["tenors"]) != set(multi["forecast_groups"]["baseline"]["tenors"])):
        raise ValueError("公式估计＋模型纠错的实读输入或期限与本期多模型版不符")
    multi["forecast_groups"][FORMULA_RESIDUAL] = formula
