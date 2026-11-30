from __future__ import annotations

import math
import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .daily_reflection import (
    LABELS,
    PREVIOUS_CLOSE_SPEC,
    _actual_direction,
    _classify_reflection_result,
    _column_or_default,
    _jsonable,
    _prediction_direction,
    _text,
    _validate_valuation_features,
    _verify_ledger_identity,
    protocol_ledger_path,
)
from .interbank_calendar import InterbankCalendarError, interbank_session_offset


DEFAULT_HORIZONS = (1, 5, 20)
GOVERNANCE_VERSION = 1


def _num(value: Any, default: float = np.nan) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if np.isfinite(out) else default


def _boolish(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = _text(value).strip().lower()
    return text in {"1", "true", "yes", "y", "有效信号"}


def _load_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _feature_dates(features: pd.DataFrame) -> list[str]:
    if features.empty or "date" not in features.columns:
        return []
    dates = pd.to_datetime(features["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    return sorted(dates.dropna().unique().tolist())


def _date_after_horizon(features: pd.DataFrame, prediction_date: str, horizon_days: int) -> str:
    dates = _feature_dates(features)
    if not prediction_date or not dates:
        return ""
    later = [item for item in dates if item > prediction_date]
    if len(later) < horizon_days:
        return ""
    return later[horizon_days - 1]


def _fmt_bp(value: Any) -> str:
    number = _num(value)
    if not np.isfinite(number):
        return "暂无"
    return f"{number:+.1f}bp"


def _driver_tag(treasury_change_bp: float | None, spread_change_bp: float | None) -> str:
    if treasury_change_bp is None or spread_change_bp is None:
        return ""
    if not np.isfinite(treasury_change_bp) or not np.isfinite(spread_change_bp):
        return ""
    if abs(treasury_change_bp) >= abs(spread_change_bp) * 1.2:
        return "利率端主导"
    if abs(spread_change_bp) >= abs(treasury_change_bp) * 1.2:
        return "利差端主导"
    return "利率利差共同驱动"


def _evaluation_reason(
    signal: pd.Series,
    horizon_days: int,
    realized_date: str,
    change_bp: float,
    actual_direction: str,
    result: str,
    treasury_change_bp: float | None,
    spread_change_bp: float | None,
) -> tuple[str, list[str]]:
    predicted_direction = _prediction_direction(signal)
    tags: list[str] = []
    driver = _driver_tag(treasury_change_bp, spread_change_bp)
    if driver:
        tags.append(driver)
    if result == "对了":
        tags.append("方向兑现")
    elif result == "基本对":
        tags.extend(["主判断兑现", "偏向未兑现"])
    else:
        tags.append("方向未兑现")
        if _text(signal.get("display_strength", "")) != "强信号":
            tags.append("信号不强")
        if _num(signal.get("margin_vs_range", np.nan)) < 0.05:
            tags.append("相对震荡优势不足")

    pieces = [
        f"T+{horizon_days}复盘：信号日为{_text(signal.get('prediction_date', ''))}，评价日为{realized_date}。",
        f"信号按“{predicted_direction}”评价，实际收益率变化{_fmt_bp(change_bp)}，实际方向为“{actual_direction}”。",
    ]
    if signal.get("feature_spec_version") == PREVIOUS_CLOSE_SPEC:
        pieces[0] = (f"发报日 {signal['signal_date']}，前收盘估值日 {signal['valuation_date']}，"
                     f"H{horizon_days}估值终点 {realized_date}。")
    if driver:
        pieces.append(f"本次更像是{driver}。")
    if result == "基本对":
        pieces.append("该信号属于震荡偏向，实际落在震荡区间，因此记为基本对：震荡主判断兑现，方向偏向未兑现。")
    elif result == "错了":
        pieces.append("方向未兑现，应进入错因样本池，后续观察同类情形是否反复出现。")
    return " ".join(pieces), list(dict.fromkeys(tags))


def build_multi_horizon_evaluations(
    signal_ledger: pd.DataFrame,
    features: pd.DataFrame,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    neutral_bp: float = 1.0,
) -> pd.DataFrame:
    if signal_ledger.empty:
        return pd.DataFrame()
    records: list[dict] = []
    feature_dates = _feature_dates(features)
    current_date = feature_dates[-1] if feature_dates else ""
    date_position = {date_text: index for index, date_text in enumerate(feature_dates)}
    feature_lookup = features.copy()
    feature_lookup["_date_key"] = pd.to_datetime(feature_lookup["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    feature_lookup = feature_lookup.dropna(subset=["_date_key"]).drop_duplicates("_date_key", keep="last").set_index("_date_key")

    def cached_date_after(prediction_date: str, horizon_days: int) -> str:
        index = date_position.get(prediction_date)
        if index is None:
            return ""
        target_index = index + horizon_days
        if target_index >= len(feature_dates):
            return ""
        return feature_dates[target_index]

    def cached_value_on(date_text: str, col: str) -> float | None:
        if not date_text or col not in feature_lookup.columns or date_text not in feature_lookup.index:
            return None
        value = pd.to_numeric(feature_lookup.at[date_text, col], errors="coerce")
        return float(value) if pd.notna(value) and np.isfinite(value) else None

    for _, signal in signal_ledger.iterrows():
        signal_id = _text(signal.get("signal_id", ""))
        prediction_date = _text(signal.get("prediction_date", ""))
        target_col = _text(signal.get("target_col", ""))
        if not signal_id or not prediction_date or not target_col:
            continue
        previous_close = signal.get("feature_spec_version") == PREVIOUS_CLOSE_SPEC
        for horizon in horizons:
            threshold = float(neutral_bp) * math.sqrt(horizon)
            label_fields = {}
            if previous_close:
                label_fields = {
                    key: signal[key] for key in
                    ("feature_spec_version", "model_edition_key", "signal_date", "valuation_date", "evaluation_end_date")
                }
                label_fields["label_basis"] = f"H{horizon}启发式噪声阈值"
                if horizon == 5:
                    theta = _num(signal.get("theta_yield_percentage_points"))
                    threshold = theta * 100
                    label_fields.update(label_basis="H5训练三分类阈值", theta_yield_percentage_points=theta)
            evaluation_id = f"{signal_id}|T+{horizon}"
            base = {
                **label_fields,
                "evaluation_id": evaluation_id,
                "signal_id": signal_id,
                "horizon_days": int(horizon),
                "prediction_date": prediction_date,
                "target_col": target_col,
                "tenor_label": _text(signal.get("tenor_label", "")),
                "display_prediction": _text(signal.get("display_prediction", "")),
                "display_direction": _text(signal.get("display_direction", "")),
                "display_strength": _text(signal.get("display_strength", "")),
                "strict_prediction": _text(signal.get("strict_prediction", "")),
                "is_active": _boolish(signal.get("is_active", False)),
                "direction_prob": _num(signal.get("direction_prob", np.nan)),
                "range_prob": _num(signal.get("range_prob", np.nan)),
                "margin_vs_range": _num(signal.get("margin_vs_range", np.nan)),
                "prob_bearish": _num(signal.get("prob_bearish", np.nan)),
                "prob_bullish": _num(signal.get("prob_bullish", np.nan)),
                "prob_range": _num(signal.get("prob_range", np.nan)),
                "model_count": int(_num(signal.get("model_count", 0), 0)),
                "neutral_bp": threshold,
                "governance_version": 2 if previous_close else GOVERNANCE_VERSION,
            }
            if previous_close:
                try:
                    realized_date = interbank_session_offset(date.fromisoformat(prediction_date), horizon).isoformat()
                except InterbankCalendarError:
                    # A long diagnostic horizon may extend beyond the published year.
                    # H5 is part of the report contract and must be verifiable.
                    if horizon == 5:
                        raise
                    realized_date = ""
                if horizon == 5 and realized_date != signal["evaluation_end_date"]:
                    raise ValueError("复盘账本记录的H5终点与交易日历不一致")
                if horizon == 5 and (not np.isfinite(theta) or theta < 0):
                    records.append({**base, "status": "threshold_unavailable", "evaluated_on": "", "realized_date": "",
                                    "reflection_result": "", "reflection_reason": "成员缺少一致的H5训练阈值"})
                    continue
            else:
                realized_date = cached_date_after(prediction_date, horizon)
            if not realized_date or target_col not in features.columns:
                records.append({**base, "status": "pending", "evaluated_on": "", "realized_date": "", "reflection_result": ""})
                continue
            start_value = cached_value_on(prediction_date, target_col)
            end_value = cached_value_on(realized_date, target_col)
            if start_value is None or end_value is None:
                records.append({**base, "status": "pending", "evaluated_on": "", "realized_date": "", "reflection_result": ""})
                continue
            change_bp = (end_value - start_value) * 100.0
            if previous_close and horizon == 5:
                # Compare in the original training unit before converting to basis points.
                actual_direction = _actual_direction(end_value - start_value, theta)
                raw_probs = [base[key] for key in ("prob_bearish", "prob_bullish", "prob_range")]
                if not np.isfinite(raw_probs).all():
                    raise ValueError("H5三类原始概率缺失")
                model_class = LABELS[int(np.argmax(raw_probs))]
                base.update(predicted_model_class=model_class, model_class_hit=model_class == actual_direction)
            else:
                actual_direction = _actual_direction(change_bp, threshold)
            predicted_direction = _prediction_direction(signal)
            result = _classify_reflection_result(signal, predicted_direction, actual_direction)
            treasury_change_bp = np.nan
            spread_change_bp = np.nan
            treasury_col = _text(signal.get("treasury_col", ""))
            if treasury_col and treasury_col in features.columns:
                treasury_start = cached_value_on(prediction_date, treasury_col)
                treasury_end = cached_value_on(realized_date, treasury_col)
                if treasury_start is not None and treasury_end is not None:
                    treasury_change_bp = (treasury_end - treasury_start) * 100.0
                    spread_change_bp = change_bp - treasury_change_bp
            reason, tags = _evaluation_reason(
                signal=signal,
                horizon_days=horizon,
                realized_date=realized_date,
                change_bp=change_bp,
                actual_direction=actual_direction,
                result=result,
                treasury_change_bp=treasury_change_bp,
                spread_change_bp=spread_change_bp,
            )
            records.append(
                {
                    **base,
                    "status": "evaluated",
                    "evaluated_on": current_date,
                    "realized_date": realized_date,
                    "realized_change_bp": change_bp,
                    "actual_direction": actual_direction,
                    "reflection_result": result,
                    "reflection_reason": reason,
                    "reason_tags": "、".join(tags),
                    "treasury_change_bp": treasury_change_bp,
                    "spread_change_bp": spread_change_bp,
                }
            )
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).sort_values(["prediction_date", "tenor_label", "horizon_days"]).reset_index(drop=True)


def _success_rate(rows: pd.DataFrame) -> float | None:
    if rows.empty:
        return None
    result = _column_or_default(rows, "reflection_result").astype(str)
    return float(result.isin(["对了", "基本对"]).mean())


def performance_monitor(evaluations: pd.DataFrame) -> dict:
    if evaluations.empty:
        return {"has_data": False, "plain": "暂无多周期复盘数据。", "by_horizon": []}
    evaluated = evaluations[_column_or_default(evaluations, "status").astype(str).eq("evaluated")].copy()
    rows = []
    for horizon, group in evaluated.groupby("horizon_days", dropna=True):
        group = group.sort_values(["realized_date", "tenor_label"])
        recent = group.tail(40)
        rows.append(
            {
                "horizon_days": int(horizon),
                "evaluated_count": int(len(group)),
                "recent_count": int(len(recent)),
                "success_rate": _success_rate(group),
                "recent_success_rate": _success_rate(recent),
                "wrong_count": int(_column_or_default(group, "reflection_result").astype(str).eq("错了").sum()),
            }
        )
        if "label_basis" in group and group["label_basis"].notna().all():
            rows[-1]["label_basis"] = group["label_basis"].iloc[0]
            if int(horizon) == 5:
                rows[-1]["model_three_class_accuracy"] = float(group["model_class_hit"].mean())
    rows = sorted(rows, key=lambda item: item["horizon_days"])
    main = next((item for item in rows if item["horizon_days"] == 5), rows[0] if rows else None)
    if not main:
        plain = "暂无已到期复盘。"
    else:
        rate = main["recent_success_rate"] if main["recent_success_rate"] is not None else main["success_rate"]
        plain = f"T+{main['horizon_days']}近期兑现/基本兑现率为{rate:.1%}，样本数{main['recent_count']}。"
        if "model_three_class_accuracy" in main:
            plain += f"H5按训练阈值的累计三类命中率为{main['model_three_class_accuracy']:.1%}，样本数{main['evaluated_count']}。"
    return {"has_data": bool(len(evaluated)), "plain": plain, "by_horizon": rows}


def data_drift_monitor(features: pd.DataFrame, recent_window: int = 20, baseline_window: int = 252) -> dict:
    if features.empty or len(features) < recent_window + 30:
        return {"has_data": False, "status": "样本不足", "plain": "数据长度不足，暂不做漂移判断。", "top_features": []}
    numeric = features.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    if numeric.empty:
        return {"has_data": False, "status": "无数值特征", "plain": "没有可用于漂移监控的数值特征。", "top_features": []}
    recent = numeric.tail(recent_window)
    baseline = numeric.iloc[-(recent_window + baseline_window) : -recent_window] if len(numeric) >= recent_window + baseline_window else numeric.iloc[:-recent_window]
    rows = []
    for col in numeric.columns:
        base = pd.to_numeric(baseline[col], errors="coerce").dropna()
        rec = pd.to_numeric(recent[col], errors="coerce").dropna()
        if len(base) < 20 or len(rec) < 5:
            continue
        base_std = float(base.std(ddof=1))
        if not np.isfinite(base_std) or base_std <= 1e-12:
            continue
        shift = (float(rec.mean()) - float(base.mean())) / base_std
        volatility_ratio = float(rec.std(ddof=1) / base_std) if len(rec) > 1 else np.nan
        rows.append(
            {
                "feature": str(col),
                "mean_shift_z": float(shift),
                "abs_mean_shift_z": float(abs(shift)),
                "recent_mean": float(rec.mean()),
                "baseline_mean": float(base.mean()),
                "volatility_ratio": volatility_ratio,
            }
        )
    rows = sorted(rows, key=lambda item: item["abs_mean_shift_z"], reverse=True)
    high = [item for item in rows if item["abs_mean_shift_z"] >= 2.0]
    max_shift = rows[0]["abs_mean_shift_z"] if rows else 0.0
    if max_shift >= 3.0 or len(high) >= 10:
        status = "显著漂移"
    elif max_shift >= 2.0 or len(high) >= 3:
        status = "轻度漂移"
    else:
        status = "稳定"
    return {
        "has_data": True,
        "status": status,
        "recent_window": recent_window,
        "baseline_window": int(len(baseline)),
        "max_abs_mean_shift_z": float(max_shift),
        "high_drift_feature_count": int(len(high)),
        "top_features": rows[:12],
        "plain": f"近{recent_window}日相对历史窗口的最大均值漂移为{max_shift:.2f}个标准差，状态：{status}。",
    }


def prediction_drift_monitor(signal_ledger: pd.DataFrame, recent_signals: int = 20, baseline_signals: int = 80) -> dict:
    if signal_ledger.empty or len(signal_ledger) < recent_signals + 8:
        return {"has_data": False, "status": "样本不足", "plain": "信号历史还不够长，暂不做预测分布漂移判断。"}
    work = signal_ledger.sort_values(["prediction_date", "tenor_label"]).copy()
    recent = work.tail(recent_signals)
    baseline = work.iloc[-(recent_signals + baseline_signals) : -recent_signals] if len(work) >= recent_signals + baseline_signals else work.iloc[:-recent_signals]
    labels = ["看空", "看多", "震荡"]

    def dist(frame: pd.DataFrame) -> dict[str, float]:
        series = _column_or_default(frame, "display_direction").astype(str)
        return {label: float(series.eq(label).mean()) for label in labels}

    recent_dist = dist(recent)
    baseline_dist = dist(baseline)
    l1 = sum(abs(recent_dist[label] - baseline_dist[label]) for label in labels) / 2.0
    recent_active = float(_column_or_default(recent, "display_direction").astype(str).isin(["看空", "看多"]).mean())
    baseline_active = float(_column_or_default(baseline, "display_direction").astype(str).isin(["看空", "看多"]).mean())
    status = "显著漂移" if l1 >= 0.35 else "轻度漂移" if l1 >= 0.2 else "稳定"
    return {
        "has_data": True,
        "status": status,
        "recent_distribution": recent_dist,
        "baseline_distribution": baseline_dist,
        "distribution_distance": float(l1),
        "recent_active_rate": recent_active,
        "baseline_active_rate": baseline_active,
        "plain": f"近{recent_signals}条信号与历史分布距离为{l1:.2f}，状态：{status}。",
    }


def _max_wrong_streak(evaluations: pd.DataFrame, horizon_days: int = 1) -> int:
    horizon_values = pd.to_numeric(_column_or_default(evaluations, "horizon_days"), errors="coerce")
    evaluated = evaluations[
        _column_or_default(evaluations, "status").astype(str).eq("evaluated")
        & horizon_values.eq(float(horizon_days))
    ].copy()
    if evaluated.empty:
        return 0
    max_streak = 0
    for _, group in evaluated.sort_values(["prediction_date"]).groupby("tenor_label", dropna=False):
        streak = 0
        for result in _column_or_default(group, "reflection_result").astype(str).tolist():
            if result == "错了":
                streak += 1
                max_streak = max(max_streak, streak)
            else:
                streak = 0
    return int(max_streak)


def retrain_decision(performance: dict, data_drift: dict, prediction_drift: dict, evaluations: pd.DataFrame, report: dict) -> dict:
    triggers = []
    by_horizon = {int(item["horizon_days"]): item for item in performance.get("by_horizon", [])}
    h5 = by_horizon.get(5)
    h1 = by_horizon.get(1)
    if h5 and h5.get("recent_count", 0) >= 12 and (h5.get("recent_success_rate") or 0.0) < 0.45:
        triggers.append({"level": "high", "name": "T+5表现下滑", "detail": f"T+5近期兑现率{h5.get('recent_success_rate'):.1%}，低于45%。"})
    if h1 and h1.get("recent_count", 0) >= 20 and (h1.get("recent_success_rate") or 0.0) < 0.45:
        triggers.append({"level": "medium", "name": "T+1短反馈走弱", "detail": f"T+1近期兑现率{h1.get('recent_success_rate'):.1%}，低于45%。"})
    streak = _max_wrong_streak(evaluations, horizon_days=1)
    if streak >= 3:
        triggers.append({"level": "medium", "name": "连续错判", "detail": f"同一期限T+1最大连续错判{streak}次。"})
    if data_drift.get("status") == "显著漂移":
        triggers.append({"level": "high", "name": "数据显著漂移", "detail": data_drift.get("plain", "")})
    elif data_drift.get("status") == "轻度漂移":
        triggers.append({"level": "medium", "name": "数据轻度漂移", "detail": data_drift.get("plain", "")})
    if prediction_drift.get("status") == "显著漂移":
        triggers.append({"level": "medium", "name": "预测分布显著漂移", "detail": prediction_drift.get("plain", "")})

    high_count = sum(1 for item in triggers if item["level"] == "high")
    if high_count or len(triggers) >= 2:
        status = "建议启动 challenger 重训"
        action = "训练新候选模型，但先 shadow 运行，不直接替换主模型。"
    elif triggers:
        status = "观察并准备重训"
        action = "继续运行主模型，同时准备候选训练任务。"
    else:
        status = "主模型继续运行"
        action = "暂无触发式重训必要。"

    data_end = str(report.get("data_end") or "").replace("-", "")
    challenger_root = f"models/challenger/{data_end or 'latest'}"
    return {
        "status": status,
        "action": action,
        "trigger_count": len(triggers),
        "triggers": triggers,
        "challenger_root": challenger_root,
        "shadow_protocol": [
            "第一步：按当前全量数据训练 challenger 模型，保存到 challenger 目录。",
            "第二步：日报同时跑主模型和 challenger，但正式信号仍使用主模型。",
            "第三步：至少积累20条T+5复盘样本后比较兑现率、错因和漂移敏感度。",
            "第四步：challenger 明显更稳且无过拟合迹象时，再人工批准升为主模型。",
        ],
        "suggested_commands": [
            f".\\scripts\\train_curve_2020_models.ps1 --data data\\dm_daily_master_curve_2020\\processed\\dm_features_latest.csv --models-root {challenger_root} --device cuda --epochs 40",
            f"python -m creditbond_ai.cli daily-dm-update --config configs\\dm_master_indicators.csv --out-dir data\\dm_daily_master_curve_2020 --models-root {challenger_root} --device cpu --skip-fetch",
        ],
    }


def historical_replay_monitor(
    comparison_path: str | Path = "data/model_governance/historical_replay_curve_available_multiseed_comparison/model_set_comparison.json",
) -> dict:
    path = Path(comparison_path)
    if not path.exists():
        return {
            "has_data": False,
            "plain": "暂无历史回放优化结果。",
            "comparison_path": str(path),
        }
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "has_data": False,
            "plain": f"历史回放结果读取失败：{exc}",
            "comparison_path": str(path),
        }
    if not rows:
        return {
            "has_data": False,
            "plain": "历史回放结果为空。",
            "comparison_path": str(path),
        }
    best = rows[0]
    baseline = next((row for row in rows if row.get("model_set") == "all_3_models"), {})
    best_success = _num(best.get("holdout_t5_success_rate"), np.nan)
    baseline_success = _num(baseline.get("holdout_t5_success_rate"), np.nan)
    best_active_success = _num(best.get("holdout_t5_active_success_rate"), np.nan)
    baseline_active_success = _num(baseline.get("holdout_t5_active_success_rate"), np.nan)
    improvement = best_success - baseline_success if np.isfinite(best_success) and np.isfinite(baseline_success) else np.nan
    active_improvement = (
        best_active_success - baseline_active_success
        if np.isfinite(best_active_success) and np.isfinite(baseline_active_success)
        else np.nan
    )
    html_path = path.with_name("model_set_comparison.html")
    if np.isfinite(improvement) and improvement >= 0:
        plain = (
            f"历史回放按校准期选中{best.get('model_set_name', '未知组合')}，"
            f"保留检验期T+5加权得分{_num(best_success, 0.0) * 100:.1f}%，"
            f"相对三模型平均高{_num(improvement, 0.0) * 100:.1f}个百分点。"
        )
    else:
        plain = (
            f"历史回放按校准期选中{best.get('model_set_name', '未知组合')}，"
            f"但保留检验期T+5加权得分{_num(best_success, 0.0) * 100:.1f}%，"
            f"低于三模型平均{_num(abs(improvement), 0.0) * 100:.1f}个百分点；"
            f"因此组合暂不升级，日报仅采用三模型平均的{baseline.get('selected_rule', '校准阈值')}。"
        )
    return {
        "has_data": True,
        "plain": plain,
        "best": best,
        "baseline": baseline,
        "improvement": improvement,
        "active_improvement": active_improvement,
        "comparison_path": str(path),
        "comparison_html_path": str(html_path),
    }


def historical_replay_robustness_monitor(
    report_path: str | Path = "data/model_governance/historical_replay_curve_available_multiseed_tcn_robustness/robustness_report.json",
) -> dict:
    path = Path(report_path)
    if not path.exists():
        return {
            "has_data": False,
            "plain": "暂无历史回放稳健性检查结果。",
            "report_path": str(path),
        }
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "has_data": False,
            "plain": f"历史回放稳健性结果读取失败：{exc}",
            "report_path": str(path),
        }
    boot = report.get("bootstrap_strict_vs_old_t5") or {}
    best = report.get("best_holdout_t5") or {}
    strategy_name = _text(best.get("strategy_name", "严格口径"))
    mean_diff = _num(boot.get("mean_diff"), np.nan)
    ci_low = _num(boot.get("ci_low"), np.nan)
    ci_high = _num(boot.get("ci_high"), np.nan)
    html_path = _text(report.get("html_path", path.with_name("robustness_report.html")))
    if np.isfinite(mean_diff) and np.isfinite(ci_low) and np.isfinite(ci_high):
        plain = (
            f"{strategy_name}相对原口径T+5加权得分高{mean_diff * 100:.1f}个百分点，"
            f"95% bootstrap区间为{ci_low * 100:.1f}至{ci_high * 100:.1f}个百分点。"
        )
    else:
        plain = _text(report.get("plain_conclusion", "历史回放稳健性检查样本不足。"))
    return {
        "has_data": True,
        "plain": plain,
        "report": report,
        "bootstrap": boot,
        "report_path": str(path),
        "html_path": html_path,
    }


def update_model_governance(
    report: dict,
    features: pd.DataFrame,
    signal_ledger_path: str | Path,
    evaluation_ledger_path: str | Path,
    governance_report_path: str | Path,
    neutral_bp: float = 1.0,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
) -> dict:
    protocol = report.get("feature_spec_version")
    signal_ledger_path = protocol_ledger_path(signal_ledger_path, protocol)
    evaluation_ledger_path = protocol_ledger_path(evaluation_ledger_path, protocol)
    governance_report_path = protocol_ledger_path(governance_report_path, protocol)
    _validate_valuation_features(features, report)
    signal_ledger = _load_csv(signal_ledger_path)
    _verify_ledger_identity(signal_ledger, report)
    evaluations = build_multi_horizon_evaluations(signal_ledger, features, horizons=horizons, neutral_bp=neutral_bp)
    if protocol == PREVIOUS_CLOSE_SPEC:
        archived = _load_csv(evaluation_ledger_path)
        _verify_ledger_identity(archived, report)
        if not archived.empty:
            settled = archived.loc[archived["status"].eq("evaluated")]
            if not settled.empty:
                fresh = evaluations[~evaluations["evaluation_id"].isin(settled["evaluation_id"])] if not evaluations.empty else evaluations
                evaluations = pd.concat([settled, fresh], ignore_index=True)
    evaluation_ledger_path.parent.mkdir(parents=True, exist_ok=True)
    evaluations.to_csv(evaluation_ledger_path, index=False, encoding="utf-8-sig")

    performance = performance_monitor(evaluations)
    data_drift = data_drift_monitor(features)
    prediction_drift = prediction_drift_monitor(signal_ledger)
    retrain = retrain_decision(performance, data_drift, prediction_drift, evaluations, report)
    if protocol == PREVIOUS_CLOSE_SPEC:
        historical_replay = {"has_data": False, "plain": "新协议的历史回放报告尚未登记。"}
        historical_replay_robustness = {"has_data": False, "plain": "新协议的历史稳健性报告尚未登记。"}
    else:
        historical_replay = historical_replay_monitor()
        historical_replay_robustness = historical_replay_robustness_monitor()
    current_data_end = _text(report.get("data_end", ""))
    latest = evaluations[
        _column_or_default(evaluations, "status").astype(str).eq("evaluated")
        & _column_or_default(evaluations, "evaluated_on").astype(str).eq(current_data_end)
    ].copy() if not evaluations.empty else pd.DataFrame()
    latest_records = latest.sort_values(["horizon_days", "tenor_label"]).replace({np.nan: None}).to_dict(orient="records") if not latest.empty else []

    result = {
        "enabled": True,
        **({"feature_spec_version": protocol,
            "latest_h5_evaluations": [row for row in latest_records if row["horizon_days"] == 5]}
           if protocol == PREVIOUS_CLOSE_SPEC else {}),
        "version": 2 if protocol == PREVIOUS_CLOSE_SPEC else GOVERNANCE_VERSION,
        "evaluation_ledger_path": str(evaluation_ledger_path),
        "governance_report_path": str(governance_report_path),
        "horizons": list(horizons),
        "performance": performance,
        "data_drift": data_drift,
        "prediction_drift": prediction_drift,
        "historical_replay": historical_replay,
        "historical_replay_robustness": historical_replay_robustness,
        "retrain_decision": retrain,
        "latest_multi_horizon_evaluations": latest_records[:24],
    }
    result = _jsonable(result)
    governance_report_path = Path(governance_report_path)
    governance_report_path.parent.mkdir(parents=True, exist_ok=True)
    governance_report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
