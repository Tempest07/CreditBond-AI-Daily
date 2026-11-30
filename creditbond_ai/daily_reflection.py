from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .interbank_calendar import interbank_session_offset, previous_interbank_trading_day
from .model_editions import EDITION_IDENTITIES


LABELS = ["看空", "看多", "震荡"]
ACTIVE_DIRECTIONS = {"看空", "看多"}
DEFAULT_NEUTRAL_BP = 1.0
REFLECTION_VERSION = 2
PREVIOUS_CLOSE_SPEC = "dm-previous-close-v2"


def protocol_ledger_path(path: str | Path, feature_spec_version: str | None) -> Path:
    path = Path(path)
    if path.parent.name == PREVIOUS_CLOSE_SPEC and feature_spec_version != PREVIOUS_CLOSE_SPEC:
        raise ValueError("旧协议不能写入前收盘协议账本目录")
    if feature_spec_version == PREVIOUS_CLOSE_SPEC and path.parent.name != PREVIOUS_CLOSE_SPEC:
        return path.parent / PREVIOUS_CLOSE_SPEC / path.name
    return path


def _verify_ledger_identity(ledger: pd.DataFrame, report: dict) -> None:
    if ledger.empty:
        return
    if report.get("feature_spec_version") != PREVIOUS_CLOSE_SPEC:
        if "feature_spec_version" in ledger and ledger["feature_spec_version"].eq(PREVIOUS_CLOSE_SPEC).any():
            raise ValueError("旧协议不能读取前收盘协议账本")
        return
    for column, value in (("feature_spec_version", PREVIOUS_CLOSE_SPEC),
                          ("model_edition_key", report["model_edition"]["key"])):
        if column not in ledger or not ledger[column].eq(value).all():
            raise ValueError(f"复盘账本与本次日报的 {column} 不一致")


def _report_dates(report: dict) -> dict:
    signal = date.fromisoformat(report["signal_date"])
    valuation = date.fromisoformat(report["valuation_date"])
    if report["data_end"] != valuation.isoformat() or previous_interbank_trading_day(signal) != valuation:
        raise ValueError("日报估值起点必须是发报日前一银行间现券交易日")
    if interbank_session_offset(valuation, 5).isoformat() != report["evaluation_end_date"]:
        raise ValueError("日报H5终点与银行间现券交易日历不一致")
    edition = report["model_edition"]["key"]
    if edition not in EDITION_IDENTITIES:
        raise ValueError(f"未知日报模型版本 {edition}")
    return {
        "feature_spec_version": PREVIOUS_CLOSE_SPEC,
        "model_edition_key": edition,
        "signal_date": signal.isoformat(),
        "valuation_date": valuation.isoformat(),
        "evaluation_end_date": report["evaluation_end_date"],
    }


def _member_threshold(report: dict, target: str, count: int) -> float | None:
    members = [item["result"] for item in report.get("predictions", [])
               if item.get("ok") and (item.get("result") or {}).get("target_col") == target]
    if not members or len(members) != count:
        return None
    values = [_num(member.get("theta_yield_percentage_points"), np.nan) for member in members]
    if any(member.get("horizon_days") != 5 for member in members):
        return None
    if all(np.isfinite(x) and x >= 0 and x == values[0] for x in values):
        return values[0]
    return None


def previous_close_window_text(report: dict) -> str:
    return (f"发报日 {report['signal_date']} · 前收盘估值日 {report['valuation_date']} · "
            f"第5个银行间交易日 {report['evaluation_end_date']}")


def h5_review_lines(report: dict) -> list[str]:
    """H5 label thresholds and newly settled outcomes, shared by both report formats."""
    lines = []
    cutoffs = []
    for tenor in (report.get("market_snapshot") or {}).get("tenors", []):
        ensemble = tenor.get("ensemble_prediction") or {}
        theta = _member_threshold(report, tenor.get("credit_col", ""), ensemble.get("model_count", 0))
        display = "缺少一致的成员阈值" if theta is None else f"{theta * 100:.6g} bp"
        cutoffs.append(f"{tenor.get('label', '')} {display}")
    if cutoffs:
        lines.append("本期各期限收益率绝对变动的训练阈值为" + "，".join(cutoffs) + "。")
    governance = report.get("model_governance") or {}
    rows = governance.get("latest_h5_evaluations", governance.get("latest_multi_horizon_evaluations", []))
    matured = [row for row in rows if row.get("horizon_days") == 5]
    for row in matured:
        lines.append(f"{row['tenor_label']} · 发报日 {row['signal_date']} · 估值起点 {row['valuation_date']} · "
                     f"第五日终 {row['realized_date']} · 训练阈值 {row['neutral_bp']:.6g} bp · "
                     f"变动 {_fmt_bp(row['realized_change_bp'])} · 模型三类判断 {row['predicted_model_class']} · "
                     f"实际 {row['actual_direction']} · {'命中' if row['model_class_hit'] else '未命中'}。")
    if not matured:
        lines.append("本期暂无已完成评分的H5记录。")
    return lines


def _validate_valuation_features(features: pd.DataFrame, report: dict) -> None:
    if report.get("feature_spec_version") != PREVIOUS_CLOSE_SPEC:
        return
    dates = _date_series(features)
    if dates.empty or dates.isna().any() or dates.duplicated().any() or dates.max() != report["valuation_date"]:
        raise ValueError("估值表必须含唯一日期且结束于日报声明的前一交易日")


def _num(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if np.isfinite(out) else default


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    return str(value)


def _fmt_bp(value: Any) -> str:
    number = _num(value, np.nan)
    if not np.isfinite(number):
        return "暂无"
    return f"{number:+.1f}bp"


def _fmt_pct(value: Any) -> str:
    number = _num(value, np.nan)
    if not np.isfinite(number):
        return "暂无"
    return f"{number * 100:.1f}%"


def _actual_direction(change_bp: float, neutral_bp: float) -> str:
    if change_bp > neutral_bp:
        return "看空"
    if change_bp < -neutral_bp:
        return "看多"
    return "震荡"


def _prediction_direction(row: pd.Series | dict) -> str:
    direction = _text(row.get("display_direction", ""))
    if direction in ACTIVE_DIRECTIONS:
        return direction
    prediction = _text(row.get("display_prediction", ""))
    if "空" in prediction:
        return "看空"
    if "多" in prediction:
        return "看多"
    return "震荡"


def _classify_reflection_result(row: pd.Series, predicted_direction: str, actual_direction: str) -> str:
    display_prediction = _text(row.get("display_prediction", ""))
    if display_prediction in {"震荡偏多", "震荡偏空"}:
        if actual_direction == predicted_direction:
            return "对了"
        if actual_direction == "震荡":
            return "基本对"
        return "错了"
    return "对了" if predicted_direction == actual_direction else "错了"


def _safe_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if pd.isna(value) if not isinstance(value, (str, bytes, list, dict, tuple)) else False:
        return None
    return value


def _column_or_default(df: pd.DataFrame, column: str, default: Any = "") -> pd.Series:
    if column in df.columns:
        return df[column]
    return pd.Series([default] * len(df), index=df.index)


def _boolish(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = _text(value).strip().lower()
    return text in {"1", "true", "yes", "y", "是", "有效信号"}


def build_today_signal_rows(report: dict) -> list[dict]:
    rows: list[dict] = []
    run_date = _text(report.get("run_date", ""))
    prediction_date = _text(report.get("data_end", ""))
    dates = _report_dates(report) if report.get("feature_spec_version") == PREVIOUS_CLOSE_SPEC else {}
    for tenor in (report.get("market_snapshot") or {}).get("tenors", []) or []:
        ensemble = tenor.get("ensemble_prediction") or {}
        probabilities = ensemble.get("probabilities") or {}
        credit_col = _text(tenor.get("credit_col", ""))
        if not credit_col or not probabilities:
            continue
        model_count = int(_num(ensemble.get("model_count", 0), 0))
        signal_id = f"{prediction_date}|{credit_col}"
        horizon_fields = {}
        if dates:
            signal_id = f"{PREVIOUS_CLOSE_SPEC}|{dates['model_edition_key']}|{dates['signal_date']}|{credit_col}"
            horizon_fields = {
                "horizon_days": 1, "label_basis": "H1启发式噪声阈值",
                "theta_yield_percentage_points": _member_threshold(report, credit_col, model_count),
            }
        rows.append(
            {
                **dates, **horizon_fields,
                "signal_id": signal_id,
                "run_date": run_date,
                "prediction_date": prediction_date,
                "target_col": credit_col,
                "treasury_col": _text(tenor.get("treasury_col", "")),
                "tenor_label": _text(tenor.get("label", "")),
                "display_prediction": _text(ensemble.get("display_prediction", "")),
                "display_direction": _text(ensemble.get("display_direction", "")),
                "display_strength": _text(ensemble.get("display_strength", "")),
                "strict_prediction": _text(ensemble.get("threshold_prediction", "")),
                "direction_prediction": _text(ensemble.get("direction_prediction", "")),
                "is_active": bool(ensemble.get("is_active", False)),
                "model_count": model_count,
                "model_dirs": _safe_json(ensemble.get("model_dirs") or []),
                "prob_bearish": _num(probabilities.get("看空", 0.0)),
                "prob_bullish": _num(probabilities.get("看多", 0.0)),
                "prob_range": _num(probabilities.get("震荡", 0.0)),
                "direction_prob": _num(ensemble.get("direction_prob", 0.0)),
                "range_prob": _num(ensemble.get("range_prob", 0.0)),
                "margin_vs_range": _num(ensemble.get("margin_vs_range", 0.0)),
                "latest_yield": _num(tenor.get("latest_yield", np.nan), np.nan),
                "signal_day_change_1d_bp": _num(tenor.get("change_1d_bp", np.nan), np.nan),
                "signal_day_change_5d_bp": _num(tenor.get("change_5d_bp", np.nan), np.nan),
                "signal_day_spread_bp": _num(tenor.get("spread_latest_bp", np.nan), np.nan),
                "signal_day_spread_change_20d_bp": _num(tenor.get("spread_change_20d_bp", np.nan), np.nan),
                "status": "pending",
                "evaluated_on": "",
                "realized_date": "",
                "realized_change_bp": np.nan,
                "actual_direction": "",
                "reflection_result": "",
                "reflection_reason": "",
                "reason_tags": "",
                "treasury_change_bp": np.nan,
                "spread_change_bp": np.nan,
                "neutral_bp": np.nan,
                "reflection_version": 3 if dates else REFLECTION_VERSION,
            }
        )
    return rows


def _date_series(features: pd.DataFrame) -> pd.Series:
    dates = pd.to_datetime(features["date"], errors="coerce")
    return dates.dt.strftime("%Y-%m-%d")


def _value_on(features: pd.DataFrame, date_text: str, col: str) -> float | None:
    if not date_text or col not in features.columns:
        return None
    dates = _date_series(features)
    matched = features.loc[dates.eq(date_text), col]
    if matched.empty:
        return None
    value = pd.to_numeric(matched.iloc[-1], errors="coerce")
    return float(value) if pd.notna(value) and np.isfinite(value) else None


def _next_feature_date(features: pd.DataFrame, after_date: str) -> str:
    dates = sorted(_date_series(features).dropna().unique().tolist())
    for item in dates:
        if item > after_date:
            return item
    return ""


def _driver_text(treasury_change_bp: float | None, spread_change_bp: float | None) -> tuple[str, str]:
    if treasury_change_bp is None or spread_change_bp is None:
        return "", ""
    if not np.isfinite(treasury_change_bp) or not np.isfinite(spread_change_bp):
        return "", ""
    if abs(treasury_change_bp) >= abs(spread_change_bp) * 1.2:
        return "利率端主导", f"国债端变化 {_fmt_bp(treasury_change_bp)}，大于信用利差变化 {_fmt_bp(spread_change_bp)}，更像是无风险利率端主导。"
    if abs(spread_change_bp) >= abs(treasury_change_bp) * 1.2:
        return "利差端主导", f"信用利差变化 {_fmt_bp(spread_change_bp)}，大于国债端变化 {_fmt_bp(treasury_change_bp)}，更像是信用利差端主导。"
    return "利率利差共同驱动", f"国债端变化 {_fmt_bp(treasury_change_bp)}，信用利差变化 {_fmt_bp(spread_change_bp)}，两端共同影响。"


def _reflection_reason(
    row: pd.Series,
    predicted_direction: str,
    actual_direction: str,
    change_bp: float,
    result: str,
    neutral_bp: float,
    treasury_change_bp: float | None,
    spread_change_bp: float | None,
) -> tuple[str, list[str]]:
    tags: list[str] = []
    reasons: list[str] = [
        f"昨日信号按“{predicted_direction}”评价，实际次日收益率变化 {_fmt_bp(change_bp)}，实际方向为“{actual_direction}”。"
    ]
    if row.get("feature_spec_version") == PREVIOUS_CLOSE_SPEC:
        reasons[0] = (f"发报日 {row['signal_date']}，前收盘估值日 {row['valuation_date']}。"
                      f"H1启发式复盘按“{predicted_direction}”评价，收益率变化 {_fmt_bp(change_bp)}，实际为“{actual_direction}”。")
    driver_tag, driver_sentence = _driver_text(treasury_change_bp, spread_change_bp)
    if driver_tag:
        tags.append(driver_tag)
        reasons.append(driver_sentence)

    direction_prob = _num(row.get("direction_prob", np.nan), np.nan)
    range_prob = _num(row.get("range_prob", np.nan), np.nan)
    margin = _num(row.get("margin_vs_range", np.nan), np.nan)
    strength = _text(row.get("display_strength", ""))
    active = _boolish(row.get("is_active", False))

    if result == "对了":
        tags.append("方向兑现")
        if np.isfinite(direction_prob):
            reasons.append(f"方向概率为 {_fmt_pct(direction_prob)}，震荡概率为 {_fmt_pct(range_prob)}，信号在次日得到验证。")
        return " ".join(reasons), tags
    if result == "基本对":
        tags.extend(["主判断兑现", "偏向未兑现"])
        reasons.append("昨日是“震荡偏多/偏空”这类倾向信号，实际落在震荡区间，说明震荡主判断兑现，但方向偏向没有兑现。")
        return " ".join(reasons), tags

    tags.append("方向未兑现")
    if abs(change_bp) <= max(neutral_bp * 2.0, 0.1):
        tags.append("噪声区间")
        reasons.append("实际变化接近噪声区间，一日复盘对这种小幅波动会比较敏感。")
    if strength != "强信号" or not active:
        tags.append("信号不强")
        reasons.append("昨日展示的是倾向或弱信号，不是强信号，说明模型本身并没有给出高置信单边判断。")
    if np.isfinite(margin) and margin < 0.05:
        tags.append("相对震荡优势不足")
        reasons.append(f"方向概率相对震荡概率只高 {margin * 100:+.1f} 个百分点，优势不够厚。")
    prior_1d = _num(row.get("signal_day_change_1d_bp", np.nan), np.nan)
    prior_5d = _num(row.get("signal_day_change_5d_bp", np.nan), np.nan)
    if np.isfinite(prior_1d) and np.sign(prior_1d) != 0 and np.sign(prior_1d) != np.sign(change_bp):
        tags.append("短线反转")
        reasons.append(f"信号日前一日变化为 {_fmt_bp(prior_1d)}，次日反向，可能是短线趋势反转。")
    elif np.isfinite(prior_5d) and np.sign(prior_5d) != 0 and np.sign(prior_5d) != np.sign(change_bp):
        tags.append("近五日趋势反转")
        reasons.append(f"信号日前五日变化为 {_fmt_bp(prior_5d)}，次日反向，可能是近五日趋势反转。")
    if _num(row.get("model_count", 0), 0) < 3:
        tags.append("模型数量偏少")
        reasons.append("该期限可用模型数量不足三个，集成稳定性相对弱。")
    return " ".join(reasons), tags


def evaluate_due_signals(ledger: pd.DataFrame, features: pd.DataFrame, neutral_bp: float = DEFAULT_NEUTRAL_BP) -> pd.DataFrame:
    if ledger.empty or features.empty or "date" not in features.columns:
        return ledger
    out = ledger.copy()
    dates = _date_series(features)
    current_date = dates.dropna().max() if not dates.dropna().empty else ""
    for idx, row in out.iterrows():
        version = int(_num(row.get("reflection_version", 0), 0))
        if _text(row.get("status", "")) == "evaluated" and version >= REFLECTION_VERSION:
            continue
        prediction_date = _text(row.get("prediction_date", ""))
        target_col = _text(row.get("target_col", ""))
        if not prediction_date or not target_col or target_col not in features.columns:
            continue
        if row.get("feature_spec_version") == PREVIOUS_CLOSE_SPEC:
            realized_date = interbank_session_offset(date.fromisoformat(prediction_date), 1).isoformat()
        else:
            realized_date = _next_feature_date(features, prediction_date)
        if not realized_date or (current_date and realized_date > current_date):
            continue
        start_value = _value_on(features, prediction_date, target_col)
        end_value = _value_on(features, realized_date, target_col)
        if start_value is None or end_value is None:
            continue
        change_bp = (end_value - start_value) * 100.0
        actual_direction = _actual_direction(change_bp, neutral_bp)
        predicted_direction = _prediction_direction(row)
        result = _classify_reflection_result(row, predicted_direction, actual_direction)

        treasury_change_bp = np.nan
        spread_change_bp = np.nan
        treasury_col = _text(row.get("treasury_col", ""))
        if treasury_col and treasury_col in features.columns:
            treasury_start = _value_on(features, prediction_date, treasury_col)
            treasury_end = _value_on(features, realized_date, treasury_col)
            if treasury_start is not None and treasury_end is not None:
                treasury_change_bp = (treasury_end - treasury_start) * 100.0
                spread_change_bp = change_bp - treasury_change_bp
        reason, tags = _reflection_reason(
            row=row,
            predicted_direction=predicted_direction,
            actual_direction=actual_direction,
            change_bp=change_bp,
            result=result,
            neutral_bp=neutral_bp,
            treasury_change_bp=treasury_change_bp,
            spread_change_bp=spread_change_bp,
        )
        out.loc[idx, "status"] = "evaluated"
        out.loc[idx, "evaluated_on"] = current_date
        out.loc[idx, "realized_date"] = realized_date
        out.loc[idx, "realized_change_bp"] = change_bp
        out.loc[idx, "actual_direction"] = actual_direction
        out.loc[idx, "reflection_result"] = result
        out.loc[idx, "reflection_reason"] = reason
        out.loc[idx, "reason_tags"] = "、".join(dict.fromkeys(tags))
        out.loc[idx, "treasury_change_bp"] = treasury_change_bp
        out.loc[idx, "spread_change_bp"] = spread_change_bp
        out.loc[idx, "neutral_bp"] = neutral_bp
        out.loc[idx, "reflection_version"] = 3 if row.get("feature_spec_version") == PREVIOUS_CLOSE_SPEC else REFLECTION_VERSION
    return out


def _load_ledger(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _merge_today_rows(ledger: pd.DataFrame, today_rows: list[dict]) -> pd.DataFrame:
    today = pd.DataFrame(today_rows)
    if today.empty:
        return ledger
    if ledger.empty:
        return today
    existing = ledger.copy()
    if "signal_id" not in existing.columns:
        existing["signal_id"] = existing["prediction_date"].astype(str) + "|" + existing["target_col"].astype(str)
    today_ids = set(today["signal_id"].astype(str))
    existing = existing[~existing["signal_id"].astype(str).isin(today_ids)].copy()
    return pd.concat([existing, today], ignore_index=True, sort=False)


def _records_for_report(ledger: pd.DataFrame, current_data_end: str) -> list[dict]:
    if ledger.empty:
        return []
    evaluated = ledger[_column_or_default(ledger, "status").astype(str).eq("evaluated")].copy()
    if evaluated.empty:
        return []
    if current_data_end:
        today_eval = evaluated[_column_or_default(evaluated, "evaluated_on").astype(str).eq(current_data_end)].copy()
        if not today_eval.empty or _column_or_default(evaluated, "feature_spec_version").eq(PREVIOUS_CLOSE_SPEC).all():
            evaluated = today_eval
    evaluated = evaluated.sort_values(["realized_date", "tenor_label"]).tail(12)
    return evaluated.replace({np.nan: None}).to_dict(orient="records")


def _summary(ledger: pd.DataFrame, current_data_end: str) -> dict:
    if ledger.empty:
        return {
            "evaluated_count": 0,
            "correct_count": 0,
            "wrong_count": 0,
            "accuracy": None,
            "pending_count": 0,
            "plain": "暂无可复盘的历史信号。今天会先记录新的期限信号，下一次有新交易日数据时自动复盘。",
        }
    status = _column_or_default(ledger, "status").astype(str)
    evaluated = ledger[status.eq("evaluated")].copy()
    pending = ledger[~status.eq("evaluated")].copy()
    result_series = _column_or_default(evaluated, "reflection_result").astype(str)
    correct = evaluated[result_series.eq("对了")]
    partial = evaluated[result_series.eq("基本对")]
    wrong = evaluated[result_series.eq("错了")]
    accuracy = float((len(correct) + len(partial)) / len(evaluated)) if len(evaluated) else None
    today_records = _records_for_report(ledger, current_data_end)
    if today_records:
        today_correct = sum(1 for item in today_records if item.get("reflection_result") == "对了")
        today_partial = sum(1 for item in today_records if item.get("reflection_result") == "基本对")
        today_wrong = sum(1 for item in today_records if item.get("reflection_result") == "错了")
        plain = f"本次复盘 {len(today_records)} 条到期信号，其中 {today_correct} 条方向兑现，{today_partial} 条基本对，{today_wrong} 条未兑现。"
    elif len(pending):
        plain = f"已有 {len(pending)} 条信号等待下一交易日数据，今天先不判对错。"
    else:
        plain = "暂无本次到期复盘，但信号日志已更新。"
    return {
        "evaluated_count": int(len(evaluated)),
        "correct_count": int(len(correct)),
        "partial_count": int(len(partial)),
        "wrong_count": int(len(wrong)),
        "accuracy": accuracy,
        "pending_count": int(len(pending)),
        "plain": plain,
    }


def update_daily_reflection_journal(
    report: dict,
    features: pd.DataFrame,
    ledger_path: str | Path,
    neutral_bp: float = DEFAULT_NEUTRAL_BP,
) -> dict:
    protocol = report.get("feature_spec_version")
    ledger_path = protocol_ledger_path(ledger_path, protocol)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    today_rows = build_today_signal_rows(report)
    ledger = _load_ledger(ledger_path)
    _verify_ledger_identity(ledger, report)
    _validate_valuation_features(features, report)
    ledger = _merge_today_rows(ledger, today_rows)
    ledger = evaluate_due_signals(ledger, features, neutral_bp=neutral_bp)
    if not ledger.empty:
        sort_cols = [col for col in ["prediction_date", "tenor_label", "target_col"] if col in ledger.columns]
        ledger = ledger.sort_values(sort_cols).reset_index(drop=True) if sort_cols else ledger.reset_index(drop=True)
    ledger.to_csv(ledger_path, index=False, encoding="utf-8-sig")
    current_data_end = _text(report.get("data_end", ""))
    records = _records_for_report(ledger, current_data_end)
    return {
        "enabled": True,
        **({"feature_spec_version": protocol, "horizon_days": 1, "label_basis": "H1启发式噪声阈值"}
           if protocol == PREVIOUS_CLOSE_SPEC else {}),
        "neutral_bp": float(neutral_bp),
        "ledger_path": str(ledger_path),
        "today_signal_count": len(today_rows),
        "today_signals": _jsonable(today_rows),
        "latest_evaluations": _jsonable(records),
        "summary": _jsonable(_summary(ledger, current_data_end)),
    }
