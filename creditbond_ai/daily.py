from __future__ import annotations

import json
import re
import html
import shutil
import hashlib
import tempfile
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .data import prepare_wide_data, read_csv_auto
from .canonical_features import FEATURE_SPEC_VERSION, build_canonical_feature_table
from .previous_close import PREVIOUS_CLOSE_VERSION, AUXILIARY_CURVE_ID, CURVE_IDS, build_previous_close_table
from .interbank_calendar import previous_interbank_trading_day, interbank_session_offset, is_interbank_trading_day
from .dm_api import (
    DEFAULT_FALLBACK_RELEASE_LAG_DAYS,
    curve_data_to_edb_like_raw,
    edb_raw_to_point_in_time_wide,
    fetch_bond_yield_curve_data,
    fetch_edb_indicator_data,
    parse_dm_china_datetime,
)
from .daily_reflection import update_daily_reflection_journal, protocol_ledger_path
from .model_governance import update_model_governance
from .model_editions import edition_identity
from .observation_ledger import ledger_is_empty, pending_observations, record_observations
from .predict import predict_latest


@dataclass
class DailyUpdatePaths:
    raw_dir: Path
    processed_dir: Path
    report_dir: Path
    wide_path: Path
    dictionary_path: Path
    model_ready_path: Path
    business_features_path: Path
    features_path: Path
    canonical_audit_path: Path
    availability_ledger_path: Path
    observation_ledger_path: Path
    signal_ledger_path: Path
    signal_evaluation_ledger_path: Path
    model_governance_report_path: Path
    json_report_path: Path
    markdown_report_path: Path
    html_report_path: Path


def _is_enabled(value) -> bool:
    if pd.isna(value):
        return True
    text = str(value).strip().lower()
    return text not in {"0", "false", "否", "no", "n", "disabled", "停用"}


def _safe_name(value: str) -> str:
    text = re.sub(r"[^0-9a-zA-Z_\-\u4e00-\u9fff]+", "_", str(value))
    return re.sub(r"_+", "_", text).strip("_") or "model"


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cell_text(value) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def _canonical_dm_columns(df: pd.DataFrame) -> pd.DataFrame:
    aliases = {
        "indicator_id": {"indicator_id", "indicatorId"},
        "indicator_name": {"indicator_name", "indicatorName"},
        "data_date": {"data_date", "dataDate"},
        "data_value": {"data_value", "dataValue"},
        "basic_indicator_unit": {"basic_indicator_unit", "basicIndicatorUnit"},
        "publish_time": {"publish_time", "publishTime"},
        "data_source": {"data_source", "dataSource"},
        "statistical_frequency": {"statistical_frequency", "statisticalFrequency"},
        "first_seen_time": {"first_seen_time", "firstSeenTime"},
    }
    mapping = {}
    for col in df.columns:
        for canonical, names in aliases.items():
            if str(col) in names:
                mapping[str(col)] = canonical
                break
    return df.rename(columns=mapping)


def load_dm_indicator_config(path: str | Path) -> pd.DataFrame:
    config = read_csv_auto(path)
    if "enabled" in config.columns:
        config = config[config["enabled"].map(_is_enabled)].copy()
    if "indicator_id" not in config.columns:
        raise ValueError("DM指标配置必须包含 indicator_id 列。")
    config["indicator_id"] = config["indicator_id"].astype(str).str.strip()
    config = config[config["indicator_id"].ne("") & config["indicator_id"].str.lower().ne("nan")].copy()
    if config.empty:
        raise ValueError("DM指标配置没有可用的 indicator_id。")
    return config.reset_index(drop=True)


def _existing_max_data_date(path: Path) -> str | None:
    if not path.exists():
        return None
    try:
        existing = _canonical_dm_columns(pd.read_csv(path, encoding="utf-8-sig"))
    except Exception:
        return None
    if "data_date" not in existing.columns or existing.empty:
        return None
    parsed = parse_dm_china_datetime(existing["data_date"]).dropna()
    if parsed.empty:
        return None
    return parsed.max().date().isoformat()


def _write_csv_atomically(frame: pd.DataFrame, path: Path) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        frame.to_csv(temp_path, index=False, encoding="utf-8-sig")
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def _merge_and_save_raw(
    existing_path: Path,
    new_data: pd.DataFrame,
    alias: str | None = None,
    replace_existing: bool = False,
) -> int:
    if replace_existing and new_data.empty:
        raise ValueError(f"全量刷新收到空响应，无法更新原始数据：{existing_path.name}")
    frames = []
    observed_at = pd.Timestamp.now(tz="Asia/Shanghai").tz_localize(None).strftime("%Y-%m-%d %H:%M:%S")
    if existing_path.exists() and not replace_existing:
        existing = _canonical_dm_columns(pd.read_csv(existing_path, encoding="utf-8-sig"))
        existing["_merge_source_order"] = 0
        if "first_seen_time" not in existing.columns:
            existing["first_seen_time"] = ""
        frames.append(existing)
    if not new_data.empty:
        frame = _canonical_dm_columns(new_data.copy())
        if alias:
            frame["alias"] = alias
        if "first_seen_time" not in frame.columns:
            frame["first_seen_time"] = observed_at
        else:
            empty_first_seen = frame["first_seen_time"].isna() | frame["first_seen_time"].astype(str).str.strip().eq("")
            frame.loc[empty_first_seen, "first_seen_time"] = observed_at
        frame["_merge_source_order"] = 1
        frames.append(frame)
    if not frames:
        return 0
    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined = _canonical_dm_columns(combined)
    if "data_date" in combined.columns:
        combined["_data_date_parsed"] = parse_dm_china_datetime(combined["data_date"]).dt.normalize()
        combined["data_date"] = combined["_data_date_parsed"].dt.strftime("%Y-%m-%d")
    else:
        combined["_data_date_parsed"] = pd.NaT
    if "publish_time" in combined.columns:
        parsed_publish = parse_dm_china_datetime(combined["publish_time"])
        combined["publish_time"] = parsed_publish.dt.strftime("%Y-%m-%d %H:%M:%S").fillna("")
    subset = [col for col in ["indicator_id", "_data_date_parsed"] if col in combined.columns]
    if subset:
        combined = combined.sort_values(subset + ["_merge_source_order"]).drop_duplicates(subset=subset, keep="last")
    combined = combined.drop(columns=[c for c in ["_data_date_parsed", "_merge_source_order"] if c in combined.columns])
    existing_path.parent.mkdir(parents=True, exist_ok=True)
    _write_csv_atomically(combined, existing_path)
    return int(len(combined))


def _row_source(row: pd.Series) -> str:
    return (_cell_text(row.get("source", "")) or "edb").strip().lower()


def _is_curve_source(source: str) -> bool:
    return source in {"curve", "curve_func", "yield_curve", "bond_yield_curve", "bond_yield_curve_func"}


def _row_fetch_start(
    row: pd.Series,
    output_file: Path,
    default_start_date: str | None,
    incremental: bool,
    overlap_days: int,
) -> str:
    config_start = _cell_text(row.get("start_date", ""))
    start = default_start_date or config_start
    existing_max = _existing_max_data_date(output_file)
    if incremental and existing_max:
        start_ts = pd.Timestamp(existing_max) - pd.Timedelta(days=overlap_days)
        start = start_ts.date().isoformat()
    if not start:
        indicator_id = _cell_text(row.get("indicator_id", ""))
        raise ValueError(f"{indicator_id} 缺少 start_date，且本地没有历史原始文件。")
    return start


def _chunked(items: list, size: int):
    for index in range(0, len(items), size):
        yield items[index : index + size]


def fetch_dm_raw_incremental(
    config: pd.DataFrame,
    raw_dir: str | Path,
    default_start_date: str | None,
    end_date: str,
    incremental: bool = True,
    overlap_days: int = 15,
    base_url: str | None = None,
    timeout: int = 30,
    observation_ledger_path: str | Path | None = None,
) -> list[dict]:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    source_by_id = {
        str(row["indicator_id"]).strip(): ("curve_func" if _is_curve_source(_row_source(row)) else "edb")
        for _, row in config.iterrows()
    }
    bootstrap_batch = False
    if observation_ledger_path and ledger_is_empty(observation_ledger_path):
        existing_files = sorted(raw_dir.glob("*.csv"))
        if existing_files:
            observed_at = pd.Timestamp.now(tz="Asia/Shanghai").tz_localize(None).strftime("%Y-%m-%d %H:%M:%S")
            for path in existing_files:
                existing = _canonical_dm_columns(pd.read_csv(path, encoding="utf-8-sig"))
                if existing.empty or "indicator_id" not in existing.columns:
                    continue
                indicator_id = str(existing["indicator_id"].dropna().iloc[0]).strip()
                record_observations(
                    existing,
                    observation_ledger_path,
                    source_kind=source_by_id.get(indicator_id, "edb"),
                    observed_at=observed_at,
                    observation_state="bootstrap_assumed",
                )
        else:
            bootstrap_batch = True

    def save_fetched(output_file: Path, data: pd.DataFrame, alias: str, source: str) -> int:
        transaction = nullcontext()
        if observation_ledger_path:
            transaction = pending_observations(
                _canonical_dm_columns(data), observation_ledger_path, source_kind=source,
                observed_at=pd.Timestamp.now(tz="Asia/Shanghai").strftime("%Y-%m-%d %H:%M:%S"),
                observation_state="bootstrap_assumed" if bootstrap_batch else "prospective",
            )
        with transaction:
            return _merge_and_save_raw(output_file, data, alias=alias, replace_existing=not incremental)

    rows = []
    curve_rows = []
    for _, row in config.iterrows():
        indicator_id = str(row["indicator_id"]).strip()
        alias = _cell_text(row.get("alias", ""))
        frequency = _cell_text(row.get("frequency", "")) or _cell_text(row.get("statistical_frequency", "")) or None
        output_file = raw_dir / f"{indicator_id}.csv"
        source = _row_source(row)

        if _is_curve_source(source):
            curve_name = _cell_text(row.get("curve_name", ""))
            curve_term = _cell_text(row.get("curve_term", "")) or _cell_text(row.get("curve_terms", ""))
            if not curve_name or not curve_term:
                raise ValueError(f"{indicator_id} 使用 curve_func 时必须配置 curve_name 和 curve_term。")
            curve_rows.append(
                {
                    "row": row,
                    "indicator_id": indicator_id,
                    "alias": alias,
                    "frequency": frequency or "日",
                    "output_file": output_file,
                    "fetch_start": _row_fetch_start(row, output_file, default_start_date, incremental, overlap_days),
                    "curve_data_source": _cell_text(row.get("curve_data_source", ""))
                    or _cell_text(row.get("data_source", ""))
                    or "18",
                    "curve_name": curve_name,
                    "curve_term": curve_term,
                    "curve_type": _cell_text(row.get("curve_type", "")) or "1",
                }
            )
            continue

        start = _row_fetch_start(row, output_file, default_start_date, incremental, overlap_days)

        data = fetch_edb_indicator_data(
            indicator_id=indicator_id,
            start_date=start,
            end_date=end_date,
            frequency=frequency,
            base_url=base_url,
            timeout=timeout,
        )
        total_rows = save_fetched(output_file, data, alias, "edb")
        rows.append(
            {
                "indicator_id": indicator_id,
                "alias": alias,
                "frequency": frequency or "",
                "fetch_start": start,
                "fetch_end": end_date,
                "new_rows": int(len(data)),
                "total_rows": total_rows,
                "output_file": str(output_file),
            }
        )
    curve_groups: dict[tuple[str, str, str], list[dict]] = {}
    for item in curve_rows:
        key = (str(item["curve_data_source"]), str(item["curve_name"]), str(item["curve_type"]))
        curve_groups.setdefault(key, []).append(item)

    for (curve_data_source, curve_name, curve_type), group in curve_groups.items():
        terms = sorted({str(item["curve_term"]) for item in group}, key=lambda value: float(value))
        by_term: dict[str, list[dict]] = {}
        for item in group:
            by_term.setdefault(str(item["curve_term"]), []).append(item)
        for term_chunk in _chunked(terms, 5):
            fetch_start = min(item["fetch_start"] for term in term_chunk for item in by_term[term])
            data = fetch_bond_yield_curve_data(
                data_source=curve_data_source,
                curve_name=curve_name,
                curve_terms=term_chunk,
                curve_type=curve_type,
                start_date=fetch_start,
                end_date=end_date,
                base_url=base_url,
                timeout=timeout,
            )
            for term in term_chunk:
                for item in by_term[term]:
                    raw_like = curve_data_to_edb_like_raw(
                        data,
                        indicator_id=item["indicator_id"],
                        alias=item["alias"],
                        curve_term=item["curve_term"],
                        frequency=item["frequency"],
                    )
                    total_rows = save_fetched(item["output_file"], raw_like, item["alias"], "curve_func")
                    rows.append(
                        {
                            "indicator_id": item["indicator_id"],
                            "alias": item["alias"],
                            "frequency": item["frequency"],
                            "source": "curve_func",
                            "curve_data_source": curve_data_source,
                            "curve_name": curve_name,
                            "curve_term": item["curve_term"],
                            "curve_type": curve_type,
                            "fetch_start": fetch_start,
                            "fetch_end": end_date,
                            "new_rows": int(len(raw_like)),
                            "total_rows": total_rows,
                            "output_file": str(item["output_file"]),
                        }
                    )
    return rows


def build_daily_paths(
    out_dir: str | Path,
    raw_dir: str | Path | None = None,
    processed_dir: str | Path | None = None,
    report_dir: str | Path | None = None,
) -> DailyUpdatePaths:
    out_dir = Path(out_dir)
    raw = Path(raw_dir) if raw_dir else out_dir / "raw"
    processed = Path(processed_dir) if processed_dir else out_dir / "processed"
    reports = Path(report_dir) if report_dir else out_dir / "reports"
    return DailyUpdatePaths(
        raw_dir=raw,
        processed_dir=processed,
        report_dir=reports,
        wide_path=processed / "dm_wide_latest.csv",
        dictionary_path=processed / "dm_dictionary_latest.csv",
        model_ready_path=processed / "dm_model_ready_latest.csv",
        business_features_path=processed / "dm_features_business_latest.csv",
        features_path=processed / "dm_features_latest.csv",
        canonical_audit_path=processed / "dm_features_canonical_audit.json",
        availability_ledger_path=processed / "dm_availability_ledger.csv",
        observation_ledger_path=processed / "dm_observation_versions.sqlite",
        signal_ledger_path=reports / "daily_signal_reflection_ledger.csv",
        signal_evaluation_ledger_path=reports / "daily_signal_multi_horizon_evaluations.csv",
        model_governance_report_path=reports / "model_governance_report.json",
        json_report_path=reports / "daily_dm_update_report.json",
        markdown_report_path=reports / "daily_dm_update_report.md",
        html_report_path=reports / "daily_dm_update_report.html",
    )


def find_model_dirs(model_dirs: Iterable[str] | None = None, models_root: str | Path | None = None) -> list[Path]:
    found: list[Path] = []
    for item in model_dirs or []:
        if not item:
            continue
        path = Path(item)
        if (path / "model.pt").exists():
            found.append(path)
    if models_root:
        root = Path(models_root)
        if root.exists():
            for model_file in sorted(root.rglob("model.pt")):
                found.append(model_file.parent)
    unique = []
    seen = set()
    for path in found:
        key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def _summarize_prediction(result: dict) -> str:
    probs = result.get("probabilities", {})
    prob_text = "，".join(f"{k} {float(v):.2%}" for k, v in probs.items())
    return f"{result.get('prediction', '')}（{prob_text}）"


def _valid_predictions(report: dict) -> list[dict]:
    return [item["result"] for item in report.get("predictions", []) if item.get("ok") and item.get("result")]


def _average_probabilities(predictions: list[dict]) -> dict[str, float]:
    labels = ["看空", "看多", "震荡"]
    if not predictions:
        return {label: 0.0 for label in labels}
    return {
        label: float(np.mean([item.get("probabilities", {}).get(label, 0.0) for item in predictions]))
        for label in labels
    }


DAILY_SIGNAL_PROB_THRESHOLD = 0.55
DAILY_SIGNAL_MARGIN_VS_RANGE = 0.05
DAILY_DISPLAY_TILT_THRESHOLD = 0.50
DAILY_DISPLAY_STRONG_THRESHOLD = 0.65
LABELS_CN_DISPLAY = ["看空", "看多", "震荡"]
CORE_CURVE_FRESHNESS_COLUMNS = [
    "中债中短期票据到期收益率(AAA):3年",
    "中债中短期票据到期收益率(AAA):5年",
    "中债中短期票据到期收益率(AAA):10年",
    "中债中短期票据到期收益率(AAA+):20年",
]


def _prob_vector(result: dict) -> np.ndarray:
    probs = result.get("probabilities", {})
    if isinstance(probs, dict) and len(probs) >= 3:
        values = list(probs.values())[:3]
        return np.asarray([float(v) for v in values], dtype=float)
    return np.zeros(3, dtype=float)


def _prob_dict_from_vector(values: np.ndarray) -> dict[str, float]:
    return {LABELS_CN_DISPLAY[i]: float(values[i]) for i in range(3)}


def _display_signal_from_threshold(
    threshold: dict,
    tilt_threshold: float = DAILY_DISPLAY_TILT_THRESHOLD,
    strong_threshold: float = DAILY_DISPLAY_STRONG_THRESHOLD,
) -> dict:
    direction = str(threshold.get("direction_prediction", ""))
    direction_prob = float(threshold.get("direction_prob", 0.0))
    if direction not in {"看空", "看多"} or direction_prob < tilt_threshold:
        display_prediction = "震荡"
        display_direction = "震荡"
        display_strength = "信号弱"
    elif direction_prob >= strong_threshold:
        display_prediction = f"强{direction}"
        display_direction = direction
        display_strength = "强信号"
    else:
        display_prediction = "震荡偏多" if direction == "看多" else "震荡偏空"
        display_direction = direction
        display_strength = "倾向信号"
    return {
        "display_prediction": display_prediction,
        "display_direction": display_direction,
        "display_strength": display_strength,
        "display_tilt_threshold": tilt_threshold,
        "display_strong_threshold": strong_threshold,
    }


def _threshold_signal_from_probs(
    probs: np.ndarray,
    min_action_prob: float = DAILY_SIGNAL_PROB_THRESHOLD,
    min_margin_vs_range: float = DAILY_SIGNAL_MARGIN_VS_RANGE,
) -> dict:
    bearish, bullish, range_prob = [float(x) for x in probs]
    raw_label = int(np.argmax(probs))
    if bullish >= bearish:
        direction_label = 1
        direction_prob = bullish
    else:
        direction_label = 0
        direction_prob = bearish
    margin_vs_range = direction_prob - range_prob
    active = direction_prob >= min_action_prob and margin_vs_range >= min_margin_vs_range
    final_label = direction_label if active else 2
    threshold = {
        "raw_label": raw_label,
        "raw_prediction": LABELS_CN_DISPLAY[raw_label],
        "threshold_label": final_label,
        "threshold_prediction": LABELS_CN_DISPLAY[final_label],
        "is_active": bool(active),
        "status": "有效信号" if active else "信号弱",
        "direction_label": direction_label,
        "direction_prediction": LABELS_CN_DISPLAY[direction_label],
        "direction_prob": direction_prob,
        "range_prob": range_prob,
        "margin_vs_range": margin_vs_range,
        "prob_threshold": min_action_prob,
        "margin_threshold": min_margin_vs_range,
    }
    threshold.update(_display_signal_from_threshold(threshold))
    return threshold


def build_ensemble_predictions(predictions: list[dict]) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = {}
    for item in predictions:
        target = str(item.get("target_col", ""))
        if target:
            grouped.setdefault(target, []).append(item)

    ensembles: dict[str, dict] = {}
    for target, items in grouped.items():
        vectors = [_prob_vector(item) for item in items]
        vectors = [vec for vec in vectors if len(vec) == 3 and np.isfinite(vec).all()]
        if not vectors:
            continue
        avg_probs = np.mean(np.vstack(vectors), axis=0)
        threshold = _threshold_signal_from_probs(avg_probs)
        ensembles[target] = {
            "target_col": target,
            "model_count": len(vectors),
            "model_dirs": [str(item.get("model_dir", "")) for item in items],
            "probabilities": _prob_dict_from_vector(avg_probs),
            **threshold,
        }
    return ensembles


def _model_history_stats(model_dir: str | Path) -> dict:
    model_dir = Path(model_dir)
    metrics_path = model_dir / "metrics.json"
    predictions_path = model_dir / "test_predictions.csv"
    stats = {
        "has_history": False,
        "accuracy": None,
        "macro_f1": None,
        "total_return_proxy": None,
        "active_signal_ratio": None,
        "test_start": "",
        "test_end": "",
        "test_count": 0,
    }
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            report = metrics.get("classification_report", {})
            backtest = metrics.get("backtest", {})
            stats.update(
                {
                    "has_history": True,
                    "accuracy": report.get("accuracy"),
                    "macro_f1": report.get("macro avg", {}).get("f1-score"),
                    "total_return_proxy": backtest.get("total_return_proxy"),
                    "active_signal_ratio": backtest.get("active_signal_ratio"),
                }
            )
        except Exception:
            pass
    if predictions_path.exists():
        try:
            pred = pd.read_csv(predictions_path, encoding="utf-8-sig")
            if "date" in pred.columns and not pred.empty:
                dates = pd.to_datetime(pred["date"])
                stats.update(
                    {
                        "has_history": True,
                        "test_start": dates.min().strftime("%Y-%m-%d"),
                        "test_end": dates.max().strftime("%Y-%m-%d"),
                        "test_count": int(len(pred)),
                    }
                )
        except Exception:
            pass
    return stats


def _series_points(df: pd.DataFrame, col: str) -> list[dict]:
    sub = df[["date", col]].dropna()
    return [
        {"date": pd.to_datetime(row["date"]).strftime("%Y-%m-%d"), "value": float(row[col])}
        for _, row in sub.iterrows()
    ]


def _session_change_bp(yields: pd.Series, periods: int) -> float | None:
    if len(yields) <= periods:
        return None
    change = yields.iloc[-1] - yields.iloc[-1 - periods]
    return float(change) * 100.0 if pd.notna(change) else None


def _latest_value(points: list[dict]) -> float | None:
    return float(points[-1]["value"]) if points else None


def _find_column(columns: Iterable[str], candidates: list[str]) -> str | None:
    available = set(columns)
    for candidate in candidates:
        if candidate in available:
            return candidate
    return None


def build_market_snapshot(features: pd.DataFrame, predictions: list[dict]) -> dict:
    columns = list(features.columns)
    prediction_by_target = {}
    for item in predictions:
        target = str(item.get("target_col", ""))
        if target and target not in prediction_by_target:
            prediction_by_target[target] = item
    ensemble_by_target = build_ensemble_predictions(predictions)
    tenor_specs = [
        {
            "label": "3年",
            "credit_candidates": ["中债中短期票据到期收益率(AAA):3年"],
            "treasury_candidates": ["中债国债到期收益率:3年"],
            "note": "AAA中短期票据3年",
        },
        {
            "label": "5年",
            "credit_candidates": ["中债中短期票据到期收益率(AAA):5年"],
            "treasury_candidates": ["中债国债到期收益率:5年"],
            "note": "AAA中短期票据5年",
        },
        {
            "label": "10年",
            "credit_candidates": ["中债中短期票据到期收益率(AAA):10年"],
            "treasury_candidates": ["中债国债到期收益率:10年"],
            "note": "AAA中短期票据10年",
        },
        {
            "label": "20年",
            "credit_candidates": ["中债中短期票据到期收益率(AAA+):20年"],
            "treasury_candidates": ["中债国债到期收益率:20年"],
            "note": "预测对象：AAA+中短期票据20年",
        },
    ]
    history = features.tail(21)
    chart = history.tail(20)
    tenors = []
    for spec in tenor_specs:
        credit_col = _find_column(columns, spec["credit_candidates"])
        treasury_col = _find_column(columns, spec["treasury_candidates"])
        credit = history[credit_col] if credit_col else pd.Series(dtype=float)
        points = _series_points(chart, credit_col) if credit_col else []
        spread = pd.Series(dtype=float)
        spread_points = []
        if credit_col and treasury_col:
            spread = credit - history[treasury_col]
            spread_points = _series_points(chart.assign(_spread=spread * 100.0), "_spread")
        model_prediction = prediction_by_target.get(credit_col or "")
        ensemble_prediction = ensemble_by_target.get(credit_col or "")
        tenors.append(
            {
                "label": spec["label"],
                "credit_col": credit_col or "",
                "treasury_col": treasury_col or "",
                "note": spec["note"],
                "available": bool(points),
                "latest_date": points[-1]["date"] if points else "",
                "latest_yield": _latest_value(points),
                "change_1d_bp": _session_change_bp(credit, 1),
                "change_5d_bp": _session_change_bp(credit, 5),
                "change_20d_bp": _session_change_bp(credit, 20),
                "yield_points": points,
                "spread_latest_bp": _latest_value(spread_points),
                "spread_change_20d_bp": _session_change_bp(spread, 20),
                "spread_points": spread_points,
                "model_prediction": model_prediction,
                "ensemble_prediction": ensemble_prediction,
            }
        )
    return {
        "chart_start": pd.to_datetime(features["date"]).tail(20).min().strftime("%Y-%m-%d") if not features.empty else "",
        "chart_end": pd.to_datetime(features["date"]).tail(20).max().strftime("%Y-%m-%d") if not features.empty else "",
        "tenors": tenors,
    }


def audit_curve_freshness(dictionary_path: str | Path, features: pd.DataFrame) -> dict:
    if features.empty or "date" not in features.columns:
        return {"status": "unknown", "plain": "暂无特征数据，无法检查曲线新鲜度。"}
    feature_end = pd.to_datetime(features["date"], errors="coerce").max()
    if pd.isna(feature_end):
        return {"status": "unknown", "plain": "特征表日期无法解析，无法检查曲线新鲜度。"}
    path = Path(dictionary_path)
    if not path.exists():
        return {
            "status": "unknown",
            "plain": "缺少数据字典，无法检查曲线新鲜度。",
            "feature_end": feature_end.strftime("%Y-%m-%d"),
        }
    try:
        dictionary = read_csv_auto(path)
    except Exception as exc:
        return {
            "status": "unknown",
            "plain": f"数据字典读取失败，无法检查曲线新鲜度：{exc}",
            "feature_end": feature_end.strftime("%Y-%m-%d"),
        }
    if "列名" not in dictionary.columns or "最晚可用日" not in dictionary.columns:
        return {
            "status": "unknown",
            "plain": "数据字典缺少最晚可用日字段，无法检查曲线新鲜度。",
            "feature_end": feature_end.strftime("%Y-%m-%d"),
        }
    rows = dictionary[dictionary["列名"].astype(str).isin(CORE_CURVE_FRESHNESS_COLUMNS)].copy()
    if rows.empty:
        return {
            "status": "unknown",
            "plain": "数据字典没有找到核心信用曲线字段，无法检查曲线新鲜度。",
            "feature_end": feature_end.strftime("%Y-%m-%d"),
        }
    rows["_latest_available"] = pd.to_datetime(rows["最晚可用日"], errors="coerce")
    latest_available = rows["_latest_available"].max()
    if pd.isna(latest_available):
        return {
            "status": "unknown",
            "plain": "核心信用曲线最晚可用日无法解析。",
            "feature_end": feature_end.strftime("%Y-%m-%d"),
        }
    stale_days = int((feature_end.normalize() - latest_available.normalize()).days)
    status = "ok" if stale_days <= 3 else "stale"
    plain = (
        f"核心信用曲线最晚可用日为{latest_available.strftime('%Y-%m-%d')}，"
        f"特征表结束日为{feature_end.strftime('%Y-%m-%d')}，相差{stale_days}天。"
    )
    if status == "stale":
        plain += " 当前结果可能包含前值填充的空转日期，正式使用前应先刷新DM数据或改用真实曲线可用日过滤。"
    return {
        "status": status,
        "plain": plain,
        "feature_end": feature_end.strftime("%Y-%m-%d"),
        "latest_curve_available": latest_available.strftime("%Y-%m-%d"),
        "stale_days": stale_days,
        "checked_columns": rows["列名"].astype(str).tolist(),
    }


def _tenor_ensemble_items(report: dict) -> list[dict]:
    tenors = (report.get("market_snapshot") or {}).get("tenors", []) or []
    items = []
    for tenor in tenors:
        ensemble = tenor.get("ensemble_prediction") or {}
        probabilities = ensemble.get("probabilities") or {}
        if not probabilities:
            continue
        threshold_prediction = str(ensemble.get("threshold_prediction") or ensemble.get("raw_prediction") or "")
        raw_prediction = str(ensemble.get("direction_prediction") or ensemble.get("raw_prediction") or threshold_prediction)
        display_prediction = str(ensemble.get("display_prediction") or threshold_prediction)
        display_direction = str(ensemble.get("display_direction") or threshold_prediction)
        items.append(
            {
                "label": str(tenor.get("label") or tenor.get("credit_col") or "未命名期限"),
                "threshold_prediction": threshold_prediction,
                "raw_prediction": raw_prediction,
                "display_prediction": display_prediction,
                "display_direction": display_direction,
                "display_strength": str(ensemble.get("display_strength") or ""),
                "is_active": bool(ensemble.get("is_active")),
                "probabilities": probabilities,
            }
        )
    return items


def _average_probability_dicts(probability_dicts: list[dict[str, float]]) -> dict[str, float]:
    labels = ["看空", "看多", "震荡"]
    if not probability_dicts:
        return {label: 0.0 for label in labels}
    return {
        label: float(np.mean([float(item.get(label, 0.0)) for item in probability_dicts]))
        for label in labels
    }


def _term_list(items: list[dict]) -> str:
    labels = [item["label"] for item in items]
    return "、".join(labels) if labels else "无"


def _signal_summary(report: dict) -> dict:
    predictions = _valid_predictions(report)
    if not predictions:
        return {
            "title": "今日只完成数据更新",
            "direction": "暂无预测",
            "tone": "neutral",
            "strength": "无",
            "plain": "本次没有可展示的模型预测结果，可以先检查模型目录是否配置正确。",
            "avg_probabilities": _average_probabilities([]),
        }

    tenor_items = _tenor_ensemble_items(report)
    if tenor_items:
        avg = _average_probability_dicts([item["probabilities"] for item in tenor_items])
        display_counts = Counter(item["display_direction"] for item in tenor_items)
        display_bearish = [item for item in tenor_items if item["display_direction"] == "看空"]
        display_bullish = [item for item in tenor_items if item["display_direction"] == "看多"]
        strict_active_count = sum(1 for item in tenor_items if item["is_active"])
        display_active_count = len(display_bearish) + len(display_bullish)
        strong_count = sum(1 for item in tenor_items if item["display_strength"] == "强信号")
        display_rule = (f"方向概率达到 {DAILY_DISPLAY_TILT_THRESHOLD * 100:g}% 显示倾向，"
                        f"达到 {DAILY_DISPLAY_STRONG_THRESHOLD * 100:g}% 显示强信号")

        if display_bearish and display_bullish:
            direction = "期限分化"
        elif display_counts.get("看空", 0) > 0:
            direction = "看空"
        elif display_counts.get("看多", 0) > 0:
            direction = "看多"
        elif display_counts.get("震荡", 0) > 0:
            direction = "震荡"
        else:
            direction = max(avg, key=avg.get)

        if direction == "看空":
            tone = "bearish"
            title = "期限信号汇总，综合偏看空"
            plain = "四个期限综合看，模型更担心信用债收益率上行，债券价格可能承压，因此不宜把它理解成追多信号。"
        elif direction == "看多":
            tone = "bullish"
            title = "期限信号汇总，综合偏看多"
            plain = "四个期限综合看，模型更倾向信用债收益率下行，这通常有利于债券价格表现，但仍需要结合资金面和信用事件复核。"
        elif direction == "期限分化":
            tone = "range"
            title = "期限方向分化，暂无单边综合信号"
            plain = "四个期限没有形成统一方向，当前更适合按期限结构分化处理，而不是把它理解成单边看多或单边看空。"
        else:
            tone = "range"
            if display_bearish and display_bullish:
                title = "综合震荡，期限方向分化"
            else:
                title = "综合震荡，方向信号偏弱"
            plain = f"四个期限的方向信号均偏弱，当前更适合作为震荡或观望处理。{display_rule}。"

        display_parts = []
        if display_bearish:
            display_parts.append(f"{_term_list(display_bearish)}震荡偏空")
        if display_bullish:
            display_parts.append(f"{_term_list(display_bullish)}震荡偏多")
        if display_parts:
            plain += f" {display_rule}。本期" + "，".join(display_parts) + "。"
        if strict_active_count < display_active_count:
            plain += (f" 部分期限未达到严格信号门槛。方向概率须至少达到 "
                      f"{DAILY_SIGNAL_PROB_THRESHOLD * 100:g}%，且比震荡概率高出至少 "
                      f"{DAILY_SIGNAL_MARGIN_VS_RANGE * 100:g} 个百分点。")

        top_prob = max(avg.values()) if avg else 0.0
        if direction == "期限分化":
            strength = "分化"
        elif strong_count > 0:
            strength = "较强"
        elif display_active_count > 0:
            strength = "倾向"
        elif strict_active_count == 0:
            strength = "偏弱"
        elif top_prob >= 0.60:
            strength = "较强"
        elif top_prob >= 0.50:
            strength = "中等"
        else:
            strength = "偏弱"

        return {
            "title": title,
            "direction": direction,
            "tone": tone,
            "strength": strength,
            "plain": plain,
            "avg_probabilities": avg,
        }

    labels = [item.get("prediction", "") for item in predictions]
    avg = _average_probabilities(predictions)
    direction = max(avg, key=avg.get)
    top_prob = avg[direction]
    unanimous = len(set(labels)) == 1
    if unanimous:
        title = f"模型一致：{direction}"
    else:
        title = f"模型分歧，综合偏{direction}"

    if not unanimous:
        strength = "偏弱"
    elif top_prob >= 0.70:
        strength = "较强"
    elif top_prob >= 0.55:
        strength = "中等"
    else:
        strength = "偏弱"

    if direction == "看空":
        plain = "模型更担心未来几个交易日信用债收益率上行。收益率上行通常意味着债券价格承压，因此这不是追多信号。"
        tone = "bearish"
    elif direction == "看多":
        plain = "模型更倾向未来几个交易日信用债收益率下行。收益率下行通常有利于债券价格表现，但仍需要结合资金面和信用事件复核。"
        tone = "bullish"
    else:
        plain = "模型更倾向市场维持震荡，方向信号不强。此时更适合维持纪律、观察新增数据，而不是主动加大方向暴露。"
        tone = "range"
    if not unanimous:
        plain += " 不同模型没有完全一致，所以应把它看成谨慎提示，而不是强信号。"

    return {
        "title": title,
        "direction": direction,
        "tone": tone,
        "strength": strength,
        "plain": plain,
        "avg_probabilities": avg,
    }


def _divergence_text(report: dict) -> str:
    predictions = _valid_predictions(report)
    if len(predictions) < 2:
        return "当前可用模型不足两个，暂不能判断模型分歧。"
    labels = [item.get("prediction", "") for item in predictions]
    if len(set(labels)) == 1:
        return f"当前 {len(predictions)} 个模型方向一致，均为“{labels[0]}”。"
    return "当前模型方向不完全一致，应降低信号置信度，并结合资金面、供给和信用事件复核。"


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _probability_rows(probabilities: dict[str, float]) -> str:
    color_class = {"看空": "bar-bearish", "看多": "bar-bullish", "震荡": "bar-range"}
    rows = []
    for label in ["看空", "看多", "震荡"]:
        raw_value = float(probabilities.get(label, 0.0))
        if not np.isfinite(raw_value):
            raw_value = 0.0
        value = float(np.clip(raw_value, 0.0, 1.0))
        value_percent = value * 100.0
        rows.append(
            f"""
            <div class="prob-row">
              <div class="prob-label">{html.escape(label)}</div>
              <div class="prob-track" role="progressbar" aria-label="{html.escape(label)}概率" aria-valuemin="0" aria-valuemax="100" aria-valuenow="{value_percent:.1f}">
                <div class="prob-fill {color_class[label]}" style="width: {_pct(value)}"></div>
              </div>
              <div class="prob-value">{_pct(value)}</div>
            </div>
            """
        )
    return "\n".join(rows)


def _fmt_bp(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "暂无"
    sign = "+" if value > 0 else ""
    return f"{sign}{value:.1f} bp"


def _bp_value_class(value: float | None) -> str:
    if value is None or not np.isfinite(value) or abs(float(value)) < 1e-12:
        return "value-flat"
    return "value-up" if float(value) > 0 else "value-down"


def _fmt_pct_value(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "暂无"
    return f"{value:.4f}%"


def _fmt_prob(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "暂无"
    return _pct(float(value))


def _fmt_float(value: float | None, digits: int = 3) -> str:
    if value is None or not np.isfinite(value):
        return "暂无"
    return f"{float(value):.{digits}f}"


def _tone_from_prediction(prediction: str) -> str:
    text = str(prediction)
    if "偏空" in text:
        return "tilt-bearish"
    if "偏多" in text:
        return "tilt-bullish"
    if "看空" in text:
        return "bearish"
    if "看多" in text:
        return "bullish"
    if "震荡" in text:
        return "range"
    return "neutral"


def _threshold_note(ensemble: dict) -> str:
    if not ensemble:
        return ""
    direction = str(ensemble.get("direction_prediction", ""))
    direction_prob = _fmt_prob(ensemble.get("direction_prob"))
    range_prob = _fmt_prob(ensemble.get("range_prob"))
    margin = float(ensemble.get("margin_vs_range", 0.0)) * 100.0
    prob_threshold = float(ensemble.get("prob_threshold", DAILY_SIGNAL_PROB_THRESHOLD)) * 100.0
    margin_threshold = float(ensemble.get("margin_threshold", DAILY_SIGNAL_MARGIN_VS_RANGE)) * 100.0
    status = str(ensemble.get("status", ""))
    if ensemble.get("is_active"):
        return (
            f"{status}：{direction}概率 {direction_prob}，震荡概率 {range_prob}，"
            f"相对震荡优势 {margin:+.1f} 个百分点。"
        )
    return (
        f"{status}：方向候选为{direction}，概率 {direction_prob}，震荡概率 {range_prob}，"
        f"相对震荡优势 {margin:+.1f} 个百分点；未同时满足概率≥{prob_threshold:.0f}%、"
        f"优势≥{margin_threshold:.0f}个百分点。"
    )


def _target_display_parts(target_col: str) -> dict[str, str]:
    text = str(target_col or "")
    tenor_match = re.search(r"(\d+)\s*年", text)
    tenor = f"{tenor_match.group(1)}年" if tenor_match else "未知期限"
    rating_match = re.search(r"\((AAA\+?|AA\+?|A\+?|AAA-?|AA-?)\)", text)
    rating = rating_match.group(1) if rating_match else ("AAA+" if "AAA+" in text else "AAA" if "AAA" in text else "信用债")
    return {"tenor": tenor, "rating": rating}


def _architecture_label(model_dir: str | Path) -> str:
    text = str(model_dir).lower()
    if re.search(r"(^|[\\/])gru($|[\\/])", text):
        return "GRU 循环神经网络"
    if re.search(r"(^|[\\/])tcn($|[\\/])", text):
        return "TCN 时序卷积网络"
    if re.search(r"(^|[\\/])transformer($|[\\/])", text):
        return "Transformer 注意力模型"
    if "lstm" in text:
        return "LSTM 循环神经网络"
    return "神经网络模型"


def _feature_set_label(model_dir: str | Path) -> str:
    text = str(model_dir).lower()
    if "01_full_features" in text:
        return "全特征"
    if "04_selected_features" in text:
        return "精选特征"
    if "07_positive_features" in text:
        return "正贡献特征"
    return "当前特征"


def _daily_model_name(item: dict, index: int) -> str:
    result = item.get("result", {}) if item.get("ok") else {}
    target = str(result.get("target_col", ""))
    parts = _target_display_parts(target)
    architecture = _architecture_label(item.get("model_dir", ""))
    feature_set = _feature_set_label(item.get("model_dir", ""))
    seed_match = re.search(r"seed(\d{4,})", str(item.get("model_dir", "")).lower())
    seed_suffix = f" · 随机种子{seed_match.group(1)}" if seed_match else ""
    if target:
        return f"{parts['tenor']} {parts['rating']} - {architecture}（{feature_set}）{seed_suffix}"
    return f"模型 {index} - {_architecture_label(item.get('model_dir', ''))}{seed_suffix}"


def _daily_model_meta(item: dict) -> str:
    result = item.get("result", {}) if item.get("ok") else {}
    target = str(result.get("target_col", ""))
    model_dir = str(item.get("model_dir", ""))
    feature_set = _feature_set_label(model_dir)
    architecture = _architecture_label(model_dir)
    pieces = [f"结构：{architecture}", f"特征组：{feature_set}"]
    if target:
        pieces.append(f"目标：{target}")
    pieces.append(f"目录：{model_dir}")
    return "；".join(pieces)


def _sparkline(points: list[dict], color: str = "#175cd3", series_label: str = "信用债收益率") -> str:
    if len(points) < 2:
        return '<div class="spark-empty">暂无足够数据</div>'
    values = np.asarray([float(item["value"]) for item in points], dtype=float)
    min_v = float(np.nanmin(values))
    max_v = float(np.nanmax(values))
    raw_span = max(max_v - min_v, 1e-9)
    pad_value = max(raw_span * 0.18, 0.006)
    y_min = min_v - pad_value
    y_max = max_v + pad_value
    span = max(y_max - y_min, 1e-9)
    width = 300
    height = 128
    pad_l = 48
    pad_r = 10
    pad_t = 20
    pad_b = 26

    def x_pos(i: int) -> float:
        return pad_l + i * (width - pad_l - pad_r) / max(len(values) - 1, 1)

    def y_pos(value: float) -> float:
        return pad_t + (y_max - value) * (height - pad_t - pad_b) / span

    coords = []
    for i, value in enumerate(values):
        coords.append(f"{x_pos(i):.1f},{y_pos(float(value)):.1f}")

    ticks = [y_max, (y_min + y_max) / 2, y_min]
    grid = []
    for tick in ticks:
        y = y_pos(tick)
        grid.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="#e3e9ee" stroke-width="1" />')
        grid.append(
            f'<text x="{pad_l - 7}" y="{y + 4:.1f}" text-anchor="end" font-size="10.5" fill="#607286">{tick:.2f}%</text>'
        )
    area_points = f"{pad_l:.1f},{height - pad_b:.1f} {' '.join(coords)} {width - pad_r:.1f},{height - pad_b:.1f}"
    last_x = x_pos(len(values) - 1)
    last_y = y_pos(float(values[-1]))
    first_date = html.escape(str(points[0]["date"]))
    last_date = html.escape(str(points[-1]["date"]))
    chart_description = html.escape(
        f"{series_label}近20个观测日走势，从{points[0]['date']}的{values[0]:.4f}%"
        f"变至{points[-1]['date']}的{values[-1]:.4f}%，区间最低{min_v:.4f}%，最高{max_v:.4f}%。"
    )
    return f"""
    <div class="spark-wrap">
      <svg viewBox="0 0 {width} {height}" role="img" aria-label="{chart_description}" focusable="false">
        <desc>{chart_description}</desc>
        <text x="{pad_l}" y="12" font-size="10.5" fill="#607286">收益率(%)</text>
        {''.join(grid)}
        <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height - pad_b}" stroke="#cfd8df" stroke-width="1" />
        <line x1="{pad_l}" y1="{height - pad_b}" x2="{width - pad_r}" y2="{height - pad_b}" stroke="#cfd8df" stroke-width="1" />
        <polygon points="{area_points}" fill="{color}" opacity="0.08" />
        <polyline points="{' '.join(coords)}" fill="none" stroke="{color}" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round" />
        <circle cx="{last_x:.1f}" cy="{last_y:.1f}" r="3.2" fill="#ffffff" stroke="{color}" stroke-width="2" />
      </svg>
      <div class="spark-dates"><span>{first_date}</span><span>{last_date}</span></div>
    </div>
    """


def _term_blocks(report: dict) -> str:
    market = report.get("market_snapshot", {})
    summary = _signal_summary(report)
    blocks = []
    for tenor in market.get("tenors", []):
        raw_label = str(tenor.get("label", ""))
        label = html.escape(raw_label)
        if not tenor.get("available"):
            blocks.append(
                f"""
                <section class="term-card">
                  <div class="term-head"><h3>{label}</h3><span class="pill neutral">暂无数据</span></div>
                  <p class="muted">DM当前配置没有可用收益率数据。</p>
                </section>
                """
            )
            continue
        ensemble = tenor.get("ensemble_prediction") or {}
        model_prediction = tenor.get("model_prediction")
        if ensemble:
            pred_text = str(ensemble.get("display_prediction") or ensemble.get("threshold_prediction", ""))
            strict_text = str(ensemble.get("threshold_prediction", ""))
            direction_text = str(ensemble.get("direction_prediction", ""))
            tone = _tone_from_prediction(pred_text)
            model_count = int(ensemble.get("model_count", 0))
            ensemble_dirs = [str(item).lower() for item in ensemble.get("model_dirs", [])]
            if ensemble_dirs and all("curve_available_seed" in item and "tcn" in item for item in ensemble_dirs):
                ensemble_basis = f"{model_count}个随机种子平均"
            else:
                ensemble_basis = f"{model_count}个模型平均"
            pred_note = (
                f"展示信号：{pred_text}（{ensemble_basis}）；"
                f"严格阈值后信号：{strict_text}；方向候选：{direction_text}。"
                f"{_threshold_note(ensemble)}"
            )
            probability_block = f"""
              <div class="ensemble-probs">
                <div class="signal-subtitle">集成概率</div>
                {_probability_rows(ensemble.get("probabilities", {}))}
              </div>
            """
        elif model_prediction:
            raw_probs = _prob_vector(model_prediction)
            threshold = _threshold_signal_from_probs(raw_probs)
            pred_text = str(threshold.get("display_prediction", ""))
            strict_text = str(threshold.get("threshold_prediction", ""))
            direction_text = str(threshold.get("direction_prediction", ""))
            tone = _tone_from_prediction(pred_text)
            pred_note = (
                f"展示信号：{pred_text}；"
                f"严格阈值后信号：{strict_text}；方向候选：{direction_text}。"
                f"{_threshold_note(threshold)}"
            )
            probability_block = f"""
              <div class="ensemble-probs">
                <div class="signal-subtitle">模型概率</div>
                {_probability_rows(_prob_dict_from_vector(raw_probs))}
              </div>
            """
        else:
            pred_text = str(summary.get("direction", ""))
            tone = _tone_from_prediction(pred_text)
            pred_note = f"总方向参考：{html.escape(pred_text)}；期限专属模型待训练"
            probability_block = ""
        blocks.append(
            f"""
            <section class="term-card">
              <div class="term-head">
                <h3>{label}</h3>
                <span class="pill {tone}">{html.escape(pred_text or "观察")}</span>
              </div>
              <p class="muted date-line">数据日期：{html.escape(str(tenor.get("latest_date", "")))}</p>
              {_sparkline(tenor.get("yield_points", []), "#175cd3", f"{raw_label}信用债收益率")}
              <div class="term-metrics">
                <div><span>最新收益率</span><strong>{_fmt_pct_value(tenor.get("latest_yield"))}</strong></div>
                <div><span>1日变化</span><strong class="{_bp_value_class(tenor.get('change_1d_bp'))}">{_fmt_bp(tenor.get("change_1d_bp"))}</strong></div>
                <div><span>5日变化</span><strong class="{_bp_value_class(tenor.get('change_5d_bp'))}">{_fmt_bp(tenor.get("change_5d_bp"))}</strong></div>
                <div><span>20日变化</span><strong class="{_bp_value_class(tenor.get('change_20d_bp'))}">{_fmt_bp(tenor.get("change_20d_bp"))}</strong></div>
              </div>
              <div class="spread-line">
                信用利差：{_fmt_bp(tenor.get("spread_latest_bp"))}；
                近20日变化：{_fmt_bp(tenor.get("spread_change_20d_bp"))}
              </div>
              {probability_block}
              <p class="muted">{html.escape(pred_note)} {html.escape(str(tenor.get("note", "")))}</p>
            </section>
            """
        )
    return "\n".join(blocks) if blocks else '<p class="muted">暂无期限走势数据。</p>'


def _history_blocks(report: dict) -> str:
    blocks = []
    for index, item in enumerate(report.get("predictions", []), start=1):
        if not item.get("ok"):
            continue
        stats = item.get("history_stats", {})
        model_name = _daily_model_name(item, index)
        model_meta = _daily_model_meta(item)
        if not stats.get("has_history"):
            blocks.append(
                f"""
                <div class="history-card">
                  <strong>{html.escape(model_name)}</strong>
                  <span>{html.escape(model_meta)}</span>
                  <span>暂无历史测试记录</span>
                </div>
                """
            )
            continue
        accuracy = stats.get("accuracy")
        macro_f1 = stats.get("macro_f1")
        active = stats.get("active_signal_ratio")
        ret = stats.get("total_return_proxy")
        blocks.append(
            f"""
            <div class="history-card">
              <strong>{html.escape(model_name)}</strong>
              <span>{html.escape(model_meta)}</span>
              <span>测试区间：{html.escape(str(stats.get("test_start", "")))} 至 {html.escape(str(stats.get("test_end", "")))}</span>
              <span>准确率：{_fmt_prob(accuracy)}；宏平均F1：{_fmt_float(macro_f1, 3)}</span>
              <span>收益代理：{_fmt_float(ret, 4)}；活跃信号占比：{_fmt_prob(active)}</span>
            </div>
            """
        )
    return "\n".join(blocks) if blocks else '<p class="muted">暂无历史表现数据。</p>'


def _daily_reflection_blocks(report: dict) -> str:
    reflection = report.get("daily_reflection") or {}
    summary = reflection.get("summary") or {}
    records = reflection.get("latest_evaluations") or []
    if not reflection.get("enabled", True):
        return '<p class="muted">每日信号复盘已关闭。</p>'
    if not records:
        plain = summary.get("plain") or "暂无到期信号可复盘。今天的信号已写入日志，下一次有新交易日数据时自动评价。"
        return f"""
        <div class="note">{html.escape(str(plain))}</div>
        <div class="file-list" style="margin-top: 10px;">
          <div>信号账本：{html.escape(str(reflection.get("ledger_path", "")))}</div>
          <div>今天新增信号：{html.escape(str(reflection.get("today_signal_count", 0)))} 条；等待复盘：{html.escape(str(summary.get("pending_count", 0)))} 条。</div>
        </div>
        """

    cards = []
    for row in records:
        result = str(row.get("reflection_result") or "")
        ok_class = "ok" if result == "对了" else "partial" if result == "基本对" else "bad"
        predicted = str(row.get("display_prediction") or row.get("display_direction") or "")
        actual = str(row.get("actual_direction") or "")
        tags = str(row.get("reason_tags") or "")
        cards.append(
            f"""
            <article class="reflection-card {ok_class}">
              <div class="reflection-head">
                <div>
                  <strong>{html.escape(str(row.get("tenor_label") or row.get("target_col") or "期限"))}</strong>
                  <span>{html.escape(str(row.get("signal_date", row.get("prediction_date", ""))))} 发报，{html.escape(str(row.get("realized_date", "")))} 复盘</span>
                </div>
                <span class="reflection-result">{html.escape(result or "待复盘")}</span>
              </div>
              <div class="reflection-facts">
                <span>昨日信号：{html.escape(predicted)}</span>
                <span>实际方向：{html.escape(actual)}</span>
                <span>收益率变化：{_fmt_bp(row.get("realized_change_bp"))}</span>
                <span>利率端：{_fmt_bp(row.get("treasury_change_bp"))}</span>
                <span>利差端：{_fmt_bp(row.get("spread_change_bp"))}</span>
              </div>
              <p>{html.escape(str(row.get("reflection_reason") or ""))}</p>
              {f'<div class="reflection-tags">{html.escape(tags)}</div>' if tags else ''}
            </article>
            """
        )
    accuracy = summary.get("accuracy")
    accuracy_text = _fmt_prob(accuracy) if accuracy is not None else "暂无"
    return f"""
    <div class="reflection-summary">
      <div>{html.escape(str(summary.get("plain", "")))}</div>
      <div>累计复盘：{html.escape(str(summary.get("evaluated_count", 0)))} 条；累计兑现/基本兑现率：{accuracy_text}；待复盘：{html.escape(str(summary.get("pending_count", 0)))} 条。</div>
    </div>
    <div class="reflection-grid">
      {''.join(cards)}
    </div>
    <div class="file-list" style="margin-top: 10px;">
      <div>信号账本：{html.escape(str(reflection.get("ledger_path", "")))}</div>
      <div>噪声阈值：收益率次日变化绝对值不超过 {html.escape(str(reflection.get("neutral_bp", "")))}bp 时，按“震荡”评价。</div>
    </div>
    """


def _model_governance_blocks(report: dict) -> str:
    governance = report.get("model_governance") or {}
    if not governance.get("enabled", False):
        return '<p class="muted">模型治理监控未开启。</p>'
    performance = governance.get("performance") or {}
    data_drift = governance.get("data_drift") or {}
    prediction_drift = governance.get("prediction_drift") or {}
    historical_replay = governance.get("historical_replay") or {}
    historical_replay_robustness = governance.get("historical_replay_robustness") or {}
    retrain = governance.get("retrain_decision") or {}
    horizon_rows = []
    for item in performance.get("by_horizon") or []:
        horizon_rows.append(
            f"""
            <div class="governance-metric">
              <span>T+{html.escape(str(item.get("horizon_days", "")))} 复盘</span>
              <strong>{_fmt_prob(item.get("recent_success_rate") if item.get("recent_success_rate") is not None else item.get("success_rate"))}</strong>
              <em>样本 {html.escape(str(item.get("recent_count", item.get("evaluated_count", 0))))}/{html.escape(str(item.get("evaluated_count", 0)))}</em>
            </div>
            """
        )
    if not horizon_rows:
        horizon_rows.append('<div class="governance-metric"><span>多周期复盘</span><strong>暂无</strong><em>等待更多样本</em></div>')

    trigger_rows = []
    for item in retrain.get("triggers") or []:
        trigger_rows.append(f"<li>{html.escape(str(item.get('name', '')))}：{html.escape(str(item.get('detail', '')))}</li>")
    if not trigger_rows:
        trigger_rows.append("<li>暂无触发式重训信号。</li>")

    top_drift = []
    for item in (data_drift.get("top_features") or [])[:5]:
        top_drift.append(
            f"<li>{html.escape(str(item.get('feature', '')))}：均值漂移 {html.escape(_fmt_float(item.get('abs_mean_shift_z'), 2))} 个标准差</li>"
        )
    if not top_drift:
        top_drift.append("<li>暂无显著漂移特征。</li>")

    commands = []
    for command in retrain.get("suggested_commands") or []:
        commands.append(f"<code>{html.escape(str(command))}</code>")

    history_block = ""
    if historical_replay.get("has_data"):
        best = historical_replay.get("best") or {}
        baseline = historical_replay.get("baseline") or {}
        history_block = f"""
        <div class="note" style="margin-bottom: 12px;">
          历史回放 shadow 候选：<strong>{html.escape(str(best.get("model_set_name", "暂无")))}</strong>；
          保留检验期 T+5 加权得分 {_fmt_prob(best.get("holdout_t5_success_rate"))}，
          三模型平均为 {_fmt_prob(baseline.get("holdout_t5_success_rate"))}。
          这只作为候选观察，不自动替换主模型。
          <div style="margin-top: 6px;">对比报告：{html.escape(str(historical_replay.get("comparison_html_path", "")))}</div>
        </div>
        """
    if historical_replay_robustness.get("has_data"):
        history_block += f"""
        <div class="note" style="margin-bottom: 12px;">
          {html.escape(str(historical_replay_robustness.get("plain", "")))}
          <div style="margin-top: 6px;">稳健性报告：{html.escape(str(historical_replay_robustness.get("html_path", "")))}</div>
        </div>
        """

    return f"""
    <div class="governance-status">
      <div>
        <span>当前决策</span>
        <strong>{html.escape(str(retrain.get("status", "暂无")) )}</strong>
        <p>{html.escape(str(retrain.get("action", "")))}</p>
      </div>
      <div>
        <span>数据漂移</span>
        <strong>{html.escape(str(data_drift.get("status", "暂无")) )}</strong>
        <p>{html.escape(str(data_drift.get("plain", "")))}</p>
      </div>
      <div>
        <span>预测分布漂移</span>
        <strong>{html.escape(str(prediction_drift.get("status", "暂无")) )}</strong>
        <p>{html.escape(str(prediction_drift.get("plain", "")))}</p>
      </div>
    </div>
    <div class="governance-grid">
      {''.join(horizon_rows)}
    </div>
    <div class="governance-columns">
      <div>
        <h3>触发器</h3>
        <ul>{''.join(trigger_rows)}</ul>
      </div>
      <div>
        <h3>漂移最大的特征</h3>
        <ul>{''.join(top_drift)}</ul>
      </div>
    </div>
    {history_block}
    <div class="note">Challenger 规则：新模型先 shadow 运行，只做旁路预测和复盘；至少积累 T+5 复盘样本后，再比较是否能升为主模型。</div>
    <div class="file-list" style="margin-top: 10px;">
      <div>多周期评价明细：{html.escape(str(governance.get("evaluation_ledger_path", "")))}</div>
      <div>治理 JSON：{html.escape(str(governance.get("governance_report_path", "")))}</div>
      {''.join(f'<div>建议命令：{item}</div>' for item in commands[:2])}
    </div>
    """


def _model_prediction_blocks(report: dict) -> str:
    blocks = []
    for index, item in enumerate(report.get("predictions", []), start=1):
        model_name = _daily_model_name(item, index)
        model_meta = _daily_model_meta(item)
        if not item.get("ok"):
            blocks.append(
                f"""
                <section class="model-block">
                  <div class="model-head">
                    <h3>{html.escape(model_name)}</h3>
                    <span class="pill neutral">预测失败</span>
                  </div>
                  <p class="model-meta">{html.escape(model_meta)}</p>
                  <p class="muted">{html.escape(str(item.get("error", "")))}</p>
                </section>
                """
            )
            continue
        result = item["result"]
        prediction = str(result.get("prediction", ""))
        tone = {"看空": "bearish", "看多": "bullish", "震荡": "range"}.get(prediction, "neutral")
        blocks.append(
            f"""
            <section class="model-block">
              <div class="model-head">
                <h3>{html.escape(model_name)}</h3>
                <span class="pill {tone}">{html.escape(prediction)}</span>
              </div>
              <p class="model-meta">{html.escape(model_meta)}</p>
              <div class="prob-list">
                {_probability_rows(result.get("probabilities", {}))}
              </div>
              <p class="muted">{html.escape(str(result.get("advice", "")))}</p>
            </section>
            """
        )
    if not blocks:
        return '<p class="muted">本次没有配置模型预测。</p>'
    return "\n".join(blocks)


def _modern_daily_report_css() -> str:
    """Visual theme layered over the portable base styles kept in the report."""
    return """
    :root {
      --ink: #101828;
      --muted: #475467;
      --subtle: #667085;
      --line: #d0d5dd;
      --line-soft: #eaecf0;
      --paper: #ffffff;
      --panel: #f9fafb;
      --back: #f2f4f7;
      --bearish: #067647;
      --bullish: #b42318;
      --range: #b54708;
      --blue: #175cd3;
      --blue-soft: #eff8ff;
      --success: #067647;
      --danger: #b42318;
      --shadow: 0 1px 2px rgba(16, 24, 40, 0.05);
    }
    html {
      scroll-behavior: smooth;
      background: var(--back);
    }
    body {
      min-width: 320px;
      background: var(--back);
      color: var(--ink);
      font-family: "Segoe UI Variable", "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif;
      font-size: 15px;
      line-height: 1.6;
      text-rendering: optimizeLegibility;
      -webkit-font-smoothing: antialiased;
      font-variant-numeric: tabular-nums;
    }
    .skip-link {
      position: fixed;
      top: 10px;
      left: 10px;
      z-index: 1000;
      transform: translateY(-160%);
      padding: 9px 12px;
      border-radius: 6px;
      background: var(--ink);
      color: #fff;
      text-decoration: none;
    }
    .skip-link:focus { transform: translateY(0); }
    .wrap { width: min(1240px, calc(100% - 48px)); }
    .top {
      border: 0;
      border-bottom: 1px solid var(--line);
      background: var(--paper);
    }
    .report-bar {
      min-height: 52px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 20px;
      border-bottom: 1px solid var(--line-soft);
    }
    .brand,
    .report-context {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .brand {
      color: var(--ink);
      font-size: 14px;
      font-weight: 700;
    }
    .brand-mark {
      width: 28px;
      height: 28px;
      display: inline-grid;
      place-items: center;
      border-radius: 6px;
      background: var(--ink);
      color: #fff;
      font-size: 14px;
      line-height: 1;
    }
    .report-context {
      color: var(--muted);
      font-size: 13px;
      white-space: nowrap;
    }
    .edition-badge {
      display: inline-flex;
      align-items: center;
      min-height: 28px;
      padding: 3px 9px;
      border: 1px solid #b2ccff;
      border-radius: 6px;
      background: var(--blue-soft);
      color: #1849a9;
      font-weight: 700;
    }
    .hero {
      padding: 30px 0 28px;
      grid-template-columns: minmax(0, 1fr) 280px;
      gap: 36px;
      align-items: center;
    }
    .eyebrow {
      margin-bottom: 8px;
      color: var(--blue);
      font-size: 13px;
      font-weight: 700;
    }
    h1 {
      max-width: 840px;
      font-size: 34px;
      line-height: 1.2;
      font-weight: 750;
      letter-spacing: 0;
    }
    .hero p {
      margin-top: 12px;
      max-width: 860px;
      color: var(--muted);
      font-size: 15px;
      line-height: 1.7;
    }
    .signal-box {
      min-height: 132px;
      padding: 18px 20px;
      border: 1px solid var(--line);
      border-left: 4px solid var(--range);
      border-radius: 8px;
      background: var(--paper);
      box-shadow: var(--shadow);
    }
    .signal-box.bullish,
    .signal-box.tilt-bullish { border-left-color: var(--bullish); }
    .signal-box.bearish,
    .signal-box.tilt-bearish { border-left-color: var(--bearish); }
    .signal-box.neutral { border-left-color: var(--subtle); }
    .signal-label {
      color: var(--subtle);
      font-size: 12px;
      font-weight: 600;
    }
    .signal-value {
      margin-top: 2px;
      font-size: 30px;
      font-weight: 750;
    }
    .signal-box .muted { margin-top: 8px; font-size: 13px; }
    .signal-details {
      margin-top: 12px;
      padding-top: 10px;
      border-top: 1px solid var(--line-soft);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      color: var(--subtle);
      font-size: 12px;
    }
    .signal-details strong { color: var(--ink); font-size: 13px; }
    .report-nav {
      position: sticky;
      top: 0;
      z-index: 20;
      border-bottom: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.96);
    }
    .nav-list {
      min-height: 46px;
      display: flex;
      align-items: stretch;
      gap: 4px;
      overflow-x: auto;
      scrollbar-width: thin;
    }
    .nav-list a {
      min-height: 44px;
      display: inline-flex;
      align-items: center;
      padding: 0 12px;
      border-bottom: 2px solid transparent;
      color: var(--muted);
      font-size: 13px;
      font-weight: 650;
      text-decoration: none;
      white-space: nowrap;
    }
    .nav-list a:hover {
      border-bottom-color: var(--blue);
      color: var(--blue);
    }
    .nav-list a:focus-visible,
    a:focus-visible {
      outline: 3px solid #84adff;
      outline-offset: 2px;
      border-radius: 4px;
    }
    .main {
      padding: 0 0 48px;
      display: block;
    }
    .section {
      padding: 32px 0;
      border: 0;
      border-bottom: 1px solid var(--line);
      border-radius: 0;
      background: transparent;
      box-shadow: none;
      scroll-margin-top: 56px;
    }
    .section:last-child { border-bottom: 0; }
    .section-heading {
      display: flex;
      align-items: flex-end;
      justify-content: space-between;
      gap: 24px;
      margin-bottom: 18px;
    }
    .section-kicker {
      display: block;
      margin-bottom: 3px;
      color: var(--blue);
      font-size: 12px;
      font-weight: 700;
    }
    .section h2,
    .section-heading h2 {
      margin: 0;
      color: var(--ink);
      font-size: 21px;
      line-height: 1.3;
      font-weight: 750;
      letter-spacing: 0;
    }
    .section-heading p {
      max-width: 620px;
      margin: 0;
      color: var(--muted);
      font-size: 13px;
      text-align: right;
    }
    .overview-grid {
      display: grid;
      grid-template-columns: minmax(0, 1.55fr) minmax(320px, 0.85fr);
      gap: 28px;
      align-items: start;
    }
    .takeaway-panel {
      min-height: 146px;
      padding: 20px 22px;
      border-left: 4px solid var(--blue);
      background: var(--paper);
    }
    .takeaway {
      margin: 0;
      color: #344054;
      font-size: 17px;
      line-height: 1.8;
    }
    .probability-panel {
      min-height: 146px;
      padding: 18px 20px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--paper);
      box-shadow: var(--shadow);
    }
    .probability-panel h3 {
      margin: 0 0 14px;
      font-size: 14px;
      font-weight: 700;
    }
    .meta-grid {
      margin-top: 22px;
      padding-top: 18px;
      border-top: 1px solid var(--line-soft);
      gap: 0;
    }
    .metric {
      min-height: 62px;
      padding: 3px 18px;
      border: 0;
      border-left: 1px solid var(--line-soft);
      border-radius: 0;
      background: transparent;
    }
    .metric:first-child { border-left: 0; padding-left: 0; }
    .metric span {
      color: var(--subtle);
      font-size: 12px;
    }
    .metric strong {
      margin-top: 5px;
      color: var(--ink);
      font-size: 15px;
      line-height: 1.45;
    }
    .term-grid,
    .model-grid,
    .history-grid,
    .reflection-grid {
      gap: 16px;
    }
    .term-card,
    .model-block,
    .history-card,
    .reflection-card {
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--paper);
      box-shadow: var(--shadow);
    }
    .term-card { padding: 18px; }
    .model-block { padding: 16px; }
    .history-card { padding: 15px; }
    .term-head,
    .model-head { gap: 16px; }
    .term-head h3 { font-size: 22px; font-weight: 750; }
    .model-head h3 { font-size: 15px; }
    .pill {
      min-width: 62px;
      min-height: 30px;
      padding: 4px 10px;
      border-radius: 6px;
      font-size: 13px;
    }
    .pill.bearish { background: var(--bearish); }
    .pill.bullish { background: var(--bullish); }
    .pill.range { background: var(--range); }
    .pill.neutral { background: #344054; }
    .pill.tilt-bearish {
      border: 1px solid #75e0a7;
      background: #ecfdf3;
      color: #05603a;
    }
    .pill.tilt-bullish {
      border: 1px solid #fda29b;
      background: #fef3f2;
      color: #912018;
    }
    .prob-list { gap: 11px; }
    .prob-row {
      grid-template-columns: 46px minmax(80px, 1fr) 58px;
      gap: 11px;
      font-size: 13px;
    }
    .prob-label { color: #344054; font-weight: 650; }
    .prob-track {
      height: 8px;
      border-radius: 4px;
      background: #eaecf0;
    }
    .prob-fill { border-radius: 4px; }
    .prob-value { color: var(--muted); font-weight: 650; }
    .bar-bearish { background: var(--bearish); }
    .bar-bullish { background: var(--bullish); }
    .bar-range { background: var(--range); }
    .muted { color: var(--muted); }
    .date-line {
      margin-bottom: 8px;
      color: var(--subtle);
      font-size: 12px;
    }
    .spark-wrap { margin: 12px 0 14px; }
    .spark-wrap svg {
      height: auto;
      aspect-ratio: 300 / 128;
      border-color: var(--line-soft);
      border-radius: 6px;
      background: #fcfcfd;
    }
    .spark-dates { color: var(--subtle); font-size: 11px; }
    .term-metrics {
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 0;
      border: 1px solid var(--line-soft);
      border-radius: 6px;
      overflow: hidden;
    }
    .term-metrics div {
      padding: 10px 11px;
      border: 0;
      border-left: 1px solid var(--line-soft);
      border-radius: 0;
      background: var(--paper);
    }
    .term-metrics div:first-child { border-left: 0; }
    .term-metrics span { color: var(--subtle); font-size: 11px; }
    .term-metrics strong { margin-top: 4px; color: var(--ink); font-size: 14px; }
    .value-up { color: var(--bullish) !important; }
    .value-down { color: var(--bearish) !important; }
    .value-flat { color: var(--muted) !important; }
    .spread-line {
      padding: 10px 12px;
      border: 1px solid #b2ddff;
      border-radius: 6px;
      background: var(--blue-soft);
      color: #175cd3;
    }
    .ensemble-probs {
      padding: 12px;
      border-color: var(--line-soft);
      border-radius: 6px;
      background: var(--panel);
    }
    .signal-subtitle { color: var(--subtle); font-weight: 650; }
    .model-meta {
      color: var(--subtle);
      font-size: 11px;
      line-height: 1.55;
    }
    .reflection-summary {
      border-left-color: var(--blue);
      border-radius: 6px;
      background: var(--blue-soft);
      color: #1849a9;
    }
    .reflection-card.ok {
      border-color: #abefc6;
      background: #f6fef9;
    }
    .reflection-card.partial {
      border-color: #fedf89;
      background: #fffaeb;
    }
    .reflection-card.bad {
      border-color: #fecdca;
      background: #fef3f2;
    }
    .reflection-result {
      min-height: 28px;
      border-radius: 6px;
    }
    .reflection-card.ok .reflection-result { background: var(--success); }
    .reflection-card.partial .reflection-result { background: var(--range); }
    .reflection-card.bad .reflection-result { background: var(--danger); }
    .governance-status,
    .governance-grid,
    .governance-columns { gap: 14px; }
    .governance-status > div,
    .governance-metric,
    .governance-columns > div {
      border-color: var(--line);
      border-radius: 8px;
      background: var(--paper);
      box-shadow: var(--shadow);
    }
    .governance-status strong { font-size: 18px; }
    .governance-metric strong { font-size: 22px; }
    .note {
      border-left: 3px solid var(--subtle);
      border-radius: 6px;
      background: var(--panel);
      color: #344054;
    }
    .good { color: var(--success); }
    .bad { color: var(--danger); }
    .file-list { color: var(--subtle); font-size: 12px; }
    code {
      padding: 2px 5px;
      border-radius: 4px;
      background: #eaecf0;
      color: #344054;
      font-family: "Cascadia Mono", Consolas, monospace;
      overflow-wrap: anywhere;
    }
    .reading-note {
      display: grid;
      grid-template-columns: auto 1fr;
      gap: 12px;
      align-items: start;
    }
    .reading-note strong { color: var(--ink); }
    @media (max-width: 960px) {
      .hero { grid-template-columns: minmax(0, 1fr) 230px; gap: 24px; }
      .overview-grid { grid-template-columns: 1fr; }
      .meta-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); row-gap: 18px; }
      .metric:nth-child(3) { border-left: 0; padding-left: 0; }
      .governance-status,
      .governance-grid { grid-template-columns: 1fr; }
    }
    @media (max-width: 720px) {
      .wrap { width: min(100% - 28px, 1240px); }
      .report-bar { min-height: 60px; align-items: flex-start; padding: 10px 0; }
      .report-context { align-items: flex-end; flex-direction: column; gap: 3px; }
      .hero,
      .term-grid,
      .model-grid,
      .history-grid,
      .reflection-grid,
      .governance-columns { grid-template-columns: 1fr; }
      .hero { padding: 24px 0; }
      h1 { font-size: 28px; }
      .signal-box { min-height: 112px; }
      .nav-list a { padding: 0 10px; }
      .section { padding: 26px 0; }
      .section-heading { align-items: flex-start; flex-direction: column; gap: 5px; }
      .section-heading p { text-align: left; }
      .meta-grid { grid-template-columns: 1fr; row-gap: 0; }
      .metric,
      .metric:first-child,
      .metric:nth-child(3) {
        min-height: 58px;
        padding: 10px 0;
        border-left: 0;
        border-top: 1px solid var(--line-soft);
      }
      .metric:first-child { border-top: 0; }
      .term-metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .term-metrics div:nth-child(3) { border-left: 0; border-top: 1px solid var(--line-soft); }
      .term-metrics div:nth-child(4) { border-top: 1px solid var(--line-soft); }
      .reflection-head,
      .model-head,
      .term-head { flex-wrap: wrap; }
      .reflection-facts { grid-template-columns: 1fr; }
      .takeaway-panel { padding: 17px 18px; }
      .takeaway { font-size: 16px; }
    }
    @media (prefers-reduced-motion: reduce) {
      html { scroll-behavior: auto; }
    }
    @media print {
      @page { size: A4; margin: 12mm; }
      * {
        -webkit-print-color-adjust: exact !important;
        print-color-adjust: exact !important;
      }
      html,
      body { background: #fff; }
      body { font-size: 10.5pt; }
      .wrap { width: 100%; max-width: none; }
      .report-nav,
      .skip-link { display: none !important; }
      .top { border-bottom: 1px solid #98a2b3; }
      .report-bar { min-height: 40px; }
      .hero { grid-template-columns: minmax(0, 1fr) 190px; padding: 18px 0; }
      h1 { font-size: 23pt; }
      .signal-box { min-height: 96px; box-shadow: none; }
      .main { padding-bottom: 0; }
      .section { padding: 18px 0; scroll-margin-top: 0; }
      .section,
      .term-card,
      .model-block,
      .history-card,
      .reflection-card,
      .governance-status > div,
      .governance-metric,
      .governance-columns > div { break-inside: avoid; box-shadow: none; }
      .term-grid,
      .model-grid,
      .history-grid,
      .reflection-grid { gap: 10px; }
      .section-heading { margin-bottom: 12px; }
      .spark-wrap svg { max-height: 120px; }
      .file-list { font-size: 8pt; }
    }
    @media (forced-colors: active) {
      .pill,
      .edition-badge,
      .signal-box,
      .term-card,
      .model-block { border: 1px solid CanvasText; }
      .prob-fill { forced-color-adjust: none; }
    }
    """


def _write_daily_html_dashboard(report: dict, path: str | Path) -> None:
    from .daily_reflection import h5_review_lines, previous_close_window_text

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = _signal_summary(report)
    avg = summary["avg_probabilities"]
    prediction_date = ""
    predictions = _valid_predictions(report)
    if predictions:
        prediction_date = str(predictions[0].get("prediction_date", ""))
        horizon = str(predictions[0].get("horizon_days", ""))
    else:
        horizon = ""
    model_paths = [str(item.get("model_dir", "")) for item in report.get("predictions", []) if item.get("model_dir")]
    explicit_edition = report.get("model_edition") or {}
    explicit_key = explicit_edition.get("key") if isinstance(explicit_edition, dict) else ""
    _, report_variant, report_variant_detail = edition_identity(model_paths, edition_key=explicit_key)
    as_of_date = prediction_date or str(report.get("data_end", ""))
    previous_close = report.get("feature_spec_version") == PREVIOUS_CLOSE_VERSION
    window_caption = previous_close_window_text(report) if previous_close else f"未来 {horizon or '未配置'} 个交易日"
    h5_details = ""
    if previous_close:
        h5_details = "<h3>H5模型三类复盘</h3><ul>" + "".join(
            f"<li>{html.escape(line)}</li>" for line in h5_review_lines(report)
        ) + "</ul><h3>H1启发式短期复盘</h3>"
    tenor_ensembles = [
        tenor.get("ensemble_prediction") or {}
        for tenor in (report.get("market_snapshot") or {}).get("tenors", [])
    ]
    strict_directions = [
        str(item.get("threshold_prediction", ""))
        for item in tenor_ensembles
        if item.get("is_active") and item.get("threshold_prediction") in {"看多", "看空"}
    ]
    if not strict_directions:
        strict_signal = "无有效方向"
    elif len(set(strict_directions)) == 1:
        strict_signal = strict_directions[0]
    else:
        strict_signal = "方向分歧"
    curve_freshness = report.get("curve_freshness") or {}
    freshness_block = ""
    if curve_freshness.get("plain"):
        tone_class = "bad" if curve_freshness.get("status") == "stale" else "good"
        freshness_block = f"""
        <div class="note" style="margin-top: 12px;">
          <strong class="{tone_class}">数据新鲜度：</strong>{html.escape(str(curve_freshness.get("plain", "")))}
        </div>
        """

    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>信用债每日 AI 观察</title>
  <style>
    :root {{
      --ink: #141b2d;
      --muted: #64748b;
      --line: #d8e1ea;
      --paper: #ffffff;
      --panel: #f8fafc;
      --back: #f3f6fa;
      --bearish: #16865a;
      --bullish: #d64545;
      --range: #b98528;
      --blue: #246f9f;
      --blue-soft: #eaf3f8;
      --shadow: 0 10px 28px rgba(20, 36, 56, 0.07);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--back);
      color: var(--ink);
      font-family: "Microsoft YaHei", "Segoe UI", Arial, sans-serif;
      line-height: 1.55;
    }}
    .top {{
      background: var(--paper);
      border-bottom: 1px solid var(--line);
      border-top: 4px solid var(--blue);
    }}
    .wrap {{
      width: min(1180px, calc(100% - 36px));
      margin: 0 auto;
    }}
    .hero {{
      padding: 24px 0 20px;
      display: grid;
      grid-template-columns: minmax(0, 1fr) 260px;
      gap: 22px;
      align-items: stretch;
    }}
    .eyebrow {{
      color: var(--blue);
      font-size: 14px;
      font-weight: 700;
      margin-bottom: 8px;
    }}
    h1 {{
      margin: 0;
      font-size: 30px;
      font-weight: 800;
      letter-spacing: 0;
    }}
    .hero p {{
      margin: 10px 0 0;
      color: var(--muted);
      max-width: 820px;
      font-size: 15px;
    }}
    .signal-box {{
      border: 1px solid var(--line);
      background: var(--panel);
      padding: 16px;
      border-radius: 8px;
      display: grid;
      align-content: center;
      box-shadow: 0 8px 22px rgba(20, 36, 56, 0.05);
    }}
    .signal-label {{
      color: var(--muted);
      font-size: 13px;
      margin-bottom: 6px;
    }}
    .signal-value {{
      font-size: 30px;
      font-weight: 800;
      line-height: 1.15;
    }}
    .signal-value.bearish {{ color: var(--bearish); }}
    .signal-value.bullish {{ color: var(--bullish); }}
    .signal-value.tilt-bearish {{ color: var(--bearish); }}
    .signal-value.tilt-bullish {{ color: var(--bullish); }}
    .signal-value.range {{ color: var(--range); }}
    .signal-value.neutral {{ color: var(--muted); }}
    .main {{
      padding: 18px 0 34px;
      display: grid;
      gap: 14px;
    }}
    .section {{
      background: var(--paper);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 18px;
      box-shadow: var(--shadow);
    }}
    .section h2 {{
      margin: 0 0 12px;
      font-size: 18px;
      letter-spacing: 0;
    }}
    .takeaway {{
      font-size: 15.5px;
      margin: 0;
    }}
    .meta-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      margin-top: 18px;
    }}
    .metric {{
      border-top: 2px solid var(--blue);
      background: var(--panel);
      padding: 10px 11px;
      border-radius: 6px;
    }}
    .metric span {{
      display: block;
      color: var(--muted);
      font-size: 12px;
    }}
    .metric strong {{
      display: block;
      margin-top: 4px;
      font-size: 16px;
    }}
    .model-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
    }}
    .term-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
    }}
    .model-block {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      background: #fbfdff;
      box-shadow: 0 5px 16px rgba(20, 36, 56, 0.045);
    }}
    .term-card {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      background: #fbfdff;
      box-shadow: 0 5px 16px rgba(20, 36, 56, 0.045);
    }}
    .model-head {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 12px;
    }}
    .term-head {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 8px;
    }}
    .model-head h3 {{
      margin: 0;
      font-size: 16px;
      line-height: 1.35;
    }}
    .term-head h3 {{
      margin: 0;
      font-size: 20px;
    }}
    .pill {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-width: 58px;
      padding: 5px 10px;
      border-radius: 999px;
      color: #fff;
      font-weight: 700;
      font-size: 13px;
    }}
    .pill.bearish {{ background: var(--bearish); }}
    .pill.bullish {{ background: var(--bullish); }}
    .pill.tilt-bearish {{ background: #e4f5ed; color: #126b47; border: 1px solid #b9e4cf; }}
    .pill.tilt-bullish {{ background: #fde7e7; color: #ad3232; border: 1px solid #f3c0c0; }}
    .pill.range {{ background: var(--range); }}
    .pill.neutral {{ background: var(--muted); }}
    .prob-list {{
      display: grid;
      gap: 10px;
    }}
    .prob-row {{
      display: grid;
      grid-template-columns: 44px 1fr 54px;
      gap: 10px;
      align-items: center;
      font-size: 14px;
    }}
    .prob-track {{
      height: 10px;
      background: #e7edf3;
      border-radius: 999px;
      overflow: hidden;
    }}
    .prob-fill {{
      height: 100%;
      border-radius: 999px;
    }}
    .bar-bearish {{ background: var(--bearish); }}
    .bar-bullish {{ background: var(--bullish); }}
    .bar-range {{ background: var(--range); }}
    .prob-value {{
      text-align: right;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
    }}
    .muted {{
      color: var(--muted);
      margin: 12px 0 0;
      font-size: 14px;
    }}
    .model-meta {{
      color: var(--muted);
      margin: -4px 0 14px;
      font-size: 12px;
      line-height: 1.5;
      overflow-wrap: anywhere;
    }}
    .date-line {{
      margin-top: 0;
    }}
    .spark-wrap {{
      margin: 10px 0;
    }}
    .spark-wrap svg {{
      width: 100%;
      height: 116px;
      display: block;
      background: #fff;
      border: 1px solid #e7edf3;
      border-radius: 6px;
    }}
    .spark-dates {{
      display: flex;
      justify-content: space-between;
      color: var(--muted);
      font-size: 12px;
      margin-top: 4px;
    }}
    .spark-empty {{
      color: var(--muted);
      background: #fff;
      border: 1px dashed var(--line);
      border-radius: 6px;
      padding: 22px;
      text-align: center;
    }}
    .term-metrics {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 8px;
      margin-top: 10px;
    }}
    .term-metrics div {{
      background: #fff;
      border: 1px solid #e7edf3;
      border-radius: 6px;
      padding: 9px;
    }}
    .term-metrics span {{
      display: block;
      color: var(--muted);
      font-size: 12px;
    }}
    .term-metrics strong {{
      display: block;
      margin-top: 2px;
      font-size: 14px;
    }}
    .spread-line {{
      margin-top: 10px;
      padding: 9px 10px;
      border-radius: 6px;
      background: var(--blue-soft);
      color: #255873;
      font-size: 13px;
    }}
    .ensemble-probs {{
      margin-top: 10px;
      padding: 10px;
      border: 1px solid #e7edf3;
      border-radius: 6px;
      background: #ffffff;
    }}
    .signal-subtitle {{
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 8px;
    }}
    .history-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
    }}
    .history-card {{
      display: grid;
      gap: 4px;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      background: #fbfdff;
      color: var(--muted);
      font-size: 13px;
      box-shadow: 0 5px 16px rgba(20, 36, 56, 0.04);
    }}
    .history-card strong {{
      color: var(--ink);
      font-size: 16px;
    }}
    .reflection-summary {{
      display: grid;
      gap: 6px;
      border-left: 4px solid var(--blue);
      padding: 12px 14px;
      background: var(--blue-soft);
      border-radius: 6px;
      color: #255873;
      margin-bottom: 14px;
    }}
    .reflection-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
    }}
    .reflection-card {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 13px;
      background: #fbfdff;
      box-shadow: 0 5px 16px rgba(20, 36, 56, 0.04);
    }}
    .reflection-card.ok {{
      border-color: #b9e4cf;
      background: #f5fcf8;
    }}
    .reflection-card.partial {{
      border-color: #ecd59e;
      background: #fffaf0;
    }}
    .reflection-card.bad {{
      border-color: #f0c2c2;
      background: #fff8f8;
    }}
    .reflection-head {{
      display: flex;
      justify-content: space-between;
      gap: 12px;
      align-items: flex-start;
      margin-bottom: 10px;
    }}
    .reflection-head strong {{
      display: block;
      font-size: 16px;
    }}
    .reflection-head span {{
      display: block;
      color: var(--muted);
      font-size: 12px;
    }}
    .reflection-result {{
      min-width: 46px;
      text-align: center;
      border-radius: 999px;
      padding: 4px 9px;
      color: #fff !important;
      font-weight: 700;
      background: var(--muted);
    }}
    .reflection-card.ok .reflection-result {{
      background: var(--bullish);
    }}
    .reflection-card.partial .reflection-result {{
      background: var(--range);
    }}
    .reflection-card.bad .reflection-result {{
      background: var(--bearish);
    }}
    .reflection-facts {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 6px;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 8px;
    }}
    .reflection-card p {{
      margin: 0;
      color: #334155;
      font-size: 13px;
    }}
    .reflection-tags {{
      margin-top: 9px;
      color: var(--muted);
      font-size: 12px;
    }}
    .governance-status {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 14px;
    }}
    .governance-status > div {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      background: linear-gradient(180deg, #fbfdff 0%, #f6f9fc 100%);
      box-shadow: 0 5px 16px rgba(20, 36, 56, 0.04);
    }}
    .governance-status span,
    .governance-metric span {{
      display: block;
      color: var(--muted);
      font-size: 13px;
      margin-bottom: 6px;
    }}
    .governance-status strong {{
      display: block;
      color: var(--ink);
      font-size: 20px;
      margin-bottom: 8px;
    }}
    .governance-status p {{
      margin: 0;
      color: #334155;
      line-height: 1.65;
      font-size: 14px;
    }}
    .governance-grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 14px;
    }}
    .governance-metric {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 13px;
      background: #ffffff;
    }}
    .governance-metric strong {{
      display: block;
      color: var(--ink);
      font-size: 24px;
      margin-bottom: 4px;
    }}
    .governance-metric em {{
      color: var(--muted);
      font-style: normal;
      font-size: 13px;
    }}
    .governance-columns {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 12px;
    }}
    .governance-columns > div {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      background: #fbfdff;
    }}
    .governance-columns h3 {{
      margin: 0 0 10px;
      font-size: 16px;
    }}
    .governance-columns ul {{
      margin: 0;
      padding-left: 18px;
      color: #334155;
      line-height: 1.75;
    }}
    .note {{
      border-left: 4px solid var(--range);
      padding: 12px 14px;
      background: #fff7e8;
      border-radius: 6px;
      color: #493622;
    }}
    .file-list {{
      display: grid;
      gap: 8px;
      color: var(--muted);
      font-size: 14px;
      overflow-wrap: anywhere;
    }}
    @media (max-width: 780px) {{
      .hero, .model-grid, .meta-grid, .term-grid, .history-grid, .reflection-grid, .governance-status, .governance-grid, .governance-columns {{
        grid-template-columns: 1fr;
      }}
      h1 {{
        font-size: 28px;
      }}
      .section {{
        padding: 18px;
      }}
      .term-metrics {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }}
    }}
  </style>
  <style>
{_modern_daily_report_css()}
  </style>
</head>
<body>
  <a class="skip-link" href="#main-content">跳到主要内容</a>
  <header class="top">
    <div class="wrap report-bar">
      <div class="brand"><span class="brand-mark" aria-hidden="true">债</span><span>信用债智能研究日报</span></div>
      <div class="report-context">
        <span class="edition-badge">{html.escape(report_variant)}</span>
        <time datetime="{html.escape(as_of_date)}">数据截至 {html.escape(as_of_date)}</time>
      </div>
    </div>
    <div class="wrap hero">
      <div>
        <div class="eyebrow">{html.escape(window_caption)} · {html.escape(report_variant_detail)}</div>
        <h1>{html.escape(summary["title"])}</h1>
        <p>基于DM点时数据，对3年、5年、10年和20年信用债收益率方向进行独立预测与联合观察。</p>
      </div>
      <aside class="signal-box {summary["tone"]}" aria-label="综合方向">
        <div class="signal-label">综合方向</div>
        <div class="signal-value {summary["tone"]}">{html.escape(summary["direction"])}</div>
        <div class="muted">信号强度：{html.escape(summary["strength"])}</div>
        <div class="signal-details"><span>严格信号</span><strong>{html.escape(strict_signal)}</strong></div>
      </aside>
    </div>
  </header>
  <nav class="report-nav" aria-label="日报章节">
    <div class="wrap nav-list">
      <a href="#overview">执行摘要</a>
      <a href="#tenors">期限信号</a>
      <a href="#reflection">信号复盘</a>
      <a href="#governance">模型治理</a>
      <a href="#models">模型明细</a>
      <a href="#method">阅读口径</a>
    </div>
  </nav>
  <main id="main-content" class="wrap main">
    <section class="section" id="overview" aria-labelledby="overview-title">
      <div class="section-heading">
        <div><span class="section-kicker">执行摘要</span><h2 id="overview-title">今日判断</h2></div>
        <p>四个期限等权观察，市场方向使用红多绿空，严格信号采用55%概率门槛。</p>
      </div>
      <div class="overview-grid">
        <div class="takeaway-panel">
          <p class="takeaway">{html.escape(summary["plain"])}</p>
          {freshness_block}
        </div>
        <div class="probability-panel" aria-label="综合概率">
          <h3>综合概率</h3>
          <div class="prob-list">
            {_probability_rows(avg)}
          </div>
        </div>
      </div>
      <div class="meta-grid">
        <div class="metric"><span>{'发报日' if previous_close else '预测日期'}</span><strong>{html.escape(report['signal_date'] if previous_close else (prediction_date or report.get("data_end", "")))}</strong></div>
        <div class="metric"><span>预测周期</span><strong>{html.escape(horizon or "未配置")} 个交易日</strong></div>
        <div class="metric"><span>数据范围</span><strong>{html.escape(report.get("data_start", ""))} 至 {html.escape(report.get("data_end", ""))}</strong></div>
        <div class="metric"><span>输入表列数（含日期）</span><strong>{html.escape(str(report.get("features_shape", ["", ""])[1]))}</strong></div>
      </div>
    </section>

    <section class="section" id="tenors" aria-labelledby="tenors-title">
      <div class="section-heading">
        <div><span class="section-kicker">核心信号</span><h2 id="tenors-title">3年 / 5年 / 10年 / 20年期限走势</h2></div>
        <p>收益率上行用红色、下行用绿色；颜色之外同时保留方向文字、正负号与精确数值。</p>
      </div>
      <div class="term-grid">
        {_term_blocks(report)}
      </div>
    </section>

    <section class="section" id="reflection" aria-labelledby="reflection-title">
      <div class="section-heading">
        <div><span class="section-kicker">持续学习</span><h2 id="reflection-title">{'五日模型复盘与一日短期观察' if previous_close else '昨日信号复盘'}</h2></div>
        <p>用新到数据检验上一期信号，记录兑现情况、方向误差与主要驱动。</p>
      </div>
      {h5_details}{_daily_reflection_blocks(report)}
    </section>

    <section class="section" id="governance" aria-labelledby="governance-title">
      <div class="section-heading">
        <div><span class="section-kicker">风险控制</span><h2 id="governance-title">模型治理与重训监控</h2></div>
        <p>监控表现、数据漂移与预测漂移；候选模型只进行旁路观察，不自动替换主模型。</p>
      </div>
      {_model_governance_blocks(report)}
    </section>

    <section class="section" id="models" aria-labelledby="models-title">
      <div class="section-heading">
        <div><span class="section-kicker">可追溯性</span><h2 id="models-title">模型明细与参照</h2></div>
        <p>{html.escape(report_variant_detail)}，每个期限独立输出概率与方向。</p>
      </div>
      <div class="model-grid">
        {_model_prediction_blocks(report)}
      </div>
    </section>

    <section class="section" id="history" aria-labelledby="history-title">
      <div class="section-heading">
        <div><span class="section-kicker">历史证据</span><h2 id="history-title">模型分歧与历史表现</h2></div>
        <p>历史区间随训练方案而异，跨版本不可直接横向比较，也不代表未来收益承诺。</p>
      </div>
      <div class="note">{html.escape(_divergence_text(report))}</div>
      <div class="history-grid" style="margin-top: 14px;">
        {_history_blocks(report)}
      </div>
    </section>

    <section class="section" id="method" aria-labelledby="method-title">
      <div class="section-heading">
        <div><span class="section-kicker">使用边界</span><h2 id="method-title">阅读口径</h2></div>
      </div>
      <div class="note reading-note"><strong>研究辅助</strong><span>这不是自动交易指令。看空表示模型更担心收益率上行、债券价格承压；看多表示模型更倾向收益率下行；震荡表示方向优势不明显。实际决策仍需结合资金面、供给、信用事件与组合约束。</span></div>
    </section>
  </main>
</body>
</html>
"""
    path.write_text(html_text, encoding="utf-8")


def write_daily_html(report: dict, path: str | Path) -> None:
    """Render the daily report with the institutional research-note layout."""
    from .institutional_daily_report import write_institutional_daily_html

    write_institutional_daily_html(
        report=report,
        path=path,
        summary=_signal_summary(report),
        divergence_text=_divergence_text(report),
    )
    if report.get("forecast_groups"):
        from .forecast_comparison_view import add_comparison_html

        path = Path(path)
        path.write_text(add_comparison_html(path.read_text(encoding="utf8"), report), encoding="utf8")


def write_daily_markdown(report: dict, path: str | Path) -> None:
    from .daily_reflection import h5_review_lines, previous_close_window_text
    from .institutional_daily_report import selective_shadow_section

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    predictions = report.get("predictions", [])
    pred_lines = []
    for item in predictions:
        if item.get("ok"):
            pred_lines.append(
                f"- `{item['model_dir']}`：{_summarize_prediction(item['result'])}"
            )
        else:
            pred_lines.append(f"- `{item.get('model_dir', '')}`：失败，{item.get('error', '')}")
    if not pred_lines:
        pred_lines.append("- 未配置模型目录，本次只完成 DM 数据更新。")
    reflection = report.get("daily_reflection") or {}
    reflection_summary = reflection.get("summary") or {}
    reflection_lines = [
        f"- 复盘说明：{reflection_summary.get('plain', '暂无可复盘的历史信号。')}",
        f"- 信号账本：`{reflection.get('ledger_path', '')}`",
        f"- 本次到期复盘：{len(reflection.get('latest_evaluations') or [])} 条；今日新增信号：{reflection.get('today_signal_count', 0)} 条；待复盘：{reflection_summary.get('pending_count', 0)} 条。",
    ]
    for item in reflection.get("latest_evaluations") or []:
        reflection_lines.append(
            f"- {item.get('tenor_label', item.get('target_col', '期限'))}：{item.get('reflection_result', '')}；"
            f"昨日信号 {item.get('display_prediction', '')}，实际 {item.get('actual_direction', '')}，"
            f"收益率变化 {_fmt_bp(item.get('realized_change_bp'))}。{item.get('reflection_reason', '')}"
        )

    governance = report.get("model_governance") or {}
    performance = governance.get("performance") or {}
    data_drift = governance.get("data_drift") or {}
    prediction_drift = governance.get("prediction_drift") or {}
    historical_replay = governance.get("historical_replay") or {}
    historical_replay_robustness = governance.get("historical_replay_robustness") or {}
    retrain = governance.get("retrain_decision") or {}
    governance_lines = [
        f"- 当前决策：{retrain.get('status', '暂无')}；{retrain.get('action', '')}",
        f"- 表现监控：{performance.get('plain', '暂无足够复盘样本。')}",
        f"- 数据漂移：{data_drift.get('plain', '暂无足够历史特征用于漂移判断。')}",
        f"- 预测分布漂移：{prediction_drift.get('plain', '暂无足够信号用于分布判断。')}",
        f"- 历史回放：{historical_replay.get('plain', '暂无历史回放优化结果。')}",
        f"- 稳健性检查：{historical_replay_robustness.get('plain', '暂无历史回放稳健性检查结果。')}",
        f"- 多周期评价明细：`{governance.get('evaluation_ledger_path', '')}`",
        f"- 治理 JSON：`{governance.get('governance_report_path', '')}`",
    ]
    triggers = retrain.get("triggers") or []
    if triggers:
        governance_lines.append("- 触发器：" + "；".join(f"{item.get('name', '')}: {item.get('detail', '')}" for item in triggers))
    else:
        governance_lines.append("- 触发器：暂无触发式重训信号。")
    curve_freshness = report.get("curve_freshness") or {}
    previous_close = report.get("feature_spec_version") == PREVIOUS_CLOSE_VERSION
    heading = "每日 DM 更新报告"
    review_heading = "昨日信号复盘"
    if previous_close:
        heading += f"｜{report['signal_date']}"
        review_heading = "H5模型三类复盘"
        reflection_lines = [*(f"- {line}" for line in h5_review_lines(report)), "", "### H1启发式短期复盘", "", *reflection_lines]

    content = f"""# {heading}

{previous_close_window_text(report) if previous_close else ''}

## 基本信息

- 运行日期：{report.get('run_date', '')}
- 配置文件：`{report.get('config_path', '')}`
- 原始数据目录：`{report.get('raw_dir', '')}`
- 特征文件：`{report.get('features_path', '')}`
- 数据日期范围：{report.get('data_start', '')} 至 {report.get('data_end', '')}
- 特征表形状：{report.get('features_shape', '')}
- 数据新鲜度：{curve_freshness.get('plain', '暂无曲线数据新鲜度检查。')}

## 预测结果

{chr(10).join(pred_lines)}

{selective_shadow_section(report, markdown=True)}## {review_heading}

{chr(10).join(reflection_lines)}

## 模型治理与重训监控

{chr(10).join(governance_lines)}

## 文件

- 防穿越宽表：`{report.get('wide_path', '')}`
- 模型就绪表：`{report.get('model_ready_path', '')}`
- 数据字典：`{report.get('dictionary_path', '')}`
- 信号账本：`{report.get('signal_ledger_path', '')}`
- HTML 报告：`{report.get('html_report_path', '')}`
- JSON 报告：`{report.get('json_report_path', '')}`
"""
    if report.get("forecast_groups"):
        from .forecast_comparison_view import comparison_markdown

        content += "\n\n" + comparison_markdown(report) + "\n"
    path.write_text(content, encoding="utf-8")


def run_daily_dm_update(
    config_path: str | Path,
    out_dir: str | Path = "data/dm_daily",
    raw_dir: str | Path | None = None,
    processed_dir: str | Path | None = None,
    report_dir: str | Path | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    freq: str = "B",
    fallback_release_lag_days: int = DEFAULT_FALLBACK_RELEASE_LAG_DAYS,
    model_ready_max_missing_ratio: float = 0.2,
    derive_features: bool = True,
    skip_fetch: bool = False,
    incremental: bool = True,
    overlap_days: int = 15,
    model_dirs: Iterable[str] | None = None,
    models_root: str | Path | None = None,
    device_name: str = "auto",
    base_url: str | None = None,
    timeout: int = 30,
    strict_predictions: bool = False,
    signal_reflection: bool = True,
    reflection_neutral_bp: float = 1.0,
    model_governance: bool = True,
    governance_horizons: tuple[int, ...] = (1, 5, 20),
    release_ledger_path: str | Path | None = "configs/dm_checkpoint_release_ledger.csv",
    signal_date: str | None = None,
    selective_shadow: bool = True,
) -> dict:
    config = load_dm_indicator_config(config_path)
    previous_close = (signal_date is not None or Path(config_path).name=="dm_master_indicators.csv" or
                      set(CURVE_IDS[:-1]).issubset(set(config.indicator_id)))
    if previous_close:
        if signal_date is None:
            signal_date = (interbank_session_offset(date.fromisoformat(end_date),1).isoformat() if end_date
                           else pd.Timestamp.now(tz="Asia/Shanghai").date().isoformat())
        if not is_interbank_trading_day(date.fromisoformat(signal_date)):
            raise ValueError(f"{signal_date} 为银行间休市日。")
        previous = previous_interbank_trading_day(date.fromisoformat(signal_date)).isoformat()
        if end_date is not None and end_date != previous:
            raise ValueError(f"{signal_date} 的日报必须使用 {previous} 日终。")
        end_date = previous
        if not derive_features or not set(CURVE_IDS).issubset(set(config.indicator_id)):
            raise ValueError("完整日终输入需启用衍生特征及全部13条曲线。")
    end_date = end_date or date.today().isoformat()
    paths = build_daily_paths(out_dir, raw_dir=raw_dir, processed_dir=processed_dir, report_dir=report_dir)
    paths.raw_dir.mkdir(parents=True, exist_ok=True)
    paths.processed_dir.mkdir(parents=True, exist_ok=True)
    paths.report_dir.mkdir(parents=True, exist_ok=True)

    fetch_rows: list[dict] = []
    if not skip_fetch:
        fetch_rows = fetch_dm_raw_incremental(
            config=config,
            raw_dir=paths.raw_dir,
            default_start_date=start_date,
            end_date=end_date,
            incremental=incremental,
            overlap_days=overlap_days,
            base_url=base_url,
            timeout=timeout,
            observation_ledger_path=paths.observation_ledger_path,
        )

    if previous_close:
        from .macro_receipts import import_verified_receipts
        import_verified_receipts(paths.observation_ledger_path, end_date)
    wide_report = edb_raw_to_point_in_time_wide(
        input_path=paths.raw_dir,
        output_path=paths.wide_path,
        dictionary_path=paths.dictionary_path,
        model_ready_path=paths.model_ready_path,
        freq=freq,
        start_date=start_date,
        end_date=end_date,
        fallback_release_lag_days=fallback_release_lag_days,
        model_ready_max_missing_ratio=model_ready_max_missing_ratio,
        release_ledger_path=release_ledger_path,
        availability_ledger_path=paths.availability_ledger_path,
        observation_ledger_path=paths.observation_ledger_path,
    )
    if previous_close:
        availability = pd.read_csv(paths.availability_ledger_path, float_precision="round_trip",low_memory=False)
        features, canonical_report = build_previous_close_table(
            paths.raw_dir,config,availability,start_date or "2020-01-01",end_date,
            observed_by=pd.Timestamp.now(tz="Asia/Shanghai"))
        # Write the complete validated table before exposing its name to inference.
        with tempfile.NamedTemporaryFile(dir=paths.processed_dir,suffix=".csv",delete=False) as temp:
            temp_path=Path(temp.name)
        try:
            features.to_csv(temp_path,index=False,encoding="utf-8-sig")
            temp_path.replace(paths.features_path)
        finally:
            temp_path.unlink(missing_ok=True)
        paths.canonical_audit_path.write_text(json.dumps(canonical_report,ensure_ascii=False,indent=2),encoding="utf8")
    else:
        business_features = prepare_wide_data(input_path=paths.model_ready_path,output_path=paths.business_features_path,
                                              freq=freq,fill="ffill",derive_features=derive_features)
        features, canonical_report = build_canonical_feature_table(
            business_features,raw_dir=paths.raw_dir,output_path=paths.features_path,audit_path=paths.canonical_audit_path,
            fallback_release_lag_days=fallback_release_lag_days)
    curve_available_alias = paths.processed_dir / "dm_features_curve_available_latest.csv"
    shutil.copyfile(paths.features_path, curve_available_alias)

    prediction_rows = []
    for model_dir in find_model_dirs(model_dirs, models_root=models_root):
        output_name = _safe_name(str(model_dir).replace("\\", "_").replace("/", "_"))
        prediction_path = paths.report_dir / f"prediction_{output_name}.json"
        try:
            result = predict_latest(
                model_dir=model_dir,
                data_path=paths.features_path,
                out_path=prediction_path,
                device_name=device_name,
                inference_feature_spec_version=PREVIOUS_CLOSE_VERSION if previous_close else None,
            )
            if previous_close and (result.get("feature_spec_version") != PREVIOUS_CLOSE_VERSION or
                                   result.get("prediction_date") != end_date):
                raise ValueError(f"{model_dir} 的推理输入协议或实际末日不匹配 {end_date}。")
            prediction_rows.append(
                {
                    "ok": True,
                    "model_dir": str(model_dir),
                    "prediction_path": str(prediction_path),
                    "result": result,
                    "history_stats": _model_history_stats(model_dir),
                }
            )
        except Exception as exc:
            if strict_predictions or previous_close:
                raise
            prediction_rows.append({"ok": False, "model_dir": str(model_dir), "error": str(exc), "history_stats": _model_history_stats(model_dir)})

    valid_prediction_results = [item["result"] for item in prediction_rows if item.get("ok")]
    edition_key, edition_name, edition_detail = edition_identity(
        [str(item.get("model_dir", "")) for item in prediction_rows]
    )
    market_snapshot = build_market_snapshot(features, valid_prediction_results)
    curve_freshness = (dict(status="ok",plain=f"已逐项核对{end_date}的13条真实日终曲线。",
                            feature_end=end_date,latest_curve_available=end_date,stale_days=0)
                       if previous_close else audit_curve_freshness(paths.dictionary_path, features))

    report = {
        "run_date": signal_date if previous_close else date.today().isoformat(),
        "config_path": str(config_path),
        "end_date": end_date,
        "raw_dir": str(paths.raw_dir),
        "processed_dir": str(paths.processed_dir),
        "report_dir": str(paths.report_dir),
        "wide_path": str(paths.wide_path),
        "dictionary_path": str(paths.dictionary_path),
        "model_ready_path": str(paths.model_ready_path),
        "features_path": str(paths.features_path),
        "business_features_path": "" if previous_close else str(paths.business_features_path),
        "canonical_audit_path": str(paths.canonical_audit_path),
        "availability_ledger_path": str(paths.availability_ledger_path),
        "observation_ledger_path": str(paths.observation_ledger_path),
        "feature_spec_version": PREVIOUS_CLOSE_VERSION if previous_close else FEATURE_SPEC_VERSION,
        "features_sha256": _file_sha256(paths.features_path),
        "latest60_dates_sha256": hashlib.sha256(
            "\n".join(pd.to_datetime(features["date"].iloc[-60:]).dt.strftime("%Y-%m-%d")).encode("utf-8")
        ).hexdigest(),
        "signal_ledger_path": str(protocol_ledger_path(paths.signal_ledger_path,PREVIOUS_CLOSE_VERSION)) if previous_close else str(paths.signal_ledger_path),
        "signal_evaluation_ledger_path": str(protocol_ledger_path(paths.signal_evaluation_ledger_path,PREVIOUS_CLOSE_VERSION)) if previous_close else str(paths.signal_evaluation_ledger_path),
        "model_governance_report_path": str(protocol_ledger_path(paths.model_governance_report_path,PREVIOUS_CLOSE_VERSION)) if previous_close else str(paths.model_governance_report_path),
        "json_report_path": str(paths.json_report_path),
        "markdown_report_path": str(paths.markdown_report_path),
        "html_report_path": str(paths.html_report_path),
        "fetch": fetch_rows,
        "wide_report": wide_report,
        "canonical_report": canonical_report,
        "features_shape": list(features.shape),
        "data_start": pd.to_datetime(features["date"]).min().strftime("%Y-%m-%d") if not features.empty else "",
        "data_end": pd.to_datetime(features["date"]).max().strftime("%Y-%m-%d") if not features.empty else "",
        "predictions": prediction_rows,
        "model_edition": {
            "key": edition_key,
            "display_name": edition_name,
            "detail": edition_detail,
        },
        "market_snapshot": market_snapshot,
        "curve_freshness": curve_freshness,
    }
    if previous_close:
        report.update(signal_date=signal_date,valuation_date=end_date,
                      evaluation_end_date=interbank_session_offset(date.fromisoformat(end_date),5).isoformat())
    report["daily_reflection"] = (
        update_daily_reflection_journal(
            report=report,
            features=features,
            ledger_path=paths.signal_ledger_path,
            neutral_bp=reflection_neutral_bp,
        )
        if signal_reflection
        else {"enabled": False, "summary": {"plain": "每日信号复盘已关闭。"}, "latest_evaluations": []}
    )
    report["model_governance"] = (
        update_model_governance(
            report=report,
            features=features,
            signal_ledger_path=paths.signal_ledger_path,
            evaluation_ledger_path=paths.signal_evaluation_ledger_path,
            governance_report_path=paths.model_governance_report_path,
            neutral_bp=reflection_neutral_bp,
            horizons=governance_horizons,
        )
        if model_governance and signal_reflection
        else {
            "enabled": False,
            "plain": "模型治理监控已关闭。",
            "performance": {},
            "data_drift": {},
            "prediction_drift": {},
            "retrain_decision": {},
        }
    )
    if previous_close and selective_shadow:
        report["selective_shadow"] = _run_gated_selective_shadow(
            report, Path(out_dir), fetch_ncd=not skip_fetch, base_url=base_url, timeout=timeout,
        )
    with paths.json_report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    write_daily_markdown(report, paths.markdown_report_path)
    write_daily_html(report, paths.html_report_path)
    return report


def _run_gated_selective_shadow(report, out_dir, *, fetch_ncd, base_url=None, timeout=30, gate=None):
    """Bind the sidecar to the exact member receipts and the standalone or paired live gate."""
    predictions = report.get("predictions") or []
    if not predictions or not all(p.get("ok") for p in predictions):
        return {"status": "not_run", "reason": "主模型尚无完整预测，旁路未登记本期信号。"}
    try:
        from .previous_close_gate import validate_live_window
        from .selective_signal import run_selective_shadow, shadow_report_view

        if gate is None:
            gate = validate_live_window(report["features_path"], report["raw_dir"],
                                        report["availability_ledger_path"], report["valuation_date"])
        if not (gate["passed"] and gate["observation_store_compared"]
                and gate["features_sha256"] == report["features_sha256"]):
            raise ValueError("前收盘门禁与主模型实际输入不一致")
        if any(p["result"].get("features_sha256") != gate["features_sha256"]
               or not p["result"].get("scaled_window_sha256") for p in predictions):
            raise ValueError("模型成员缺少与本期标准输入一致的推理回执")
        private = run_selective_shadow(report, out_dir, gate=gate, fetch_ncd=fetch_ncd,
                                       base_url=base_url, timeout=timeout)
        return shadow_report_view(private)
    except Exception as exc:
        return {"status": "error", "error_type": type(exc).__name__, "reason": str(exc)}
