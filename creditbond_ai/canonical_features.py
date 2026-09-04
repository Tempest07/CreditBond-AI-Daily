from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .data import read_csv_auto
from .dm_api import (
    DEFAULT_FALLBACK_RELEASE_LAG_DAYS,
    MODEL_CUTOFF_HOUR,
    MODEL_CUTOFF_MINUTE,
    _next_model_available_business_day,
    parse_dm_china_datetime,
)


FEATURE_SPEC_VERSION = "dm-canonical-pit-v1"
CORE_CURVE_IDS = (
    "D00184268100000",  # AAA 3Y
    "D00184288100000",  # AAA 5Y
    "D00184338100000",  # AAA 10Y
    "D00191449100000",  # AAA+ 20Y
)
ALL_INPUT_CURVE_IDS = (
    "D00184688100000",  # government 1Y
    "D00184708100000",  # government 3Y
    "D00184728100000",  # government 5Y
    "D00184748100000",  # government 7Y
    "D00184778100000",  # government 10Y
    "D00184878100000",  # government 20Y
    "D00184248100000",  # AAA 1Y
    "D00184268100000",  # AAA 3Y
    "D00184288100000",  # AAA 5Y
    "D00184308100000",  # AAA 7Y
    "D00184338100000",  # AAA 10Y
    "D00191449100000",  # AAA+ 20Y
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _date_key(values: pd.Series) -> pd.Series:
    return parse_dm_china_datetime(values).dt.normalize()


def _load_core_raw(raw_dir: Path, indicator_id: str) -> pd.DataFrame:
    path = raw_dir / f"{indicator_id}.csv"
    if not path.exists():
        raise FileNotFoundError(f"缺少核心曲线原始文件：{path}")
    raw = read_csv_auto(path)
    if raw.empty or "data_date" not in raw.columns:
        raise ValueError(f"核心曲线没有有效估值日：{indicator_id}")
    return raw


def map_core_updates_to_feature_dates(
    features: pd.DataFrame,
    raw_dir: str | Path,
    core_ids: Iterable[str] = CORE_CURVE_IDS,
    required_curve_ids: Iterable[str] = ALL_INPUT_CURVE_IDS,
    fallback_release_lag_days: int = DEFAULT_FALLBACK_RELEASE_LAG_DAYS,
    cutoff_hour: int = MODEL_CUTOFF_HOUR,
    cutoff_minute: int = MODEL_CUTOFF_MINUTE,
) -> tuple[pd.DataFrame, dict]:
    """Map core-curve releases onto the first model run that can see them.

    The model calendar is the intersection of the four core curve valuation
    calendars. Publication timestamps use the same China timezone and 07:56
    cutoff as the point-in-time macro feature builder.
    """
    if "date" not in features.columns:
        raise ValueError("特征表必须包含 date 列。")
    raw_dir = Path(raw_dir)
    core_ids = tuple(str(item).strip() for item in core_ids if str(item).strip())
    feature_dates = _date_key(features["date"]).dropna().sort_values().drop_duplicates()

    raw_by_id: dict[str, pd.DataFrame] = {}
    valuation_sets: list[set[pd.Timestamp]] = []
    for indicator_id in core_ids:
        raw = _load_core_raw(raw_dir, indicator_id)
        raw_by_id[indicator_id] = raw
        valuation_dates = set(_date_key(raw["data_date"]).dropna().tolist())
        if not valuation_dates:
            raise ValueError(f"核心曲线没有有效估值日：{indicator_id}")
        valuation_sets.append(valuation_dates)

    common_valuation_dates = set.intersection(*valuation_sets)
    eligible_dates = feature_dates[feature_dates.isin(common_valuation_dates)]
    eligible_values = eligible_dates.to_numpy(dtype="datetime64[ns]")
    if not len(eligible_values):
        raise ValueError("特征日期与四条核心曲线的共同估值日没有交集。")

    input_curve_calendar_audit: dict[str, dict] = {}
    for indicator_id in tuple(str(item).strip() for item in required_curve_ids if str(item).strip()):
        raw = raw_by_id[indicator_id] if indicator_id in raw_by_id else _load_core_raw(raw_dir, indicator_id)
        valuation_dates = set(_date_key(raw["data_date"]).dropna().tolist())
        missing_dates = common_valuation_dates - valuation_dates
        if missing_dates:
            raise ValueError(
                f"入模曲线 {indicator_id} 缺少 {len(missing_dates)} 个核心共同估值日，不能构建标准输入。"
            )
        input_curve_calendar_audit[indicator_id] = {
            "valuation_dates": int(len(valuation_dates)),
            "missing_common_dates": 0,
            "last_valuation_date": max(valuation_dates).strftime("%Y-%m-%d"),
        }

    update_rows: list[dict] = []
    per_series: dict[str, dict] = {}
    for indicator_id, raw in raw_by_id.items():
        data_dates = _date_key(raw["data_date"])
        if "publish_time" in raw.columns:
            publish_times = parse_dm_china_datetime(raw["publish_time"])
        else:
            publish_times = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns]")
        fallback_times = data_dates + pd.to_timedelta(fallback_release_lag_days, unit="D")
        available_timestamps = publish_times.fillna(fallback_times)
        model_available_dates = available_timestamps.map(
            lambda value: _next_model_available_business_day(
                value,
                cutoff_hour=cutoff_hour,
                cutoff_minute=cutoff_minute,
            )
        )
        valid = pd.DataFrame(
            {
                "data_date": data_dates,
                "publish_time": publish_times,
                "available_timestamp": available_timestamps,
                "model_available_date": model_available_dates,
                "fallback_used": publish_times.isna(),
            }
        ).dropna(subset=["data_date", "model_available_date"])

        mapped_dates: list[pd.Timestamp] = []
        for row in valid.itertuples(index=False):
            if pd.Timestamp(row.model_available_date) < pd.Timestamp(eligible_dates.iloc[0]):
                continue
            search_value = np.datetime64(pd.Timestamp(row.model_available_date).to_datetime64(), "ns")
            index = int(np.searchsorted(eligible_values, search_value, side="left"))
            if index >= len(eligible_values):
                continue
            effective_date = pd.Timestamp(eligible_values[index]).normalize()
            mapped_dates.append(effective_date)
            update_rows.append(
                {
                    "indicator_id": indicator_id,
                    "data_date": pd.Timestamp(row.data_date).strftime("%Y-%m-%d"),
                    "publish_time": (
                        pd.Timestamp(row.publish_time).strftime("%Y-%m-%d %H:%M:%S")
                        if not pd.isna(row.publish_time)
                        else ""
                    ),
                    "fallback_used": bool(row.fallback_used),
                    "model_available_date": pd.Timestamp(row.model_available_date).strftime("%Y-%m-%d"),
                    "effective_feature_date": effective_date.strftime("%Y-%m-%d"),
                }
            )
        per_series[indicator_id] = {
            "raw_rows": int(len(raw)),
            "mapped_updates": int(len(mapped_dates)),
            "fallback_updates": int(valid["fallback_used"].sum()),
            "first_effective_date": min(mapped_dates).strftime("%Y-%m-%d") if mapped_dates else "",
            "last_effective_date": max(mapped_dates).strftime("%Y-%m-%d") if mapped_dates else "",
        }

    updates = pd.DataFrame(update_rows)
    audit = {
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "timezone": "Asia/Shanghai",
        "model_cutoff": f"{cutoff_hour:02d}:{cutoff_minute:02d}",
        "fallback_release_lag_days": int(fallback_release_lag_days),
        "calendar": {
            "source": "四条核心曲线估值日交集",
            "common_valuation_dates": int(len(common_valuation_dates)),
            "eligible_feature_dates": int(len(eligible_dates)),
            "first_eligible_date": eligible_dates.min().strftime("%Y-%m-%d"),
            "last_eligible_date": eligible_dates.max().strftime("%Y-%m-%d"),
        },
        "per_series": per_series,
        "input_curve_calendars": input_curve_calendar_audit,
    }
    return updates, audit


def build_canonical_feature_table(
    features: pd.DataFrame,
    raw_dir: str | Path,
    output_path: str | Path | None = None,
    audit_path: str | Path | None = None,
    core_ids: Iterable[str] = CORE_CURVE_IDS,
    required_curve_ids: Iterable[str] = ALL_INPUT_CURVE_IDS,
    min_core_updates: int = 4,
    fallback_release_lag_days: int = DEFAULT_FALLBACK_RELEASE_LAG_DAYS,
    cutoff_hour: int = MODEL_CUTOFF_HOUR,
    cutoff_minute: int = MODEL_CUTOFF_MINUTE,
) -> tuple[pd.DataFrame, dict]:
    working = features.copy()
    working["_date_key"] = _date_key(working["date"])
    working = (
        working.dropna(subset=["_date_key"])
        .sort_values("_date_key")
        .drop_duplicates("_date_key", keep="last")
    )
    updates, audit = map_core_updates_to_feature_dates(
        working,
        raw_dir=raw_dir,
        core_ids=core_ids,
        required_curve_ids=required_curve_ids,
        fallback_release_lag_days=fallback_release_lag_days,
        cutoff_hour=cutoff_hour,
        cutoff_minute=cutoff_minute,
    )
    if updates.empty:
        raise ValueError("核心曲线发布时间无法映射到标准特征日期。")
    update_counts = (
        updates.groupby("effective_feature_date")["indicator_id"]
        .nunique()
        .rename("core_update_count")
        .reset_index()
    )
    keep_dates = set(
        update_counts.loc[
            update_counts["core_update_count"] >= int(min_core_updates),
            "effective_feature_date",
        ].astype(str)
    )
    canonical = working[
        working["_date_key"].dt.strftime("%Y-%m-%d").isin(keep_dates)
    ].drop(columns=["_date_key"]).reset_index(drop=True)

    report = {
        **audit,
        "core_ids": list(core_ids),
        "min_core_updates": int(min_core_updates),
        "input_rows": int(len(working)),
        "output_rows": int(len(canonical)),
        "removed_rows": int(len(working) - len(canonical)),
        "input_date_range": [
            working["_date_key"].min().strftime("%Y-%m-%d"),
            working["_date_key"].max().strftime("%Y-%m-%d"),
        ],
        "output_date_range": [
            pd.Timestamp(canonical["date"].min()).strftime("%Y-%m-%d") if len(canonical) else "",
            pd.Timestamp(canonical["date"].max()).strftime("%Y-%m-%d") if len(canonical) else "",
        ],
    }

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        canonical.to_csv(output_path, index=False, encoding="utf-8-sig")
        report["output_path"] = str(output_path)
    if audit_path:
        audit_path = Path(audit_path)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        updates_path = audit_path.with_name(f"{audit_path.stem}_updates.csv")
        counts_path = audit_path.with_name(f"{audit_path.stem}_counts.csv")
        updates.to_csv(updates_path, index=False, encoding="utf-8-sig")
        update_counts.to_csv(counts_path, index=False, encoding="utf-8-sig")
        report["updates_path"] = str(updates_path)
        report["counts_path"] = str(counts_path)
        audit_path.write_text(
            json.dumps(_jsonable(report), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        report["audit_path"] = str(audit_path)
    return canonical, report
