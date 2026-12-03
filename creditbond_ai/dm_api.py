from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DEFAULT_WHEEL_PATH = Path("references/dm_api/dm_quant_api_client-0.2.3-py3-none-any.whl")
EDB_CODE_PATH = "/dm-quant-func-service/api/v1/edb/data-info/code"
EDB_DATA_PATH = "/dm-quant-func-service/api/v1/edb/data-info/data"
BOND_YIELD_CURVE_DATA_PATH = "/dm-quant-func-service/api/v1/bond/yield-curve/data"


def _ensure_dm_package(wheel_path: str | Path = DEFAULT_WHEEL_PATH):
    try:
        return importlib.import_module("dm_quant_api_client")
    except ModuleNotFoundError as exc:
        if exc.name != "dm_quant_api_client":
            raise
        wheel = Path(wheel_path)
        if wheel.exists():
            sys.path.insert(0, str(wheel.resolve()))
            try:
                return importlib.import_module("dm_quant_api_client")
            except ModuleNotFoundError as wheel_exc:
                if wheel_exc.name != "dm_quant_api_client":
                    raise
        raise RuntimeError(
            "未找到 dm_quant_api_client。请先安装 references/dm_api 下的 whl 包。"
        )


def create_dm_client(
    app_key: str | None = None,
    app_secret: str | None = None,
    base_url: str | None = None,
    timeout: int = 30,
    wheel_path: str | Path = DEFAULT_WHEEL_PATH,
):
    try:
        module = _ensure_dm_package(wheel_path)
    except ModuleNotFoundError as exc:
        raise RuntimeError("DM SDK 导入失败。") from exc
    try:
        client_cls = getattr(module, "DMQuantApiClient")
    except AttributeError as exc:
        raise RuntimeError("DM SDK 中未找到 DMQuantApiClient。") from exc
    try:
        return client_cls(
            app_key=app_key or os.getenv("INNO_APP_KEY"),
            app_secret=app_secret or os.getenv("INNO_APP_SECRET"),
            base_url=base_url,
            timeout=timeout,
        )
    except ModuleNotFoundError as exc:
        if exc.name == "gmssl":
            raise RuntimeError("缺少 gmssl 依赖。请安装 gmssl 后再调用 DM 接口。") from exc
        raise


def _records_from_result(result) -> list[dict]:
    if isinstance(result, pd.DataFrame):
        return result.to_dict("records")
    if isinstance(result, list):
        return result
    if isinstance(result, dict):
        for key in ("list", "records", "data", "rows"):
            value = result.get(key)
            if isinstance(value, list):
                return value
        return [result]
    return [{"value": result}]


def _max_offset_from_result(result, records: list[dict]) -> str | None:
    candidates = []
    if isinstance(result, dict):
        candidates.extend([
            result.get("Max_Offset"),
            result.get("max_Offset"),
            result.get("max_offset"),
            result.get("MaxOffset"),
            result.get("maxOffset"),
        ])
    if records:
        last = records[-1]
        candidates.extend([
            last.get("Max_Offset"),
            last.get("max_Offset"),
            last.get("max_offset"),
            last.get("MaxOffset"),
            last.get("maxOffset"),
        ])
    for item in candidates:
        if item is not None and str(item).strip():
            return str(item)
    return None


def _post_data_with_retry(client, payload: dict, api_path: str, retries: int = 4):
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            return client.post_data(data=payload, api_path=api_path, return_type="dict")
        except Exception as exc:
            last_error = exc
            text = str(exc)
            retryable = "429" in text or "请求过于频繁" in text
            if retryable and attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
                continue
            raise
    if last_error is not None:
        raise last_error
    raise RuntimeError("DM请求失败。")


def fetch_edb_indicator_codes(
    edb_level_ids: Iterable[str],
    field_names: list[str] | None = None,
    app_key: str | None = None,
    app_secret: str | None = None,
    base_url: str | None = None,
    timeout: int = 30,
    max_pages: int = 100,
) -> pd.DataFrame:
    client = create_dm_client(app_key=app_key, app_secret=app_secret, base_url=base_url, timeout=timeout)
    all_records: list[dict] = []
    offset: str | None = None
    for _ in range(max_pages):
        payload = {"edbLevelIdList": list(edb_level_ids)}
        if field_names:
            payload["fieldNames"] = field_names
        if offset:
            payload["offset"] = offset
        result = _post_data_with_retry(client, payload=payload, api_path=EDB_CODE_PATH)
        records = _records_from_result(result)
        all_records.extend(records)
        next_offset = _max_offset_from_result(result, records)
        if not next_offset or next_offset == offset or not records:
            break
        offset = next_offset
    return pd.DataFrame(all_records)


def _parse_date(value: str | date | datetime) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return datetime.strptime(str(value), "%Y-%m-%d").date()


def _chunk_days_for_frequency(frequency: str | None) -> int:
    text = str(frequency or "").lower()
    if any(key in text for key in ("日", "daily", "不定期")):
        return 360
    if any(key in text for key in ("周", "旬", "weekly")):
        return 365 * 4
    return 365 * 9


def iter_date_chunks(start_date: str, end_date: str, frequency: str | None = None):
    start = _parse_date(start_date)
    end = _parse_date(end_date)
    step_days = _chunk_days_for_frequency(frequency)
    current = start
    while current <= end:
        chunk_end = min(end, current + timedelta(days=step_days))
        yield current.isoformat(), chunk_end.isoformat()
        current = chunk_end + timedelta(days=1)


def iter_month_chunks(start_date: str, end_date: str):
    """Yield chunks that respect DM yield-curve endpoint's 30-day limit."""
    start = _parse_date(start_date)
    end = _parse_date(end_date)
    current = start
    while current <= end:
        chunk_end = min(end, current + timedelta(days=29))
        yield current.isoformat(), chunk_end.isoformat()
        current = chunk_end + timedelta(days=1)


def _distinct_observations(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Keep every distinct supplier row, including revisions within one response."""
    out = pd.concat(frames, ignore_index=True, sort=False)
    try:
        out = out.drop_duplicates(ignore_index=True)
    except TypeError:
        # Optional supplier fields can contain JSON objects or arrays. Compare
        # those fields structurally while keeping the original columns intact.
        def comparable(value):
            if isinstance(value, (dict, list)):
                return ("json", json.dumps(value, sort_keys=True, ensure_ascii=False))
            return value

        keys = out.apply(lambda column: column.map(comparable))
        out = out.loc[~keys.duplicated()].reset_index(drop=True)
    release = out.get("publish_time", out.get("publishTime"))
    if release is not None:
        # The daily raw snapshot keeps the last row for each date. Put the latest
        # dated release last, independent of the supplier's order in the batch.
        out = out.sort_values(release.name, key=parse_dm_china_datetime, kind="stable",
                              na_position="first", ignore_index=True)
    return out


def fetch_edb_indicator_data(
    indicator_id: str,
    start_date: str,
    end_date: str,
    frequency: str | None = None,
    field_names: list[str] | None = None,
    app_key: str | None = None,
    app_secret: str | None = None,
    base_url: str | None = None,
    timeout: int = 30,
) -> pd.DataFrame:
    client = create_dm_client(app_key=app_key, app_secret=app_secret, base_url=base_url, timeout=timeout)
    frames = []
    for chunk_start, chunk_end in iter_date_chunks(start_date, end_date, frequency=frequency):
        payload = {
            "indicatorId": indicator_id,
            "startDate": chunk_start,
            "endDate": chunk_end,
        }
        if field_names:
            payload["fieldNames"] = field_names
        result = _post_data_with_retry(client, payload=payload, api_path=EDB_DATA_PATH)
        records = _records_from_result(result)
        frames.append(pd.DataFrame(records))
    if not frames:
        return pd.DataFrame()
    out = _distinct_observations(frames)
    if {"indicator_id", "data_date"}.issubset(out.columns):
        out = out.sort_values(["indicator_id", "data_date"], kind="stable", ignore_index=True)
    return out


def fetch_bond_yield_curve_data(
    data_source: int | str,
    curve_name: str,
    curve_terms: Iterable[str | int | float],
    start_date: str,
    end_date: str,
    curve_type: int | str = 1,
    field_names: list[str] | None = None,
    app_key: str | None = None,
    app_secret: str | None = None,
    base_url: str | None = None,
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch DM bond yield-curve function data.

    DM limits this endpoint to at most 5 terms and a one-month date span per
    request, so this helper chunks date ranges while preserving one output
    table.
    """
    def _number_text(item) -> str:
        number = float(str(item).strip())
        return f"{number:g}"

    terms = [_number_text(item) for item in curve_terms if str(item).strip()]
    if not terms:
        raise ValueError("curve_terms 不能为空。")
    if len(terms) > 5:
        raise ValueError("DM收益率曲线函数单次调用 curveTermList 不能超过5个。")
    client = create_dm_client(app_key=app_key, app_secret=app_secret, base_url=base_url, timeout=timeout)
    frames = []
    for chunk_start, chunk_end in iter_month_chunks(start_date, end_date):
        payload = {
            "dataSource": int(float(data_source)),
            "curveName": curve_name,
            "curveTermList": terms,
            "curveType": int(float(curve_type)),
            "startDate": chunk_start,
            "endDate": chunk_end,
        }
        if field_names:
            payload["fieldNames"] = field_names
        result = _post_data_with_retry(client, payload=payload, api_path=BOND_YIELD_CURVE_DATA_PATH)
        records = _records_from_result(result)
        if records:
            frames.append(pd.DataFrame(records))
    if not frames:
        return pd.DataFrame()
    out = _distinct_observations(frames)
    out = out.rename(columns=_canonical_curve_column_map(out.columns))
    if "valuation_date" in out.columns and "curve_term" in out.columns:
        out["_valuation_date_parsed"] = parse_dm_china_datetime(out["valuation_date"])
        out["_curve_term_num"] = pd.to_numeric(out["curve_term"], errors="coerce")
        out = (
            out.sort_values(["_valuation_date_parsed", "_curve_term_num"], kind="stable")
            .drop(columns=["_valuation_date_parsed", "_curve_term_num"])
            .reset_index(drop=True)
        )
    return out


def _canonical_curve_column_map(columns: Iterable[str]) -> dict[str, str]:
    aliases = {
        "data_source": {"data_source", "dataSource"},
        "curve_ch_name": {"curve_ch_name", "curveChName"},
        "curve_term": {"curve_term", "curveTerm"},
        "curve_type": {"curve_type", "curveType"},
        "forward_n": {"forward_n", "forwardN"},
        "forward_k": {"forward_k", "forwardK"},
        "valuation_date": {"valuation_date", "valuationDate"},
        "yield": {"yield", "curveYield"},
    }
    mapping = {}
    for col in columns:
        for canonical, names in aliases.items():
            if str(col) in names:
                mapping[str(col)] = canonical
                break
    return mapping


def curve_data_to_edb_like_raw(
    curve_df: pd.DataFrame,
    indicator_id: str,
    alias: str,
    curve_term: str | int | float,
    frequency: str = "日",
    publish_lag_days: int = 1,
) -> pd.DataFrame:
    """Convert yield-curve function rows to the existing raw EDB-like schema."""
    if curve_df.empty:
        return pd.DataFrame()
    df = curve_df.rename(columns=_canonical_curve_column_map(curve_df.columns)).copy()
    if "curve_term" not in df.columns or "valuation_date" not in df.columns or "yield" not in df.columns:
        raise ValueError("收益率曲线函数返回缺少 curve_term / valuation_date / yield 字段。")
    wanted_term = float(curve_term)
    df["_curve_term_num"] = pd.to_numeric(df["curve_term"], errors="coerce")
    df = df[np.isclose(df["_curve_term_num"], wanted_term, equal_nan=False)].copy()
    if df.empty:
        return pd.DataFrame()
    valuation = parse_dm_china_datetime(df["valuation_date"]).dt.normalize()
    publish_time = (valuation + pd.to_timedelta(publish_lag_days, unit="D")).dt.strftime("%Y-%m-%d")
    release = df.get("publish_time", df.get("publishTime"))
    if release is not None:
        supplied = release.notna() & release.astype(str).str.strip().ne("")
        parsed = parse_dm_china_datetime(release)
        if (supplied & parsed.isna()).any():
            raise ValueError("收益率曲线函数返回无法解析的发布时间。")
        publish_time = parsed.dt.strftime("%Y-%m-%d %H:%M:%S").where(supplied, publish_time)
    curve_name = df["curve_ch_name"] if "curve_ch_name" in df.columns else ""
    out = pd.DataFrame(
        {
            "indicator_id": str(indicator_id),
            "indicator_name": alias or (curve_name.astype(str) + f":{wanted_term:g}年"),
            "data_date": valuation.dt.strftime("%Y-%m-%d"),
            "data_value": pd.to_numeric(df["yield"], errors="coerce"),
            "basic_indicator_unit": "%",
            "publish_time": publish_time,
            "data_source": "DM_BOND_YIELD_CURVE_FUNC",
            "statistical_frequency": frequency or "日",
            "curve_ch_name": df["curve_ch_name"] if "curve_ch_name" in df.columns else "",
            "curve_term": df["_curve_term_num"],
            "curve_type": df["curve_type"] if "curve_type" in df.columns else "",
        }
    )
    out = out.dropna(subset=["data_date", "data_value"]).reset_index(drop=True)
    return out


def save_dataframe(df: pd.DataFrame, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".json":
        output_path.write_text(df.to_json(orient="records", force_ascii=False, indent=2), encoding="utf-8")
    else:
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path


def _canonical_column_map(columns: Iterable[str]) -> dict[str, str]:
    aliases = {
        "indicator_id": {"indicator_id", "indicatorId"},
        "indicator_name": {"indicator_name", "indicatorName"},
        "data_date": {"data_date", "dataDate"},
        "data_value": {"data_value", "dataValue"},
        "basic_indicator_unit": {"basic_indicator_unit", "basicIndicatorUnit"},
        "publish_time": {"publish_time", "publishTime"},
        "data_source": {"data_source", "dataSource"},
        "statistical_frequency": {"statistical_frequency", "statisticalFrequency"},
    }
    mapping = {}
    for col in columns:
        for canonical, names in aliases.items():
            if str(col) in names:
                mapping[str(col)] = canonical
                break
    return mapping


def parse_dm_datetime(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    parsed = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    ms_mask = numeric.notna() & (numeric.abs() >= 10**11)
    sec_mask = numeric.notna() & (numeric.abs() >= 10**8) & ~ms_mask
    if ms_mask.any():
        parsed.loc[ms_mask] = pd.to_datetime(numeric.loc[ms_mask], unit="ms", errors="coerce")
    if sec_mask.any():
        parsed.loc[sec_mask] = pd.to_datetime(numeric.loc[sec_mask], unit="s", errors="coerce")
    text_mask = parsed.isna()
    if text_mask.any():
        def parse_text_value(value):
            timestamp = pd.to_datetime(value, errors="coerce")
            if pd.isna(timestamp):
                return pd.NaT
            timestamp = pd.Timestamp(timestamp)
            if timestamp.tzinfo is not None:
                timestamp = timestamp.tz_convert("Asia/Shanghai").tz_localize(None)
            return timestamp

        text_parsed = values.loc[text_mask].map(parse_text_value)
        parsed.loc[text_mask] = pd.to_datetime(text_parsed, errors="coerce")
    return parsed


def parse_dm_china_datetime(values: pd.Series) -> pd.Series:
    """Parse DM epoch timestamps as Asia/Shanghai wall dates.

    Some function endpoints encode a China-local midnight as epoch milliseconds.
    Parsing those timestamps as naive UTC shifts dates to the previous day, so
    curve valuation dates need this China-time parser.
    """
    numeric = pd.to_numeric(values, errors="coerce")
    parsed = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    ms_mask = numeric.notna() & (numeric.abs() >= 10**11)
    sec_mask = numeric.notna() & (numeric.abs() >= 10**8) & ~ms_mask
    if ms_mask.any():
        parsed.loc[ms_mask] = (
            pd.to_datetime(numeric.loc[ms_mask], unit="ms", utc=True, errors="coerce")
            .dt.tz_convert("Asia/Shanghai")
            .dt.tz_localize(None)
        )
    if sec_mask.any():
        parsed.loc[sec_mask] = (
            pd.to_datetime(numeric.loc[sec_mask], unit="s", utc=True, errors="coerce")
            .dt.tz_convert("Asia/Shanghai")
            .dt.tz_localize(None)
        )
    text_mask = parsed.isna()
    if text_mask.any():
        def parse_text_value(value):
            timestamp = pd.to_datetime(value, errors="coerce")
            if pd.isna(timestamp):
                return pd.NaT
            timestamp = pd.Timestamp(timestamp)
            if timestamp.tzinfo is not None:
                timestamp = timestamp.tz_convert("Asia/Shanghai").tz_localize(None)
            return timestamp

        text_parsed = values.loc[text_mask].map(parse_text_value)
        parsed.loc[text_mask] = pd.to_datetime(text_parsed, errors="coerce")
    return parsed


DEFAULT_FALLBACK_RELEASE_LAG_DAYS = 20
MODEL_CUTOFF_HOUR = 7
MODEL_CUTOFF_MINUTE = 56


def _next_model_available_business_day(
    value: pd.Timestamp,
    cutoff_hour: int = MODEL_CUTOFF_HOUR,
    cutoff_minute: int = MODEL_CUTOFF_MINUTE,
) -> pd.Timestamp:
    """Map a publication timestamp to the first business-day model run that can see it."""
    if pd.isna(value):
        return pd.NaT
    day = value.normalize()
    if day.dayofweek >= 5:
        return (day + pd.offsets.BDay(1)).normalize()
    if (value.hour, value.minute) > (cutoff_hour, cutoff_minute):
        return (day + pd.offsets.BDay(1)).normalize()
    return day


def read_edb_raw(input_path: str | Path, pattern: str = "*.csv") -> pd.DataFrame:
    input_path = Path(input_path)
    files = sorted(input_path.glob(pattern)) if input_path.is_dir() else [input_path]
    frames = []
    for file in files:
        if file.suffix.lower() == ".json":
            frame = pd.read_json(file)
        else:
            frame = pd.read_csv(file, encoding="utf-8-sig")
        frame["source_file"] = file.name
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"没有找到 EDB 原始数据文件: {input_path}")
    raw = pd.concat(frames, ignore_index=True)
    raw = raw.rename(columns=_canonical_column_map(raw.columns))
    required = {"indicator_id", "data_date", "data_value"}
    missing = [col for col in required if col not in raw.columns]
    if missing:
        raise ValueError(f"EDB原始数据缺少必要列: {missing}")
    return raw


def _apply_release_ledger(raw: pd.DataFrame, release_ledger_path: str | Path | None) -> tuple[pd.DataFrame, int]:
    if not release_ledger_path:
        raw = raw.copy()
        raw["release_record_source"] = raw.get("release_record_source", "dm_raw")
        return raw, 0
    path = Path(release_ledger_path)
    if not path.exists():
        raise FileNotFoundError(f"历史发布台账不存在：{path}")
    ledger = pd.read_csv(path, encoding="utf-8-sig")
    ledger = ledger.rename(columns=_canonical_column_map(ledger.columns))
    required = {"indicator_id", "data_date", "data_value"}
    missing = sorted(required - set(ledger.columns))
    if missing:
        raise ValueError(f"历史发布台账缺少必要列：{missing}")
    ledger = ledger.copy()
    ledger["data_date"] = parse_dm_china_datetime(ledger["data_date"])
    ledger["data_value"] = pd.to_numeric(ledger["data_value"], errors="coerce")
    if "publish_time" in ledger.columns:
        ledger["publish_time"] = parse_dm_china_datetime(ledger["publish_time"])
    else:
        ledger["publish_time"] = pd.NaT
    ledger = ledger.dropna(subset=["indicator_id", "data_date", "data_value"])
    ledger["release_record_source"] = "checkpoint_compatibility_ledger"
    ledger["source_file"] = path.name

    working = raw.copy()
    working["release_record_source"] = working.get("release_record_source", "dm_raw")
    working["_release_key"] = (
        working["indicator_id"].astype(str).str.strip()
        + "|"
        + working["data_date"].dt.strftime("%Y-%m-%d")
    )
    ledger["_release_key"] = (
        ledger["indicator_id"].astype(str).str.strip()
        + "|"
        + ledger["data_date"].dt.strftime("%Y-%m-%d")
    )
    ledger = ledger.sort_values(["indicator_id", "data_date"]).drop_duplicates("_release_key", keep="last")
    working = working[~working["_release_key"].isin(set(ledger["_release_key"]))]
    combined = pd.concat([working, ledger], ignore_index=True, sort=False)
    combined = combined.drop(columns=["_release_key"])
    return combined, int(len(ledger))


def _apply_observation_versions(
    raw: pd.DataFrame,
    observation_ledger_path: str | Path | None,
) -> tuple[pd.DataFrame, int]:
    if not observation_ledger_path:
        return raw, 0
    from .observation_ledger import load_observation_versions

    versions = load_observation_versions(observation_ledger_path)
    if versions.empty:
        return raw, 0
    versions = versions.rename(columns=_canonical_column_map(versions.columns)).copy()
    versions["data_date"] = parse_dm_china_datetime(versions["data_date"])
    versions["data_value"] = pd.to_numeric(versions["data_value"], errors="coerce")
    versions["publish_time"] = parse_dm_china_datetime(versions["publish_time"])
    versions["first_seen_time"] = parse_dm_china_datetime(versions["first_seen_time"])
    versions["release_record_source"] = "observation_version_ledger"
    versions["source_file"] = Path(observation_ledger_path).name
    versions = versions.dropna(subset=["indicator_id", "data_date", "data_value"])
    if versions.empty:
        return raw, 0

    working = raw.copy()
    working["_observation_key"] = (
        working["indicator_id"].astype(str).str.strip()
        + "|"
        + working["data_date"].dt.strftime("%Y-%m-%d")
    )
    versions["_observation_key"] = (
        versions["indicator_id"].astype(str).str.strip()
        + "|"
        + versions["data_date"].dt.strftime("%Y-%m-%d")
    )
    release_sources = (
        working["release_record_source"]
        if "release_record_source" in working.columns
        else pd.Series("", index=working.index)
    )
    keep_checkpoint = release_sources.eq("checkpoint_compatibility_ledger")
    checkpoint_keys = set(working.loc[keep_checkpoint, "_observation_key"])
    version_states = (
        versions["observation_state"]
        if "observation_state" in versions.columns
        else pd.Series("", index=versions.index)
    )
    versions = versions[
        ~versions["_observation_key"].isin(checkpoint_keys) | version_states.eq("prospective")
    ].copy()
    version_keys = set(versions["_observation_key"])
    working = working[~working["_observation_key"].isin(version_keys) | keep_checkpoint]
    combined = pd.concat([working, versions], ignore_index=True, sort=False)

    combined["_publish_key"] = combined["publish_time"].dt.strftime("%Y-%m-%d %H:%M:%S").fillna("")
    combined["_value_key"] = pd.to_numeric(combined["data_value"], errors="coerce").map(
        lambda value: format(float(value), ".17g") if not pd.isna(value) else ""
    )
    combined["_source_priority"] = (
        combined.get("release_record_source", "").eq("checkpoint_compatibility_ledger").astype(int)
    )
    combined = (
        combined.sort_values(["_observation_key", "_source_priority"], ascending=[True, False])
        .drop_duplicates(["_observation_key", "_publish_key", "_value_key"], keep="first")
        .drop(columns=["_observation_key", "_publish_key", "_value_key", "_source_priority"])
    )
    return combined, int(len(versions))


def _safe_indicator_col(indicator_id: str, indicator_name: str | None, used: set[str]) -> str:
    base = str(indicator_name or indicator_id).strip()
    for bad in ["/", "\\", "*", "?", "\"", "<", ">", "|", "\n", "\r", "\t"]:
        base = base.replace(bad, "_")
    base = base or str(indicator_id)
    candidate = base
    suffix = 2
    while candidate in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def edb_raw_to_point_in_time_wide(
    input_path: str | Path,
    output_path: str | Path,
    dictionary_path: str | Path | None = None,
    model_ready_path: str | Path | None = None,
    pattern: str = "*.csv",
    freq: str = "B",
    start_date: str | None = None,
    end_date: str | None = None,
    fallback_release_lag_days: int = DEFAULT_FALLBACK_RELEASE_LAG_DAYS,
    model_ready_max_missing_ratio: float = 0.2,
    release_ledger_path: str | Path | None = None,
    availability_ledger_path: str | Path | None = None,
    observation_ledger_path: str | Path | None = None,
) -> dict:
    raw = read_edb_raw(input_path, pattern=pattern)
    # DM function endpoints can return China-local dates/times as epoch values.
    # Parse both the observation date and publication timestamp on the same
    # Asia/Shanghai wall-clock basis so their calendar semantics stay intact.
    raw["data_date"] = parse_dm_china_datetime(raw["data_date"])
    raw["data_value"] = pd.to_numeric(raw["data_value"], errors="coerce")
    if "publish_time" in raw.columns:
        raw["publish_time"] = parse_dm_china_datetime(raw["publish_time"])
    else:
        raw["publish_time"] = pd.NaT
    raw, release_ledger_rows = _apply_release_ledger(raw, release_ledger_path)
    raw, observation_version_rows = _apply_observation_versions(raw, observation_ledger_path)
    fallback_publish = raw["data_date"] + pd.to_timedelta(fallback_release_lag_days, unit="D")
    release_or_fallback = raw["publish_time"].fillna(fallback_publish)
    if "first_seen_time" in raw.columns:
        first_seen = parse_dm_china_datetime(raw["first_seen_time"])
    else:
        first_seen = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns]")
    observation_states = (
        raw["observation_state"]
        if "observation_state" in raw.columns
        else pd.Series("", index=raw.index)
    )
    prospective = observation_states.eq("prospective")
    available_timestamp = release_or_fallback.copy()
    later_first_seen = prospective & first_seen.notna() & (first_seen > available_timestamp)
    available_timestamp.loc[later_first_seen] = first_seen.loc[later_first_seen]
    raw["fallback_used"] = raw["publish_time"].isna()
    raw["available_timestamp"] = available_timestamp
    raw["available_date"] = available_timestamp.map(_next_model_available_business_day)
    raw = raw.dropna(subset=["indicator_id", "data_date", "data_value", "available_date"]).copy()
    if raw.empty:
        raise ValueError("EDB原始数据清洗后为空。")

    if availability_ledger_path:
        availability_ledger_path = Path(availability_ledger_path)
        availability_ledger_path.parent.mkdir(parents=True, exist_ok=True)
        ledger_columns = [
            column
            for column in [
                "indicator_id",
                "indicator_name",
                "alias",
                "data_date",
                "data_value",
                "publish_time",
                "fallback_used",
                "available_timestamp",
                "available_date",
                "first_seen_time",
                "last_seen_time",
                "payload_sha256",
                "observation_state",
                "release_record_source",
                "source_file",
            ]
            if column in raw.columns
        ]
        availability = raw[ledger_columns].sort_values(["indicator_id", "data_date"]).reset_index(drop=True)
        availability.to_csv(availability_ledger_path, index=False, encoding="utf-8-sig")

    min_date = pd.Timestamp(start_date) if start_date else raw["available_date"].min()
    max_date = pd.Timestamp(end_date) if end_date else raw["available_date"].max()
    base = pd.DataFrame({"date": pd.date_range(min_date, max_date, freq=freq)})

    wide = base.copy()
    dictionary_rows = []
    used_cols = {"date"}
    for indicator_id, part in raw.groupby("indicator_id", sort=False):
        part = (
            part.sort_values(["available_date", "available_timestamp", "data_date"])
            .drop_duplicates(["available_date", "data_date", "data_value"], keep="last")
            .reset_index(drop=True)
        )
        indicator_name = part["indicator_name"].dropna().iloc[-1] if "indicator_name" in part.columns and part["indicator_name"].notna().any() else str(indicator_id)
        alias = part["alias"].dropna().iloc[-1] if "alias" in part.columns and part["alias"].notna().any() else ""
        output_col = _safe_indicator_col(str(indicator_id), str(alias or indicator_name), used_cols)
        state: dict[pd.Timestamp, float] = {}
        values: list[float] = []
        event_index = 0
        events = list(part.itertuples(index=False))
        for model_date in wide["date"]:
            while event_index < len(events) and pd.Timestamp(events[event_index].available_date) <= pd.Timestamp(model_date):
                event = events[event_index]
                state[pd.Timestamp(event.data_date).normalize()] = float(event.data_value)
                event_index += 1
            values.append(state[max(state)] if state else np.nan)
        wide[output_col] = values
        dictionary_rows.append(
            {
                "列名": output_col,
                "指标名称": indicator_name,
                "本地别名": alias,
                "DM指标ID": indicator_id,
                "频率": part["statistical_frequency"].dropna().iloc[-1] if "statistical_frequency" in part.columns and part["statistical_frequency"].notna().any() else "",
                "单位": part["basic_indicator_unit"].dropna().iloc[-1] if "basic_indicator_unit" in part.columns and part["basic_indicator_unit"].notna().any() else "",
                "数据来源": part["data_source"].dropna().iloc[-1] if "data_source" in part.columns and part["data_source"].notna().any() else "",
                "可获得规则": "按publish_time进入模型；publish_time缺失时使用fallback_release_lag_days",
                "发布滞后天数": fallback_release_lag_days,
                "填充方法": "按公告日merge_asof后向前持有，不向后填充",
                "是否入模": "是",
                "是否目标候选": "否",
                "指标类别": "DM_EDB",
                "开始日期": part["data_date"].min().strftime("%Y-%m-%d"),
                "结束日期": part["data_date"].max().strftime("%Y-%m-%d"),
                "最早可用日": part["available_date"].min().strftime("%Y-%m-%d"),
                "最晚可用日": part["available_date"].max().strftime("%Y-%m-%d"),
                "缺失publish_time条数": int(part["publish_time"].isna().sum()),
                "备注": "",
            }
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wide.to_csv(output_path, index=False, encoding="utf-8-sig")

    missing_ratio = wide.drop(columns=["date"]).isna().mean()
    kept_model_cols = ["date"] + missing_ratio[missing_ratio <= model_ready_max_missing_ratio].index.tolist()
    dropped_model_cols = missing_ratio[missing_ratio > model_ready_max_missing_ratio].index.tolist()
    model_ready_df = wide[kept_model_cols].dropna(how="any").reset_index(drop=True)
    model_ready_rows = int(model_ready_df.shape[0])
    if model_ready_path:
        model_ready_path = Path(model_ready_path)
        model_ready_path.parent.mkdir(parents=True, exist_ok=True)
        model_ready_df.to_csv(model_ready_path, index=False, encoding="utf-8-sig")

    dictionary_df = pd.DataFrame(dictionary_rows)
    if dictionary_path:
        dictionary_path = Path(dictionary_path)
        dictionary_path.parent.mkdir(parents=True, exist_ok=True)
        dictionary_df.to_csv(dictionary_path, index=False, encoding="utf-8-sig")

    return {
        "输入行数": int(len(raw)),
        "指标数量": int(raw["indicator_id"].nunique()),
        "输出宽表": str(output_path),
        "输出形状": list(wide.shape),
        "模型就绪行数": model_ready_rows,
        "模型就绪列数": int(len(kept_model_cols)),
        "模型就绪最大缺失率": model_ready_max_missing_ratio,
        "模型就绪剔除列": dropped_model_cols,
        "模型就绪表": str(model_ready_path) if model_ready_path else "",
        "数据字典": str(dictionary_path) if dictionary_path else "",
        "日期范围": [wide["date"].min().strftime("%Y-%m-%d"), wide["date"].max().strftime("%Y-%m-%d")],
        "存在publish_time缺失": bool(raw["publish_time"].isna().any()),
        "fallback_release_lag_days": int(fallback_release_lag_days),
        "历史发布台账": str(release_ledger_path) if release_ledger_path else "",
        "历史发布台账覆盖行数": release_ledger_rows,
        "可用性台账": str(availability_ledger_path) if availability_ledger_path else "",
        "观察版本台账": str(observation_ledger_path) if observation_ledger_path else "",
        "观察版本行数": observation_version_rows,
    }


def fetch_edb_data_from_config(
    config_path: str | Path,
    output_dir: str | Path,
    start_date: str | None = None,
    end_date: str | None = None,
    app_key: str | None = None,
    app_secret: str | None = None,
    base_url: str | None = None,
    timeout: int = 30,
) -> dict:
    config = pd.read_csv(config_path, encoding="utf-8-sig")
    if "indicator_id" not in config.columns:
        raise ValueError("配置文件必须包含 indicator_id 列。")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_files = []
    for _, row in config.iterrows():
        indicator_id = str(row["indicator_id"]).strip()
        if not indicator_id or indicator_id.lower() == "nan":
            continue
        row_start = start_date or str(row.get("start_date", "") or "").strip()
        row_end = end_date or str(row.get("end_date", "") or "").strip()
        if not row_start or not row_end:
            raise ValueError(f"{indicator_id} 缺少 start_date/end_date。")
        frequency = str(row.get("frequency", "") or row.get("statistical_frequency", "") or "").strip() or None
        data = fetch_edb_indicator_data(
            indicator_id=indicator_id,
            start_date=row_start,
            end_date=row_end,
            frequency=frequency,
            app_key=app_key,
            app_secret=app_secret,
            base_url=base_url,
            timeout=timeout,
        )
        if "alias" in config.columns and pd.notna(row.get("alias")):
            data["alias"] = str(row["alias"])
        output_file = output_dir / f"{indicator_id}.csv"
        data.to_csv(output_file, index=False, encoding="utf-8-sig")
        saved_files.append(str(output_file))
    return {"配置文件": str(config_path), "输出目录": str(output_dir), "文件数": len(saved_files), "文件列表": saved_files}


def credentials_help() -> str:
    return json.dumps(
        {
            "PowerShell临时设置": [
                "$env:INNO_APP_KEY='你的AppKey'",
                "$env:INNO_APP_SECRET='你的AppSecret'",
            ],
            "说明": "不要把密钥写进代码或提交到仓库。当前命令只从环境变量或命令行参数读取。",
        },
        ensure_ascii=False,
        indent=2,
    )


def check_dm_environment(wheel_path: str | Path = DEFAULT_WHEEL_PATH) -> dict:
    wheel = Path(wheel_path)
    result = {
        "wheel存在": wheel.exists(),
        "wheel路径": str(wheel),
        "requests可用": importlib.util.find_spec("requests") is not None,
        "pandas可用": importlib.util.find_spec("pandas") is not None,
        "gmssl可用": importlib.util.find_spec("gmssl") is not None,
        "INNO_APP_KEY已设置": bool(os.getenv("INNO_APP_KEY")),
        "INNO_APP_SECRET已设置": bool(os.getenv("INNO_APP_SECRET")),
        "dm_quant_api_client可导入": False,
        "提示": [],
    }
    try:
        _ensure_dm_package(wheel)
        result["dm_quant_api_client可导入"] = True
    except Exception as exc:
        result["提示"].append(f"SDK导入检查未通过: {exc}")
    if not result["gmssl可用"]:
        result["提示"].append("缺少 gmssl；真实调用前需要安装。")
    if not result["INNO_APP_KEY已设置"] or not result["INNO_APP_SECRET已设置"]:
        result["提示"].append("未检测到完整凭证环境变量。")
    return result
