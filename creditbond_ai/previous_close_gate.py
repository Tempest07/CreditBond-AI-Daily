"""Independent release check of the actual last 60 model rows, in Beijing time."""
from datetime import date
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import sqlite3
import unicodedata

import numpy as np
import pandas as pd

from .interbank_calendar import interbank_session_offset, interbank_trading_days


CONFIG = Path(__file__).absolute().parents[1] / "configs"
GOV = ("D00184688100000", "D00184708100000", "D00184728100000", "D00184748100000", "D00184778100000", "D00184878100000")
CREDIT = ("D00184248100000", "D00184268100000", "D00184288100000", "D00184308100000", "D00184338100000", "D00191449100000")
PLUS_ONE = "LOCAL_CURVE_AAAP_1Y"
MACRO = ("M00100009100000", "M00100025100000", "M00100026100000", "M00100034100000", "M00100035100000", "M00100038100000", "M00107541100000")
YEARS = (1, 3, 5, 7, 10, 20)
GAP_DIGEST = "429098e7beefa5cd71da5e3cea22241038e66a5632ad7558037ea365cc306211"


def _read(path):
    return pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip", low_memory=False)


def _read_hashed(path):
    blob = path.read_bytes()
    frame = pd.read_csv(BytesIO(blob), compression="gzip" if blob.startswith(b"\x1f\x8b") else None,
                        encoding="utf-8-sig", float_precision="round_trip", low_memory=False)
    return frame, hashlib.sha256(blob).hexdigest()


def _timestamps(column):
    # Unzoned output of the fetcher is local Beijing time. Offsets in ISO records
    # (e.g. the auxiliary curve's original receipt) designate actual instants.
    unique = {}
    for text in column.dropna().unique():
        ts = pd.Timestamp(text)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("Asia/Shanghai").tz_localize(None)
        unique[text] = ts
    return pd.to_datetime(column.map(unique))


def _payload(r):
    pub = "" if pd.isna(r.publish_time) else r.publish_time.strftime("%Y-%m-%d %H:%M:%S")
    parts = (r.indicator_id, r.data_date.strftime("%Y-%m-%d"), format(r.data_value, ".17g"), pub)
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


def _check_payloads(events):
    for r in events.itertuples():
        if _payload(r) != r.payload_sha256:
            raise ValueError(f"{r.indicator_id} {r.data_date.date()} 观察版本载荷与哈希不一致")


def _verify_store(path, events, start, end):
    if not path.is_file():
        return False
    recorded = events[events.release_record_source.eq("observation_version_ledger")]
    indexed = {(r.payload_sha256, r.first_seen_time, r.observation_state) for r in recorded.itertuples()}
    frozen = {_payload(r) for r in events[events.release_record_source.eq("checkpoint_compatibility_ledger")].itertuples()}
    matched = set()
    with sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True) as db:
        for key in GOV + CREDIT + (PLUS_ONE,) + MACRO:
            sql = "SELECT payload_sha256, first_seen_time, observation_state FROM observation_versions WHERE indicator_id=? AND source_kind=? "
            if key in MACRO:
                query = db.execute(sql+"AND observation_state='prospective'", (key, "edb"))
            else:
                query = db.execute(sql+"AND data_date BETWEEN ? AND ?", (key, "curve_func", str(start), str(end)))
            for payload, first_seen, state in query:
                if payload not in frozen:
                    matched.add((payload,pd.Timestamp(first_seen),state))
    if indexed != matched:
        raise ValueError("可用性导出与原始观察版本库的载荷、首见或状态不一致")
    return True


def _approved_gaps():
    path = CONFIG / "previous_close_publisher_backfill.csv"
    digest = hashlib.sha256(path.read_text(encoding="utf-8-sig").encode()).hexdigest()
    gap = _read(path)
    if digest != GAP_DIGEST or len(gap) != 65 or gap.duplicated(["indicator_id","data_date"]).any():
        raise ValueError("发行方65项历史补点清单校验失败")
    gap["data_date"] = _timestamps(gap.data_date)
    return gap.set_index(["indicator_id","data_date"]).data_value


def _curve_series(key, contract, raw_dir, versions, days, gaps, checked_at):
    raw, digest = _read_hashed(raw_dir / f"{key}.csv")
    raw["data_date"] = _timestamps(raw.data_date)
    raw = raw[raw.data_date.isin(days)].copy()
    normalize = lambda x: unicodedata.normalize("NFKC", str(x)).strip()
    if (not raw.indicator_id.eq(key).all() or not raw.basic_indicator_unit.eq("%").all()
            or not raw.curve_ch_name.map(normalize).eq(normalize(contract.curve_name)).all()
            or not raw.curve_term.eq(float(contract.curve_term)).all() or not raw.curve_type.eq(1).all()
            or raw.data_date.duplicated().any()):
        raise ValueError(f"{key} 原始评级、期限、单位、到期口径或估值日唯一性错误")
    raw = raw.set_index("data_date")
    if days[-1] not in raw.index:
        raise ValueError(f"{key} 缺当期原始日终估值")
    selected = pd.to_numeric(raw.data_value, errors="raise").reindex(days).copy()
    fills = []
    for day in selected.index[selected.isna()]:
        if (key,day) not in gaps.index:
            raise ValueError(f"{key} {day.date()} 缺实际日终估值")
        selected.at[day] = gaps.loc[key,day]
        fills.append(f"{key}/{day.date()}")

    versions = versions.loc[versions.indicator_id.eq(key) & versions.data_date.isin(days)].copy()
    revised = []
    last_receipts = []
    if not versions.empty:
        versions["ready"] = versions[["publish_time","first_seen_time"]].max(axis=1)
        for day, history in versions.groupby("data_date"):
            ready = history[history.ready.le(checked_at)].sort_values(["ready","first_seen_time"])
            if ready.empty or ready.ready.isna().any():
                raise ValueError(f"{key} {day.date()} 缺可见版本")
            if history.data_value.nunique() > 1:
                if (history.first_seen_time.isna().any() or history.payload_sha256.isna().any()
                        or history.groupby(["ready","first_seen_time"]).data_value.nunique().gt(1).any()):
                    raise ValueError(f"{key} {day.date()} 修订先后不可核")
                revised.append(f"{key}/{day.date()}")
            same_value = ready.loc[ready.data_value.eq(selected.at[day]),"first_seen_time"].dropna()
            if day == days[-1]:
                last_receipts.extend(same_value.tolist())
                continue
            # The raw export can carry a later revision. Earlier model rows
            # must retain their first verified value even when that later
            # version is beyond the run cutoff.
            if not history.data_value.eq(selected.at[day]).any():
                raise ValueError(f"{key} {day.date()} 供应商原值与所有可见版本不符")
            selected.at[day] = ready.iloc[0].data_value
    last = raw.loc[days[-1]]
    clocks = pd.Series([last.get(c) for c in ("first_seen_time","source_received_utc")]).dropna()
    last_receipts.extend(_timestamps(clocks).tolist())
    published = _timestamps(pd.Series([last.get("publish_time")])).iloc[0]
    if not last_receipts or min(last_receipts) > checked_at or (pd.notna(published) and published > checked_at):
        raise ValueError(f"{key} 当期原值缺少截止前的收妥记录")
    return selected, revised, fills, digest


def _macro_series(events, clock_ledger, days):
    events = events[events.indicator_id.isin(MACRO)].copy()
    prospective = events.observation_state.eq("prospective")
    frozen = events.release_record_source.eq("checkpoint_compatibility_ledger")
    if (~(prospective | frozen)).any() or events.loc[prospective,"first_seen_time"].isna().any():
        raise ValueError("宏观输入缺可核的原始发布时间或观察版本")
    approved = _read(clock_ledger)
    approved["data_date"] = _timestamps(approved.data_date)
    approved["publish_time"] = _timestamps(approved.publish_time)
    keys = ["indicator_id","data_date","data_value","publish_time"]
    baseline = events.loc[frozen,keys].merge(approved[keys].drop_duplicates(), on=keys, how="left", indicator=True)
    if baseline._merge.ne("both").any():
        raise ValueError("宏观兼容发布时间或原值与冻结发布台账不符")
    source_time = events.publish_time.fillna(events.data_date + pd.Timedelta(days=20))
    known = source_time.where(~(prospective & events.first_seen_time.gt(source_time)), events.first_seen_time)
    if not known.eq(events.available_timestamp).all():
        raise ValueError("宏观发布时间、20日滞后或首次观察与可用时间不符")
    events["known"] = pd.concat([known, events.data_date],axis=1).max(axis=1)
    # Include frozen source releases independently of the export, so a missing
    # release cannot silently hold the previous month's value across both paths.
    approved = approved[approved.indicator_id.isin(MACRO)].copy()
    approved["known"] = approved.publish_time.fillna(approved.data_date + pd.Timedelta(days=20))
    approved["known"] = approved[["known","data_date"]].max(axis=1)
    events = pd.concat([events[["indicator_id","data_date","data_value","known"]],
                        approved[["indicator_id","data_date","data_value","known"]]]).drop_duplicates()
    if events.groupby(["indicator_id","data_date","known"]).data_value.nunique().gt(1).any():
        raise ValueError("宏观同一时刻存在数值冲突")
    macros = {}
    for key in MACRO:
        group = events[events.indicator_id.eq(key)].sort_values(["data_date","known"])
        values = []
        for stamp in days + pd.Timedelta(hours=17,minutes=30):
            visible = group[group.known.le(stamp)]
            if visible.empty:
                raise ValueError(f"{key} 在 {stamp} 前缺可用版本")
            values.append(visible.iloc[-1].data_value)
        macros[key] = pd.Series(values,index=days)
    return macros, int(prospective.sum())


def _derived(raw, aliases):
    result = {}
    for key in GOV + CREDIT + MACRO:
        name = aliases[key]
        result[name] = values = raw[key]
        prefix = re.sub(r"[:()/\\ ]", "_", name)
        for lag in (1,5,20):
            result[f"{prefix}_变动_{lag}日"] = values - values.shift(lag)
        result[f"{prefix}_波动_20日"] = values.diff().rolling(20).std(ddof=1)
    for y, gov, credit in zip(YEARS,GOV,CREDIT):
        result[f"AAA信用利差_{y}年"] = raw[credit] - raw[gov]
    result["AAA+信用利差_20年"] = raw[CREDIT[-1]] - raw[GOV[-1]]
    for name, keys in (("国债",GOV),("AAA",CREDIT)):
        for idx in (1,2,4,5):
            result[f"{name}期限利差_{YEARS[idx]}年减1年"] = raw[keys[idx]] - raw[keys[0]]
    result["AAA+期限利差_20年减1年"] = raw[CREDIT[-1]] - raw[PLUS_ONE]
    return pd.DataFrame(result).iloc[-60:]


def validate_live_window(features_path, raw_dir, availability_path, valuation_date) -> dict:
    """Validate the common two-edition window, returning a JSON-ready receipt or raising."""
    features_path, raw_dir, availability_path = map(Path,(features_path,raw_dir,availability_path))
    day = date.fromisoformat(str(valuation_date))
    start = interbank_session_offset(day, -79)
    days = pd.DatetimeIndex(interbank_trading_days(start,day))
    checked = pd.Timestamp.now(tz="Asia/Shanghai").tz_localize(None)
    current = checked
    # Bind the receipt to the original run's input cutoff when running on a
    # real daily artifact. Do not accept later evidence acquired before scoring.
    audit_path = features_path.with_name("dm_features_canonical_audit.json")
    if features_path.name == "dm_features_latest.csv":
        audit = json.loads(audit_path.read_text(encoding="utf-8-sig"))
        if audit["feature_spec_version"] != "dm-previous-close-v2" or audit["valuation_date"] != str(day):
            raise ValueError("当期标准表的估值日或采集协议与审计回执不符")
        current = _timestamps(pd.Series([audit["observed_by_bj"]])).iloc[0]
        if pd.isna(current) or current > checked:
            raise ValueError("当期标准表的原始采集截止无效")
    if current < days[-1]+pd.Timedelta(hours=17,minutes=30):
        raise ValueError(f"{day} 当日日终尚未到时")
    submitted, features_hash = _read_hashed(features_path)
    dates = pd.DatetimeIndex(_timestamps(submitted.pop("date")))
    if dates.has_duplicates or not dates.is_monotonic_increasing or not dates[-60:].equals(days[-60:]):
        raise ValueError("当期末60行日期未逐日对应真实银行间交易日")
    submitted.index = dates
    cfg = _read(CONFIG/"dm_master_indicators.csv").set_index("indicator_id",verify_integrity=True)
    events, availability_hash = _read_hashed(availability_path)
    wanted = events.indicator_id.isin(MACRO) | (events.indicator_id.isin(GOV+CREDIT+(PLUS_ONE,)) &
                                               events.data_date.between(str(start),str(day)))
    events = events.loc[wanted].copy()
    for k in ("data_date","publish_time","first_seen_time","available_timestamp"):
        events[k] = _timestamps(events[k])
    _check_payloads(events.loc[events.release_record_source.eq("observation_version_ledger")])
    checked_store = _verify_store(availability_path.parent/"dm_observation_versions.sqlite", events,start,day)
    gaps = _approved_gaps()
    raw, revised, fills, curve_hashes = {}, [], [], {}
    for key in GOV+CREDIT+(PLUS_ONE,):
        values, revisions, used_gaps, curve_hashes[key] = _curve_series(key,cfg.loc[key],raw_dir,events,days,gaps,current)
        raw[key] = values
        revised.extend(revisions)
        fills.extend(used_gaps)
    macros, version_count = _macro_series(events,CONFIG/"dm_checkpoint_release_ledger.csv",days)
    raw.update(macros)
    expected = _derived(raw,cfg.alias)
    if set(submitted.columns) != set(expected.columns):
        raise ValueError("前收盘标准表字段与已核输入合同不同")
    observed = submitted.loc[expected.index,expected.columns].to_numpy(dtype=float)
    reference = expected.to_numpy(dtype=float)
    difference = np.abs(observed - reference)
    # Float64 rolling sums use a different prehistory in the full table. Allow
    # only roundoff there. Levels/spreads/deltas have no accumulated roundoff.
    tolerance = np.array([2e-10 if c.endswith("_波动_20日") else 1e-12 for c in expected])
    ok = np.isfinite(difference) & (difference <= tolerance + np.abs(reference)*2e-15)
    if not ok.all():
        i,j = np.argwhere(~ok)[0]
        raise ValueError(f"前收盘核验失败 {expected.index[i].date()} {expected.columns[j]}："
                         f"标准表 {observed[i,j]!r}，原始重算 {reference[i,j]!r}")
    return dict(passed=True, feature_spec_version="dm-previous-close-v2", valuation_date=str(day),
                window_start=str(days[-60].date()), source_window_start=str(start),
                window_sessions=60, source_sessions=80, curve_series=13, macro_series=7,
                checked_columns=len(expected.columns), checked_cells=int(difference.size),
                max_abs_error=float(difference.max()), revised_curve_points=revised, publisher_backfill_points=fills,
                macro_cutoff_bj="17:30:00", prospective_macro_versions=version_count, checked_at_bj=checked.isoformat(),
                source_cutoff_bj=current.isoformat(),
                features_sha256=features_hash, availability_sha256=availability_hash,
                raw_curve_sha256=curve_hashes, observation_store_compared=checked_store)
