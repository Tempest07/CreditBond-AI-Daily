"""Construct model rows on actual interbank valuation dates for the next session's report."""
from __future__ import annotations

from datetime import date
from pathlib import Path
import unicodedata

import numpy as np
import pandas as pd

from .canonical_features import ALL_INPUT_CURVE_IDS
from .data import add_derived_features, read_csv_auto
from .dm_api import parse_dm_china_datetime
from .interbank_calendar import interbank_trading_days

PREVIOUS_CLOSE_VERSION = "dm-previous-close-v2"
AUXILIARY_CURVE_ID = "LOCAL_CURVE_AAAP_1Y"
CURVE_IDS = (*ALL_INPUT_CURVE_IDS, AUXILIARY_CURVE_ID)
PUBLISHER_GAP = Path(__file__).absolute().parents[1]/"configs/previous_close_publisher_backfill.csv"
# Freeze the macro universe independently of the fraction of future missing observations.
MACRO_IDS = ("M00100009100000", "M00100025100000", "M00100026100000",
             "M00100034100000", "M00100035100000", "M00100038100000", "M00107541100000")


def _curve_name(value: str) -> str:
    return unicodedata.normalize("NFKC", str(value)).strip()


def _macro_at_close(events: pd.DataFrame, sessions: pd.DatetimeIndex) -> list[float]:
    # Macro releases and historical revisions must both respect actual availability.
    prior = events.dropna(subset=["available_timestamp", "data_date", "data_value"]).copy()
    prior["effective"] = prior[["available_timestamp", "data_date"]].max(axis=1)
    prior = prior.sort_values(["effective","data_date"],kind="stable")
    state = {}
    result = []
    items = iter(prior.itertuples())
    row = next(items, None)
    latest = pd.Timestamp.min
    for session in sessions:
        cutoff = session + pd.Timedelta(hours=17, minutes=30)
        while row is not None and row.effective <= cutoff:
            state[row.data_date] = float(row.data_value)
            latest = max(latest, row.data_date)
            row = next(items, None)
        result.append(state.get(latest, np.nan))
    return result


def build_previous_close_table(raw_dir: str | Path, config: pd.DataFrame,
                               availability: pd.DataFrame, start_date: str, valuation_date: str,
                               *, observed_by: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """Use genuine same-day curve observations. Missing market sessions cannot be filled."""
    raw_dir = Path(raw_dir)
    sessions = pd.DatetimeIndex(interbank_trading_days(date.fromisoformat(start_date), date.fromisoformat(valuation_date)))
    if sessions.empty or sessions[-1] != pd.Timestamp(valuation_date):
        raise ValueError(f"估值终点须是已核银行间交易日：{valuation_date}")
    cutoff = pd.Timestamp(observed_by)
    if cutoff.tzinfo is None:
        raise ValueError("采集截止必须带时区。")
    cutoff = cutoff.tz_convert("Asia/Shanghai").tz_localize(None)
    if sessions[-1] + pd.Timedelta(hours=17,minutes=30) > cutoff:
        raise ValueError(f"{valuation_date} 日终估值尚未到发布时段。")
    cfg = config.set_index("indicator_id", verify_integrity=True)
    ledger = availability.copy()
    for key in ["data_date","available_timestamp","first_seen_time","publish_time"]:
        if key in ledger:
            ledger[key] = parse_dm_china_datetime(ledger[key])
    ledger["data_value"] = pd.to_numeric(ledger["data_value"],errors="raise")
    market = pd.DataFrame(index=sessions)
    proof = {}
    backfill = pd.read_csv(PUBLISHER_GAP,parse_dates=["data_date"])
    if backfill.duplicated(["indicator_id","data_date"]).any():
        raise ValueError("发布方补录含冲突键。")
    filled = {}
    for key in CURVE_IDS:
        contract = cfg.loc[key]
        raw = read_csv_auto(raw_dir/f"{key}.csv")
        if (not raw.indicator_id.eq(key).all() or not raw.basic_indicator_unit.eq("%").all() or
                not raw.curve_ch_name.map(_curve_name).eq(_curve_name(contract.curve_name)).all() or
                not pd.to_numeric(raw.curve_term).eq(float(contract.curve_term)).all() or
                not pd.to_numeric(raw.curve_type).eq(float(contract.curve_type)).all()):
            raise ValueError(f"{key} 原始曲线、评级、期限或到期口径错误。")
        raw["date"] = parse_dm_china_datetime(raw.data_date).dt.normalize()
        raw = raw[raw.date.isin(sessions)]
        if raw.date.duplicated().any():
            raise ValueError(f"{key} 同估值日出现多条原值，需要明确版本。")
        levels = pd.to_numeric(raw.set_index("date").data_value,errors="raise").reindex(sessions)
        supplement = backfill[backfill.indicator_id.eq(key)].set_index("data_date").data_value
        holes = levels.index[levels.isna()].intersection(supplement.index)
        levels.loc[holes] = supplement.loc[holes]
        filled[key] = [day.date().isoformat() for day in holes]
        missing = sessions[~np.isfinite(levels)]
        if len(missing):
            raise ValueError(f"{key} 缺少实际日终估值：{missing[0].date()}，共{len(missing)}日。")
        versions = ledger[ledger.indicator_id.eq(key)].copy()
        chosen = pd.DataFrame()
        if not versions.empty:
            # For each historical valuation select the first observed release. A later
            # revision cannot change the past inputs to an already issued forecast.
            versions["observed"] = versions.get("first_seen_time", pd.Series(pd.NaT,index=versions.index))
            versions["ready"] = versions[["observed","publish_time"]].max(axis=1)
            ready = versions[versions.ready.le(cutoff)].sort_values(["data_date","ready","observed"],kind="stable")
            chosen = ready.drop_duplicates("data_date",keep="first").set_index("data_date")
            unavailable = sessions.intersection(versions.data_date).difference(chosen.index)
            if len(unavailable):
                raise ValueError(f"{key} 在截止时刻尚无可用版本：{unavailable[0].date()}")
            match = sessions.intersection(chosen.index)
            levels.loc[match] = chosen.loc[match,"data_value"]
        if not np.isfinite(levels.to_numpy()).all():
            raise ValueError(f"{key} 存在非有限的日终收益率。")
        if not raw.date.eq(sessions[-1]).any():
            raise ValueError(f"{key} 当期缺少供应商原始数据：{valuation_date}")
        last = raw[raw.date.eq(sessions[-1])].iloc[0]
        observed = parse_dm_china_datetime(pd.Series([last.get("first_seen_time")])).iloc[0]
        if pd.isna(observed) and pd.notna(last.get("source_received_utc")):
            observed = pd.to_datetime(last["source_received_utc"], utc=True).tz_convert("Asia/Shanghai").tz_localize(None)
        published = parse_dm_china_datetime(pd.Series([last.get("publish_time")])).iloc[0]
        last_versions = versions[versions.data_date.eq(sessions[-1])] if not versions.empty else versions
        verified = pd.Series(dtype="datetime64[ns]")
        if not last_versions.empty:
            verified = last_versions.loc[last_versions.data_value.eq(float(last.data_value)) &
                          last_versions.ready.le(cutoff),"observed"].dropna()
        if len(verified):
            observed = verified.min() if pd.isna(observed) else min(observed,verified.min())
        if pd.isna(observed) or observed > cutoff or (pd.notna(published) and published > cutoff):
            raise ValueError(f"{key} 缺少发报前收到 {valuation_date} 实际估值的记录。")
        # The latest row is the latest verified fixing for V at the report run, including
        # a source correction already received by that run. Prior rows retain their vintage.
        levels.iloc[-1] = float(last.data_value)
        alias = str(contract.alias)
        market[alias] = levels
        proof[key] = dict(column=alias,valuation_date=valuation_date,value=float(levels.iloc[-1]),
                          raw_latest_value=float(last.data_value),first_observed_bj=observed.isoformat())
    for key in MACRO_IDS:
        market[str(cfg.loc[key,"alias"])] = _macro_at_close(ledger[ledger.indicator_id.eq(key)],sessions)
    complete = market.dropna()
    if complete.empty or not complete.index.equals(sessions[sessions>=complete.index.min()]):
        raise ValueError("宏观可得数据就绪后的交易日日历存在断档。")
    features = add_derived_features(complete.rename_axis("date").reset_index())
    days = pd.DatetimeIndex(features.date)
    if len(days)<60 or not days.equals(sessions[sessions>=days.min()]) or days[-1]!=sessions[-1]:
        raise ValueError("模型的真实估值日窗口不完整。")
    features["date"] = days.strftime("%Y-%m-%d")
    audit = dict(feature_spec_version=PREVIOUS_CLOSE_VERSION,valuation_date=valuation_date,
                 curve_rows=len(sessions),feature_rows=len(features),input_curves=proof,
                 observed_by_bj=cutoff.isoformat(),macro_cutoff="valuation_date 17:30 Asia/Shanghai",
                 macro_ids=list(MACRO_IDS),first_valuation_date=features.date.iat[0],
                 official_historical_backfill=filled)
    return features.reset_index(drop=True),audit
