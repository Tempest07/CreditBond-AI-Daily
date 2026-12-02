"""Settle accepted forecasts after the fifth actual interbank close, without sending mail."""
import argparse
from datetime import datetime, time, timedelta, timezone
import json
import math
from pathlib import Path
from shutil import copyfile

import pandas as pd

from .dm_api import curve_data_to_edb_like_raw, fetch_bond_yield_curve_data, parse_dm_china_datetime
from .interbank_calendar import is_interbank_trading_day, previous_interbank_trading_day
from .observation_ledger import load_observation_versions, record_observations
from .paired_delivery import PREVIOUS_CLOSE_SPEC, TARGETS, _encode, _hash, _journal, _read, mature_at_close

BEIJING = timezone(timedelta(hours=8))
MASTER = Path(__file__).absolute().parents[1] / "configs/dm_master_indicators.csv"


def valuation_day(now):
    local = now.astimezone(BEIJING)
    if is_interbank_trading_day(local.date()) and local.time() >= time(17, 30):
        return local.date()
    return previous_interbank_trading_day(local.date())


def collect(day, folder, *, fetch, clock):
    master = pd.read_csv(MASTER, dtype=str)
    targets = master.loc[master.alias.isin(TARGETS.values()) & master.source.eq("curve_func") & master.enabled.eq("1")]
    if len(targets) != 4 or set(targets.alias) != set(TARGETS.values()):
        raise ValueError("四条目标估值曲线配置不完整")
    receipt = {"valuation_date": day, "unit": "%", "curves": {}}
    prices, hashes = {}, {}
    ledger = folder / "dm_observation_versions.sqlite"
    for (source, name, kind), group in targets.groupby(["data_source", "curve_name", "curve_type"]):
        terms = group.curve_term.tolist()
        frame = fetch(data_source=source,curve_name=name,curve_terms=terms,curve_type=kind,
                      start_date=day,end_date=day,timeout=60)
        observed = clock().astimezone(BEIJING)
        if (valuation_day(observed).isoformat() < day or len(frame) != len(terms)
                or not frame.curve_ch_name.str.normalize("NFKC").eq(name).all()
                or not pd.to_numeric(frame.data_source).eq(int(source)).all()
                or not pd.to_numeric(frame.curve_type).eq(int(kind)).all()
                or not parse_dm_china_datetime(frame.valuation_date).dt.strftime("%Y-%m-%d").eq(day).all()):
            raise ValueError(f"{day} {name} 日终原值缺失或来源不匹配")
        for row in group.itertuples():
            raw = curve_data_to_edb_like_raw(frame,row.indicator_id,row.alias,row.curve_term)
            if len(raw) != 1 or not math.isfinite(float(raw.iloc[0].data_value)):
                raise ValueError(f"{row.alias} 缺少当期唯一真实估值")
            price = float(raw.iloc[0].data_value)
            record_observations(raw,ledger,"curve_func",observed.replace(tzinfo=None).isoformat(" "),"prospective")
            record = dict(indicator_id=row.indicator_id, source=int(source), curve=name, curve_type=int(kind),
                          term=float(row.curve_term), valuation_date=day, value=price, observed_at=observed.isoformat())
            source_row = frame.loc[pd.to_numeric(frame.curve_term).eq(float(row.curve_term))]
            record["dm_response"] = json.loads(source_row.to_json(orient="records", double_precision=15))[0]
            receipt["curves"][row.alias]=record
            hashes[row.indicator_id]=_hash(_encode(record))
            prices[row.alias]=price
    stored = load_observation_versions(ledger)
    for col, record in receipt["curves"].items():
        stamped = stored[(stored.indicator_id == record["indicator_id"]) & (stored.source_kind == "curve_func")
                         & (stored.data_date == day) & (stored.data_value == prices[col])]
        if stamped.empty:
            raise ValueError(f"{col} 收盘原值未绑定实际收件记录")
    data = _encode(receipt)
    digest = _hash(data)
    (folder / f"{day}-{digest}.json").write_bytes(data)
    gate = dict(valuation_date=day, passed=True, observation_store_compared=True,feature_spec_version=PREVIOUS_CLOSE_SPEC,
                raw_curve_sha256=hashes, settlement_source_sha256=digest, settlement_source=receipt,
                source_cutoff_bj=max(r["observed_at"] for r in receipt["curves"].values()))
    return pd.DataFrame([prices],index=[day]),gate


def run(out_dir, archive, *, fetch=fetch_bond_yield_curve_data, clock=lambda: datetime.now(BEIJING)):
    through = valuation_day(clock()).isoformat()
    receipts = archive / "receipts"
    receipts.mkdir(parents=True,exist_ok=True)
    journal = _journal(out_dir)
    dates = {through}
    for file in (journal/"deliveries").glob("*.json"):
        due = _read(file)["snapshot"]["evaluation_end_date"]
        if due <= through and not (journal/"settlements"/file.name).exists():
            dates.add(due)
    for day in sorted(dates):
        prices, gate = collect(day,receipts,fetch=fetch,clock=clock)
        summary = mature_at_close(out_dir,day,prices,gate)
    dest = archive / "settlements"
    dest.mkdir(exist_ok=True)
    for file in (journal/"settlements").glob("*.json"):
        if _read(file)["observed_valuation_date"] <= through:
            copyfile(file,dest/file.name)
    if len(list(dest.glob("*.json"))) != summary["settled_deliveries"]:
        raise ValueError("已确认实发的到期数量与结算原件不一致")
    (archive/"summary.json").write_bytes(_encode(summary))
    print(f"{through} 收盘，已到期 {summary['settled_deliveries']} 封，待到期 {summary['pending_deliveries']} 封。")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir",type=Path,required=True)
    parser.add_argument("--archive",type=Path,required=True)
    args = parser.parse_args()
    run(args.out_dir,args.archive)
