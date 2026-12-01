"""Observe the seven report series through today's Beijing date for subsequent reports."""
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0,str(ROOT))
from creditbond_ai.dm_api import _canonical_column_map, fetch_edb_indicator_data, parse_dm_china_datetime
from creditbond_ai.observation_ledger import ledger_is_empty, record_observations
from creditbond_ai.previous_close import MACRO_IDS


def capture(store, day, *, fetch=fetch_edb_indicator_data, clock=None):
    clock = clock or (lambda: datetime.now(tz=ZoneInfo("Asia/Shanghai")))
    if ledger_is_empty(store) or clock().date().isoformat() != day:
        raise ValueError("当日宏观采集需要同一北京时间日期及已建立的观察库。")
    start = (pd.Timestamp(day) - timedelta(days=62)).date().isoformat()
    result = []
    for key in MACRO_IDS:
        df = fetch(indicator_id=key,start_date=start,end_date=day,frequency="月",timeout=45)
        observed = clock()
        df = df.rename(columns=_canonical_column_map(df.columns))
        if df.empty or not df.indicator_id.eq(key).all():
            raise ValueError(f"{key} 当日宏观查询未返回所需指标。")
        dates = parse_dm_china_datetime(df.data_date).dt.strftime("%Y-%m-%d")
        if (dates.isna().any() or not dates.between(start,day).all()
                or not pd.to_numeric(df.data_value,errors="coerce").notna().all()):
            raise ValueError(f"{key} 当日宏观查询的所属期或数值无效。")
        clock_text = observed.astimezone(ZoneInfo("Asia/Shanghai")).replace(tzinfo=None).isoformat(sep=" ")
        record_observations(df,store,"edb",clock_text,"prospective",verified_earlier_receipt=True)
        result.append(dict(indicator_id=key,request_end=day,last_period=dates.max(),rows=len(df),received=observed.isoformat()))
    return result


if __name__ == "__main__":
    day, folder = sys.argv[1:]
    base = Path(folder)
    observations = capture(base/"dm_observation_versions.sqlite",day)
    (base/"current_macro_capture.json").write_text(json.dumps(observations,indent=2),encoding="utf8")
    print(f"已按实际收件时间记录 {len(observations)} 项宏观序列。")
