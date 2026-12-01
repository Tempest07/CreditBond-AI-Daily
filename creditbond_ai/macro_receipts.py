"""Import independently retained, hash-pinned DM receipts into the report's own store."""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from .dm_api import EDB_DATA_PATH, _canonical_column_map
from .observation_ledger import _payload_hash, record_observations


CONFIG = Path(__file__).absolute().parents[1] / "configs"
SECRET = "CREDITBOND_VERIFIED_EDB_RECEIPTS"


def import_verified_receipts(store: Path, valuation: str, *, bundle=None, config=CONFIG):
    approved = json.loads((config / "verified_edb_receipts.json").read_bytes())
    eligible = [pin for pin in approved if pin["data_date"] <= valuation]
    if not eligible:
        return []
    if bundle is None:
        packed = os.environ.get(SECRET)
        if packed:
            bundle = json.loads(packed)
        else:
            local = config / "verified_edb_receipts.private.json"
            if not local.is_file():
                raise ValueError("缺少已登记的DM实收原件，请恢复生产收件包。")
            bundle = json.loads(local.read_bytes())

    verified = []
    for pin in eligible:
        item = bundle[pin["receipt_sha256"]]
        body = base64.b64decode(item["body"], validate=True)
        receipt_bytes = base64.b64decode(item["receipt"], validate=True)
        if (hashlib.sha256(body).hexdigest() != pin["body_sha256"] or
                hashlib.sha256(receipt_bytes).hexdigest() != pin["receipt_sha256"]):
            raise ValueError("独立DM响应或实收回执的字节与登记不符。")
        receipt = json.loads(receipt_bytes)
        query = receipt["request"]
        started = pd.Timestamp(receipt["request_started_bj"])
        received = pd.Timestamp(receipt["local_received_bj"])
        if (receipt["endpoint"] != EDB_DATA_PATH or receipt["sha256"] != pin["body_sha256"]
                or query["indicatorId"] != pin["indicator_id"]
                or not query["startDate"] <= pin["data_date"] <= query["endDate"]
                or received.tzinfo is None or started.tzinfo is None or not started <= received <= pd.Timestamp.now(tz="UTC")):
            raise ValueError("独立DM实收回执的请求、日期或实际时钟无效。")
        rows = [r for r in json.loads(body) if r["indicatorId"] == pin["indicator_id"] and r["dataDate"] == pin["data_date"]]
        if len(rows) != 1 or rows[0]["basicIndicatorUnit"] != pin["unit"]:
            raise ValueError("独立DM原件所属期、单位或唯一性错误。")
        row = rows[0]
        if _payload_hash(row["indicatorId"],row["dataDate"],row["dataValue"],row["publishTime"]) != pin["payload_sha256"]:
            raise ValueError("独立DM指标数值或发布时间与登记不符。")
        frame = pd.DataFrame(rows)
        frame = frame.rename(columns=_canonical_column_map(frame.columns))
        frame["alias"] = pin["alias"]
        frame["retained_source_sha256"] = pin["body_sha256"]
        frame["retained_receipt_sha256"] = pin["receipt_sha256"]
        clock = received.tz_convert("Asia/Shanghai").tz_localize(None).isoformat(sep=" ")
        verified.append((frame,clock,pin["receipt_sha256"]))

    for frame,clock,_ in verified:
        record_observations(frame,store,"edb",clock,"prospective",verified_earlier_receipt=True)
    return [pin for _,_,pin in verified]
