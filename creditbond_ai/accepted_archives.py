"""Recover the accepted H5 journal from the daily workflow's cumulative delivery artifacts."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

import pandas as pd

from .paired_delivery import (PREVIOUS_CLOSE_SPEC, _encode, _hash, _journal, _read,
                              _settlement, _snapshot_editions, _store, _validate_roster, delivery_entry)


FULL = "creditbond-ai-daily-report"
RECOVERY = "creditbond-delivery-recovery-"
CLOSE = "creditbond-h5-close"
FIRST_ACCEPTED = "2026-12-01T13:22:32Z"
FIRST_FILE = "43c7436553a0aa921dac48fa9df956bf5edeb1950ac6514056f7aaf9137bc95c.json"
FIRST_PREPARED = "75dbad62317b6f0d7ed195d9b3fdb0756415d38c8b2f47e3110c5de21886b10d"
PREFIX = "data/dm_daily_master_curve_2020/"
JOURNAL = f"reports_multi_model/{PREVIOUS_CLOSE_SPEC}/paired_h5/"
RECORD = re.compile(r"(deliveries|settlements)/([a-f0-9]{64}\.json)")


def check_entry(name, entry):
    expected = delivery_entry(entry["snapshot"], entry["message_id"], entry["acceptance"])
    if (name != _hash(entry["message_id"].encode()) + ".json" or entry["provider"] != "resend"
            or expected["snapshot_sha256"] != entry["snapshot_sha256"] or expected["acceptance"] != entry["acceptance"]
            or len(entry["acceptance"].get("pdf_sha256", [])) != len(entry["snapshot"]["artifacts"])):
        raise ValueError("实发归档的附件、消息ID或快照校验失败")


def _check_settlement(item, linked):
    unsigned = {k:v for k,v in item.items() if k != "settlement_sha256"}
    if (item["snapshot_sha256"] != linked["snapshot_sha256"] or item["message_id"] != linked["message_id"]
            or _hash(_encode(unsigned)) != item["settlement_sha256"]):
        raise ValueError("历史结算与实发记录不一致")
    snap = linked["snapshot"]
    end = snap["evaluation_end_date"]
    if (any(item[k] != snap[k] for k in ("signal_date", "valuation_date", "evaluation_end_date"))
            or item["observed_valuation_date"] < end):
        raise ValueError("实发归档的结算日期不一致")
    # Use the four recorded endpoint levels to replay the original sent predictions, including legacy issues.
    # This binds the row set, classification, unchanged yields and hits to that exact receipt.
    _validate_roster(item["rows"], _snapshot_editions(snap))
    levels = {row["target_col"]: row["end_yield_pct"] for row in item["rows"]}
    prices = pd.DataFrame([levels], index=[end])
    gate = {k:item[k] for k in ("settlement_source", "settlement_source_sha256", "raw_curve_sha256") if k in item}
    expected = _settlement(linked, prices, gate | {"valuation_date":item["observed_valuation_date"]})
    if expected is None or expected["rows"] != item["rows"]:
        raise ValueError("结算行与实发预测和终点收益率不一致")


def _compare_settlement(old, item, linked):
    if old != item:
        # Independently observed identical closes may have different acquisition provenance.
        # Retain the first immutable receipt only if it independently verifies to the same outcomes.
        _check_settlement(old, linked)
        if old["rows"] != item["rows"]:
            raise ValueError("同一封实发的已结算原件发生冲突")


def _keep_first(path, item, linked):
    _compare_settlement(_store(path, item), item, linked)


def merge_archive(blob, out_dir, *, full):
    """Only accept the two supported journal subdirectories and original provider/prepared evidence."""
    deliveries, settlements, providers = {}, {}, []
    prepared = None
    with ZipFile(BytesIO(blob)) as archive:
        for item in archive.infolist():
            name = item.filename.removeprefix(PREFIX)
            match = RECORD.fullmatch(name.removeprefix(JOURNAL)) if name.startswith(JOURNAL) else None
            is_provider = re.fullmatch(r"processed/paired_provider_[0-9a-f]+\.json", name)
            if not (match or is_provider or name == "processed/paired_delivery_prepared.json"):
                continue
            obj = json.loads(archive.read(item))
            if match:
                directory = deliveries if match[1] == "deliveries" else settlements
                if match[2] in directory:
                    raise ValueError("归档内重复的实发记录路径")
                directory[match[2]] = obj
            elif is_provider:
                providers.append(obj)
            else:
                if prepared is not None:
                    raise ValueError("同一归档出现多个发送前快照")
                prepared = obj
    if not providers:
        if full:
            raise ValueError("正式发件归档缺少服务商受理凭据")
        return
    if prepared is None:
        raise ValueError("受理回执缺少同轮发送前快照")
    for provider in providers:
        reconstructed = delivery_entry(prepared, provider["id"], provider)
        name = _hash(provider["id"].encode()) + ".json"
        if name in deliveries:
            existing = deliveries[name]
            if existing["acceptance"] != reconstructed["acceptance"] or existing["snapshot"] != prepared:
                raise ValueError("本轮原始回执与累计账内记录不一致")
        else:
            # The runner can fail after writing the provider receipt and before confirming the journal.
            reconstructed["confirmed_at_utc"] = datetime.fromisoformat(provider["accepted_at"]).astimezone(timezone.utc).isoformat()
            deliveries[name] = reconstructed
    root = _journal(out_dir)
    for name, item in deliveries.items():
        check_entry(name, item)
    for name, item in settlements.items():
        _check_settlement(item, deliveries[name])
        path = root/"settlements"/name
        if path.is_file():
            _compare_settlement(_read(path), item, deliveries[name])
    for name, item in deliveries.items():
        old = _store(root/"deliveries"/name, item)
        if old["acceptance"] != item["acceptance"] or old["snapshot"] != item["snapshot"]:
            raise ValueError("同一封实发归档发生冲突")
    for name, item in settlements.items():
        _keep_first(root/"settlements"/name, item, deliveries[name])


def merge_close_archive(blob, out_dir):
    """Import only settled H5 records whose original accepted emails are already in the journal."""
    root = _journal(out_dir)
    entries = {}
    with ZipFile(BytesIO(blob)) as archive:
        names = archive.namelist()
        if names.count("summary.json") != 1:
            raise ValueError("收盘归档缺少唯一的结算汇总")
        summary = json.loads(archive.read("summary.json"))
        for item in archive.infolist():
            if item.is_dir() or not item.filename.startswith("settlements/"):
                continue
            match = RECORD.fullmatch(item.filename)
            if not match or match[2] in entries:
                raise ValueError("收盘归档结算路径无效或重复")
            name = match[2]
            path = root / "deliveries" / name
            if not path.is_file():
                raise ValueError("收盘归档缺少已受理的原始发件记录")
            linked = _read(path)
            check_entry(name, linked)
            settlement = json.loads(archive.read(item))
            _check_settlement(settlement, linked)
            if settlement["observed_valuation_date"] > summary["valuation_date"]:
                raise ValueError("收盘归档包含晚于本期估值日的结算")
            existing = root / "settlements" / name
            if existing.is_file():
                _compare_settlement(_read(existing), settlement, linked)
            entries[name] = (settlement, linked)
    if len(entries) != summary["settled_deliveries"]:
        raise ValueError("收盘归档的累计已到期封数与所附结算原件数不一致")
    for name, (settlement, linked) in entries.items():
        _keep_first(root/"settlements"/name, settlement, linked)


def github_bytes(repo, resource):
    return subprocess.check_output(["gh","api",f"repos/{repo}/{resource}"])


def restore(repo, out_dir, day, request=github_bytes):
    def api(resource):
        return json.loads(request(repo, resource))

    workflow = api("actions/workflows/daily-creditbond-ai.yml")["id"]
    recoveries = []
    base = None
    page = 1
    while base is None:
        artifacts = api(f"actions/artifacts?per_page=100&page={page}")["artifacts"]
        for artifact in artifacts:
            name = artifact["name"]
            if artifact["created_at"] < FIRST_ACCEPTED or (name not in (FULL, CLOSE) and not name.startswith(RECOVERY)):
                continue
            origin = artifact.get("workflow_run") or {}
            if origin.get("head_branch") != "main" or origin.get("head_repository_id") != origin.get("repository_id"):
                continue
            run = api(f"actions/runs/{origin['id']}")
            if run["workflow_id"] != workflow or run["event"] not in ("schedule","workflow_dispatch"):
                continue
            if artifact["expired"]:
                raise ValueError("最新的生产发件归档已过期，需要恢复最近的实发对照账")
            if name == FULL:
                base = artifact
                break
            recoveries.append(artifact)
        if len(artifacts) < 100 or artifacts[-1]["created_at"] < FIRST_ACCEPTED:
            break
        page += 1
    if not base:
        raise ValueError("首次共同实发已确认，但未找到生产发件归档")
    for artifact in [base,*reversed(recoveries)]:
        blob = request(repo,f"actions/artifacts/{artifact['id']}/zip")
        if artifact["digest"] != "sha256:" + _hash(blob):
            raise ValueError("GitHub工件下载摘要不符")
        if artifact["name"] == CLOSE:
            merge_close_archive(blob, out_dir)
        else:
            merge_archive(blob,out_dir,full=artifact is base)
    joint = _journal(out_dir)/"deliveries"
    if _read(joint/FIRST_FILE)["snapshot"]["prepared_sha256"] != FIRST_PREPARED:
        raise ValueError("累计记录未包含首封真实双组日报")
    days = []
    for p in joint.glob("*.json"):
        item = _read(p)
        check_entry(p.name,item)
        days.append(item["snapshot"]["signal_date"])
    print(f"Recovered {len(days)} accepted emails. Latest report date {max(days)}.")
    return day in days


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir",type=Path,required=True)
    parser.add_argument("--day",required=True)
    args = parser.parse_args()
    delivered = restore(os.environ["GITHUB_REPOSITORY"],args.out_dir,args.day)
    with open(os.environ["GITHUB_OUTPUT"],"a",encoding="utf8") as handle:
        handle.write(f"delivered={'true' if delivered else 'false'}\n")
