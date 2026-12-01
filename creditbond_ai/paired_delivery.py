"""Archive the forecasts accepted in one email and settle them against actual H5 closes."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from io import BytesIO
from pathlib import Path

import pandas as pd

from .daily_reflection import LABELS, PREVIOUS_CLOSE_SPEC, _report_dates
from .interbank_calendar import interbank_session_offset, is_interbank_trading_day, previous_interbank_trading_day
from .model_editions import EDITION_IDENTITIES


GROUPS = ("baseline", "recent_fit")
TARGETS = {f"{year}年": f"中债中短期票据到期收益率({'AAA+' if year == 20 else 'AAA'}):{year}年"
           for year in (3, 5, 10, 20)}


def _journal(out_dir):
    # This joint journal is stored under an existing cache path shared by the delivery job.
    return Path(out_dir) / "reports_multi_model" / PREVIOUS_CLOSE_SPEC / "paired_h5"


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf8")


def _hash(content):
    return hashlib.sha256(content).hexdigest()


def _store(path, obj, *, replace=False):
    """Install complete JSON atomically; for immutable records return the first writer's value."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as handle:
            tmp = Path(handle.name)
            handle.write(_encode(obj))
            handle.flush()
            os.fsync(handle.fileno())
        if replace:
            os.replace(tmp, path)
        else:
            os.link(tmp, path)
    except FileExistsError:
        return _read(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return obj


def _market(out_dir, signal_day, features_csv, live_gate):
    day = date.fromisoformat(str(signal_day))
    if not is_interbank_trading_day(day):
        raise ValueError("非银行间开市日报告不可进入实发对照账")
    valuation = previous_interbank_trading_day(day).isoformat()
    gate = live_gate if live_gate is not None else _read(Path(out_dir)/"processed/previous_close_live_gate.json")
    csv = Path(features_csv)
    # Verify and parse the same bytes, including the endpoints used in settlement.
    content = csv.read_bytes()
    data_sha = _hash(content)
    if not (gate.get("passed") is True and gate.get("observation_store_compared") is True
            and gate.get("feature_spec_version")==PREVIOUS_CLOSE_SPEC and gate.get("valuation_date")==valuation
            and gate.get("features_sha256")==data_sha):
        raise ValueError("实发对照账需要同一前收盘标准输入及已通过的实收门禁")
    prices = pd.read_csv(BytesIO(content),usecols=["date",*TARGETS.values()],dtype=str).set_index("date",verify_integrity=True)
    start = gate["window_start"]
    if prices.empty or not prices.index.is_monotonic_increasing or prices.index[-1]!=valuation or start not in prices.index:
        raise ValueError("标准估值日期与已核行情窗口不一致")
    return prices.loc[start:valuation], gate


def _value(number):
    v = float(number)
    if not math.isfinite(v):
        raise ValueError("日报概率、阈值和估值必须是有限数")
    return v


def prepare_delivery(out_dir, artifacts):
    """Validate and freeze both editions and both groups before attempting delivery. No sent entry is created."""
    hashes = {}
    predictions = []
    threshold = {}
    day = None
    for item in artifacts:
        edition = item["key"]
        if edition not in EDITION_IDENTITIES or edition in hashes:
            raise ValueError("同一发件轮次的日报模型版本重复或无效")
        content = Path(item["json"]).read_bytes()
        report = json.loads(content.decode("utf-8-sig"))
        if report.get("feature_spec_version") != PREVIOUS_CLOSE_SPEC or report["model_edition"]["key"] != edition:
            raise ValueError("实发日报协议或版本不一致")
        dates = _report_dates(report)
        if day is None:
            day = dates["signal_date"]
            prices, gate = _market(out_dir,day,Path(out_dir)/"processed/dm_features_latest.csv",None)
        if dates["signal_date"]!=day or report.get("features_sha256")!=gate["features_sha256"]:
            raise ValueError("两份实发日报须使用同一发报日和标准输入")
        hashes[edition] = {"json": _hash(content), **{k: _hash(Path(item[k]).read_bytes()) for k in ("html","pdf")}}
        groups = report["forecast_groups"]
        if set(groups)!=set(GROUPS):
            raise ValueError("当期实发日报须包含基线模型与近期拟合模型")
        for name in GROUPS:
            terms = groups[name]["tenors"]
            if set(terms)!=set(TARGETS):
                raise ValueError("每组实发预测须完整覆盖四个期限")
            for tenor,col in TARGETS.items():
                row = terms[tenor]
                prob = {k:_value(row["probabilities"][k]) for k in LABELS}
                if (set(row["probabilities"])!=set(LABELS) or min(prob.values())<0 or max(prob.values())>1
                        or abs(sum(prob.values())-1)>1e-6 or row["target_col"]!=col):
                    raise ValueError("实发预测的评级、期限或三类概率无效")
                direction = "收益率上行" if prob["看空"]>=prob["看多"] else "收益率下行"
                theta = _value(row["theta_bp"])
                if theta<0 or abs(threshold.setdefault(tenor,theta)-theta)>1e-7 or row["direction"]!=direction:
                    raise ValueError("同一实发期限的分类阈值或展示方向不一致")
                predictions.append(dict(edition=edition,group=name,tenor=tenor,target_col=col,theta_bp=theta,
                                        probabilities=prob,direction=direction,
                                        start_yield_pct=_value(prices.at[dates["valuation_date"],col])))
    if set(hashes)!=set(EDITION_IDENTITIES):
        raise ValueError("同一封邮件必须包含两个完整模型版本")
    snapshot=dict(feature_spec_version=PREVIOUS_CLOSE_SPEC,signal_date=day,valuation_date=dates["valuation_date"],
                  evaluation_end_date=dates["evaluation_end_date"],features_sha256=gate["features_sha256"],
                  artifacts=hashes,predictions=sorted(predictions,key=lambda r:(r["edition"],r["group"],r["tenor"])))
    snapshot["prepared_sha256"]=_hash(_encode(snapshot))
    prepared=Path(out_dir)/"processed"/"paired_delivery_prepared.json"
    _store(prepared,snapshot,replace=True)
    return snapshot


def delivery_entry(snapshot, message_id, provider_receipt=None):
    """Validate a prepared forecast and its provider evidence before journaling it."""
    if not isinstance(message_id,str) or not message_id.strip():
        raise ValueError("实发记录缺少邮件服务商确认的消息ID")
    if snapshot.get("prepared_sha256")!=_hash(_encode({k:v for k,v in snapshot.items() if k!="prepared_sha256"})):
        raise ValueError("实发快照与发送前固定的内容不一致")
    digest = _hash(_encode(snapshot))
    entry = dict(provider="resend",message_id=message_id,snapshot_sha256=digest,
                 confirmed_at_utc=datetime.now(timezone.utc).isoformat(),snapshot=snapshot)
    if provider_receipt is not None:
        accepted = datetime.fromisoformat(provider_receipt["accepted_at"])
        payload_hash = provider_receipt["payload_sha256"]
        if (provider_receipt["id"]!=message_id or not 200<=provider_receipt["status"]<300
                or provider_receipt["signal_date"]!=snapshot["signal_date"] or accepted.utcoffset() is None
                or accepted.astimezone(timezone(timedelta(hours=8))).date().isoformat()!=snapshot["signal_date"]
                or not isinstance(payload_hash,str) or len(payload_hash)!=64
                or any(c not in "0123456789abcdef" for c in payload_hash)):
            raise ValueError("邮件回执的状态、发报日、消息ID或发送内容哈希无效")
        if "pdf_sha256" in provider_receipt and sorted(provider_receipt["pdf_sha256"])!=sorted(
                artifact["pdf"] for artifact in snapshot["artifacts"].values()):
            raise ValueError("邮件服务商接收的附件与两个模型版本的PDF不一致")
        fields=["id","status","signal_date","accepted_at","payload_sha256","pdf_sha256"]
        entry["acceptance"]={k:provider_receipt[k] for k in fields if k in provider_receipt}
    return entry


def confirm_delivery(out_dir, snapshot, message_id, *, provider_receipt=None):
    """Call only after a successful, genuine provider response. One provider ID identifies one immutable forecast."""
    entry = delivery_entry(snapshot, message_id, provider_receipt)
    digest = entry["snapshot_sha256"]
    path = _journal(out_dir)/"deliveries"/(_hash(message_id.encode())+".json")
    receipt = _store(path,entry)
    if receipt["message_id"]!=message_id or receipt["snapshot_sha256"]!=digest or _hash(_encode(receipt["snapshot"]))!=digest:
        raise ValueError("同一服务商消息ID已绑定不同的实发内容")
    if provider_receipt is not None and "acceptance" in receipt and receipt["acceptance"]["payload_sha256"]!=provider_receipt["payload_sha256"]:
        raise ValueError("同一服务商消息ID不能对应两个不同的邮件正文或附件")
    return receipt


def recover_delivery(out_dir, prepared_path, provider_path):
    """Rebuild a missing journal entry from the two files of a single accepted send, without sending mail."""
    snapshot = _read(prepared_path)
    accepted = _read(provider_path)
    if not isinstance(accepted.get("pdf_sha256"),list) or len(accepted["pdf_sha256"])!=len(EDITION_IDENTITIES):
        raise ValueError("恢复实发记录须提供两个实际发送PDF的哈希")
    return confirm_delivery(out_dir,snapshot,accepted["id"],provider_receipt=accepted)


def _settlement(delivery, prices, gate):
    snap=delivery["snapshot"]
    e=snap["evaluation_end_date"]
    if e!=interbank_session_offset(date.fromisoformat(snap["valuation_date"]),5).isoformat():
        raise ValueError("历史实发账的第五个交易日与日历不一致")
    if e not in prices.index:
        return None
    scored=[]
    for row in snap["predictions"]:
        close=Decimal(str(prices.at[e,row["target_col"]]))
        if not close.is_finite():
            return None
        start=Decimal(str(row["start_yield_pct"]))
        delta=(close-start)*100
        theta=Decimal(str(row["theta_bp"]))
        # Reported thresholds may carry floating-point serialization noise, much smaller than one quote tick.
        eps=Decimal("1e-10")
        truth=LABELS[0] if delta>theta+eps else LABELS[1] if delta< -theta-eps else LABELS[2]
        p=row["probabilities"]
        chosen=max(LABELS,key=p.__getitem__)
        ordinary=(row["direction"]=="收益率上行")==bool(delta>0) if delta!=0 else None
        scored.append(dict(edition=row["edition"],group=row["group"],tenor=row["tenor"],target_col=row["target_col"],
                           start_yield_pct=float(start),end_yield_pct=float(close),actual_bp=float(delta),
                           theta_bp=row["theta_bp"],actual_class=truth,predicted_class=chosen,
                           direction_hit=ordinary,class_hit=chosen==truth,
                           brier=sum((p[k]-int(k==truth))**2 for k in LABELS)))
    result=dict(message_id=delivery["message_id"],snapshot_sha256=delivery["snapshot_sha256"],
                signal_date=snap["signal_date"],valuation_date=snap["valuation_date"],evaluation_end_date=e,
                observed_valuation_date=gate["valuation_date"],features_sha256=gate["features_sha256"],
                observed_at_bj=gate.get("source_cutoff_bj"),raw_curve_sha256=gate.get("raw_curve_sha256",{}),rows=scored)
    result["settlement_sha256"]=_hash(_encode(result))
    return result


def matured_summary(out_dir, signal_day, features_csv, *, live_gate=None):
    """Score only confirmed sent snapshots using quoted H5 endpoints; return cumulative reader-facing hits per edition."""
    root=_journal(out_dir)
    prices,gate=_market(out_dir,signal_day,features_csv,live_gate)
    v=gate["valuation_date"]
    latest=[]
    pending=0
    count=0
    editions={ed:{group:dict(direction_hits=0,direction_n=0,class_hits=0,class_n=0,large_direction_hits=0,
                            large_n=0,brier=None) for group in GROUPS} for ed in EDITION_IDENTITIES}
    for file in sorted((root/"deliveries").glob("*.json")):
        receipt=_read(file)
        snap=receipt["snapshot"]
        if _hash(_encode(snap))!=receipt["snapshot_sha256"] or file.stem!=_hash(receipt["message_id"].encode()):
            raise ValueError("实发快照与消息ID或哈希不符")
        if snap["signal_date"]>=str(signal_day):
            continue
        if snap["evaluation_end_date"]>v:
            pending+=1
            continue
        settled=root/"settlements"/file.name
        if settled.exists():
            result=_read(settled)
        else:
            result=_settlement(receipt,prices,gate)
            if result is not None:
                result=_store(settled,result)
        if result is None or result["observed_valuation_date"]>v:
            pending+=1
            continue
        result_hash=_hash(_encode({k:value for k,value in result.items() if k!="settlement_sha256"}))
        if (result["snapshot_sha256"]!=receipt["snapshot_sha256"] or result["message_id"]!=receipt["message_id"]
                or result["settlement_sha256"]!=result_hash):
            raise ValueError("到期复盘与实发预测不一致")
        count+=1
        if result["observed_valuation_date"]==v:
            latest.append(result)
        for r in result["rows"]:
            s=editions[r["edition"]][r["group"]]
            if r["direction_hit"] is not None:
                s["direction_n"]+=1
                s["direction_hits"]+=int(r["direction_hit"])
            if r["actual_class"]!="震荡":
                s["large_n"]+=1
                s["large_direction_hits"]+=int(r["direction_hit"])
            s["class_hits"]+=int(r["class_hit"])
            s["class_n"]+=1
            s["brier"]=(s["brier"] or 0)+r["brier"]
    for groups in editions.values():
        for scores in groups.values():
            if scores["class_n"]:
                scores["brier"]/=scores["class_n"]
    return dict(valuation_date=v,settled_deliveries=count,pending_deliveries=pending,editions=editions,latest=latest)


if __name__ == "__main__":
    import argparse

    parser=argparse.ArgumentParser(description="从同一次已获邮件服务商确认的工件恢复实发对照账")
    parser.add_argument("--out-dir",required=True,type=Path)
    parser.add_argument("--prepared",required=True,type=Path)
    parser.add_argument("--provider-receipt",required=True,type=Path)
    args=parser.parse_args()
    saved=recover_delivery(args.out_dir,args.prepared,args.provider_receipt)
    print(f"{saved['snapshot']['signal_date']} 实发对照记录已确认，消息ID {saved['message_id']}")
