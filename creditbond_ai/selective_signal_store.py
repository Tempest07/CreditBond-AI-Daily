"""Isolated, append-only receipts, first daily slots and five-session settlement."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from datetime import date
from decimal import Decimal
from io import BytesIO
from pathlib import Path

import pandas as pd

from . import dm_api
from .interbank_calendar import interbank_session_offset, interbank_trading_days


NCD_SEED_NAME = "ncd_aaa_1y.csv.gz"
NCD_NAME = "中债商业银行同业存单收益率曲线(AAA)"
NCD_SEED_SHA256 = "f09fec41d486a858aa27649649fa4f231b1ecf079e6564d1841c3cbf4922ee49"
TRACKS = ("primary", "strong_tier", "pure_curve_control")
SCORED_TRACKS = ("primary", "pure_curve_control")


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _time(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("旁路收件时间必须带时区")
    return stamp.tz_convert("Asia/Shanghai").isoformat(timespec="microseconds")


def _now():
    return pd.Timestamp.now(tz="Asia/Shanghai")


_SCHEMA = """
CREATE TABLE IF NOT EXISTS shadow_signals(
  signal_date TEXT NOT NULL, tenor TEXT NOT NULL, track TEXT NOT NULL,
  valuation_date TEXT NOT NULL, evaluation_end_date TEXT NOT NULL, first_slot TEXT NOT NULL,
  selected INTEGER NOT NULL, direction INTEGER NOT NULL, start_yield_pct REAL NOT NULL,
  state TEXT NOT NULL, payload_json TEXT NOT NULL, payload_sha256 TEXT NOT NULL,
  PRIMARY KEY(signal_date,tenor,track));
CREATE TABLE IF NOT EXISTS shadow_settlements(
  signal_date TEXT NOT NULL, tenor TEXT NOT NULL, track TEXT NOT NULL,
  evaluation_end_date TEXT NOT NULL, settled_at TEXT NOT NULL, end_yield_pct REAL NOT NULL,
  actual_bp REAL NOT NULL, directed_bp REAL NOT NULL, hit INTEGER, close_evidence_json TEXT NOT NULL,
  PRIMARY KEY(signal_date,tenor,track),
  FOREIGN KEY(signal_date,tenor,track) REFERENCES shadow_signals(signal_date,tenor,track));
CREATE TABLE IF NOT EXISTS shadow_reruns(
  id INTEGER PRIMARY KEY, signal_date TEXT NOT NULL, observed_at TEXT NOT NULL,
  first_slot TEXT NOT NULL, locked_rows INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS ncd_versions(
  valuation_date TEXT NOT NULL, yield_pct REAL NOT NULL, publish_time TEXT NOT NULL,
  source TEXT NOT NULL, payload_sha256 TEXT NOT NULL, first_seen_time TEXT NOT NULL,
  observed_at TEXT NOT NULL,
  PRIMARY KEY(valuation_date,source,payload_sha256,observed_at));
CREATE INDEX IF NOT EXISTS ncd_first_payload ON ncd_versions(valuation_date,source,payload_sha256);
CREATE TABLE IF NOT EXISTS ncd_bootstrap(archive_sha256 TEXT PRIMARY KEY);
"""


@contextmanager
def _transaction(shadow_dir):
    path = Path(shadow_dir) / "ledger" / "selective_shadow.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=60)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(_SCHEMA)
        for table in ("shadow_signals", "shadow_settlements", "shadow_reruns", "ncd_versions"):
            for operation in ("UPDATE", "DELETE"):
                conn.execute(f"CREATE TRIGGER IF NOT EXISTS lock_{table}_{operation} BEFORE {operation} "
                             f"ON {table} BEGIN SELECT RAISE(ABORT,'append-only shadow ledger'); END")
        for table in ("shadow_signals", "shadow_settlements"):
            conn.execute(f"CREATE TRIGGER IF NOT EXISTS first_{table} BEFORE INSERT ON {table} "
                         f"WHEN EXISTS(SELECT 1 FROM {table} WHERE signal_date=NEW.signal_date "
                         "AND tenor=NEW.tenor AND track=NEW.track) "
                         "BEGIN SELECT RAISE(ABORT,'slot already locked'); END")
        conn.execute("BEGIN IMMEDIATE")
        with conn:
            yield conn


def _bootstrap(conn, archive_dir):
    if archive_dir is None:
        return
    if conn.execute("SELECT 1 FROM ncd_bootstrap WHERE archive_sha256=?", (NCD_SEED_SHA256,)).fetchone():
        return
    data = (Path(archive_dir) / NCD_SEED_NAME).read_bytes()
    if _digest(data) != NCD_SEED_SHA256:
        raise ValueError("存单预热种子 SHA-256 不匹配")
    frame = pd.read_csv(BytesIO(data), compression="gzip", float_precision="round_trip")
    records = []
    for day, value, received in frame.itertuples(index=False, name=None):
        seen = _time(received)  # The historical batch receipt, never an invented V-day time.
        key = _digest(_json([day, value, ""]).encode())
        records.append((day,value,"","archive",key,seen,seen))
    conn.executemany("INSERT INTO ncd_versions VALUES (?,?,?,?,?,?,?)", records)
    conn.execute("INSERT INTO ncd_bootstrap VALUES (?)", (NCD_SEED_SHA256,))


def _admit(conn, frame, start, end, at):
    if frame.empty:
        return
    wanted = frame[pd.to_numeric(frame["curve_term"], errors="coerce").eq(1)].copy()
    for col, value in (("data_source",18), ("curve_type",1)):
        if col in wanted:
            wanted = wanted[pd.to_numeric(wanted[col], errors="coerce").eq(value)]
    if "curve_ch_name" in wanted:
        wanted = wanted[wanted.curve_ch_name.eq(NCD_NAME)]
    wanted["day"] = dm_api.parse_dm_china_datetime(wanted.valuation_date).dt.strftime("%Y-%m-%d")
    pub = wanted.get("publish_time", wanted.get("publishTime"))
    wanted["published"] = ""
    if pub is not None:
        specified = pub.notna() & pub.astype(str).str.strip().ne("")
        stamps = dm_api.parse_dm_china_datetime(pub)
        if (specified & stamps.isna()).any():
            raise ValueError("存单发布时间无效")
        wanted["published"] = stamps.map(lambda t: _time(t.tz_localize("Asia/Shanghai")) if pd.notna(t) else "")
    for record in wanted[wanted.day.between(start,end)].to_dict("records"):
        day, value, pub = record["day"], float(record["yield"]), record["published"]
        if not math.isfinite(value):
            continue
        key = _digest(_json([day,value,pub]).encode())
        prev = conn.execute("SELECT MIN(first_seen_time) FROM ncd_versions WHERE valuation_date=? "
                            "AND source='dm' AND payload_sha256=?", (day,key)).fetchone()[0]
        conn.execute("INSERT OR IGNORE INTO ncd_versions VALUES (?,?,?,?,?,?,?)",
                     (day,value,pub,"dm",key,prev or at,at))


def _observations(conn, asof=None, through=None):
    query = "SELECT * FROM ncd_versions"
    args = ()
    if asof is not None:
        query += " WHERE observed_at<=? AND publish_time<=? AND valuation_date<=?"
        args = (asof,asof,through)
    query += " ORDER BY valuation_date,observed_at,source,publish_time"
    # Multiple values at one receipt with no distinguishing publication time are ambiguous.
    latest = {}
    for r in conn.execute(query,args):
        day = r["valuation_date"]
        priority = (r["observed_at"],r["source"],r["publish_time"])
        current = latest.get(day)
        if current and priority == current[0]:
            if current[1] is None or r["yield_pct"] != current[1]["yield_pct"]:
                latest[day] = (priority,None)
        else:
            latest[day] = (priority,r)
    return {d:r for d,(_,r) in latest.items() if r is not None}


def ncd_mirror_bytes(conn):
    """Export the latest unambiguous NCD fixes from this SQLite snapshot."""
    fields = ["valuation_date","yield_pct","source","first_seen_time","publish_time","payload_sha256"]
    rows = [{k:r[k] for k in fields} for r in _observations(conn).values()]
    return pd.DataFrame(rows, columns=fields).to_csv(index=False,lineterminator="\n").encode("utf-8")


def _atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as dst:
            temporary = Path(dst.name)
            dst.write(data)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_ncd(shadow_dir, valuation_date, *, fetch=True, base_url=None, timeout=30,
             archive_dir=None, clock=None):
    """Return the exact as-of 1Y yield history in percent and its receipt evidence."""
    clock = clock or _now
    day = date.fromisoformat(str(valuation_date))
    v = day.isoformat()
    start5 = interbank_session_offset(day,-5).isoformat()
    window = [d.isoformat() for d in interbank_trading_days(date.fromisoformat(start5),day)]
    asof = _time(clock())
    reason = ""
    with _transaction(shadow_dir) as conn:
        try:
            _bootstrap(conn, archive_dir)
        except (OSError,ValueError,KeyError) as exc:
            reason = f"历史归档未通过核验（{type(exc).__name__}）"
        prev = _observations(conn,asof,v)
    if fetch:
        # Catch up missed daily runs and retry any missing links in the current five-day change.
        start = min((d for d in window if d not in prev),default=v)
        if prev and max(prev) < start:
            next_date = interbank_session_offset(date.fromisoformat(max(prev)),1).isoformat()
            start = min(start,next_date)
        try:
            batch = dm_api.fetch_bond_yield_curve_data(data_source=18, curve_name=NCD_NAME, curve_terms=["1"],
                        start_date=start, end_date=v, curve_type=1, base_url=base_url, timeout=timeout)
            asof = _time(clock())  # Captured after the actual response.
            with _transaction(shadow_dir) as conn:
                _admit(conn,batch,start,v,asof)
        except Exception as exc:
            # Do not persist credential-bearing vendor exception text.
            asof = _time(clock())
            reason = f"DM 存单回包不可用（{type(exc).__name__}）"
    raw_path = Path(shadow_dir) / "raw_sidecar" / "LOCAL_CURVE_NCD_AAA_1Y.csv"
    with _transaction(shadow_dir) as conn:
        # Database is the source of truth. Regenerate the atomic mirror also after an interrupted export.
        data = ncd_mirror_bytes(conn)
        _atomic_write(raw_path,data)
        current = _observations(conn,asof,v)
    series = pd.Series({pd.Timestamp(d): r["yield_pct"] for d, r in current.items()},
                       dtype=float, name="NCD1Y")
    version_keys = [(d, r["source"], r["payload_sha256"], r["first_seen_time"])
                    for d, r in current.items()]
    missing = [d for d in window if d not in current]
    item = current.get(v)
    return series, {"ncd_status":"missing_fallback" if missing else "verified", "valuation_date":v if item else None,
                    "first_seen_time":item["first_seen_time"] if item else None,
                    "source":item["source"] if item else None, "as_of":asof, "missing_dates":missing,
                    "observations_5d":{d:dict(current[d]) for d in window if d in current},
                    "raw_path":str(raw_path), "raw_sha256":_digest(data),
                    "asof_versions_sha256":_digest(_json(version_keys).encode()),
                    "reason":"；".join(x for x in (reason,("五日窗口缺值 " + "、".join(missing)) if missing else "") if x)}


def _settle(conn, v, at, closes):
    pending = conn.execute("""
        SELECT s.* FROM shadow_signals s LEFT JOIN shadow_settlements t
        USING(signal_date,tenor,track) WHERE s.selected=1 AND s.track IN ('primary','pure_curve_control')
        AND s.evaluation_end_date<=? AND s.first_slot<=? AND t.signal_date IS NULL
        """,(v,at)).fetchall()
    for r in pending:
        close = closes.get(r["tenor"],{}).get(r["evaluation_end_date"])
        evidence = close if isinstance(close,dict) else {"value":close}
        finish = evidence.get("value")
        if finish is None or not math.isfinite(float(finish)):
            continue
        if evidence.get("first_seen_time") and _time(evidence["first_seen_time"]) > at:
            continue
        actual = float((Decimal(str(finish))-Decimal(str(r["start_yield_pct"])))*100)
        signed = actual * r["direction"]
        conn.execute("INSERT INTO shadow_settlements VALUES(?,?,?,?,?,?,?,?,?,?)",
                     (r["signal_date"],r["tenor"],r["track"],r["evaluation_end_date"],at,float(finish),
                      actual,signed,None if actual==0 else int(signed>0),_json(evidence)))


def _statistics(conn,v,at):
    start = interbank_session_offset(date.fromisoformat(v),-59).isoformat()
    answer = {}
    for track in SCORED_TRACKS:
        rows = conn.execute("SELECT hit,evaluation_end_date FROM shadow_settlements "
                            "WHERE track=? AND evaluation_end_date<=? AND settled_at<=?",(track,v,at)).fetchall()
        valid = [r for r in rows if r["hit"] is not None]
        n, correct = len(valid),sum(r["hit"] for r in valid)
        due = conn.execute("SELECT COUNT(*) FROM shadow_signals WHERE track=? AND selected=1 "
                           "AND evaluation_end_date<=? AND first_slot<=?", (track,v,at)).fetchone()[0]
        answer[track] = dict(n=n,correct=correct,win_rate=correct/n if n else None,zero=len(rows)-n,
                             recent_n=sum(r["evaluation_end_date"]>=start for r in valid),
                             recent_sessions=60,pending_due=due-len(rows))
    return answer


def has_first_slot(shadow_dir, signal_date):
    """Locate a previously issued day without creating a database during a replay."""
    path = Path(shadow_dir) / "ledger" / "selective_shadow.sqlite"
    if not path.is_file():
        return False
    # A concurrent first run may have just created the file; schema setup and
    # locking use the same transaction path as issuance in that case.
    with _transaction(shadow_dir) as conn:
        return conn.execute("SELECT 1 FROM shadow_signals WHERE signal_date=? LIMIT 1",
                            (signal_date,)).fetchone() is not None


def record_day(shadow_dir, signal_date, valuation_date, evaluation_end_date, *, observed_at, closes, make_rows):
    """Persist all three tracks as one first-slot transaction, then settle exact DM endpoints."""
    d,v,e = map(str,(signal_date,valuation_date,evaluation_end_date))
    day = date.fromisoformat(d)
    if (interbank_session_offset(day,-1).isoformat(),interbank_session_offset(day,4).isoformat()) != (v,e):
        raise ValueError("旁路信号 V/D/E 与真实开市日不一致")
    at = _time(observed_at)
    with _transaction(shadow_dir) as conn:
        locked = conn.execute("SELECT payload_json,payload_sha256 FROM shadow_signals "
                              "WHERE signal_date=? ORDER BY rowid",(d,)).fetchall()
        if locked:
            if any(_digest(r["payload_json"].encode())!=r["payload_sha256"] for r in locked):
                raise ValueError("已锁定信号快照校验失败")
            rows = [json.loads(r["payload_json"]) for r in locked]
            conn.execute("INSERT INTO shadow_reruns(signal_date,observed_at,first_slot,locked_rows) "
                         "VALUES(?,?,?,?)",(d,at,rows[0]["first_slot"],len(rows)))
        else:
            calls = conn.execute("SELECT tenor,payload_json FROM shadow_signals WHERE track='primary' "
                                 "AND selected=1 AND signal_date<? AND evaluation_end_date>=? AND first_slot<=? "
                                 "ORDER BY signal_date",(d,d,at))
            open_calls = {r["tenor"]:json.loads(r["payload_json"]) for r in calls}
            rows = [dict(r,signal_date=d,valuation_date=v,evaluation_end_date=e,first_slot=at)
                    for r in make_rows(open_calls)]
            keys = {(r["tenor"],r["track"]) for r in rows}
            if len(rows)!=12 or len(keys)!=12 or any(sum(track==t for _,track in keys)!=4 for t in TRACKS):
                raise ValueError("每日首槽必须包含四期限三条轨道")
            if len({tenor for tenor,_ in keys}) != 4:
                raise ValueError("三条轨道期限不一致")
            for r in rows:
                value = float(r["start_yield_pct"])
                side = r["direction"]
                if not math.isfinite(value) or side not in (-1,0,1) or (r["selected"] and not side):
                    raise ValueError("无效的起点收益率或信号方向")
                bound = _json(r)
                conn.execute("INSERT INTO shadow_signals VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                             (d,r["tenor"],r["track"],v,e,at,int(r["selected"]),side,value,r["state"],
                              bound,_digest(bound.encode())))
        _settle(conn,v,at,closes)
        return rows,_statistics(conn,v,at),bool(locked)
