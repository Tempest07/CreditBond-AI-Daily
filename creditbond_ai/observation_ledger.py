from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

import pandas as pd


SCHEMA_VERSION = 1


def _connect(path: str | Path) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS observation_versions (
            source_kind TEXT NOT NULL,
            indicator_id TEXT NOT NULL,
            data_date TEXT NOT NULL,
            payload_sha256 TEXT NOT NULL,
            data_value REAL,
            publish_time TEXT,
            first_seen_time TEXT NOT NULL,
            last_seen_time TEXT NOT NULL,
            observation_state TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            PRIMARY KEY (source_kind, indicator_id, data_date, payload_sha256)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS ledger_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    connection.execute(
        "INSERT OR IGNORE INTO ledger_meta(key, value) VALUES('schema_version', ?)",
        (str(SCHEMA_VERSION),),
    )
    return connection


def ledger_is_empty(path: str | Path) -> bool:
    path = Path(path)
    if not path.exists():
        return True
    with closing(_connect(path)) as connection, connection:
        row = connection.execute("SELECT 1 FROM observation_versions LIMIT 1").fetchone()
    return row is None


def _parse_china_timestamp(value) -> pd.Timestamp:
    if value is None or pd.isna(value) or str(value).strip().lower() in {"", "nan", "nat"}:
        return pd.NaT
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if not pd.isna(numeric) and abs(float(numeric)) >= 10**8:
        unit = "ms" if abs(float(numeric)) >= 10**11 else "s"
        parsed = pd.to_datetime(numeric, unit=unit, utc=True, errors="coerce")
        return parsed.tz_convert("Asia/Shanghai").tz_localize(None) if not pd.isna(parsed) else pd.NaT
    parsed = pd.to_datetime(value, errors="coerce")
    if not pd.isna(parsed) and getattr(parsed, "tzinfo", None) is not None:
        parsed = parsed.tz_convert("Asia/Shanghai").tz_localize(None)
    return parsed


def _timestamp_text(value) -> str:
    parsed = _parse_china_timestamp(value)
    if pd.isna(parsed):
        return ""
    return pd.Timestamp(parsed).strftime("%Y-%m-%d %H:%M:%S")


def _date_text(value) -> str:
    parsed = _parse_china_timestamp(value)
    return "" if pd.isna(parsed) else pd.Timestamp(parsed).strftime("%Y-%m-%d")


def _payload_hash(indicator_id: str, data_date: str, data_value, publish_time: str) -> str:
    try:
        value_text = format(float(data_value), ".17g")
    except (TypeError, ValueError):
        value_text = str(data_value).strip()
    payload = "\x1f".join([indicator_id, data_date, value_text, publish_time])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def record_observations(
    frame: pd.DataFrame,
    path: str | Path,
    source_kind: str,
    observed_at: str,
    observation_state: str,
    *,
    verified_earlier_receipt: bool = False,
) -> int:
    with pending_observations(frame, path, source_kind, observed_at, observation_state,
                              verified_earlier_receipt=verified_earlier_receipt) as count:
        return count


@contextmanager
def pending_observations(
    frame: pd.DataFrame,
    path: str | Path,
    source_kind: str,
    observed_at: str,
    observation_state: str,
    *,
    verified_earlier_receipt: bool = False,
) -> Iterator[int]:
    """Commit versions after the caller has successfully replaced the raw CSV."""
    if frame.empty:
        yield 0
        return
    if verified_earlier_receipt and (source_kind != "edb" or observation_state != "prospective"):
        raise ValueError("只有已核验的EDB实收记录可以补充首见时间。")
    rows: list[tuple] = []
    for record in frame.to_dict(orient="records"):
        indicator_id = str(record.get("indicator_id", "")).strip()
        data_date = _date_text(record.get("data_date"))
        if not indicator_id or not data_date:
            continue
        publish_time = _timestamp_text(record.get("publish_time"))
        payload_sha256 = _payload_hash(indicator_id, data_date, record.get("data_value"), publish_time)
        payload = dict(record)
        payload["indicator_id"] = indicator_id
        payload["data_date"] = data_date
        payload["publish_time"] = publish_time
        numeric_value = pd.to_numeric(pd.Series([record.get("data_value")]), errors="coerce").iloc[0]
        rows.append(
            (
                source_kind,
                indicator_id,
                data_date,
                payload_sha256,
                None if pd.isna(numeric_value) else float(numeric_value),
                publish_time,
                observed_at,
                observed_at,
                observation_state,
                json.dumps(payload, ensure_ascii=False, default=str, sort_keys=True),
            )
        )
    if not rows:
        yield 0
        return
    # Ordinary re-fetches keep the first observation. An independently
    # authenticated receipt can also establish an earlier prospective clock.
    on_conflict = "last_seen_time=MAX(observation_versions.last_seen_time, excluded.last_seen_time)"
    if verified_earlier_receipt:
        on_conflict += """,
            first_seen_time=CASE WHEN observation_versions.observation_state='prospective'
                THEN MIN(observation_versions.first_seen_time, excluded.first_seen_time)
                ELSE excluded.first_seen_time END,
            observation_state='prospective',
            payload_json=CASE WHEN observation_versions.observation_state!='prospective'
                OR excluded.first_seen_time < observation_versions.first_seen_time
                THEN excluded.payload_json ELSE observation_versions.payload_json END"""
    with closing(_connect(path)) as connection, connection:
        connection.executemany(
            """
            INSERT INTO observation_versions(
                source_kind, indicator_id, data_date, payload_sha256,
                data_value, publish_time, first_seen_time, last_seen_time,
                observation_state, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_kind, indicator_id, data_date, payload_sha256)
            DO UPDATE SET """ + on_conflict,
            rows,
        )
        yield len(rows)


def load_observation_versions(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    with closing(_connect(path)) as connection, connection:
        stored = pd.read_sql_query(
            """
            SELECT source_kind, indicator_id, data_date, payload_sha256,
                   data_value, publish_time, first_seen_time, last_seen_time,
                   observation_state, payload_json
            FROM observation_versions
            ORDER BY indicator_id, data_date, first_seen_time, payload_sha256
            """,
            connection,
        )
    if stored.empty:
        return stored
    payload_rows = [json.loads(value) for value in stored.pop("payload_json")]
    payload = pd.DataFrame(payload_rows)
    for column in stored.columns:
        payload[column] = stored[column].to_numpy()
    return payload
