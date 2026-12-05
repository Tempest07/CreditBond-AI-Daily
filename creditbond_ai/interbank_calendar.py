"""Verified mainland interbank cash-bond sessions for dating a Beijing report.

The packaged calendar records every civil day from 2013-03-01 to 2027-12-31.
The date-level source and its supporting documents are archived in
outputs/creditbond_20261128_hit_curve/sources.json. Sources include the CFETS
RMB calendar, Bond Connect's CIBM calendar and the year-end cash-bond notices.
The CFETS 2026 bond-market notice is available at
https://www.chinamoney.com.cn/chinese/rdgz/20251219/3254572.html .
The 2027 schedule follows the official State Council holiday notice
(国办发明电〔2026〕10号, 2026-11-05) under CIBM adjusted-workday conventions
and should be cross-checked once CFETS publishes its formal 2027 RMB
bond-market notice.
Through 2026-11-27 the sessions also match the actual dates of all four
ChinaBond yield-curve series.
"""
from __future__ import annotations

import csv
import hashlib
from bisect import bisect_left
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path


_CALENDAR_FILE = Path(__file__).absolute().parents[1] / "configs" / "interbank_trading_calendar.csv"
# Hash of UTF-8 text with LF line endings, independent of checkout line endings.
_CALENDAR_SHA256 = "586e49c22d86d73bd6d61f219058f9aab46221c003f9ee15975007ba8e2fb582"
_BEIJING = timezone(timedelta(hours=8))


class InterbankCalendarError(ValueError):
    """The requested date or its preceding session cannot be verified."""


@lru_cache(maxsize=1)
def _calendar() -> dict[date, bool]:
    contents = _CALENDAR_FILE.read_text(encoding="utf-8-sig")
    if hashlib.sha256(contents.encode("utf-8")).hexdigest() != _CALENDAR_SHA256:
        raise InterbankCalendarError(f"银行间现券日历校验失败：{_CALENDAR_FILE}")
    return {
        date.fromisoformat(row["date"]): row["open"] == "1"
        for row in csv.DictReader(contents.splitlines())
    }


def _beijing_day(value: date) -> date:
    if isinstance(value, datetime):
        if value.utcoffset() is not None:
            value = value.astimezone(_BEIJING)
        return value.date()
    if not isinstance(value, date):
        raise TypeError("需要北京当地日期或 datetime")
    return value


def is_interbank_trading_day(day: date) -> bool:
    """Return the audited cash-bond session status; a naive datetime means Beijing time."""
    day = _beijing_day(day)
    calendar = _calendar()
    if day not in calendar:
        raise InterbankCalendarError(
            f"{day} 超出已核银行间现券交易日历范围（{min(calendar)} 至 {max(calendar)}）"
        )
    return calendar[day]


def previous_interbank_trading_day(report_day: date) -> date:
    """Return the last open session strictly before the report's Beijing calendar date."""
    report_day = _beijing_day(report_day)
    # Even if the prior date is covered, the report date itself must be verified.
    is_interbank_trading_day(report_day)
    candidate = report_day - timedelta(days=1)
    while not is_interbank_trading_day(candidate):
        candidate -= timedelta(days=1)
    return candidate


def interbank_trading_days(start: date, end: date) -> list[date]:
    """Return all verified cash-bond sessions in an inclusive Beijing date range."""
    start, end = _beijing_day(start), _beijing_day(end)
    if start > end:
        raise ValueError("交易日历起日不能晚于止日")
    is_interbank_trading_day(start)
    is_interbank_trading_day(end)
    return [day for day, is_open in _calendar().items() if start <= day <= end and is_open]


@lru_cache(maxsize=1)
def _sessions() -> tuple[date, ...]:
    return tuple(day for day, is_open in _calendar().items() if is_open)


def interbank_session_offset(day: date, sessions: int) -> date:
    """Shift an open Beijing cash-bond session by an exact number of sessions."""
    day = _beijing_day(day)
    if not is_interbank_trading_day(day):
        raise InterbankCalendarError(f"{day} 非银行间现券交易日")
    dates = _sessions()
    index = bisect_left(dates, day) + sessions
    if index < 0 or index >= len(dates):
        raise InterbankCalendarError(f"{day} 顺移 {sessions} 个交易日超出已核日历")
    return dates[index]
