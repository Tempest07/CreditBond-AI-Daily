import csv
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from creditbond_ai import interbank_calendar as calendar


class InterbankCalendarTest(unittest.TestCase):
    def test_holidays_and_open_weekends(self):
        cases = {
            "2027-10-09": "2027-10-08",
            "2027-10-08": "2027-09-30",
            "2027-09-26": "2027-09-24",
            "2027-05-08": "2027-05-07",
            "2027-02-15": "2027-02-14",
            "2027-02-14": "2027-02-04",
            "2027-02-01": "2027-01-31",
            "2027-01-31": "2027-01-29",
            "2027-01-04": "2026-12-31",
            "2026-11-30": "2026-11-27",
            "2026-11-29": "2026-11-27",
            "2026-10-07": "2026-09-30",
            "2026-10-08": "2026-09-30",
            "2026-10-10": "2026-10-09",
            "2026-10-12": "2026-10-10",
            "2026-09-20": "2026-09-18",
            "2026-09-21": "2026-09-20",
            "2026-01-04": "2025-12-31",
            "2024-01-02": "2023-12-31",
            "2023-12-31": "2023-12-29",
            "2023-01-03": "2022-12-31",
            "2020-01-02": "2019-12-31",
            "2019-01-02": "2018-12-31",
            "2018-12-31": "2018-12-30",
            "2018-12-30": "2018-12-29",
        }
        for day, expected in cases.items():
            with self.subTest(day=day):
                self.assertEqual(calendar.previous_interbank_trading_day(date.fromisoformat(day)), date.fromisoformat(expected))
        self.assertEqual(calendar.interbank_session_offset(date(2026, 12, 25), 5), date(2027, 1, 4))
        self.assertEqual(calendar.interbank_session_offset(date(2026, 12, 28), 5), date(2027, 1, 5))

    def test_time_of_day_and_zone(self):
        for hour, minute in [(0, 0), (7, 56), (16, 30), (23, 59)]:
            self.assertEqual(calendar.previous_interbank_trading_day(datetime(2026, 11, 30, hour, minute)), date(2026, 11, 27))
        instant = datetime(2026, 11, 30, 16, 5, tzinfo=timezone.utc)
        self.assertEqual(calendar.previous_interbank_trading_day(instant), date(2026, 11, 30))

    def test_unknown_range_fails_closed(self):
        for day in [date(2013, 2, 28), date(2028, 1, 1)]:
            for fn in [calendar.previous_interbank_trading_day, calendar.is_interbank_trading_day]:
                with self.subTest(day=day, fn=fn), self.assertRaises(calendar.InterbankCalendarError):
                    fn(day)
        with self.assertRaises(calendar.InterbankCalendarError):
            calendar.previous_interbank_trading_day(date(2013, 3, 1))
        with self.assertRaises(TypeError):
            calendar.previous_interbank_trading_day("2026-11-30")
        with self.assertRaises(calendar.InterbankCalendarError):
            calendar.interbank_trading_days(date(2027, 12, 31), date(2028, 1, 3))

    def test_contiguous_verified_source_and_training_range(self):
        with calendar._CALENDAR_FILE.open(encoding="utf-8") as stream:
            records = list(csv.DictReader(stream))
        self.assertEqual(len(records), 5419)
        self.assertEqual(sum(row["open"] == "1" for row in records), 3708)
        start = date(2013, 3, 1)
        previous = None
        for i, row in enumerate(records):
            day = start + timedelta(days=i)
            self.assertEqual(row["date"], day.isoformat())
            self.assertIn(row["open"], ("0", "1"))
            if previous is not None:
                self.assertEqual(calendar.previous_interbank_trading_day(day), previous)
            if row["open"] == "1":
                previous = day
        self.assertEqual(calendar.interbank_trading_days(date(2023, 12, 29), date(2024, 1, 2)),
                         [date(2023, 12, 29), date(2023, 12, 31), date(2024, 1, 2)])

    def test_tampered_source_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp, "calendar.csv")
            path.write_text("date,open\n2026-11-30,0\n", encoding="utf-8")
            calendar._calendar.cache_clear()
            self.addCleanup(calendar._calendar.cache_clear)
            with patch.object(calendar, "_CALENDAR_FILE", path), self.assertRaises(calendar.InterbankCalendarError):
                calendar.is_interbank_trading_day(date(2026, 11, 30))


if __name__ == "__main__":
    unittest.main()
