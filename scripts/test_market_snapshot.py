from datetime import date
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).absolute().parents[1]))
from creditbond_ai.daily import build_market_snapshot
from creditbond_ai.interbank_calendar import interbank_trading_days


class MarketSnapshotTest(unittest.TestCase):
    def setUp(self):
        days = interbank_trading_days(date(2026, 2, 2), date(2026, 3, 6))
        self.credit = "中债中短期票据到期收益率(AAA):3年"
        self.gov = "中债国债到期收益率:3年"
        step = np.arange(len(days), dtype=float)
        self.data = pd.DataFrame({"date": days, self.credit: 2 + .03 * step, self.gov: 1 + .01 * step})

    def test_calendar_sessions_and_chart_length(self):
        self.assertGreaterEqual(len(self.data), 21)
        report = build_market_snapshot(self.data, [])
        term = report["tenors"][0]
        expected_dates = self.data.date.tail(20).astype(str).tolist()
        self.assertIn("2026-02-28", expected_dates)
        self.assertEqual([p["date"] for p in term["yield_points"]], expected_dates)
        self.assertEqual([p["date"] for p in term["spread_points"]], expected_dates)
        self.assertEqual(report["chart_start"], expected_dates[0])
        self.assertEqual(term["latest_date"], expected_dates[-1])
        self.assertAlmostEqual(term["change_1d_bp"], 3)
        self.assertAlmostEqual(term["change_5d_bp"], 15)
        self.assertAlmostEqual(term["change_20d_bp"], 60)
        self.assertAlmostEqual(term["spread_change_20d_bp"], 40)

    def test_missing_endpoint_and_short_history(self):
        data = self.data.copy()
        data.loc[data.index[-6], self.credit] = np.nan
        data.loc[data.index[-21], self.gov] = np.nan
        term = build_market_snapshot(data, [])["tenors"][0]
        self.assertIsNone(term["change_5d_bp"])
        self.assertAlmostEqual(term["change_20d_bp"], 60)
        self.assertIsNone(term["spread_change_20d_bp"])
        self.assertEqual(len(term["yield_points"]), 19)
        short = build_market_snapshot(self.data.tail(20), [])["tenors"][0]
        self.assertIsNone(short["change_20d_bp"])
        self.assertIsNone(short["spread_change_20d_bp"])


if __name__ == "__main__":
    unittest.main()
