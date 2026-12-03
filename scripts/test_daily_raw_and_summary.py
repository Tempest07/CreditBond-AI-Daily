import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from creditbond_ai import daily
from creditbond_ai.cli import main


class RawRefreshTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.raw_dir = self.root / "raw"
        self.raw_dir.mkdir()
        self.csv = self.raw_dir / "sample.csv"
        self.original = b"indicator_id,data_date,data_value\nsample,2025-06-09,1.0\n"
        self.csv.write_bytes(self.original)
        self.config = pd.DataFrame([{"indicator_id": "sample", "source": "edb", "start_date": "2025-06-09"}])
        self.new = pd.DataFrame([{"indicator_id": "sample", "data_date": "2025-06-10", "data_value": 2.5}])
        self.store = self.root / "processed" / "dm_observation_versions.sqlite"

    def test_cli_full_refresh_empty_response_preserves_existing_file(self):
        config_path = self.root / "indicators.csv"
        self.config.to_csv(config_path, index=False)
        with patch.object(daily, "fetch_edb_indicator_data", return_value=pd.DataFrame()):
            with self.assertRaisesRegex(ValueError, "全量刷新.*空响应.*sample"):
                main(["daily-dm-update", "--full-refresh", "--config", str(config_path),
                      "--out-dir", str(self.root), "--end-date", "2025-06-10"])
        self.assertEqual(self.csv.read_bytes(), self.original)

    def fetch(self):
        with patch.object(daily, "fetch_edb_indicator_data", return_value=self.new):
            return daily.fetch_dm_raw_incremental(self.config, self.raw_dir, None, "2025-06-10",
                                                  incremental=False, observation_ledger_path=self.store)

    def recorded_values(self):
        with closing(sqlite3.connect(self.store)) as db:
            return list(db.execute("SELECT data_value FROM observation_versions ORDER BY data_date"))

    def test_partial_csv_write_rolls_back_batch_and_retry_succeeds(self):
        def partial_write(frame, target, **kwargs):
            target = Path(target)
            self.assertEqual(target.parent, self.raw_dir)
            self.assertNotEqual(target, self.csv)
            target.write_bytes(b"incomplete CSV")
            raise OSError("write interrupted")

        with patch.object(pd.DataFrame, "to_csv", autospec=True, side_effect=partial_write):
            with self.assertRaisesRegex(OSError, "write interrupted"):
                self.fetch()
        self.assertEqual(self.csv.read_bytes(), self.original)
        self.assertEqual(list(self.raw_dir.iterdir()), [self.csv])
        self.assertEqual(self.recorded_values(), [(1.0,)])
        self.assertEqual(self.fetch()[0]["total_rows"], 1)
        self.assertEqual(pd.read_csv(self.csv)["data_value"].tolist(), [2.5])
        self.assertEqual(self.recorded_values(), [(1.0,), (2.5,)])

    def test_failed_replace_preserves_file_and_rolls_back_observations(self):
        with patch.object(Path, "replace", side_effect=PermissionError("replace denied")):
            with self.assertRaisesRegex(PermissionError, "replace denied"):
                self.fetch()
        self.assertEqual(self.csv.read_bytes(), self.original)
        self.assertEqual(list(self.raw_dir.iterdir()), [self.csv])
        self.assertEqual(self.recorded_values(), [(1.0,)])


class SummaryThresholdTests(unittest.TestCase):
    def test_range_and_tilt_use_configured_display_and_strict_thresholds(self):
        probabilities = {"看空": 0.51, "看多": 0.20, "震荡": 0.29}
        ensemble = {"probabilities": probabilities, "display_direction": "震荡", "is_active": False}
        report = {
            "predictions": [{"ok": True, "result": {"probabilities": probabilities}}],
            "market_snapshot": {"tenors": [{"label": "3年", "ensemble_prediction": ensemble}]},
        }
        with patch.multiple(daily, DAILY_DISPLAY_TILT_THRESHOLD=0.475, DAILY_DISPLAY_STRONG_THRESHOLD=0.67,
                            DAILY_SIGNAL_PROB_THRESHOLD=0.57, DAILY_SIGNAL_MARGIN_VS_RANGE=0.075):
            for direction in ("震荡", "看空"):
                ensemble["display_direction"] = direction
                with self.subTest(direction=direction):
                    text = daily._signal_summary(report)["plain"]
                    self.assertIn("47.5%", text)
                    self.assertIn("67%", text)
                    if direction == "看空":
                        self.assertIn("57%", text)
                        self.assertIn("7.5 个百分点", text)


if __name__ == "__main__":
    unittest.main()
