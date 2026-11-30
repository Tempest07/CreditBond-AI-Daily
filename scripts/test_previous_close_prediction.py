import json
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from creditbond_ai.interbank_calendar import interbank_trading_days
from creditbond_ai.predict import predict_latest, validate_previous_close_checkpoint
from creditbond_ai.previous_close import PREVIOUS_CLOSE_VERSION


class PreviousClosePredictionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        manifest = json.loads((ROOT / "configs/production_models.json").read_text(encoding="utf-8"))
        cls.directory = ROOT / manifest["editions"][0]["models"][0]
        cls.checkpoint = torch.load(cls.directory / "model.pt", weights_only=False, map_location="cpu")

    def test_legacy_weights_cannot_be_marked_as_retrained(self):
        validate_previous_close_checkpoint(self.checkpoint)
        with self.assertRaises(ValueError):
            validate_previous_close_checkpoint({**self.checkpoint, "feature_spec_version": PREVIOUS_CLOSE_VERSION})

    def test_missing_session_and_nan_are_rejected(self):
        dates = interbank_trading_days(date(2026, 6, 1), date(2026, 10, 15))[-61:]
        cols = self.checkpoint["feature_cols"]
        frame = pd.DataFrame(np.ones((61, len(cols))), columns=cols)
        frame.insert(0, "date", dates)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.csv"
            frame.drop(index=31).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "开市日"):
                predict_latest(self.directory, path, device_name="cpu", inference_feature_spec_version=PREVIOUS_CLOSE_VERSION)
            frame.loc[50, cols[0]] = np.nan
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "非有限"):
                predict_latest(self.directory, path, device_name="cpu", inference_feature_spec_version=PREVIOUS_CLOSE_VERSION)


if __name__ == "__main__":
    unittest.main()
