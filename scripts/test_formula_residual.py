"""Exercise the locked residual weights, live feature path and fail-closed checks."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from creditbond_ai.formula_residual import build_formula_residual, MANIFEST_SHA256
from creditbond_ai.period_fit import GOLDEN_ATOL, PROBABILITIES


class FormulaResidualTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.bundle = ROOT / "models/formula_residual"
        cls.gold = gzip.decompress((cls.bundle / "golden_features.csv.gz").read_bytes())
        cls.spec = json.loads((cls.bundle / "manifest.json").read_bytes())

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def predicted(self, data, *, day="2026-12-02", name="dm_features_latest.csv"):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_bytes(data)
            return build_formula_residual(path, root=ROOT, signal_date=day)

    def test_four_tenors_against_pre_issue_forecast(self):
        result = self.predicted(self.gold)
        self.assertEqual(result["manifest_sha256"], MANIFEST_SHA256)
        self.assertEqual(result["features_sha256"], hashlib.sha256(self.gold).hexdigest())
        self.assertEqual((result["valuation_date"], result["signal_date"], result["evaluation_end_date"]),
                         ("2026-12-01", "2026-12-02", "2026-12-08"))
        self.assertEqual(result["display_name"], "公式估计＋模型纠错")
        self.assertEqual(len(result["members"]), 12)
        for term, spec in self.spec["curves"].items():
            with self.subTest(term=term):
                row = result["tenors"][term]
                self.assertEqual(row["direction"], "收益率下行")
                self.assertEqual(row["target_col"], spec["target"])
                got = [row["probabilities"][k] for k in PROBABILITIES]
                np.testing.assert_allclose(got, spec["golden"], rtol=0, atol=GOLDEN_ATOL)
                parts = [m for m in result["members"] if m["tenor"] == term]
                self.assertEqual({m["member"] for m in parts}, {"gru_seed42", "tcn_seed43", "transformer_seed44"})
                np.testing.assert_allclose(got, np.mean([[m["probabilities"][k] for k in PROBABILITIES]
                                                         for m in parts], axis=0), rtol=0, atol=1e-15)

    def test_distinct_live_window_is_computed_from_current_quotes(self):
        window = pd.read_csv(io.BytesIO(self.gold), float_precision="round_trip")
        last = window.iloc[-1].copy()
        last["date"] = "2026-12-02"
        last[self.spec["curves"]["3年"]["target"]] += .032
        live = pd.concat([window.iloc[1:], last.to_frame().T], ignore_index=True)
        data = live.to_csv(index=False).encode("utf8")
        result = self.predicted(data, day="2026-12-03")
        self.assertEqual(result["features_sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(result["evaluation_end_date"], "2026-12-09")
        m = next(row for row in result["members"] if row["tenor"]=="3年")
        corresponding = next(x for x in self.spec["members"] if x["term"]=="3年" and x["member"]==m["member"])
        self.assertGreater(abs(m["linear_bp"]-corresponding["golden_linear_bp"]), 1e-3)
        self.assertNotEqual(m["scaled_window_sha256"],corresponding["golden_scaled"])

    def test_wrong_data_day_calendar_and_invalid_standard_file(self):
        with self.assertRaisesRegex(ValueError,"发报日"):
            self.predicted(self.gold, day="2026-12-03")
        with self.assertRaisesRegex(ValueError,"标准文件"):
            self.predicted(self.gold, name="dm_features_business_latest.csv")
        lines = self.gold.splitlines(keepends=True)
        with self.assertRaisesRegex(ValueError,"连续60"):
            self.predicted(b"".join(lines[:21]+lines[22:]))

    def test_corrupt_weights_are_refused_before_deserialization(self):
        original = Path.read_bytes
        def corrupted(path):
            data = original(path)
            return data+b"unexpected" if path.suffix==".pt" else data
        with patch.object(Path,"read_bytes",corrupted), self.assertRaisesRegex(ValueError,"哈希不符"):
            self.predicted(self.gold)


if __name__ == "__main__":
    unittest.main()
