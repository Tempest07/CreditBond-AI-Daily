"""Recompute the frozen PRE analyst and external veto from synthetic closing levels."""
from hashlib import sha256
import unittest

import numpy as np
import pandas as pd

from creditbond_ai.selective_signal_math import _history, calculate_day
from scripts.selective_shadow_test_inputs import market


class SelectiveHistoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.curves, cls.ncd = market()
        replay = _history(cls.curves, cls.ncd, "2026-11-24")
        cls.panel = replay[replay.D.dt.year.ge(2020)].set_index(["D","tenor"]).sort_index()

    def test_all_annual_predictions_and_strict_fit_endpoints(self):
        self.assertEqual(len(self.panel), 6880)
        self.assertTrue(self.panel.fit_last_E.lt(self.panel.V).all())
        self.assertTrue(self.panel.history_last_E.eq(self.panel.V).all())
        january = self.panel.xs("AAA5Y",level="tenor").loc["2020-01-02":"2020-01-03"]
        self.assertEqual(list(january.fit_last_E.dt.date.astype(str)), ["2019-12-30", "2019-12-31"])
        self.assertTrue(self.panel.history_n.eq(250).all())
        for field, signature in (
            ("fit_n", "d1ebd1936d0da40ec110f303ef3c93e1c74052f0b5219733e63a77f81e7e5375"),
            ("pred_bp","1012d115335e7ee9ff47b153e0d3775a10a94f1e9b6a94d0acfb9b7258b282c2"),
        ):
            frozen = np.rint(self.panel[field].to_numpy() * 1e6).astype("<i8").tobytes()
            self.assertEqual(sha256(frozen).hexdigest(),signature)

    def test_all_rolling_strengths_and_post_veto_decisions(self):
        # Frozen signatures of fictitious observations cover all four terms on every date.
        numerics = {
            "vol_20d": "653ff273b527d3a37871a056b85f770fcb966b90b184a20beadebc5d2d5e8334",
            "vol_p80": "91a0f018964ad97e148a387aa849d9efba16c72d9b6e31c6f7d099d78e908043",
            "snr": "281c9798d1923861c9df01825822fed7808a829dcbc3048a23a86fdced1d1015",
            "threshold20": "ec01a98b317fdd7da50c569e94f9d9f6dddb2fb6492a6da6b20989f20d6b2bb4",
            "threshold10": "ae214066cdcd085dfc86d397861f29461616aa8a2660c2f18bc5674e5e40c080",
        }
        decisions = {
            "pre_eligible":"57bc6c644583b2fee7bf4a6e32b13214613212cad54ff3bb9ce7e71642a3a544",
            "primary":"222652bab3f2a5e489d74803ed4b6cf25adc38b6e70b7041fad5432f39dc4f82",
            "pure_curve_control":"13cc01fac951b3d7ac649910d4b2602169e5fc416c320a778584fc0f2bfb3713",
            "strong_tier":"86dbe0b61c930284a8fc8bcd7632a819d2f6109b8b6125ff26413c14217c6563",
            "ncd_shock":"77aefee05a8d9c646638400f0d2e838f46eb1f74ae7d93f0900439cfb6d2b437",
        }
        for field, signature in numerics.items():
            frozen = np.rint(self.panel[field].to_numpy() * 1e6).astype("<i8").tobytes()
            self.assertEqual(sha256(frozen).hexdigest(), signature, field)
        for field, signature in decisions.items():
            self.assertEqual(sha256(self.panel[field].to_numpy(dtype=np.uint8).tobytes()).hexdigest(), signature, field)

    def test_online_representative_dates_equal_frozen_reference(self):
        snapshots = [
            ("2019-12-31","AAAp20Y",-2.156971486622634,2.603219659574744,1.2834906113152251,1.6486211002084201),
            ("2026-01-08","AAA3Y",-1.579956098873476,2.2259666859310925,1.51941342788594,2.0156231864753473),
            ("2026-01-07","AAA5Y",-2.339958221351865,3.0175271943540585,.8879670569998478,1.583135998327527),
            ("2026-04-01","AAA10Y",-1.3192147491967239,1.7774129663113514,.9988010040123517,1.6940025571258714),
        ]
        for v, tenor, *expected in snapshots:
            rows = calculate_day(self.curves.loc[:v],self.ncd.loc[:v],v)
            actual = next(row for row in rows if row["tenor"]==tenor)
            np.testing.assert_allclose([actual[k] for k in ("pred_bp","snr","threshold20","threshold10")],
                                       expected, rtol=0, atol=1e-10)

    def test_future_price_and_ncd_changes_cannot_change_forecast(self):
        valuation = "2025-12-31"
        levels, ncd = self.curves.copy(), self.ncd.copy()
        levels.loc[levels.index > valuation] += 25
        ncd.loc[ncd.index > valuation] -= 25
        changed = calculate_day(levels, ncd, valuation)
        control = calculate_day(self.curves.loc[:valuation], self.ncd.loc[:valuation], valuation)
        self.assertEqual(changed, control)

    def test_v_ncd_missing_and_gap_inside_five_day_window(self):
        # This date vetoes the otherwise eligible AAA5Y signal.
        valuation = "2026-01-07"
        expected = {r["tenor"]:r for r in calculate_day(self.curves,self.ncd,valuation)}
        self.assertTrue(expected["AAA5Y"]["pure_curve_control"])
        self.assertFalse(expected["AAA5Y"]["primary"])
        for missing in (valuation, "2026-01-06"):
            with self.subTest(missing=missing):
                for r in calculate_day(self.curves, self.ncd.drop(missing), valuation):
                    self.assertEqual(r["ncd_status"], "missing_fallback")
                    self.assertIsNone(r["ncd_change5_bp"])
                    self.assertEqual(r["primary"], expected[r["tenor"]]["pure_curve_control"])


if __name__ == "__main__":
    unittest.main()
