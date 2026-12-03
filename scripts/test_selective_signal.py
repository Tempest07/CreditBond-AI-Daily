"""State transitions and an end-to-end read-only exercise using a temporary gate receipt."""
from datetime import date
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from scripts.selective_shadow_test_inputs import market, gate_inputs
from creditbond_ai import selective_signal as shadow
from creditbond_ai.interbank_calendar import interbank_session_offset


class ShadowStateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.curves, cls.ncd = market()

    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.report, self.gate = gate_inputs(work.name, self.curves)
        seeds = Path(work.name) / "private_seed"
        seeds.mkdir()
        history = seeds / shadow.HISTORY_NAME
        self.curves.to_csv(history, compression="gzip")
        self.enterContext(patch.dict(os.environ, CREDITBOND_SELECTIVE_SEED_DIR=str(seeds)))
        self.enterContext(patch.object(shadow, "HISTORY_SHA256", sha256(history.read_bytes()).hexdigest()))
        self.enterContext(patch.object(shadow, "_now_bj", return_value=pd.Timestamp("2026-12-03T07:56:00+08:00")))

    def test_historical_states_follow_frozen_primary_calls(self):
        cases = {"2026-01-08":"ACTION_STRONG", "2026-01-12":"ACTION_STANDARD", "2026-01-09":"IN_FLIGHT",
                 "2026-04-01":"LOW_VOL_CARRY", "2026-01-04":"ABSTAIN_GUARD", "2026-01-07":"ABSTAIN_GUARD"}
        for v, expected in cases.items():
            with self.subTest(V=v):
                row = next(r for r in shadow.calculate_day(self.curves,self.ncd,v) if r["tenor"]=="AAA5Y")
                first = None
                if expected=="IN_FLIGHT":
                    entry = next(r for r in shadow.calculate_day(self.curves,self.ncd,"2026-01-08") if r["tenor"]=="AAA5Y")
                    self.assertTrue(entry["primary"])
                    first = dict(signal_date=entry["D"], valuation_date=entry["V"], evaluation_end_date=entry["E"],
                                 start_yield_pct=entry["credit_yield_pct"], vol_20d=entry["vol_20d"], direction=entry["direction"])
                result = shadow._classify(row, "primary", first)
                self.assertEqual(result["state"], expected)
                if first:
                    self.assertEqual(result["flight"]["signal_date"],first["signal_date"])
                    self.assertAlmostEqual(result["flight"]["directed_bp"],
                                           100*(row["credit_yield_pct"]-first["start_yield_pct"])*first["direction"])
                if v=="2026-01-04":
                    self.assertEqual(result["reasons"][0],"高波动一票否决")
                if v=="2026-01-07":
                    self.assertEqual(result["reasons"][0],"1Y存单5日逆风否决")
                    self.assertTrue(shadow._classify(row,"pure_curve_control",None)["selected"])

    def test_flight_warning_uses_entry_risk_and_includes_fifth_day(self):
        d = date(2026,1,5)
        e = interbank_session_offset(d,4).isoformat()
        first = dict(signal_date=d.isoformat(), valuation_date=interbank_session_offset(d,-1).isoformat(),
                     evaluation_end_date=e, start_yield_pct=2.0, direction=-1, vol_20d=2.)
        row = dict(D=e, credit_yield_pct=2.03, up_count=1, down_count=3)
        result = shadow._flight(row, first)
        self.assertEqual((result["day"],result["directed_bp"],result["warning"]),(5,-3.,False))
        self.assertTrue(shadow._flight(dict(row,credit_yield_pct=2.0301), first)["warning"])
        self.assertTrue(shadow._flight(dict(row,up_count=4,down_count=0), first)["warning"])

    def test_gate_replay_isolated_and_first_display_locked(self):
        report, gate = self.report, self.gate
        watched = [Path(report["features_path"]), *Path(report["raw_dir"]).glob("*.csv")]
        def fingerprint():
            return {p.name: sha256(p.read_bytes()).hexdigest() for p in watched}
        before = fingerprint()
        with TemporaryDirectory() as tmp, patch("creditbond_ai.dm_api.fetch_bond_yield_curve_data",
                                                side_effect=AssertionError("offline")) as fetch:
            with self.assertRaisesRegex(ValueError, "raw"):
                shadow.run_selective_shadow(report,report["raw_dir"],gate=gate,fetch_ncd=False)
            result = shadow.run_selective_shadow(report,tmp,gate=gate,fetch_ncd=False)
            self.assertEqual((result["status"],result["mode"],len(result["rows"])),("ok","replay",4))
            self.assertEqual(result["ncd_status"],"missing_fallback")
            for r in result["rows"]:
                self.assertEqual(len(r["curve_receipts"]),13)
                self.assertEqual(r["selected"],r["pure_curve_control"])
                self.assertEqual(r["input_hashes"]["features_sha256"],before["features.csv"])
            with patch.object(shadow,"load_ncd",side_effect=AssertionError("locked")):
                rerun = shadow.run_selective_shadow(report,tmp,gate=gate)
            self.assertTrue(rerun["rerun"])
            self.assertEqual(result["rows"],rerun["rows"])
            self.assertFalse((Path(tmp)/"selective_shadow/ledger").exists())
            self.assertTrue((Path(tmp)/"selective_shadow/replay/raw_sidecar/LOCAL_CURVE_NCD_AAA_1Y.csv").exists())
            fetch.assert_not_called()
        self.assertEqual(fingerprint(),before)

    def test_curve_seed_hash_failure_creates_no_signal(self):
        with TemporaryDirectory() as tmp, patch.object(shadow,"HISTORY_SHA256","invalid"):
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                shadow.run_selective_shadow(self.report,tmp,gate=self.gate,fetch_ncd=False)
            self.assertFalse((Path(tmp)/"selective_shadow/replay/ledger/selective_shadow.sqlite").exists())

    def test_wrong_ncd_date_falls_back_and_changed_core_input_stops_sidecar(self):
        report, gate = self.report, self.gate
        metadata = dict(valuation_date="2026-11-26", ncd_status="verified",first_seen_time="2026-11-27T18:00:00+08:00",
                        raw_sha256="test",reason="")
        with TemporaryDirectory() as tmp, patch.object(shadow,"load_ncd",return_value=(self.ncd.set_axis(
                pd.to_datetime(self.ncd.index)), metadata)):
            result = shadow.run_selective_shadow(report,tmp,gate=gate,fetch_ncd=False)
            self.assertEqual(result["ncd_status"],"missing_fallback")
            self.assertTrue(all(r["primary"]==r["pure_curve_control"] for r in result["rows"]))
            with self.assertRaises(ValueError):
                shadow.run_selective_shadow(dict(report,features_sha256="wrong"),tmp,gate=gate,fetch_ncd=False)

    def test_forward_first_slot_survives_a_later_calendar_day_rerun(self):
        report, gate = self.report, self.gate
        with TemporaryDirectory() as tmp, patch.object(shadow, "_now_bj") as clock:
            clock.return_value = pd.Timestamp("2026-11-30T16:02:00+08:00")
            initial = shadow.run_selective_shadow(report,tmp,gate=gate,fetch_ncd=False)
            self.assertEqual(initial["mode"],"forward")
            self.assertFalse(initial["rerun"])
            self.assertEqual(initial["statistics"]["primary"]["n"],0)
            self.assertTrue((Path(tmp)/"selective_shadow/ledger/selective_shadow.sqlite").is_file())
            clock.return_value = pd.Timestamp("2026-12-01T08:00:00+08:00")
            with patch.object(shadow, "load_ncd", side_effect=AssertionError("locked")):
                repeat = shadow.run_selective_shadow(report,tmp,gate=gate,fetch_ncd=False)
            self.assertEqual((repeat["mode"],repeat["rerun"]),("forward",True))
            self.assertEqual(repeat["rows"],initial["rows"])
            self.assertFalse((Path(tmp)/"selective_shadow/replay").exists())


if __name__ == "__main__":
    unittest.main()
