import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from creditbond_ai.daily_reflection import (
    PREVIOUS_CLOSE_SPEC, build_today_signal_rows, evaluate_due_signals,
    protocol_ledger_path, update_daily_reflection_journal,
)
from creditbond_ai.interbank_calendar import interbank_session_offset, previous_interbank_trading_day
from creditbond_ai.model_governance import build_multi_horizon_evaluations, update_model_governance


def make_report(signal_day="2026-10-10"):
    valuation = previous_interbank_trading_day(date.fromisoformat(signal_day))
    members = [{"ok": True, "result": {"target_col": "信用", "horizon_days": 5, "theta_yield_percentage_points": 0.03125}}
               for _ in range(3)]
    return {
        "feature_spec_version": PREVIOUS_CLOSE_SPEC, "model_edition": {"key": "multi_model"},
        "run_date": signal_day, "signal_date": signal_day, "valuation_date": valuation.isoformat(),
        "data_end": valuation.isoformat(), "evaluation_end_date": interbank_session_offset(valuation, 5).isoformat(),
        "predictions": members,
        "market_snapshot": {"tenors": [{"credit_col": "信用", "label": "3年", "latest_yield": 2.,
                                         "ensemble_prediction": {"model_count": 3, "display_prediction": "震荡",
                                                                 "probabilities": {"看空": 0.2, "看多": 0.1, "震荡": 0.7}}}]},
    }


class PreviousCloseReflectionTest(unittest.TestCase):
    def test_reports_show_issue_valuation_due_date_and_h5_threshold(self):
        from creditbond_ai.daily import _write_daily_html_dashboard, write_daily_html, write_daily_markdown

        report = make_report()
        report["features_shape"] = [100, 20]
        for member in report["predictions"]:
            member["model_dir"] = "models/gru"
            member["result"]["prediction_date"] = report["valuation_date"]
            member["result"]["probabilities"] = {"看空": 0.2, "看多": 0.1, "震荡": 0.7}
        report["model_governance"] = {"latest_multi_horizon_evaluations": [
            {"horizon_days": 5, "tenor_label": "3年", "signal_date": "2026-09-28", "valuation_date": "2026-09-24",
             "realized_date": "2026-10-09", "neutral_bp": 5.125, "realized_change_bp": 6.2,
             "predicted_model_class": "看空", "actual_direction": "看空", "model_class_hit": True},
        ]}
        with tempfile.TemporaryDirectory() as temp:
            for fn in [write_daily_html, _write_daily_html_dashboard, write_daily_markdown]:
                path = Path(temp, fn.__name__)
                fn(report, path)
                content = path.read_text(encoding="utf-8")
                for needle in ["发报日 2026-10-10", "前收盘估值日 2026-10-09", "第5个银行间交易日 2026-10-15",
                               "H5模型三类复盘", "3年 3.125 bp", "训练阈值 5.125 bp", "实际 看空", "H1启发式"]:
                    self.assertIn(needle, content, (fn.__name__, needle))

    def test_h5_uses_real_sessions_and_training_threshold_in_original_units(self):
        report = make_report()
        ledger = pd.DataFrame(build_today_signal_rows(report))
        self.assertEqual(ledger.iloc[0]["valuation_date"], "2026-10-09")
        self.assertEqual(ledger.iloc[0]["evaluation_end_date"], "2026-10-15")
        # No Saturday observation. Five later feature rows would end on Oct 16.
        features = pd.DataFrame({"date": ["2026-10-09", "2026-10-12", "2026-10-13", "2026-10-14", "2026-10-15", "2026-10-16"],
                                 "信用": [2., 2.07, 2., 2., 2.03125, 1.90]})
        self.assertEqual(evaluate_due_signals(ledger, features).iloc[0]["status"], "pending")
        evaluations = build_multi_horizon_evaluations(ledger, features).set_index("horizon_days")
        self.assertEqual(evaluations.loc[1, "status"], "pending")
        self.assertEqual(evaluations.loc[5, "realized_date"], "2026-10-15")
        self.assertEqual(evaluations.loc[5, "actual_direction"], "震荡")
        self.assertEqual(evaluations.loc[5, "neutral_bp"], 3.125)
        self.assertTrue(evaluations.loc[5, "model_class_hit"])
        missing_h5 = build_multi_horizon_evaluations(ledger, features.drop(index=4), horizons=(5,))
        self.assertEqual(missing_h5.iloc[0]["status"], "pending")

    def test_missing_or_conflicting_theta_stays_unscored(self):
        for disagreement in (None, 0.125):
            report = make_report()
            report["predictions"][2]["result"]["theta_yield_percentage_points"] = disagreement
            ledger = pd.DataFrame(build_today_signal_rows(report))
            evaluations = build_multi_horizon_evaluations(ledger, pd.DataFrame({"date": ["2026-10-09", "2026-10-10", "2026-10-15"],
                                                                                "信用": [2., 2.05, 2.05]})).set_index("horizon_days")
            self.assertEqual(evaluations.loc[1, "actual_direction"], "看空")
            self.assertEqual(evaluations.loc[5, "status"], "threshold_unavailable")

    def test_report_clock_and_h5_endpoint_must_match(self):
        for field, value in [("evaluation_end_date", "2026-10-16"), ("data_end", "2026-10-10"), ("signal_date", "2026-10-13")]:
            report = {**make_report(), field: value}
            with self.subTest(field=field), self.assertRaises(ValueError):
                build_today_signal_rows(report)

    def test_ledger_isolation_persistence_and_edition(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            signal, evaluation, governance = (root / name for name in ["signal.csv", "scores.csv", "governance.json"])
            for path in (signal, evaluation, governance):
                path.write_bytes(b"legacy")
            features = pd.DataFrame({"date": ["2026-10-09", "2026-10-10", "2026-10-15", "2026-10-16"], "信用": [2., 2.05, 2.03125, 2.3]})
            for signal_day, size in [("2026-10-10", 1), ("2026-10-16", 3), ("2026-10-19", 4)]:
                report = make_report(signal_day)
                market = features.iloc[:size]
                journal = update_daily_reflection_journal(report, market, signal)
                monitored = update_model_governance(report, market, signal, evaluation, governance)
                self.assertEqual(Path(journal["ledger_path"]), protocol_ledger_path(signal, PREVIOUS_CLOSE_SPEC))
                self.assertFalse(monitored["historical_replay"]["has_data"])
            self.assertEqual(monitored["performance"]["by_horizon"][1]["model_three_class_accuracy"], 1.)
            h5 = pd.read_csv(monitored["evaluation_ledger_path"]).query("horizon_days == 5 and status == 'evaluated'")
            self.assertEqual(h5["evaluated_on"].tolist(), ["2026-10-15"])
            for path in (signal, evaluation, governance):
                self.assertEqual(path.read_bytes(), b"legacy")
            other = {**report, "model_edition": {"key": "single_model_multi_seed"}}
            with self.assertRaisesRegex(ValueError, "model_edition"):
                update_daily_reflection_journal(other, market, signal)
            with self.assertRaises(ValueError):
                protocol_ledger_path(Path(journal["ledger_path"]), "dm-canonical-pit-v1")


if __name__ == "__main__":
    unittest.main()
