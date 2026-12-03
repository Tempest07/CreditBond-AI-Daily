"""Check the saved training contract and the duration used by the training backtest."""
import hashlib
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).absolute().parents[1]))
from creditbond_ai.cli import build_dataset_from_args, build_parser, train_config_from_args
from creditbond_ai.data import build_windowed_dataset
from creditbond_ai.interbank_calendar import interbank_trading_days
from creditbond_ai.model import ModelConfig, build_model, model_config_dict
from creditbond_ai.predict import predict_latest
from creditbond_ai.training import TrainConfig, evaluate_and_save, save_assets
from creditbond_ai.previous_close import CURVE_IDS, MACRO_IDS, PREVIOUS_CLOSE_VERSION, build_previous_close_table


TARGETS = tuple(f"中债中短期票据到期收益率({rating}):{tenor}年" for rating, tenor in
                (("AAA", 3), ("AAA", 5), ("AAA", 10), ("AAA+", 20)))


class TrainingAssetsAndDuration(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.csv = self.out / "dm_features_latest.csv"
        days = interbank_trading_days(date(2025, 1, 2), date(2025, 12, 31))
        (self.out / "raw").mkdir()
        processed = self.out / "processed"
        processed.mkdir()
        config_path = Path(__file__).absolute().parents[1] / "configs/dm_master_indicators.csv"
        config = pd.read_csv(config_path)
        for number, row in enumerate(config[config.indicator_id.isin(CURVE_IDS)].itertuples()):
            pd.DataFrame({
                "indicator_id": row.indicator_id, "data_date": days,
                "data_value": 1.2 + (number + 1) / 20 + np.arange(len(days)) % 13 / 100,
                "curve_type": row.curve_type, "curve_term": row.curve_term,
                "curve_ch_name": row.curve_name, "basic_indicator_unit": "%",
                "first_seen_time": pd.to_datetime(days) + pd.Timedelta(hours=18),
            }).to_csv(self.out / "raw" / f"{row.indicator_id}.csv", index=False)
        events = pd.DataFrame({"indicator_id": MACRO_IDS, "data_date": "2024-12-01",
                               "available_timestamp": "2024-12-20", "data_value": np.arange(len(MACRO_IDS)) + 1})
        events.to_csv(processed / "dm_availability_ledger.csv", index=False)
        self.frame, audit = build_previous_close_table(
            self.out / "raw", config, events, str(days[0]), str(days[-1]),
            observed_by=pd.Timestamp(days[-1], tz="Asia/Shanghai") + pd.Timedelta(hours=23))
        (processed / "dm_features_canonical_audit.json").write_text(json.dumps(audit), encoding="utf8")
        self.frame.to_csv(self.csv, index=False)
        self.args = build_parser().parse_args(["train", "--data", str(self.csv), "--dm-state", str(self.out),
                                               "--target-col", TARGETS[-1]])
        self.dataset = build_dataset_from_args(self.args)
        self.model_config = ModelConfig(input_size=len(self.dataset.feature_cols), architecture="gru", hidden_size=4, num_layers=1)
        self.model = build_model(model_config_dict(self.model_config))

    def save(self, dataset, config):
        save_assets(self.model, dataset, self.out, self.model_config, config, history=[], best_f1=0.0)
        return torch.load(self.out / "model.pt", weights_only=True, map_location="cpu")

    def test_verified_checkpoint_enters_strict_prediction(self):
        ck = self.save(self.dataset, TrainConfig())
        self.assertEqual(ck["training_label_clock"], PREVIOUS_CLOSE_VERSION)
        self.assertEqual(ck["feature_spec_version"], PREVIOUS_CLOSE_VERSION)
        self.assertEqual(ck["train_config"]["duration"], 12.0)
        result = predict_latest(self.out, self.csv, device_name="cpu")
        self.assertEqual(result["features_sha256"], hashlib.sha256(self.csv.read_bytes()).hexdigest())
        self.assertEqual(result["prediction_date"], self.frame.date.iloc[-1])
        self.frame.drop(self.frame.index[-2]).to_csv(self.csv, index=False)
        with self.assertRaisesRegex(ValueError, "开市日|估值日"):
            predict_latest(self.out, self.csv, device_name="cpu")

    def test_verified_training_rejects_displaced_or_tampered_inputs(self):
        broken = self.frame.copy()
        broken.loc[20, TARGETS[-1]] += 0.002
        broken.to_csv(self.csv, index=False)
        with self.assertRaisesRegex(ValueError, "日终原值"):
            build_dataset_from_args(self.args)
        self.frame.drop(index=20).to_csv(self.csv, index=False)
        with self.assertRaisesRegex(ValueError, "开市日"):
            build_dataset_from_args(self.args)

    def test_unversioned_checkpoint_preserves_legacy_contract(self):
        unversioned = build_windowed_dataset(self.csv, TARGETS[-1], horizon=5, window=60)
        ck = self.save(unversioned, TrainConfig(duration=5.25))
        self.assertNotIn("training_label_clock", ck)
        self.assertNotIn("feature_spec_version", ck)
        self.assertEqual(ck["train_config"]["duration"], 5.25)
        result = predict_latest(self.out, self.csv, device_name="cpu")
        self.assertNotIn("features_sha256", result)

    def test_backtest_uses_target_tenor_and_cli_override(self):
        parser = build_parser()
        cases = [(target, [], value) for target, value in zip(TARGETS, (2.8, 4.5, 7.5, 12.0))]
        cases.extend([
            ("credit_aaa_10y_yield", [], 7.5), ("AAAp20Y", [], 12.0),
            ("非期限目标", [], 3.0), ("收益率:7年", [], 3.0), ("收益率:3.5年", [], 3.0),
            (TARGETS[-1], ["--duration", "3"], 3.0),
        ])
        with patch("creditbond_ai.training.predict_proba", return_value=np.array([[0., 1., 0.]])), \
             patch("creditbond_ai.training.plot_backtest"):
            for target, options, duration in cases:
                with self.subTest(target=target, options=options):
                    args = parser.parse_args(["train", "--data", str(self.csv), "--target-col", target, *options])
                    data = replace(
                        self.dataset, target_col=target, X_test=self.dataset.X_test[:1], y_test=np.array([1]),
                        dates_test=self.dataset.dates_test[:1], changes_test=np.array([-0.1])
                    )
                    metrics = evaluate_and_save(self.model, data, self.out, train_config_from_args(args), torch.device("cpu"))
                    self.assertAlmostEqual(metrics["backtest"]["total_return_proxy"], duration * 0.001)


if __name__ == "__main__":
    unittest.main()
