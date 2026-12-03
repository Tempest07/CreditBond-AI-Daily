"""Portable golden and fail-closed tests for the frozen recent-fit forecast."""
import gzip
import hashlib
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
from creditbond_ai.model_editions import EDITION_IDENTITIES
from creditbond_ai.period_fit import build_period_fit, DATES, GOLDEN_ATOL, PROBABILITIES
from creditbond_ai.predict import predict_latest
from creditbond_ai.previous_close import PREVIOUS_CLOSE_VERSION


class RecentFitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name) / "dm_features_latest.csv"
        bundle = ROOT / "models/period_fit"
        cls.spec = json.loads((bundle / "manifest.json").read_text(encoding="utf8"))
        cls.content = gzip.decompress((bundle / "golden_features.csv.gz").read_bytes())
        assert len(cls.content.splitlines()) == 61
        cls.path.write_bytes(cls.content)
        cls.members = pd.DataFrame([
            dict(edition=EDITION_IDENTITIES[m["edition"]][0], model=m["model"],
                 target=cls.spec["tenor_contract"][m["tenor"]]["target"], **cls.spec["golden_dates"],
                 **dict(zip(PROBABILITIES, m["golden_p"])), scaled_window_sha256=m["golden_scaled"],
                 features_sha256=hashlib.sha256(cls.content).hexdigest())
            for m in cls.spec["baseline_members"]])
        cls.groups = cls._combine_baseline(cls.members)

    @staticmethod
    def _combine_baseline(members):
        return members.groupby(["edition", "target", *DATES], as_index=False)[PROBABILITIES].mean()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        torch.set_num_threads(cls.old_threads)

    def run_data(self, members=None, groups=None):
        return build_period_fit(self.path, self.members if members is None else members,
                                self.groups if groups is None else groups, root=ROOT)

    def test_december_seal_all_tenors_both_architectures(self):
        all_members, actual = self.run_data()
        self.assertEqual((len(all_members), len(actual)), (96, 8))
        n = all_members.groupby(["edition", "target", "role"]).size()
        self.assertTrue((n.xs("baseline", level="role") == 3).all())
        self.assertTrue((n.xs("recent_fit", level="role") == 9).all())
        self.assertEqual(set(all_members.nominal_year.dropna()), {2024, 2025, 2026})
        self.assertTrue(all_members.model.is_unique)
        self.assertTrue(all_members.scaled_window_sha256.str.fullmatch(r"[a-f0-9]{64}").all())
        np.testing.assert_allclose(all_members.groupby(["edition", "target"]).weight.sum(), 1, atol=1e-12, rtol=0)
        for _, row in actual.iterrows():
            self.assertEqual(row.features_sha256, self.spec["golden_window_sha256"])
            for k in DATES:
                self.assertEqual(row[k], self.spec["golden_dates"][k])
            record = next(g for g in self.spec["golden_predictions"]
                          if EDITION_IDENTITIES[g["edition"]][0] == row.edition
                          and self.spec["tenor_contract"][g["tenor"]]["target"] == row.target)
            np.testing.assert_allclose(row[PROBABILITIES].to_numpy(float), record["recent_fit"], atol=GOLDEN_ATOL, rtol=0)

    def test_other_valuation_uses_current_rows_and_same_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dm_features_latest.csv"
            # Mock the next dated input by repeating its preceding quote. No later actual
            # valuation or realized outcome is used by the portable release test.
            lines = self.content.splitlines(keepends=True)
            self.assertTrue(lines[-1].startswith(b"2026-11-30,"))
            next_row = lines[-1].replace(b"2026-11-30,", b"2026-12-01,", 1)
            path.write_bytes(b"".join(lines[:1] + lines[2:] + [next_row]))
            prior = self.members.copy()
            prior["valuation_date"], prior["signal_date"], prior["evaluation_end_date"] = "2026-12-01", "2026-12-02", "2026-12-08"
            for i, member in prior.iterrows():
                p = predict_latest(ROOT / member.model, path, device_name="cpu", inference_feature_spec_version=PREVIOUS_CLOSE_VERSION,
                                   valuation_date="2026-12-01")
                prior.loc[i, PROBABILITIES] = [p["probabilities"][k] for k in PROBABILITIES]
                prior.loc[i, "features_sha256"] = p["features_sha256"]
                prior.loc[i, "scaled_window_sha256"] = p["scaled_window_sha256"]
            parts, result = build_period_fit(path, prior, self._combine_baseline(prior), root=ROOT)
            self.assertEqual(len(parts), 96)
            self.assertEqual(set(result.features_sha256), {hashlib.sha256(path.read_bytes()).hexdigest()})
            self.assertEqual(set(result.valuation_date), {"2026-12-01"})
            baseline_gold = {m["model"]: m["golden_scaled"] for m in self.spec["baseline_members"]}
            for m in parts[parts.role=="baseline"].itertuples():
                self.assertNotEqual(baseline_gold[m.model], m.scaled_window_sha256)

    def test_daily_edition_only_opens_its_own_frozen_members(self):
        from creditbond_ai.period_fit import _asset_paths

        key = "multi_model"
        name = EDITION_IDENTITIES[key][0]
        def active_assets(root, bundle, role, member):
            self.assertEqual(member["edition"], key)
            return _asset_paths(root, bundle, role, member)

        with patch("creditbond_ai.period_fit._asset_paths", side_effect=active_assets) as opened:
            members, result = build_period_fit(
                self.path, self.members[self.members.edition == name], self.groups[self.groups.edition == name],
                root=ROOT, edition_keys=[key],
            )
        self.assertEqual((opened.call_count, len(members), len(result)), (48, 48, 4))
        gold = {self.spec["tenor_contract"][r["tenor"]]["target"]: r["recent_fit"]
                for r in self.spec["golden_predictions"] if r["edition"] == key}
        self.assertEqual(set(result.target), set(gold))
        for _, row in result.iterrows():
            np.testing.assert_allclose(row[PROBABILITIES].to_numpy(float), gold[row.target], atol=GOLDEN_ATOL, rtol=0)

    def test_clock_hash_members_and_weights_fail_closed(self):
        bad = self.members.copy()
        bad.loc[0, "features_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "标准输入哈希"):
            self.run_data(bad)
        with self.assertRaisesRegex(ValueError, "第五个交易日"):
            self.run_data(groups=self.groups.assign(evaluation_end_date="2026-12-08"))
        with self.assertRaisesRegex(ValueError, "24个成员"):
            self.run_data(pd.concat([self.members.iloc[[1]], self.members.iloc[1:]], ignore_index=True))
        bad = self.members.copy()
        bad.loc[0, "scaled_window_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "缩放窗口哈希"):
            self.run_data(bad)
        bad = self.members.copy()
        bad.loc[0, PROBABILITIES[:2]] = bad.loc[0, PROBABILITIES[:2]].to_numpy()[::-1]
        with self.assertRaisesRegex(ValueError, "成员概率"):
            self.run_data(bad)
        with self.assertRaisesRegex(ValueError, "阈值"):
            self.run_data(groups=self.groups.assign(theta_bp=0.))
        with patch("creditbond_ai.period_fit.MANIFEST_SHA256", "0"*64):
            with self.assertRaisesRegex(ValueError, "清单哈希"):
                self.run_data()

    def test_missing_member_resource_is_not_skipped(self):
        original = Path.read_bytes
        def altered(path):
            data = original(path)
            return data + b"x" if path.suffix == ".pt" and "period_fit" in path.parts else data
        with patch.object(Path, "read_bytes", altered):
            with self.assertRaisesRegex(ValueError, "资源哈希不符"):
                self.run_data()

    def test_missing_session(self):
        lines=self.content.splitlines(keepends=True)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"dm_features_latest.csv"
            path.write_bytes(b"".join(lines[:-22]+lines[-21:]))
            with self.assertRaisesRegex(ValueError,"连续60个银行间开市日"):
                build_period_fit(path,self.members,self.groups,root=ROOT)

    def test_corrupt_golden_and_missing_recent_fit_feature(self):
        original = Path.read_bytes
        with patch.object(Path, "read_bytes", lambda p: gzip.compress(b"bad") if p.name=="golden_features.csv.gz" else original(p)):
            with self.assertRaisesRegex(ValueError, "金本输入哈希"):
                self.run_data()
        lines = self.content.splitlines(keepends=True)
        col = lines[0].decode("utf-8-sig").rstrip().split(",").index("AAA+信用利差_20年")
        last = lines[-1].split(b",")
        last[col] = b"nan"
        content = b"".join(lines[:-1] + [b",".join(last)])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"dm_features_latest.csv"
            path.write_bytes(content)
            marked = self.members.assign(features_sha256=hashlib.sha256(content).hexdigest())
            with self.assertRaisesRegex(ValueError, "缺失或非有限数值"):
                build_period_fit(path, marked, self.groups, root=ROOT)


if __name__ == "__main__":
    unittest.main()
