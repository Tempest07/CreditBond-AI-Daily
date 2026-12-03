from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))

from creditbond_ai.daily import fetch_dm_raw_incremental
from creditbond_ai.dm_api import curve_data_to_edb_like_raw
from creditbond_ai.observation_ledger import load_observation_versions


class BatchRevisionTest(unittest.TestCase):
    day = "2026-12-01"
    releases = ("2026-12-01 17:00:00", "2026-12-01 17:10:00", "2026-12-01 17:20:00")

    def check_batch(self, source, rows):
        config = pd.DataFrame([dict(indicator_id="sample", alias="sample", source=source,
                                    curve_name="sample", curve_term=3)])
        expected = {(1.1, self.releases[0]), (1.15, self.releases[0]),
                    (1.2, self.releases[1]), (1.2, self.releases[2])}
        for reverse in (False, True):
            with self.subTest(source=source, reverse=reverse):
                temp = self.enterContext(tempfile.TemporaryDirectory())
                batch = rows[::-1] if reverse else rows
                raw = Path(temp) / "raw"
                ledger = Path(temp) / "observations.sqlite"
                with patch("creditbond_ai.dm_api.create_dm_client") as make_client:
                    make_client.return_value.post_data.return_value = {"records": batch}
                    result = fetch_dm_raw_incremental(config, raw, self.day, self.day,
                                                      observation_ledger_path=ledger)
                # The response contains one exact duplicate and two rows differing
                # only in supplier metadata. Only the former disappears at fetch.
                self.assertEqual(result[0]["new_rows"], 5)
                versions = load_observation_versions(ledger)
                self.assertEqual(len(versions), 4)
                self.assertEqual(set(zip(versions.data_value, versions.publish_time)), expected)
                self.assertEqual(versions.payload_sha256.nunique(), 4)
                self.assertEqual(set(versions.source_kind), {source})
                snapshot = pd.read_csv(raw / "sample.csv")
                self.assertEqual(len(snapshot), 1)
                self.assertEqual(snapshot.loc[0, "data_value"], 1.2)
                self.assertEqual(snapshot.loc[0, "publish_time"], self.releases[-1])

    def test_edb_revisions_reach_ledger(self):
        rows = [dict(indicator_id="sample", data_date=self.day, data_value=value, publish_time=release)
                for value, release in zip((1.1, 1.2, 1.2), self.releases)]
        self.check_batch("edb", [*rows, rows[0].copy(), dict(rows[0], data_value=1.15),
                                 dict(rows[0], note={"labels": ["updated source note"]})])

    def test_curve_revisions_reach_ledger(self):
        rows = [dict(curveChName="sample", curveTerm=3, curveType=1, valuationDate=self.day,
                     curveYield=value, publishTime=release)
                for value, release in zip((1.1, 1.2, 1.2), self.releases)]
        self.check_batch("curve_func", [*rows, rows[0].copy(), dict(rows[0], curveYield=1.15),
                                        dict(rows[0], note={"labels": ["updated source note"]})])

    def test_curve_release_fallback_only_for_missing_timestamps(self):
        rows = pd.DataFrame({"curve_term": [3] * 3, "valuation_date": [self.day] * 3,
                             "yield": [1.1] * 3, "publish_time": [None, "", "2026-12-01T09:00:00Z"]})
        raw = curve_data_to_edb_like_raw(rows, "sample", "sample", 3)
        self.assertEqual(list(raw.publish_time), ["2026-12-02", "2026-12-02", self.releases[0]])


if __name__ == "__main__":
    unittest.main()
