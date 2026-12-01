import base64
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0,str(Path(__file__).absolute().parents[1]))
from creditbond_ai.dm_api import EDB_DATA_PATH
from creditbond_ai.macro_receipts import import_verified_receipts
from creditbond_ai.observation_ledger import _payload_hash, load_observation_versions, record_observations
from capture_current_macros import capture, MACRO_IDS


class VerifiedReceipts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.config = Path(self.temp.name)
        self.store = self.config / "versions.sqlite"
        self.frame = pd.DataFrame([dict(indicator_id="pmi",data_date="2020-11-30",data_value=49.4,
                                        publish_time="2020-11-30 09:30:00")])
        row = dict(indicatorId="pmi", dataDate="2020-11-30", dataValue=49.4,
                   publishTime="2020-11-30 09:30:00", basicIndicatorUnit="%")
        body = json.dumps([row,dict(row,dataDate="2020-10-31",dataValue=49.3)]).encode()
        digest = lambda b: hashlib.sha256(b).hexdigest()
        receipt = json.dumps(dict(endpoint=EDB_DATA_PATH,sha256=digest(body),
                                  request=dict(indicatorId="pmi",startDate="2020-10-01",endDate="2020-11-30"),
                                  request_started_bj="2020-11-30T23:14:04+08:00",
                                  local_received_bj="2020-11-30T23:14:09.906801+08:00")).encode()
        pin = dict(data_date="2020-11-30",indicator_id="pmi",alias="PMI",unit="%",
                   body_sha256=digest(body),receipt_sha256=digest(receipt),
                   payload_sha256=_payload_hash("pmi","2020-11-30",49.4,"2020-11-30 09:30:00"))
        (self.config/"verified_edb_receipts.json").write_text(json.dumps([pin]),encoding="utf8")
        self.bundle = {digest(receipt):dict(body=base64.b64encode(body).decode(),
                                             receipt=base64.b64encode(receipt).decode())}

    def ingest(self, valuation="2020-12-01"):
        return import_verified_receipts(self.store,valuation,bundle=self.bundle,config=self.config)

    def test_dates_duplicates_and_later_revision(self):
        self.assertEqual(self.ingest("2020-11-27"),[])
        self.assertFalse(self.store.exists())
        record_observations(self.frame,self.store,"edb","2020-12-02 08:00:00","prospective")
        record_observations(self.frame.assign(data_value=49.6),self.store,"edb","2020-12-03 09:00:00","prospective")
        self.ingest()
        self.ingest()
        out = load_observation_versions(self.store).set_index("data_value")
        self.assertEqual(len(out),2)
        self.assertEqual(set(out.data_date),{"2020-11-30"})
        self.assertEqual(out.at[49.4,"first_seen_time"],"2020-11-30 23:14:09.906801")
        self.assertEqual(out.at[49.4,"last_seen_time"],"2020-12-02 08:00:00")
        self.assertEqual(out.at[49.6,"first_seen_time"],"2020-12-03 09:00:00")
        self.assertIn(out.at[49.4,"retained_receipt_sha256"],self.bundle)

    def test_bootstrap_cannot_claim_earlier_verified_time(self):
        record_observations(self.frame,self.store,"edb","2020-11-30 10:00:00","bootstrap_assumed")
        self.ingest()
        row = load_observation_versions(self.store).iloc[0]
        self.assertEqual(row.observation_state,"prospective")
        self.assertEqual(row.first_seen_time,"2020-11-30 23:14:09.906801")

    def test_genuine_earlier_live_observation_retained(self):
        record_observations(self.frame,self.store,"edb","2020-11-30 11:15:00","prospective")
        self.ingest()
        row = load_observation_versions(self.store).iloc[0]
        self.assertEqual(row.first_seen_time,"2020-11-30 11:15:00")
        self.assertEqual(row.last_seen_time,"2020-11-30 23:14:09.906801")

    def test_tampering_fails_before_any_write(self):
        next(iter(self.bundle.values()))["body"] = base64.b64encode(b"[]").decode()
        with self.assertRaisesRegex(ValueError,"字节"):
            self.ingest()
        self.assertFalse(self.store.exists())

    def test_current_day_capture_stamps_real_clock_and_preserves_previous_receipts(self):
        self.ingest()
        now = pd.Timestamp("2020-12-01 14:16:07",tz="Asia/Shanghai")
        def fetch(indicator_id,start_date,end_date,**kwargs):
            self.assertEqual(end_date,"2020-12-01")
            return pd.DataFrame([dict(indicatorId=indicator_id,dataDate=end_date,dataValue=17.3,
                                      publishTime="2020-12-01 10:30:00")])
        captures = capture(self.store,"2020-12-01",fetch=fetch,clock=lambda:now)
        self.assertEqual({r["indicator_id"] for r in captures},set(MACRO_IDS))
        versions = load_observation_versions(self.store)
        self.assertEqual(len(versions),8)
        self.assertTrue(versions.loc[versions.data_date.eq("2020-12-01"),"first_seen_time"].eq("2020-12-01 14:16:07").all())


if __name__ == "__main__":
    unittest.main()
