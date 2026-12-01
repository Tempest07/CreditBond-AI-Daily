from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).absolute().parents[1]))
from creditbond_ai import accepted_archives as archive
from creditbond_ai.paired_delivery import _encode, _hash, _journal, delivery_entry


class ArchiveRecoveryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.snapshot = {"signal_date":"2026-12-01","artifacts":{"multi_model":{"pdf":"a"*64},
                        "single_model_multi_seed":{"pdf":"b"*64}}}
        self.snapshot["prepared_sha256"] = _hash(_encode(self.snapshot))
        self.provider = dict(id="local-test",status=200,signal_date="2026-12-01",
                             accepted_at="2026-12-01T21:22:00+08:00",payload_sha256="c"*64,
                             pdf_sha256=["a"*64,"b"*64])
        self.name = _hash(self.provider["id"].encode()) + ".json"
        self.entry = delivery_entry(self.snapshot,self.provider["id"],self.provider)
        self.raw = {"processed/paired_delivery_prepared.json":self.snapshot,
                    "processed/paired_provider_ab12.json":self.provider}
        self.records = self.raw | {archive.JOURNAL+"deliveries/"+self.name:self.entry}
        self.settled = dict(snapshot_sha256=self.entry["snapshot_sha256"],message_id=self.provider["id"])
        self.settled["settlement_sha256"] = _hash(_encode(self.settled))
        self.records[archive.JOURNAL+"settlements/"+self.name] = self.settled

    def zip(self, records):
        data = BytesIO()
        with ZipFile(data,"w") as dest:
            for name, item in records.items():
                dest.writestr(archive.PREFIX+name, _encode(item))
        return data.getvalue()

    def test_accepted_before_journal_write_and_cumulative_restore(self):
        archive.merge_archive(self.zip({"processed/paired_delivery_prepared.json":self.snapshot}),self.out,full=False)
        self.assertFalse(_journal(self.out).exists())
        archive.merge_archive(self.zip(self.raw),self.out,full=False)
        archive.merge_archive(self.zip(self.records),self.out,full=True)
        self.assertEqual(len(list((_journal(self.out)/"deliveries").iterdir())),1)
        self.assertEqual(json.loads((_journal(self.out)/"settlements"/self.name).read_bytes()),self.settled)

    def test_corrupt_receipt_or_settlement_rejected_before_import(self):
        for slot, replacement in [
            ("processed/paired_provider_ab12.json",self.provider|{"pdf_sha256":["0"*64,"1"*64]}),
            (archive.JOURNAL+"deliveries/"+self.name,self.entry|{"snapshot_sha256":"0"*64}),
            (archive.JOURNAL+"settlements/"+self.name,self.settled|{"message_id":"other"})]:
            with self.subTest(slot=slot), self.assertRaises(ValueError):
                archive.merge_archive(self.zip(self.records|{slot:replacement}),self.out,full=True)
            self.assertFalse(_journal(self.out).exists())

    def test_only_trusted_run_restores_and_suppresses_second_send(self):
        blob = self.zip(self.records)
        meta = dict(name=archive.FULL,created_at="2026-12-01T13:22:40Z",expired=False,id=9,
                    digest="sha256:"+_hash(blob),workflow_run=dict(id=7,head_repository_id=4,repository_id=4,head_branch="main"))
        fake = meta | {"workflow_run":dict(id=6,head_repository_id=4,repository_id=4,head_branch="main")}
        def request(repo,path):
            if path.endswith("/zip"):
                self.assertEqual(path,"actions/artifacts/9/zip")
                return blob
            values = {"actions/workflows/daily-creditbond-ai.yml":{"id":88},
                      "actions/artifacts?per_page=100&page=1":{"artifacts":[fake,meta]},
                      "actions/runs/6":{"workflow_id":88,"event":"pull_request_target"},
                      "actions/runs/7":{"workflow_id":88,"event":"schedule"}}
            return _encode(values[path])
        with (patch.object(archive,"FIRST_FILE",self.name),
              patch.object(archive,"FIRST_PREPARED",self.snapshot["prepared_sha256"])):
            self.assertTrue(archive.restore("local/test",self.out,"2026-12-01",request))
            self.assertFalse(archive.restore("local/test",self.out,"2026-12-02",request))
            meta["digest"] = "wrong"
            with self.assertRaisesRegex(ValueError,"摘要"):
                archive.restore("local/test",self.out,"2026-12-02",request)


if __name__ == "__main__":
    unittest.main()
