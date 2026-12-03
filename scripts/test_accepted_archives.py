from io import BytesIO
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd

sys.path.insert(0, str(Path(__file__).absolute().parents[1]))
from creditbond_ai import accepted_archives as archive
from creditbond_ai.forecast_groups import COMMON_GROUPS, FORMULA_RESIDUAL
from creditbond_ai.paired_delivery import TARGETS, _encode, _hash, _journal, _settlement, delivery_entry


class ArchiveRecoveryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.snapshot = {"signal_date":"2026-12-01", "valuation_date":"2026-11-30", "evaluation_end_date":"2026-12-07",
                         "artifacts":{"multi_model":{"pdf":"a"*64},
                        "single_model_multi_seed":{"pdf":"b"*64}}}
        self.snapshot["predictions"] = [
            dict(edition=edition, group=group, tenor=t, target_col=col, theta_bp=3.0, start_yield_pct=2.0,
                 probabilities={"看空":0.6,"看多":0.2,"震荡":0.2}, direction="收益率上行")
            for edition in self.snapshot["artifacts"] for group in COMMON_GROUPS for t,col in TARGETS.items()]
        self.snapshot["prepared_sha256"] = _hash(_encode(self.snapshot))
        self.provider = dict(id="local-test",status=200,signal_date="2026-12-01",
                             accepted_at="2026-12-01T21:22:00+08:00",payload_sha256="c"*64,
                             pdf_sha256=["a"*64,"b"*64])
        self.name = _hash(self.provider["id"].encode()) + ".json"
        self.entry = delivery_entry(self.snapshot,self.provider["id"],self.provider)
        self.raw = {"processed/paired_delivery_prepared.json":self.snapshot,
                    "processed/paired_provider_ab12.json":self.provider}
        self.records = self.raw | {archive.JOURNAL+"deliveries/"+self.name:self.entry}
        self.settled = self.score(self.entry)
        self.records[archive.JOURNAL+"settlements/"+self.name] = self.settled

    def score(self, entry, price=2.04, v="2026-12-07"):
        end = entry["snapshot"]["evaluation_end_date"]
        return _settlement(entry, pd.DataFrame([dict.fromkeys(TARGETS.values(),price)],index=[end]),
                           {"valuation_date":v,"settlement_source_sha256":"a"*64,"source_cutoff_bj":v+"T20:20:00+08:00"})

    def zip(self, records, prefix=archive.PREFIX):
        data = BytesIO()
        with ZipFile(data,"w") as dest:
            for name, item in records.items():
                dest.writestr(prefix+name, _encode(item))
        return data.getvalue()

    def test_accepted_before_journal_write_and_cumulative_restore(self):
        archive.merge_archive(self.zip({"processed/paired_delivery_prepared.json":self.snapshot}),self.out,full=False)
        self.assertFalse(_journal(self.out).exists())
        archive.merge_archive(self.zip(self.raw),self.out,full=False)
        archive.merge_archive(self.zip(self.records),self.out,full=True)
        self.assertEqual(len(list((_journal(self.out)/"deliveries").iterdir())),1)
        self.assertEqual(json.loads((_journal(self.out)/"settlements"/self.name).read_bytes()),self.settled)

    def test_single_edition_archive_requires_proof_and_complete_third_group(self):
        single = deepcopy(self.snapshot)
        single["edition_keys"] = ["multi_model"]
        del single["artifacts"]["single_model_multi_seed"]
        single["predictions"] = [r for r in single["predictions"] if r["edition"] == "multi_model"]
        single["predictions"] += [r | {"group":FORMULA_RESIDUAL}
                                  for r in single["predictions"] if r["group"] == "baseline"]
        def prepared(snapshot):
            unsigned = {k:v for k,v in snapshot.items() if k != "prepared_sha256"}
            return unsigned | {"prepared_sha256": _hash(_encode(unsigned))}
        single = prepared(single)
        accepted = self.provider | {"id": "current", "edition_keys": ["multi_model"], "pdf_sha256": ["a"*64]}
        def records(snapshot, receipt):
            return {"processed/paired_delivery_prepared.json":snapshot, "processed/paired_provider_ab12.json":receipt}
        markerless = {k:v for k,v in single.items() if k != "edition_keys"}
        for snapshot, receipt in (
                (prepared(markerless), {k:v for k,v in accepted.items() if k != "edition_keys"}),
                (prepared(single | {"predictions":single["predictions"][:-4]}), accepted),
                (single, accepted | {"pdf_sha256": self.provider["pdf_sha256"]})):
            with self.subTest(snapshot=snapshot.keys(), receipt=receipt["id"]), self.assertRaises(ValueError):
                archive.merge_archive(self.zip(records(snapshot, receipt)), self.out, full=False)
            self.assertFalse(_journal(self.out).exists())
        original = {k:v for k,v in self.records.items() if k.startswith(archive.JOURNAL)}
        archive.merge_archive(self.zip(original | records(single, accepted)), self.out, full=True)
        name = _hash(b"current") + ".json"
        entry = json.loads((_journal(self.out)/"deliveries"/name).read_bytes())
        score = self.score(entry)
        archive.merge_close_archive(self.close_zip({self.name:self.settled, name:score}), self.out)
        self.assertEqual(len(score["rows"]), 12)
        self.assertEqual(json.loads((_journal(self.out)/"settlements"/self.name).read_bytes()), self.settled)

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

    def close_zip(self, records):
        return self.zip({"summary.json":{"settled_deliveries":len(records),
                                         "valuation_date":max(r["observed_valuation_date"] for r in records.values())},
                         **{"settlements/"+name:value for name,value in records.items()}}, prefix="")

    def test_close_requires_real_send_and_preserves_first_observation(self):
        blob = self.close_zip({self.name:self.settled})
        with self.assertRaisesRegex(ValueError,"原始发件"):
            archive.merge_close_archive(blob,self.out)
        self.assertFalse(_journal(self.out).exists())
        archive.merge_archive(self.zip(self.raw),self.out,full=True)
        archive.merge_close_archive(blob,self.out)
        path = _journal(self.out)/"settlements"/self.name
        original = path.read_bytes()
        later = self.score(self.entry, v="2026-12-08")
        archive.merge_close_archive(self.close_zip({self.name:later}),self.out)
        self.assertEqual(path.read_bytes(),original)
        with self.assertRaisesRegex(ValueError,"冲突"):
            archive.merge_close_archive(self.close_zip({self.name:self.score(self.entry,2.02)}),self.out)
        with self.assertRaisesRegex(ValueError,"累计"):
            archive.merge_close_archive(self.zip({"summary.json":{"settled_deliveries":1}},prefix=""),self.out)
        bad = dict(self.settled,rows=list(self.settled["rows"]))
        bad["rows"][0] = dict(bad["rows"][0], direction_hit=False)
        del bad["settlement_sha256"]
        bad["settlement_sha256"] = _hash(_encode(bad))
        with self.assertRaisesRegex(ValueError,"预测和终点"):
            archive.merge_close_archive(self.close_zip({self.name:bad}),self.out)

    def test_restore_close_and_recovery_in_publication_order(self):
        extra = dict(self.provider,id="another-real-send")
        extra_entry = delivery_entry(self.snapshot,extra["id"],extra)
        second_name = _hash(extra["id"].encode())+".json"
        blobs = {9:self.zip(self.raw),
                 10:self.zip({"processed/paired_provider_ca12.json":extra,
                              "processed/paired_delivery_prepared.json":self.snapshot}),
                 11:self.close_zip({self.name:self.settled, second_name:self.score(extra_entry)})}
        names = [archive.FULL, archive.RECOVERY+"10", archive.CLOSE, archive.CLOSE+"-verification"]
        artifacts = [dict(name=name,created_at="2026-12-07T13:00:00Z",expired=False,id=i,
                          digest="sha256:"+_hash(blobs.get(i,b"")),workflow_run=dict(id=7,head_repository_id=4,
                          repository_id=4,head_branch="main")) for i,name in enumerate(names,9)]
        downloaded = []
        def request(repo,path):
            if path.endswith("/zip"):
                number=int(path.split("/")[-2])
                downloaded.append(number)
                return blobs[number]
            return _encode({"actions/workflows/daily-creditbond-ai.yml":{"id":88},
                            "actions/artifacts?per_page=100&page=1":{"artifacts":list(reversed(artifacts))},
                            "actions/runs/7":{"workflow_id":88,"event":"schedule"}}[path])
        with (patch.object(archive,"FIRST_FILE",self.name),
              patch.object(archive,"FIRST_PREPARED",self.snapshot["prepared_sha256"])):
            archive.restore("local/test",self.out,"2026-12-07",request)
        self.assertEqual(downloaded,[9,10,11])
        self.assertEqual(len(list((_journal(self.out)/"settlements").iterdir())),2)


if __name__ == "__main__":
    unittest.main()
