import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import unittest
from copy import deepcopy

import pandas as pd

ROOT=Path(__file__).absolute().parents[1]
sys.path.insert(0,str(ROOT))
from creditbond_ai.paired_delivery import (
    TARGETS, EDITION_IDENTITIES, PREVIOUS_CLOSE_SPEC, _encode, _hash, confirm_delivery, mature_at_close,
    matured_summary, prepare_delivery, recover_delivery,
)
from creditbond_ai.forecast_groups import FORMULA_RESIDUAL, groups_for_edition


class SentComparisonTest(unittest.TestCase):
    def setUp(self):
        directory=tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out=Path(directory.name)
        self.processed=self.out/"processed"
        self.processed.mkdir()
        self.csv=self.processed/"dm_features_latest.csv"
        self.gate_path=self.processed/"previous_close_live_gate.json"
        self.rows=[{"date":"2026-11-16",**dict.fromkeys(TARGETS.values(),2.0)}]
        self.set_market()
        self.artifacts=[]
        for ed in EDITION_IDENTITIES:
            directory=self.out/("reports_"+ed)
            directory.mkdir()
            groups={}
            for name in groups_for_edition(ed):
                recent=name=="recent_fit"
                probs=({"看空":.6,"看多":.2,"震荡":.2} if recent else {"看空":.2,"看多":.3,"震荡":.5})
                groups[name]={"tenors":{t:dict(target_col=c,theta_bp=5.,probabilities=probs,
                                                direction="收益率上行" if recent else "收益率下行") for t,c in TARGETS.items()}}
            report=dict(feature_spec_version=PREVIOUS_CLOSE_SPEC,features_sha256=self.gate["features_sha256"],
                        model_edition={"key":ed},signal_date="2026-11-17",valuation_date="2026-11-16",
                        data_end="2026-11-16",evaluation_end_date="2026-11-23",forecast_groups=groups)
            paths={"key":ed,**{ext:directory/("report."+ext) for ext in ["json","pdf","html"]}}
            paths["json"].write_text(json.dumps(report,ensure_ascii=False),encoding="utf8")
            paths["pdf"].write_bytes(ed.encode())
            paths["html"].write_text(ed,encoding="utf8")
            self.artifacts.append(paths)

    def set_market(self):
        pd.DataFrame(self.rows).to_csv(self.csv,index=False)
        self.gate=dict(passed=True,observation_store_compared=True,feature_spec_version=PREVIOUS_CLOSE_SPEC,
                       features_sha256=hashlib.sha256(self.csv.read_bytes()).hexdigest(),
                       valuation_date=self.rows[-1]["date"],window_start=self.rows[0]["date"],
                       raw_curve_sha256={"mock":"evidence"},source_cutoff_bj="2026-11-23T20:10:00+08:00")
        self.gate_path.write_text(json.dumps(self.gate),encoding="utf8")

    def test_pending_confirmed_settled_and_preserved(self):
        old=self.out/"reports_multi_model"/PREVIOUS_CLOSE_SPEC/"daily_signal_reflection_ledger.csv"
        old.parent.mkdir()
        old.write_bytes(b"previous baseline history")
        snap=prepare_delivery(self.out,self.artifacts)
        self.assertEqual(len(snap["predictions"]),20)
        self.assertEqual(snap,json.loads((self.processed/"paired_delivery_prepared.json").read_text(encoding="utf8")))
        self.assertEqual(matured_summary(self.out,"2026-11-17",self.csv)["settled_deliveries"],0)
        self.assertFalse((old.parent/"paired_h5").exists())
        receipt=confirm_delivery(self.out,snap,"provider-issued-id")
        self.assertEqual(confirm_delivery(self.out,snap,"provider-issued-id"),receipt)
        with self.assertRaises(ValueError):
            confirm_delivery(self.out,{**snap,"features_sha256":"changed"},"provider-issued-id")
        self.rows.append({"date":"2026-11-20",**dict.fromkeys(TARGETS.values(),4.)})
        self.set_market()
        pending=matured_summary(self.out,"2026-11-23",self.csv)
        self.assertEqual((pending["settled_deliveries"],pending["pending_deliveries"]),(0,1))
        # A later revision of the start never substitutes for the value in the accepted report.
        self.rows[0][TARGETS["3年"]]=2.9
        self.rows.append({"date":"2026-11-23",**dict(zip(TARGETS.values(),[1.9137,2.05,2.,2.1]))})
        self.set_market()
        result=matured_summary(self.out,"2026-11-24",self.csv,live_gate=self.gate)
        self.assertEqual((result["settled_deliveries"],result["pending_deliveries"],len(result["latest"])),(1,0,1))
        for ed,s in result["editions"].items():
            self.assertEqual((s["baseline"]["direction_n"],s["baseline"]["direction_hits"]),(3,1))
            self.assertEqual((s["recent_fit"]["direction_n"],s["recent_fit"]["direction_hits"]),(3,2))
            self.assertEqual((s["baseline"]["class_n"],s["baseline"]["class_hits"]),(4,2))
            self.assertEqual((s["recent_fit"]["class_n"],s["recent_fit"]["class_hits"]),(4,1))
            self.assertEqual((s["baseline"]["large_direction_hits"],s["baseline"]["large_n"]),(1,2))
            self.assertAlmostEqual(s["baseline"]["brier"],(.04+.49+.25 + 2*(.04+.09+.25)+.64+.09+.25)/4)
        self.assertAlmostEqual(result["editions"]["multi_model"][FORMULA_RESIDUAL]["direction_accuracy"],1/3)
        self.assertEqual(result["comparable_editions"],result["editions"])
        self.assertNotIn(FORMULA_RESIDUAL,result["editions"]["single_model_multi_seed"])
        term=next(row for row in result["latest"][0]["rows"] if row["tenor"]=="3年")
        self.assertEqual((term["start_yield_pct"],term["actual_bp"]),(2.,-8.63))
        self.rows[-1][TARGETS["3年"]]=7.
        self.rows.append({"date":"2026-11-24",**dict.fromkeys(TARGETS.values(),8.)})
        self.set_market()
        later=matured_summary(self.out,"2026-11-25",self.csv)
        self.assertEqual(later["editions"],result["editions"])
        self.assertEqual(later["latest"],[])
        self.assertEqual(later["latest_issues"],result["latest_issues"])
        self.assertEqual(old.read_bytes(),b"previous baseline history")

    def test_duplicate_real_sends_keep_separate_message_ids_and_tie_rule(self):
        report=self.artifacts[0]["json"]
        obj=json.loads(report.read_text(encoding="utf8"))
        row=obj["forecast_groups"]["recent_fit"]["tenors"]["20年"]
        row.update(probabilities={"看空":.3,"看多":.3,"震荡":.4},direction="收益率上行")
        report.write_text(json.dumps(obj),encoding="utf8")
        snap=prepare_delivery(self.out,self.artifacts)
        for key in ["provider-1","provider-2"]:
            confirm_delivery(self.out,snap,key)
        self.rows.append({"date":"2026-11-23",**dict.fromkeys(TARGETS.values(),1.99)})
        self.set_market()
        out=matured_summary(self.out,"2026-11-24",self.csv)
        self.assertEqual(out["settled_deliveries"],2)
        self.assertEqual(out["editions"]["multi_model"]["baseline"]["direction_n"],8)
        self.assertEqual(len(out["latest_issues"]["multi_model"]),2)

    def test_mixed_legacy_and_three_group_receipts_settle_at_exact_close(self):
        new = prepare_delivery(self.out,self.artifacts)
        old = deepcopy(new)
        old["predictions"] = [r for r in old["predictions"] if r["group"] != FORMULA_RESIDUAL]
        del old["prepared_sha256"]
        old["prepared_sha256"] = _hash(_encode(old))
        confirm_delivery(self.out, old, "legacy")
        confirm_delivery(self.out, new, "triple")
        def close(day, prices):
            gate = dict(self.gate, valuation_date=day, settlement_source_sha256="a"*64)
            del gate["features_sha256"]
            frame = pd.DataFrame([prices], index=[pd.Timestamp(day)], columns=list(TARGETS.values()))
            return mature_at_close(self.out, day, frame, gate)
        before = close("2026-11-20", [3,3,3,3])
        self.assertEqual((before["pending_deliveries"],before["settled_deliveries"]),(2,0))
        got = close("2026-11-23", [2,2,2,2.1])
        self.assertEqual((got["pending_deliveries"],got["settled_deliveries"]),(0,2))
        multi = got["editions"]["multi_model"]
        self.assertEqual([multi[g]["direction_n"] for g in groups_for_edition("multi_model")],[2,2,1])
        self.assertEqual([multi[g]["direction_hits"] for g in groups_for_edition("multi_model")],[0,2,0])
        comparable = got["comparable_editions"]["multi_model"]
        self.assertEqual([comparable[g]["direction_n"] for g in groups_for_edition("multi_model")],[1,1,1])
        self.assertEqual([comparable[g]["direction_accuracy"] for g in groups_for_edition("multi_model")],[0,1,0])
        single = got["editions"]["single_model_multi_seed"]
        self.assertEqual(single,got["comparable_editions"]["single_model_multi_seed"])
        self.assertEqual(single["baseline"]["direction_n"],2)
        records = got["latest_issues"]["multi_model"]
        self.assertEqual([r["message_id"] for r in records],["legacy","triple"])
        self.assertNotIn(FORMULA_RESIDUAL,records[0]["groups"])
        self.assertEqual(got["latest"][0]["settlement_source_sha256"],"a"*64)
        self.assertNotIn("features_sha256",got["latest"][0])
        # A revised quote and the next morning must preserve the already-recorded endpoint and scores.
        self.assertEqual(got,close("2026-11-23", [1,1,1,1]))
        self.rows.append({"date":"2026-11-23",**dict.fromkeys(TARGETS.values(),1)})
        self.set_market()
        self.assertEqual(got,matured_summary(self.out,"2026-11-24",self.csv))

    def test_all_ties_are_not_zero_percent(self):
        snap=prepare_delivery(self.out,self.artifacts)
        confirm_delivery(self.out,snap,"test")
        self.rows.append({"date":"2026-11-23",**dict.fromkeys(TARGETS.values(),2)})
        self.set_market()
        score=matured_summary(self.out,"2026-11-24",self.csv)["editions"]["multi_model"][FORMULA_RESIDUAL]
        self.assertEqual((score["direction_n"],score["direction_accuracy"],score["class_n"]),(0,None,4))

    def test_new_send_requires_third_group_only_in_multi(self):
        multi,single = (json.loads(a["json"].read_bytes()) for a in self.artifacts)
        single["forecast_groups"][FORMULA_RESIDUAL] = multi["forecast_groups"][FORMULA_RESIDUAL]
        self.artifacts[1]["json"].write_text(json.dumps(single),encoding="utf8")
        with self.assertRaisesRegex(ValueError,"单模型多种子版"):
            prepare_delivery(self.out,self.artifacts)
        del single["forecast_groups"][FORMULA_RESIDUAL]
        self.artifacts[1]["json"].write_text(json.dumps(single),encoding="utf8")
        del multi["forecast_groups"][FORMULA_RESIDUAL]
        self.artifacts[0]["json"].write_text(json.dumps(multi),encoding="utf8")
        with self.assertRaisesRegex(ValueError,"公式估计"):
            prepare_delivery(self.out,self.artifacts)

    def test_missing_exact_end_stays_pending_and_wrong_inputs_fail(self):
        with self.assertRaises(ValueError):
            prepare_delivery(self.out,self.artifacts[1:])
        snap=prepare_delivery(self.out,self.artifacts)
        with self.assertRaises(ValueError):
            confirm_delivery(self.out,snap,"")
        confirm_delivery(self.out,snap,"one")
        self.rows.append({"date":"2026-11-24",**dict.fromkeys(TARGETS.values(),1.99)})
        self.set_market()
        out=matured_summary(self.out,"2026-11-25",self.csv)
        self.assertEqual((out["pending_deliveries"],out["settled_deliveries"]),(1,0))
        self.csv.write_text(self.csv.read_text(encoding="utf8")+"\n",encoding="utf8")
        with self.assertRaisesRegex(ValueError,"实收门禁"):
            matured_summary(self.out,"2026-11-25",self.csv)

    def test_invalid_rating_or_conflicting_threshold_fails_before_delivery(self):
        path=self.artifacts[-1]["json"]
        clean=json.loads(path.read_text(encoding="utf8"))
        for key,value in [("target_col","中债中短期票据到期收益率(AAA):20年"),("theta_bp",6.),("direction","收益率下行")]:
            obj=json.loads(json.dumps(clean))
            obj["forecast_groups"]["recent_fit"]["tenors"]["20年"][key]=value
            path.write_text(json.dumps(obj),encoding="utf8")
            with self.subTest(key=key),self.assertRaises(ValueError):
                prepare_delivery(self.out,self.artifacts)
        self.assertFalse((self.out/"reports_multi_model"/PREVIOUS_CLOSE_SPEC/"paired_h5").exists())

    def test_concurrent_acceptance_and_scoring_preserve_one_original(self):
        snap=prepare_delivery(self.out,self.artifacts)
        accepted=dict(id="provider-stable",status=200,signal_date="2026-11-17",accepted_at="2026-11-17T07:57:12+08:00",
                      payload_sha256="a"*64,pdf_sha256=[r["pdf"] for r in snap["artifacts"].values()])
        def write(_):
            return confirm_delivery(self.out,snap,accepted["id"],provider_receipt=accepted)
        with ThreadPoolExecutor(max_workers=6) as pool:
            saved=list(pool.map(write,range(12)))
        self.assertTrue(all(record==saved[0] for record in saved))
        self.assertEqual(saved[0]["acceptance"],accepted)
        self.assertEqual(len(list((self.out/"reports_multi_model"/PREVIOUS_CLOSE_SPEC/"paired_h5"/"deliveries").glob("*.json"))),1)
        with self.assertRaisesRegex(ValueError,"邮件正文或附件"):
            confirm_delivery(self.out,snap,accepted["id"],provider_receipt={**accepted,"payload_sha256":"b"*64})
        for k,v in [("pdf_sha256",["c"*64,"d"*64]),("id","stale-id"),("status",503),
                    ("signal_date","2026-11-16"),("accepted_at","2026-11-18T00:00:00+08:00")]:
            with self.subTest(field=k),self.assertRaises(ValueError):
                confirm_delivery(self.out,snap,accepted["id"],provider_receipt={**accepted,k:v})
        self.rows.append({"date":"2026-11-23",**dict.fromkeys(TARGETS.values(),2.1)})
        self.set_market()
        with ThreadPoolExecutor(max_workers=6) as pool:
            results=list(pool.map(lambda _:matured_summary(self.out,"2026-11-24",self.csv),range(12)))
        self.assertTrue(all(result==results[0] for result in results))
        self.assertEqual(results[0]["settled_deliveries"],1)
        folder=self.out/"reports_multi_model"/PREVIOUS_CLOSE_SPEC/"paired_h5"/"settlements"
        file,=list(folder.glob("*.json"))
        result=json.loads(file.read_text(encoding="utf8"))
        result["rows"].pop()
        file.write_text(json.dumps(result),encoding="utf8")
        with self.assertRaisesRegex(ValueError,"到期复盘"):
            matured_summary(self.out,"2026-11-24",self.csv)

    def test_recover_after_provider_accepts_before_journal_write(self):
        import base64
        from datetime import datetime, timedelta, timezone
        from unittest.mock import patch
        from send_daily_report_resend import write_acceptance

        snap=prepare_delivery(self.out,self.artifacts[:1])
        attachments=[{"filename":item["key"]+".pdf","content":base64.b64encode(item["pdf"].read_bytes()).decode("ascii")}
                     for item in self.artifacts[:1]]
        receipt_path=self.processed/"paired_provider_offline_fixture.json"
        provider_reply={"status":200,"response":{"id":"fixture-accepted"}}
        payload={"tags":[{"name":"report_date","value":"2026_11_17"}],"attachments":attachments}
        with patch("send_daily_report_resend.datetime") as clock:
            clock.now.return_value=datetime(2026,11,17,12,0,tzinfo=timezone(timedelta(hours=8)))
            write_acceptance(receipt_path,provider_reply,payload)
        prepared=self.processed/"paired_delivery_prepared.json"
        dest=self.out/"restored_cache"
        receipt=recover_delivery(dest,prepared,receipt_path)
        self.assertEqual(receipt["snapshot"],snap)
        self.assertEqual(receipt["acceptance"]["edition_keys"],["multi_model"])
        self.assertEqual(receipt["message_id"],"fixture-accepted")
        self.assertEqual(recover_delivery(dest,prepared,receipt_path),receipt)
        bad=json.loads(receipt_path.read_text(encoding="utf8"))
        bad["pdf_sha256"][0]="0"*64
        receipt_path.write_text(json.dumps(bad),encoding="utf8")
        with self.assertRaisesRegex(ValueError,"附件"):
            recover_delivery(dest,prepared,receipt_path)
        changed=json.loads(prepared.read_text(encoding="utf8"))
        changed["predictions"][0]["theta_bp"]+=1.
        prepared.write_text(json.dumps(changed),encoding="utf8")
        with self.assertRaisesRegex(ValueError,"实发快照"):
            recover_delivery(dest,prepared,receipt_path)

    def test_new_multi_only_issue_contributes_no_single_model_samples(self):
        paired = prepare_delivery(self.out, self.artifacts)
        confirm_delivery(self.out, paired, "archived-paired")
        current = prepare_delivery(self.out, self.artifacts[:1])
        self.assertEqual(current["edition_keys"], ["multi_model"])
        self.assertEqual(len(current["predictions"]), 12)
        proof = dict(id="multi-only", status=200, signal_date="2026-11-17",
                     accepted_at="2026-11-17T08:00:00+08:00", payload_sha256="a"*64,
                     pdf_sha256=[current["artifacts"]["multi_model"]["pdf"]], edition_keys=["multi_model"])
        for broken in (None, {k:v for k,v in proof.items() if k != "edition_keys"}, proof | {"pdf_sha256": []}):
            with self.subTest(proof=broken), self.assertRaises(ValueError):
                confirm_delivery(self.out, current, proof["id"], provider_receipt=broken)
        confirm_delivery(self.out, current, proof["id"], provider_receipt=proof)
        self.rows.append({"date":"2026-11-23", **dict.fromkeys(TARGETS.values(), 2.1)})
        self.set_market()
        stats = matured_summary(self.out, "2026-11-24", self.csv)
        self.assertEqual(stats["settled_deliveries"], 2)
        self.assertEqual(stats["editions"]["multi_model"]["baseline"]["direction_n"], 8)
        self.assertEqual(stats["editions"]["single_model_multi_seed"]["baseline"]["direction_n"], 4)
        self.assertEqual(stats["editions"], stats["comparable_editions"])
        self.assertEqual([r["message_id"] for r in stats["issues"]["single_model_multi_seed"]], ["archived-paired"])


if __name__=="__main__":
    unittest.main()
