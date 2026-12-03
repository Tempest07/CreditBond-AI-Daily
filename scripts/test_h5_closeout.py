"""Close-only integration tests using the canonical DM curve-function response fields."""
from datetime import datetime
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from creditbond_ai import closeout
from creditbond_ai.accepted_archives import _check_settlement
from creditbond_ai.forecast_groups import FORMULA_RESIDUAL, groups_for_edition
from creditbond_ai.model_editions import EDITION_IDENTITIES
from creditbond_ai.observation_ledger import load_observation_versions
from creditbond_ai.paired_delivery import TARGETS, _encode, _hash, _journal, confirm_delivery


def local(timestamp):
    return datetime.fromisoformat(timestamp).replace(tzinfo=closeout.BEIJING)


class H5CloseoutTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)/"daily"
        self.archive = Path(tmp.name)/"archive"
        self.queries = []
        self.quotes = {3:1.9137, 5:2.05, 10:2.0, 20:2.1}

    def accepted(self, identifier, v, d, e, *, multi_only=False):
        snap = dict(signal_date=d, valuation_date=v, evaluation_end_date=e, artifacts={},
                    predictions=[])
        if multi_only:
            snap["edition_keys"] = ["multi_model"]
        for edition in snap.get("edition_keys", EDITION_IDENTITIES):
            snap["artifacts"][edition] = {"pdf":_hash(edition.encode())}
            for group in groups_for_edition(edition):
                up = group == FORMULA_RESIDUAL
                for tenor,col in TARGETS.items():
                    snap["predictions"].append(dict(edition=edition, group=group, tenor=tenor, target_col=col,
                        theta_bp=5.0, start_yield_pct=2.0, direction="收益率上行" if up else "收益率下行",
                        probabilities={"看空":0.7 if up else 0.1, "看多":0.1 if up else 0.7, "震荡":0.2}))
        snap["prepared_sha256"] = _hash(_encode(snap))
        provider = dict(id=identifier,status=200,signal_date=d,accepted_at=d+"T08:00:00+08:00",
                        payload_sha256=_hash(identifier.encode()),pdf_sha256=[x["pdf"] for x in snap["artifacts"].values()])
        if multi_only:
            provider["edition_keys"] = snap["edition_keys"]
        confirm_delivery(self.out,snap,identifier,provider_receipt=provider)

    def dm(self, *, data_source, curve_name, curve_terms, curve_type, start_date, end_date, timeout):
        self.assertEqual(start_date,end_date)
        self.assertEqual((int(data_source),int(curve_type)),(18,1))
        terms = tuple(int(float(t)) for t in curve_terms)
        self.assertEqual(set(terms), {20} if curve_name.endswith("(AAA+)") else {3,5,10})
        self.queries.append((start_date,curve_name,terms))
        # DM sends valuationDate in milliseconds for these curves; the adapter normalizes field names.
        instant = int(local(start_date+"T00:00:00").timestamp()*1000)
        return pd.DataFrame([{"data_source":18, "curve_ch_name":curve_name.replace("+","＋"), "curve_term":str(t),
                              "curve_type":1, "valuation_date":instant, "yield":self.quotes[t]}
                             for t in terms])

    def close(self, stamp, fetch=None):
        return closeout.run(self.out,self.archive,clock=lambda:local(stamp),fetch=fetch or self.dm)

    def test_exact_close_binds_four_dm_versions_and_settlement_before_next_report(self):
        self.accepted("fixture","2026-11-16","2026-11-17","2026-11-23",multi_only=True)
        result = self.close("2026-11-23T20:00:00")
        self.assertEqual((result["valuation_date"],result["settled_deliveries"],result["pending_deliveries"]),
                         ("2026-11-23",1,0))
        observed = load_observation_versions(self.archive/"receipts/dm_observation_versions.sqlite")
        self.assertEqual((len(observed),set(observed.data_date)),(4,{"2026-11-23"}))
        self.assertEqual(set(observed.data_value),set(self.quotes.values()))
        self.assertEqual([(r["direction_hits"],r["direction_n"]) for r in
                          result["latest_issues"]["multi_model"][0]["groups"].values()],[(1,3),(1,3),(2,3)])
        self.assertEqual(result["latest_issues"]["single_model_multi_seed"], [])
        settlement, = (self.archive/"settlements").glob("*.json")
        self.assertEqual(settlement.read_bytes(),(_journal(self.out)/"settlements"/settlement.name).read_bytes())
        original = settlement.read_bytes()
        signed = json.loads(original)
        evidence = signed["settlement_source_sha256"]
        self.assertEqual(_hash(_encode(signed["settlement_source"])),evidence)
        self.assertIn(evidence,{_hash(f.read_bytes()) for f in (self.archive/"receipts").glob("*.json")})
        linked = json.loads((_journal(self.out)/"deliveries"/settlement.name).read_bytes())
        _check_settlement(signed,linked)
        for change in ({"value":2.91},{"valuation_date":"2026-11-20"}):
            with self.subTest(change=change):
                tampered = deepcopy(signed)
                curve = tampered["settlement_source"]["curves"][TARGETS["3年"]]
                curve.update(change)
                tampered["raw_curve_sha256"][curve["indicator_id"]] = _hash(_encode(curve))
                tampered["settlement_source_sha256"] = _hash(_encode(tampered["settlement_source"]))
                del tampered["settlement_sha256"]
                tampered["settlement_sha256"] = _hash(_encode(tampered))
                with self.assertRaisesRegex(ValueError,"结算收益率或估值日"):
                    _check_settlement(tampered,linked)
        self.assertEqual(json.loads((self.archive/"summary.json").read_bytes()),result)
        self.quotes[3] = 2.135
        again = self.close("2026-11-23T21:00:00")
        self.assertEqual(again["editions"],result["editions"])
        self.assertEqual(settlement.read_bytes(),original)
        self.assertIn(evidence,{_hash(f.read_bytes()) for f in (self.archive/"receipts").glob("*.json")})

    def test_incomplete_or_foreign_date_cannot_close(self):
        self.accepted("fixture","2026-11-16","2026-11-17","2026-11-23")
        def dropped(**query):
            return self.dm(**query).query("curve_term != '5'")
        def wrong_date(**query):
            frame = self.dm(**query)
            if query["curve_name"].endswith("(AAA+)"):
                frame["valuation_date"] = int(local("2026-11-20T00:00:00").timestamp()*1000)
            return frame
        def wrong_rating(**query):
            frame = self.dm(**query)
            frame["curve_ch_name"] = frame.curve_ch_name.str.replace("＋", "", regex=False)
            return frame
        for fetch in (dropped,wrong_date,wrong_rating):
            with self.subTest(fetch=fetch.__name__), self.assertRaises(ValueError):
                self.close("2026-11-23T19:00:00", fetch)
            self.assertFalse((_journal(self.out)/"settlements").exists())
            self.assertFalse((self.archive/"summary.json").exists())

    def test_morning_uses_previous_close_and_historical_catchup_uses_exact_due_day(self):
        self.accepted("first","2026-11-16","2026-11-17","2026-11-23")
        self.accepted("second","2026-11-17","2026-11-18","2026-11-24")
        before = self.close("2026-11-23T07:56:00")
        self.assertEqual({day for day,_,_ in self.queries},{"2026-11-20"})
        self.assertEqual((before["settled_deliveries"],before["pending_deliveries"]),(0,2))
        self.queries.clear()
        after = self.close("2026-11-25T20:00:00")
        self.assertEqual(sorted(day for day,_,_ in self.queries),
                         ["2026-11-23"]*2+["2026-11-24"]*2+["2026-11-25"]*2)
        self.assertEqual((after["settled_deliveries"],after["pending_deliveries"]),(2,0))
        records = [json.loads(f.read_bytes()) for f in (self.archive/"settlements").glob("*.json")]
        self.assertEqual({(r["evaluation_end_date"],r["observed_valuation_date"]) for r in records},
                         {("2026-11-23","2026-11-23"),("2026-11-24","2026-11-24")})
        self.assertTrue(all(r["observed_at_bj"].startswith("2026-11-25") for r in records))


if __name__=="__main__":
    unittest.main()
