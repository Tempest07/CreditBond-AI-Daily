import hashlib
import json
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from creditbond_ai import selective_signal_store as store
from creditbond_ai.interbank_calendar import interbank_session_offset


def shift(day, n):
    return interbank_session_offset(date.fromisoformat(day), n).isoformat()


def slots(active, revision="first"):
    return [dict(tenor=t, track=track, selected=active, direction=1, start_yield_pct=2.5,
                 state="ACTION_STRONG" if active else "LOW_VOL_CARRY", threshold=revision)
            for t in ["AAA3Y","AAA5Y","AAA10Y","AAAp20Y"] for track in store.TRACKS]


class ShadowStoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.side = Path(self.tmp.name) / "selective_shadow"
        self.db = self.side / "ledger/selective_shadow.sqlite"
        self.v = "2026-12-02"
        self.d = shift(self.v,1)
        self.when = "2026-12-03T07:55:03.123456+08:00"

    def get(self, frame=None, archive=None, when=None):
        fake = patch.object(store.dm_api, "fetch_bond_yield_curve_data",return_value=frame)
        with fake as fetch:
            result = store.load_ncd(self.side,self.v,archive_dir=archive,fetch=frame is not None,
                                    clock=lambda:when or self.when)
            return *result,fetch

    def batch(self):
        return pd.DataFrame([dict(valuation_date=shift(self.v,-k),curve_term="1",curve_type=1,
                                  data_source=18,curve_ch_name=store.NCD_NAME, yield_value=1.7+k*.001)
                             for k in range(5,-1,-1)]).rename(columns={"yield_value":"yield"})

    def record(self, d, create, closes=None):
        return store.record_day(self.side,d,shift(d,-1),shift(d,4),observed_at=d+"T07:55:00+08:00",
                                closes=closes or {},make_rows=create)

    def test_sidecar_and_first_observed_dm_revision(self):
        frame = self.batch()
        series,meta,api = self.get(frame)
        kwargs = api.call_args.kwargs
        self.assertEqual([kwargs[k] for k in ("data_source","curve_type","curve_terms","curve_name")],
                         [18,1,["1"],store.NCD_NAME])
        self.assertEqual(kwargs["end_date"],self.v)
        self.assertEqual(meta["first_seen_time"],self.when)
        self.assertEqual(meta["ncd_status"],"verified")
        self.assertEqual(len(meta["observations_5d"]),6)
        self.assertEqual(series.loc[self.v],1.7)
        self.assertEqual(Path(meta["raw_path"]).parent,self.side / "raw_sidecar")
        self.assertEqual(meta["raw_sha256"],hashlib.sha256(Path(meta["raw_path"]).read_bytes()).hexdigest())
        _,repeat,_ = self.get(frame,when="2026-12-03T08:00:00+08:00")
        self.assertEqual(repeat["first_seen_time"],self.when)
        frame.loc[frame.valuation_date==self.v,"yield"] = 1.75
        revised,revised_meta,_ = self.get(frame,when="2026-12-03T08:12:00.000001+08:00")
        self.assertEqual(revised.loc[self.v],1.75)
        self.assertEqual(revised_meta["first_seen_time"],"2026-12-03T08:12:00.000001+08:00")
        old,old_meta,no_network = self.get(when=self.when)
        no_network.assert_not_called()
        self.assertEqual(old.loc[self.v],1.7)
        self.assertEqual(old_meta["first_seen_time"],self.when)
        self.assertFalse((self.side.parent/"raw").exists())

    def test_stale_wrong_node_future_publication_and_ambiguous_revision(self):
        frame = self.batch()
        wrong = frame.iloc[[-1]].copy()
        wrong["curve_ch_name"] = "另一曲线"
        _,meta,_ = self.get(pd.concat([frame.iloc[:-1],wrong]))
        self.assertEqual(meta["ncd_status"],"missing_fallback")
        self.assertIsNone(meta["valuation_date"])
        self.assertEqual(meta["missing_dates"],[self.v])
        future = frame.copy()
        future["publishTime"] = "2026-12-03T12:00:00+08:00"
        _,meta,_ = self.get(future)
        self.assertEqual(meta["ncd_status"],"missing_fallback")
        conflicting = frame.iloc[[-1]].copy()
        conflicting["yield"] += 0.2
        _,meta,_ = self.get(pd.concat([conflicting,frame]),when="2026-12-03T07:56:00+08:00")
        self.assertIsNone(meta["first_seen_time"])
        self.assertEqual(meta["ncd_status"],"missing_fallback")

    def test_cold_archive_uses_authentic_receipt_time_and_only_initializes_once(self):
        self.v = "2026-11-30"
        seen = "2026-11-30T18:32:10.717148+08:00"
        folder = Path(self.tmp.name) / "seed"
        folder.mkdir()
        days = [shift(self.v, -i) for i in range(300, -1, -1)]
        frame = pd.DataFrame({"valuation_date":days, "yield_pct":1.25, "first_seen_time":seen})
        seed = folder / store.NCD_SEED_NAME
        frame.to_csv(seed, index=False, compression="gzip")
        with patch.object(store,"NCD_SEED_SHA256",hashlib.sha256(seed.read_bytes()).hexdigest()):
            series,meta,fetch = self.get(archive=folder)
            fetch.assert_not_called()
            self.assertEqual(len(series),301)
            self.assertEqual(meta["source"],"archive")
            self.assertEqual(meta["first_seen_time"],seen)
            seed.unlink()
            early,meta,_ = self.get(archive=folder,when="2026-11-30T17:30:00+08:00")
            self.assertNotIn(pd.Timestamp(self.v),early.index)
            self.assertEqual(meta["ncd_status"],"missing_fallback")
            with closing(sqlite3.connect(self.db)) as conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM ncd_bootstrap").fetchone()[0],1)

    def test_corrupt_ncd_seed_falls_back_without_importing(self):
        seed = Path(self.tmp.name) / store.NCD_SEED_NAME
        seed.write_bytes(b"bad")
        series, meta, _ = self.get(archive=seed.parent)
        self.assertTrue(series.empty)
        self.assertEqual(meta["ncd_status"],"missing_fallback")
        self.assertIn("历史归档未通过核验",meta["reason"])
        with closing(sqlite3.connect(self.db)) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM ncd_bootstrap").fetchone()[0],0)

    def test_failure_and_incomplete_five_day_gap_fallback(self):
        with patch.object(store.dm_api,"fetch_bond_yield_curve_data",side_effect=RuntimeError("private-value")):
            series,meta = store.load_ncd(self.side,self.v,archive_dir=None,clock=lambda:self.when)
        self.assertTrue(series.empty)
        self.assertNotIn("private-value",meta["reason"])
        self.assertEqual(meta["ncd_status"],"missing_fallback")
        _,meta,_ = self.get(self.batch().drop(index=2))
        self.assertEqual(meta["valuation_date"],self.v)
        self.assertEqual(meta["ncd_status"],"missing_fallback")
        self.assertEqual(meta["missing_dates"],[shift(self.v,-3)])

    def test_rerun_lock_transaction_rollback_and_concurrency(self):
        def broken(_):
            batch = slots(True)
            batch[-1]["start_yield_pct"] = float("nan")
            return batch
        with self.assertRaises(ValueError):
            self.record(self.d,broken)
        def competing(label):
            return self.record(self.d,lambda _:slots(True,label))
        with ThreadPoolExecutor(max_workers=2) as pool:
            first,second = list(pool.map(competing,["A","B"]))
        self.assertEqual(first[0],second[0])
        self.assertEqual({first[2],second[2]},{False,True})
        rows = self.record(self.d,lambda _:self.fail("locked day was recalculated"))[0]
        self.assertEqual(rows,first[0])
        with closing(sqlite3.connect(self.db)) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM shadow_reruns").fetchone()[0],2)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM shadow_signals").fetchone()[0],12)
            for mutation in ("UPDATE shadow_signals SET direction=-1","DELETE FROM shadow_signals",
                             "INSERT OR REPLACE INTO shadow_signals SELECT * FROM shadow_signals LIMIT 1"):
                with self.assertRaises(sqlite3.IntegrityError):
                    conn.execute(mutation)

    def test_inflight_maturity_exact_close_missing_and_zero(self):
        self.record(self.d,lambda _:slots(True))
        e = shift(self.d,4)
        def during(open_calls):
            self.assertEqual(len(open_calls),4)
            self.assertEqual(open_calls["AAAp20Y"]["signal_date"],self.d)
            return slots(False)
        self.assertEqual(self.record(e,during)[1]["primary"]["n"],0)
        due_day = shift(e,1)
        closes = {t:{e:{"value":value,"raw_sha256":"abc","first_seen_time":e+"T18:01:00+08:00"}}
                  for t,value in (("AAA3Y",2.52),("AAA5Y",2.48),("AAAp20Y",2.5))}
        closes["AAA10Y"] = {shift(e,1):9}
        def after(open_calls):
            self.assertEqual(open_calls,{})
            return slots(False)
        _,stats,_ = self.record(due_day,after,closes)
        for key in store.SCORED_TRACKS:
            self.assertEqual(stats[key],dict(n=2,correct=1,win_rate=0.5,recent_n=2,recent_sessions=60,
                                             pending_due=1,zero=1))
        with closing(sqlite3.connect(self.db)) as conn:
            settled = conn.execute("SELECT directed_bp,close_evidence_json FROM shadow_settlements "
                                   "WHERE track='primary' AND tenor='AAA3Y'").fetchone()
            self.assertEqual(settled[0],2)
            self.assertEqual(json.loads(settled[1])["raw_sha256"],"abc")
        closes["AAA10Y"][e] = {"value":2.6,"first_seen_time":shift(due_day,1)+"T08:00:00+08:00"}
        self.assertEqual(self.record(due_day,after,closes)[1]["primary"]["n"],2)
        self.assertEqual(self.record(shift(due_day,2),after,closes)[1]["primary"]["n"],3)


if __name__ == "__main__":
    unittest.main()
