from datetime import date
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from creditbond_ai import previous_close_gate as gate
from creditbond_ai.data import add_derived_features
from creditbond_ai.interbank_calendar import interbank_session_offset, interbank_trading_days


class LiveWindowGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.base = Path(cls.temp.name)
        cls.day = date(2025,6,10)
        cls.days = pd.DatetimeIndex(interbank_trading_days(interbank_session_offset(cls.day,-79),cls.day))
        cls.cfg = gate._read(gate.CONFIG/"dm_master_indicators.csv").set_index("indicator_id")
        cls.raw = cls.base/"raw"
        cls.raw.mkdir()
        expected = {}
        for index,key in enumerate(gate.GOV+gate.CREDIT+(gate.PLUS_ONE,)):
            spec = cls.cfg.loc[key]
            values = 1.2 + index*.1 + np.arange(80)%9*.01
            frame = pd.DataFrame(dict(indicator_id=key,data_date=cls.days,data_value=values,curve_type=1,
                                      basic_indicator_unit="%",curve_ch_name=spec.curve_name,curve_term=spec.curve_term,
                                      first_seen_time=cls.days+pd.Timedelta(hours=18)))
            frame.to_csv(cls.raw/f"{key}.csv",index=False)
            expected[spec.alias] = values
        frozen = gate._read(gate.CONFIG/"dm_checkpoint_release_ledger.csv")
        frozen = frozen[frozen.indicator_id.isin(gate.MACRO)].copy()
        frozen["data_date"] = pd.to_datetime(frozen.data_date)
        frozen["publish_time"] = pd.to_datetime(frozen.publish_time,format="mixed")
        frozen["available_timestamp"] = frozen.publish_time.fillna(frozen.data_date+pd.Timedelta(days=20))
        frozen["first_seen_time"] = pd.NaT
        frozen["observation_state"] = None
        frozen["payload_sha256"] = None
        frozen["release_record_source"] = "checkpoint_compatibility_ledger"
        cls.events = frozen
        cls.ledger = cls.base/"availability.csv"
        frozen.to_csv(cls.ledger,index=False)
        for key in gate.MACRO:
            history = frozen[frozen.indicator_id.eq(key)].sort_values(["data_date","available_timestamp"])
            expected[cls.cfg.loc[key,"alias"]] = [history.loc[(history.data_date<=d)&(history.available_timestamp<=d+pd.Timedelta(hours=17,minutes=30)),"data_value"].iat[-1] for d in cls.days]
        values = add_derived_features(pd.DataFrame(expected,index=cls.days).rename_axis("date").reset_index())
        cls.features = cls.base/"features.csv"
        values.to_csv(cls.features,index=False)

    def test_live_60_and_displaced_or_mutated_row(self):
        receipt = gate.validate_live_window(self.features,self.raw,self.ledger,self.day)
        self.assertEqual(receipt["checked_cells"],6660)
        self.assertEqual(receipt["source_sessions"],80)
        original = gate._read(self.features)
        for name in ["date","AAA+期限利差_20年减1年",next(c for c in original if c.endswith("_波动_20日"))]:
            with self.subTest(column=name):
                modified = original.copy()
                if name == "date":
                    modified.loc[10,name] = modified.loc[9,name]
                else:
                    modified.loc[10,name] += .00001
                path = self.base/"changed.csv"
                modified.to_csv(path,index=False)
                with self.assertRaises(ValueError):
                    gate.validate_live_window(path,self.raw,self.ledger,self.day)

    def test_historical_first_release_and_current_received_revision(self):
        key = gate.GOV[0]
        days = self.days[-2:]
        raw = gate._read(self.raw/f"{key}.csv").tail(2).copy()
        raw["data_value"] = [2.1,3.1]
        raw["first_seen_time"] = None
        cutoff = days[-1]+pd.Timedelta(hours=23)
        times = [days[0]+pd.Timedelta(hours=18),cutoff+pd.Timedelta(days=1),
                 days[1]+pd.Timedelta(hours=18),days[1]+pd.Timedelta(hours=19)]
        history = pd.DataFrame({"indicator_id":key,"data_date":[days[0],days[0],days[1],days[1]],
                                "data_value":[2.,2.1,3.,3.1],"first_seen_time":times,"publish_time":times,"payload_sha256":["original","revision"]*2})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            raw.to_csv(path/f"{key}.csv",index=False)
            def selected(events):
                return gate._curve_series(key,self.cfg.loc[key],path,events,days,gate._approved_gaps(),cutoff)[0].tolist()
            self.assertEqual(selected(history),[2.,3.1])
            history.loc[3,"first_seen_time"] = cutoff+pd.Timedelta(days=1)
            with self.assertRaisesRegex(ValueError,"收妥"):
                selected(history)
            raw["publish_time"] = cutoff-pd.Timedelta(hours=1)
            raw.to_csv(path/f"{key}.csv",index=False)
            with self.assertRaisesRegex(ValueError,"收妥"):
                selected(history.iloc[:0])

    def test_macro_cutoff_and_version_timestamp(self):
        key = gate.MACRO[0]
        days = pd.DatetimeIndex(["2025-06-09","2025-06-10"])
        cutoff = days[0]+pd.Timedelta(hours=17,minutes=30)
        event = dict(indicator_id=key,data_date=days[0],publish_time=cutoff,first_seen_time=cutoff,
                     available_timestamp=cutoff,release_record_source="observation_version_ledger",observation_state="prospective",data_value=100.)
        correction = {**event,"first_seen_time":cutoff+pd.Timedelta(seconds=1),
                      "available_timestamp":cutoff+pd.Timedelta(seconds=1),"data_value":109.}
        history=pd.concat([self.events,pd.DataFrame([event,correction])],ignore_index=True)
        rows,_ = gate._macro_series(history,gate.CONFIG/"dm_checkpoint_release_ledger.csv",days)
        self.assertEqual(rows[key].tolist(),[100.,109.])
        history.loc[history.index[-1],"available_timestamp"] = cutoff
        with self.assertRaisesRegex(ValueError,"可用时间"):
            gate._macro_series(history,gate.CONFIG/"dm_checkpoint_release_ledger.csv",days)

    def test_only_65_pinned_supplements(self):
        gaps = gate._approved_gaps()
        self.assertEqual((len(gaps),len(set(gaps.index.get_level_values(0)))),(65,13))
        self.assertNotIn((gate.GOV[0],pd.Timestamp(self.day)),gaps)


if __name__ == "__main__":
    unittest.main()
