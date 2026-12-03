"""Deterministic fictitious market closes for public, offline shadow tests."""
from datetime import date
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from creditbond_ai.interbank_calendar import interbank_trading_days
from creditbond_ai.selective_signal import NODE, PREVIOUS_CLOSE_VERSION


def market():
    days = interbank_trading_days(date(2013, 3, 1), date(2026, 12, 1))
    t = np.arange(len(days))
    rng = np.random.default_rng(40217)
    # Integer ticks keep these made-up closes exactly at the source precision.
    common = np.cumsum(rng.integers(-50, 51, len(t)) + ((t // 15) % 2 * 2 - 1) * 23)
    columns = {}
    for i, node in enumerate(NODE.values()):
        local = rng.integers(-75, 76, len(t))
        columns[node] = (21000 + i * 600 + common + local) / 10000
    index = pd.Index([d.isoformat() for d in days], name="date")
    curves = pd.DataFrame(columns, index=index)
    ncd = pd.Series((19000 + np.cumsum(rng.integers(-60, 61, len(t)))) / 10000,
                    index=index, name="NCD1Y")
    return curves, ncd


def gate_inputs(folder, curves):
    """Construct a same-date gate/receipt contract in a temporary directory."""
    folder = Path(folder)
    raw_dir = folder / "raw"
    raw_dir.mkdir()
    v, d, e = "2026-11-27", "2026-11-30", "2026-12-04"
    observed = "2026-11-30T07:50:00+08:00"
    levels = curves.loc[:v]
    feature_path = folder / "features.csv"
    levels.drop(columns="AAAp1Y").loc["2020":].to_csv(feature_path)
    features_hash = sha256(feature_path.read_bytes()).hexdigest()
    receipts, raw_hashes = {}, {}
    for indicator, node in NODE.items():
        value = levels[node].iat[-1]
        receipts[indicator] = dict(column=node, valuation_date=v, value=value, raw_latest_value=value,
                                    first_observed_bj=observed)
        raw_path = raw_dir / f"{indicator}.csv"
        pd.DataFrame([dict(indicator_id=indicator, data_date=v, data_value=value, basic_indicator_unit="%",
                           first_seen_time=observed, data_source="DM_BOND_YIELD_CURVE_FUNC")]).to_csv(raw_path, index=False)
        raw_hashes[indicator] = sha256(raw_path.read_bytes()).hexdigest()
    audit = dict(feature_spec_version=PREVIOUS_CLOSE_VERSION, valuation_date=v, input_curves=receipts)
    gate = dict(passed=True, observation_store_compared=True, feature_spec_version=PREVIOUS_CLOSE_VERSION,
                valuation_date=v, raw_curve_sha256=raw_hashes, checked_at_bj="2026-11-30T07:54:00+08:00",
                availability_sha256="test", features_sha256=features_hash)
    return dict(canonical_report=audit, valuation_date=v, signal_date=d, evaluation_end_date=e,
                features_sha256=features_hash, features_path=str(feature_path), raw_dir=str(raw_dir)), gate
