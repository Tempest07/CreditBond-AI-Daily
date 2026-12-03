"""Causal annual curve analyst and S5_CREDIT_PRE reference distributions.

Inputs are the verified interbank closing yields in percent. Calendar offsets
are in open sessions; no external observations are forward-filled.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .interbank_calendar import interbank_session_offset, interbank_trading_days


TENORS = ("AAA3Y", "AAA5Y", "AAA10Y", "AAAp20Y")
GOVERNMENT = dict(zip(TENORS, ("CGB3Y", "CGB5Y", "CGB10Y", "CGB20Y")))
FEATURES = ("credit_1d", "credit_5d", "credit_20d", "gov_1d", "gov_5d", "gov_20d", "spread_minus_median60")
WINDOW = 250
HORIZON = 5


def _rank(values: pd.Series, window: int, current: pd.Series | None = None) -> pd.Series:
    """Rank today's value against the last window with E < D (ties included)."""
    arr = values.to_numpy(dtype=float)
    out = np.full(len(arr), np.nan)
    first = window + HORIZON - 1
    if len(arr) > first:
        ref = np.lib.stride_tricks.sliding_window_view(arr, window)[:len(arr) - first]
        today = arr[first:] if current is None else current.to_numpy(dtype=float)[first:]
        complete = np.isfinite(ref).all(axis=1) & np.isfinite(today)
        out[first:] = np.where(complete, (ref <= today[:, None]).mean(axis=1), np.nan)
    return pd.Series(out, index=values.index)


def _analyst(x: pd.DataFrame, credit: pd.Series, d: pd.DatetimeIndex, e: pd.DatetimeIndex):
    """Fit each dispatch year's slopes on five preceding dispatch years.

    The first dispatch of a year can have V in December. Its fit separately
    excludes training endpoints equal to V, just like the frozen annual model.
    """
    v = x.index
    inputs = x.to_numpy()
    actual = (credit.shift(-HORIZON) - credit).round(2).to_numpy()
    finite_x = np.isfinite(inputs).all(axis=1)
    labels = finite_x & np.isfinite(actual)
    forecasts = np.full(len(v), np.nan)
    n_fit = np.zeros(len(v), dtype=int)
    last_e = np.full(len(v), np.datetime64("NaT"), dtype="datetime64[ns]")
    first_d = last_e.copy()
    years = d.year.to_numpy()
    for year in np.unique(years):
        origin = pd.Timestamp(year=int(year), month=1, day=1)
        # The archival series begins in March 2013. For any later start,
        # do not silently substitute a shorter annual history.
        floor = origin - pd.DateOffset(years=5)
        if v[0] > pd.Timestamp("2013-03-01") and (len(v) < 60 or v[59] > floor):
            continue
        current = np.flatnonzero((years == year) & finite_x)
        boundaries = np.minimum(v[current].to_numpy(), origin.to_datetime64())
        for boundary in np.unique(boundaries):
            endpoints = np.flatnonzero(labels & (years >= year - 5) & (e < boundary))
            if len(endpoints) < 600:
                continue
            rows = current[boundaries == boundary]
            train = inputs[endpoints]
            center, scale = train.mean(0), train.std(0)
            if (scale <= 1e-9).any():
                continue
            design = np.column_stack((np.ones(len(train)), np.clip((train-center)/scale, -8, 8)))
            penalty = np.diag([0., *([.001 * len(train)] * len(FEATURES))])
            coef = np.linalg.solve(design.T @ design + penalty, design.T @ actual[endpoints])
            scaled = np.clip((inputs[rows] - center) / scale, -8, 8)
            forecasts[rows] = coef[0] + scaled @ coef[1:]
            first_d[rows] = d[endpoints[0]].to_datetime64()
            last_e[rows] = e[endpoints[-1]].to_datetime64()
            n_fit[rows] = len(train)
    return forecasts, n_fit, first_d, last_e


def _date_index(frame):
    frame = frame.copy()
    frame.index = pd.to_datetime(frame.index, errors="raise")
    if frame.index.tz is not None:
        frame.index = frame.index.tz_convert("Asia/Shanghai").tz_localize(None)
    frame.index = frame.index.normalize()
    return frame


def _ncd_inputs(ncd: pd.Series, v: pd.DatetimeIndex):
    series = _date_index(ncd)
    series = series.loc[series.index <= v[-1]]
    if series.index.has_duplicates:
        raise ValueError("1Y 存单存在同日多值，须先按已收件版本取值。")
    values = pd.to_numeric(series.reindex(v), errors="raise").astype(float)
    values = values.where(np.isfinite(values))
    complete = values.notna().rolling(6).sum().eq(6)
    five = (values.diff(5)*100).round(8).where(complete)
    daily = (values.diff()*100).round(8)
    # A missing external observation consumes no slot in the diagnostic's
    # 250-valid-mature-observation reference. Only the threshold can persist.
    valid = daily.abs().dropna()
    q = valid.rolling(WINDOW).quantile(.8).reindex(v).ffill().shift(HORIZON)
    return values, five, daily, q


def _history(curves: pd.DataFrame, ncd: pd.Series, valuation_date: str) -> pd.DataFrame:
    last = date.fromisoformat(valuation_date)
    end = interbank_session_offset(last, HORIZON)
    levels = _date_index(curves[list(TENORS) + list(GOVERNMENT.values())])
    levels = levels.loc[levels.index <= pd.Timestamp(last)].sort_index().astype(float)
    if levels.empty or levels.index.has_duplicates:
        raise ValueError("精选曲线历史缺失或含重复估值日。")
    calendar = pd.DatetimeIndex(interbank_trading_days(levels.index[0].date(), end))
    v, d, e = calendar[:-HORIZON], calendar[1:1-HORIZON], calendar[HORIZON:]
    if not levels.index.equals(v) or not np.isfinite(levels.to_numpy(dtype=float)).all():
        raise ValueError("精选曲线须在截至 V 的全部银行间开市日有实际收盘原值。")
    # The archived linear design uses integer 0.01 bp ticks. V2 separately
    # calculated the volatility / SNR on the original percent values * 100.
    ticks = np.rint(levels * 10000)
    if not np.allclose(ticks / 10000, levels, rtol=0, atol=1e-9):
        raise ValueError("曲线精度超出估值原档的 0.01 bp 刻度。")
    bp = ticks / 100.
    ncd_level, ncd5, ncd1, ncd_p80 = _ncd_inputs(ncd, v)
    frames = []
    for tenor in TENORS:
        credit, gov = bp[tenor], bp[GOVERNMENT[tenor]]
        spread = credit - gov
        x = pd.concat([s.diff(lag) for s in (credit, gov) for lag in (1,5,20)] +
                      [spread - spread.rolling(60).median()], axis=1)
        x.columns = FEATURES
        prediction, n, first_d, last_e = _analyst(x, credit, d, e)
        close = levels[tenor] * 100
        vol = close.diff().rolling(20).std()
        spread = close - levels[GOVERNMENT[tenor]] * 100
        # Round spreads to the source tick before comparing for ties in the
        # descriptive percentile; volatility keeps the V2 arithmetic verbatim.
        spread = spread.round(2)
        g = x.assign(V=v, D=d, E=e, tenor=tenor, credit_yield_pct=levels[tenor],
                     fit_n=n, fit_first_D=first_d, fit_last_E=last_e, pred_bp=prediction,
                     direction=np.sign(prediction), snr=np.abs(prediction)/vol.where(vol > 0),
                     vol_20d=vol, vol_p80=vol.shift(HORIZON).rolling(WINDOW).quantile(.8),
                     spread_bp=spread, spread_pct60=_rank(spread,60), spread_pct250=_rank(spread,250),
                     past_credit5=close.diff(5).round(2), ncd_yield_pct=ncd_level, ncd_change5_bp=ncd5,
                     ncd_change1_bp=ncd1, ncd_shock_p80=ncd_p80)
        frames.append(g)
    directions = pd.concat([g.direction for g in frames], axis=1)
    up, down = directions.gt(0).sum(axis=1), directions.lt(0).sum(axis=1)
    for g in frames:
        g["up_count"], g["down_count"] = up, down
        g["agreement_count"] = np.select([g.direction.gt(0),g.direction.lt(0)], [up,down], default=0)
        g["high_vol"] = g.vol_20d > g.vol_p80
        g["credit_aligned"] = g.direction * g.past_credit5 > 0
        g["pre_eligible"] = g.agreement_count.eq(4) & g.vol_20d.le(g.vol_p80) & g.credit_aligned
        # PRE retains all 250 origins. Score -1 for a historically ineligible
        # origin; do not rank only the eligible subsample.
        known = directions.notna().all(axis=1) & g.vol_p80.notna() & g.snr.notna()
        gated = g.snr.where(g.pre_eligible, -1.).where(known)
        mature = gated.shift(HORIZON).rolling(WINDOW)
        g["threshold20"], g["threshold10"] = mature.quantile(.8), mature.quantile(.9)
        ready = g.threshold20.notna()
        g["history_first_V"] = g.V.shift(HORIZON + WINDOW - 1).where(ready)
        g["history_last_E"] = g.E.shift(HORIZON).where(ready)
        g["history_n"] = mature.count().fillna(0).astype(int)
        # Rank the current raw strength against the same 250 PRE references.
        g["snr_percentile"] = _rank(gated, WINDOW, g.snr)
        g["pure_curve_control"] = g.pre_eligible & g.snr.ge(g.threshold20)
        g["ncd_adverse"] = (g.direction * g.ncd_change5_bp).lt(0)
        g["ncd_shock_available"] = g.ncd_change1_bp.notna() & g.ncd_shock_p80.notna()
        g["ncd_shock"] = ((g.direction * g.ncd_change1_bp).lt(0) &
                          g.ncd_change1_bp.abs().gt(g.ncd_shock_p80))
        g["primary"] = g.pure_curve_control & ~g.ncd_adverse
        g["strong_tier"] = g.primary & g.snr.ge(g.threshold10)
        g["ncd_status"] = np.where(g.ncd_change5_bp.notna(), "verified", "missing_fallback")
    return pd.concat(frames, ignore_index=True)


def calculate_day(curves: pd.DataFrame, ncd: pd.Series, valuation_date: str) -> list[dict]:
    """Return four JSON-compatible forecasts using only observations through V.

    Both inputs are indexed by valuation date, in percentage yield units. Caller
    must mask unavailable versions before calling. Missing NCD dates are allowed.
    """
    history = _history(curves, ncd, valuation_date)
    today = history.loc[history.V.eq(pd.Timestamp(valuation_date))]
    if len(today) != len(TENORS) or today[["pred_bp","threshold10","snr_percentile"]].isna().any().any():
        raise ValueError("精选信号缺少年度拟合或完整 250 个已成熟起点。")
    records = []
    for rec in today.to_dict("records"):
        features = {k: rec.pop(k) for k in FEATURES}
        for k, value in rec.items():
            if isinstance(value, pd.Timestamp):
                rec[k] = value.date().isoformat()
            elif pd.isna(value):
                rec[k] = None
        rec["features"] = features
        rec["direction"] = int(rec["direction"])
        records.append(rec)
    return records
