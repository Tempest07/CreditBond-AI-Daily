"""Local previous-close shadow forecasts. Only the sidecar owns writable state."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import date
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from .canonical_features import CORE_CURVE_IDS
from .dm_api import parse_dm_china_datetime
from .interbank_calendar import interbank_session_offset, interbank_trading_days
from .previous_close import AUXILIARY_CURVE_ID, CURVE_IDS, PREVIOUS_CLOSE_VERSION
from .selective_signal_math import GOVERNMENT, TENORS, calculate_day
from .selective_signal_store import TRACKS, _atomic_write, has_first_slot, load_ncd, record_day


# Eight inputs projected from the authenticated 13-node closing tape; raw levels stay private.
HISTORY_NAME = "curves_8.csv.gz"
HISTORY_SHA256 = "d8dd1965a0401b8e6789b8b1470739c309be8f30ead7f75c8a4ed16eb927e9e3"
NODE = dict(zip(CURVE_IDS, ("CGB1Y", "CGB3Y", "CGB5Y", "CGB7Y", "CGB10Y", "CGB20Y",
                            "AAA1Y", "AAA3Y", "AAA5Y", "AAA7Y", "AAA10Y", "AAAp20Y", "AAAp1Y")))
MARKET_ORDER = ("ACTION_STRONG", "ACTION_STANDARD", "IN_FLIGHT", "ABSTAIN_GUARD", "LOW_VOL_CARRY")


def _verified_bytes(path, expected):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"旁路输入与已核 SHA-256 不符：{Path(path).name}")
    return data


def _beijing(value):
    time = pd.Timestamp(value)
    if pd.isna(time):
        raise ValueError("缺少收件时钟")
    return time.tz_localize("Asia/Shanghai") if time.tzinfo is None else time.tz_convert("Asia/Shanghai")


def _now_bj():
    return pd.Timestamp.now(tz="Asia/Shanghai")


def _inputs(report, gate, as_of, history_path):
    d, v, e = (report[k] for k in ("signal_date", "valuation_date", "evaluation_end_date"))
    day = date.fromisoformat(d)
    if (interbank_session_offset(day, -1).isoformat(), interbank_session_offset(day, 4).isoformat()) != (v,e):
        raise ValueError("主表与旁路 V/D/E 不一致")
    audit = report["canonical_report"]
    if not (gate["passed"] and gate["observation_store_compared"] and
            audit["feature_spec_version"] == gate["feature_spec_version"] == PREVIOUS_CLOSE_VERSION and
            audit["valuation_date"] == gate["valuation_date"] == v and
            report["features_sha256"] == gate["features_sha256"] and
            set(audit["input_curves"]) == set(gate["raw_curve_sha256"]) == set(CURVE_IDS)):
        raise ValueError("旁路缺少当期完整的 13 曲线验收凭据")
    if _beijing(gate["checked_at_bj"]) > as_of:
        raise ValueError("所用曲线门禁晚于本次旁路时钟")
    data = _verified_bytes(report["features_path"], gate["features_sha256"])
    feature_table = pd.read_csv(BytesIO(data), float_precision="round_trip", index_col="date", parse_dates=["date"])
    if feature_table.index[-1] != pd.Timestamp(v) or not feature_table.index.is_monotonic_increasing or not feature_table.index.is_unique:
        raise ValueError("标准输入的末日或估值日顺序不符")
    columns, curve_receipts = {}, {}
    for key, proof in audit["input_curves"].items():
        name = proof["column"]
        if (proof["valuation_date"] != v or _beijing(proof["first_observed_bj"]) > as_of
                or proof["value"] != proof["raw_latest_value"]):
            raise ValueError(f"{key} 缺少与标准表末值相同的当期收件")
        # AAA+ 1Y is audited as the thirteenth input, then used in the
        # same-rating term spread. The standard model table omits its level.
        if key != AUXILIARY_CURVE_ID or name in feature_table:
            if feature_table[name].iat[-1] != proof["raw_latest_value"]:
                raise ValueError(f"{key} 的标准表末值与收件不一致")
            columns[name] = NODE[key]
        curve_receipts[key] = {**proof, "first_seen_time": _beijing(proof["first_observed_bj"]).isoformat(),
                               "raw_sha256": gate["raw_curve_sha256"][key]}
    curves = feature_table[list(columns)].rename(columns=columns)[[*TENORS, *GOVERNMENT.values()]]
    hashes = {"features_sha256": gate["features_sha256"], "availability_sha256": gate["availability_sha256"],
              "raw_curve_sha256": gate["raw_curve_sha256"]}
    if curves.index[0] > pd.Timestamp("2013-03-01"):
        data = _verified_bytes(history_path, HISTORY_SHA256)
        warm = pd.read_csv(BytesIO(data), compression="gzip", index_col="date", parse_dates=["date"],
                           float_precision="round_trip")
        prefix = warm.loc[warm.index < curves.index[0], curves.columns]
        curves = pd.concat([prefix, curves])
        hashes["curve_warmup_sha256"] = HISTORY_SHA256
    # Settlement uses only exact dated unfilled *DM* observations. Historical
    # publisher warmup and filled feature cells never supply an endpoint.
    closes = {}
    for key, tenor in zip(CORE_CURVE_IDS, TENORS):
        digest = gate["raw_curve_sha256"][key]
        raw = pd.read_csv(BytesIO(_verified_bytes(Path(report["raw_dir"]) / f"{key}.csv", digest)),
                          float_precision="round_trip")
        raw["day"] = parse_dm_china_datetime(raw.data_date).dt.strftime("%Y-%m-%d")
        raw = raw.loc[raw.day.le(v)].copy()
        if raw.day.duplicated().any() or not raw.indicator_id.eq(key).all() or not raw.basic_indicator_unit.eq("%").all():
            raise ValueError(f"{key} 日期、单位或代码不符")
        if "data_source" in raw and not raw.data_source.eq("DM_BOND_YIELD_CURVE_FUNC").all():
            raise ValueError(f"{key} 结算行情来源不符")
        cutoff = as_of.tz_localize(None)
        published = parse_dm_china_datetime(raw.publish_time) if "publish_time" in raw else pd.Series(pd.NaT,index=raw.index)
        seen = parse_dm_china_datetime(raw.first_seen_time) if "first_seen_time" in raw else pd.Series(pd.NaT,index=raw.index)
        if "source_received_utc" in raw:
            received = pd.to_datetime(raw.source_received_utc, utc=True, errors="raise").dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
            seen = seen.fillna(received)
        raw["seen"] = seen
        admitted = raw[published.fillna(cutoff).le(cutoff) & seen.fillna(cutoff).le(cutoff)]
        closes[tenor] = {r.day: {"value": float(r.data_value), "raw_sha256": digest, "source": "DM",
                                 "indicator_id": key, "first_seen_time": _beijing(r.seen).isoformat() if pd.notna(r.seen) else None}
                         for r in admitted.itertuples() if np.isfinite(r.data_value)}
        if v not in closes[tenor] or closes[tenor][v]["value"] != curves[tenor].iat[-1]:
            raise ValueError(f"{key} 当期 DM 原值与曲线输入不符")
    return curves, closes, curve_receipts, hashes


def _flight(row, first):
    """Latest still-open primary call; its entry volatility is fixed on issuance."""
    k = len(interbank_trading_days(date.fromisoformat(first["signal_date"]), date.fromisoformat(row["D"])))
    if not 2 <= k <= 5 or first["evaluation_end_date"] < row["D"]:
        raise ValueError("在途起点或到期日不在五日窗口")
    direction = first["direction"]
    signed = round((row["credit_yield_pct"] - first["start_yield_pct"]) * 100 * direction, 8)
    reversal = (row["up_count"] if direction < 0 else row["down_count"]) == 4
    return {"signal_date": first["signal_date"], "valuation_date": first["valuation_date"],
            "evaluation_end_date": first["evaluation_end_date"], "day": k, "directed_bp": signed,
            "direction": direction, "entry_vol_20d": first["vol_20d"],
            "warning": bool(signed < -1.5 * first["vol_20d"] or reversal)}


def _classify(row, track, open_primary):
    selected = row[track]
    control = track == "pure_curve_control"
    reasons = []
    if row["high_vol"]:
        reasons.append("高波动一票否决")
    if not control and row["pure_curve_control"] and row["ncd_adverse"]:
        reasons.append("1Y存单5日逆风否决")
    if not row["credit_aligned"]:
        reasons.append("前5日信用逆势否决")
    if row["agreement_count"] < 4:
        reasons.append(f"四期限方向分化（{row['down_count']}多{row['up_count']}空）")
    risk = bool(reasons)
    cutoff = row["threshold10" if track == "strong_tier" else "threshold20"]
    if row["snr"] < cutoff:
        reasons.append("信噪比不足")
    flight = None
    if selected:
        state = "ACTION_STRONG" if row["snr"] >= row["threshold10"] else "ACTION_STANDARD"
    elif track == "primary" and open_primary is not None:
        state, flight = "IN_FLIGHT", _flight(row, open_primary)
    else:
        state = "ABSTAIN_GUARD" if risk else "LOW_VOL_CARRY"
    return dict(row, track=track, selected=bool(selected), state=state, reasons=reasons, flight=flight,
                snr_pct=row["snr_percentile"], start_yield_pct=row["credit_yield_pct"])


def shadow_report_view(payload):
    """Expose decision fields in public report JSON. Source observations stay in the private ledger."""
    headers = ("status", "mode", "signal_date", "valuation_date", "evaluation_end_date", "first_slot",
               "rerun", "market_state", "state_counts", "ncd_status", "ncd_reason", "statistics")
    fields = ("tenor", "state", "direction", "pred_bp", "snr", "snr_pct", "agreement_count", "up_count",
              "down_count", "reasons", "spread_bp", "spread_pct60", "spread_pct250", "threshold20", "threshold10",
              "selected", "primary", "strong_tier", "pure_curve_control", "ncd_shock", "ncd_adverse")
    summary = {key: payload[key] for key in headers if key in payload}
    rows = []
    for row in payload["rows"]:
        item = {key: row[key] for key in fields if key in row}
        if row.get("flight"):
            item["flight"] = {k: row["flight"][k] for k in ("signal_date", "valuation_date", "evaluation_end_date",
                             "day", "direction", "directed_bp", "warning") if k in row["flight"]}
        if row.get("ncd_receipt"):
            item["ncd_receipt"] = {k: row["ncd_receipt"][k] for k in ("first_seen_time", "missing_dates")
                                   if k in row["ncd_receipt"]}
        rows.append(item)
    return dict(summary, rows=rows)


def run_selective_shadow(report, out_dir, *, gate, fetch_ncd=True, base_url=None, timeout=30):
    """Register before/on D in the forward ledger; older invocations get an isolated replay ledger."""
    d, v, e = (report[k] for k in ("signal_date", "valuation_date", "evaluation_end_date"))
    now = _now_bj()
    if now < _beijing(v) + pd.Timedelta(hours=17, minutes=30):
        raise ValueError("V 日尚未收盘")
    shadow_dir = Path(os.path.abspath(Path(out_dir) / "selective_shadow"))
    main_raw = Path(os.path.abspath(report["raw_dir"]))
    if shadow_dir.is_relative_to(main_raw) or main_raw.is_relative_to(shadow_dir):
        raise ValueError("主 raw 与旁路状态目录必须独立")
    # The read-only seed is shared by both editions and both clocks. Forward and
    # replay writes have separate ledgers and never write back to this directory.
    seed_dir = Path(os.environ.get("CREDITBOND_SELECTIVE_SEED_DIR") or shadow_dir / "seed")
    locked = has_first_slot(shadow_dir, d)
    historical = now.date() > date.fromisoformat(d)
    replay = historical and not locked
    as_of = min(now, _beijing(gate["checked_at_bj"])) if replay else now
    mode = "replay" if replay else "forward"
    if replay:
        shadow_dir = shadow_dir / "replay"
        locked = has_first_slot(shadow_dir, d)
    curves, closes, receipts, hashes = _inputs(report, gate, as_of, seed_dir / HISTORY_NAME)
    if not locked:
        ncd, meta = load_ncd(shadow_dir, v, fetch=fetch_ncd and not replay, base_url=base_url, timeout=timeout,
                             archive_dir=seed_dir, clock=(lambda: as_of) if replay else _now_bj)
        if meta["valuation_date"] != v:
            ncd = ncd.drop(pd.Timestamp(v), errors="ignore")
            if meta["ncd_status"] == "verified":
                meta = dict(meta, rejected_valuation_date=meta["valuation_date"], valuation_date=None,
                            first_seen_time=None, ncd_status="missing_fallback", reason="存单收件估值日与 V 不符")
        forecasts = calculate_day(curves, ncd, v)
    first_slot = as_of if replay else _now_bj()
    if not replay and not locked and first_slot.date() > date.fromisoformat(d):
        raise ValueError("本次跨过发报日，无法登记当日首次前瞻记录")
    def make_rows(open_calls):
        result = []
        for row in forecasts:
            if row["ncd_status"] != meta["ncd_status"]:
                raise ValueError("存单收件与五日窗口状态不一致")
            for track in TRACKS:
                r = _classify(row, track, open_calls.get(row["tenor"]))
                r.update(mode=mode, curve_receipts=receipts, ncd_receipt=meta,
                         input_hashes={**hashes, "ncd_sidecar_sha256": meta["raw_sha256"]})
                result.append(r)
        return result
    slots, stats, rerun = record_day(shadow_dir, d,v,e, observed_at=first_slot, closes=closes, make_rows=make_rows)
    primary = [r for r in slots if r["track"] == "primary"]
    first = primary[0]
    counts = {state: sum(r["state"] == state for r in primary) for state in MARKET_ORDER}
    payload = dict(status="ok", mode=mode, signal_date=d, valuation_date=v, evaluation_end_date=e,
                   first_slot=first["first_slot"], rerun=rerun, market_state=next(s for s in counts if counts[s]),
                   state_counts=counts, ncd_status=first["ncd_status"], ncd_reason=first["ncd_receipt"]["reason"],
                   rows=primary, statistics=stats)
    archive = shadow_dir / "reports" / f"{d}.json"
    archive.parent.mkdir(parents=True, exist_ok=True)
    # A rerun may update the cumulative statistics, but always renders the original locked rows.
    _atomic_write(archive, (json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)+"\n").encode())
    return payload
