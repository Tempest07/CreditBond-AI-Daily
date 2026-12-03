"""Table-based email digest built from the same report JSON as the accepted attachments."""
from __future__ import annotations

from dataclasses import dataclass
from html import escape
from math import isfinite

from creditbond_ai.model_editions import EDITION_IDENTITIES
from daily_report_utils import fmt_bp, fmt_pct, fmt_yield, report_date


TENORS = (("3年", "3Y", "AAA3Y"), ("5年", "5Y", "AAA5Y"),
          ("10年", "10Y", "AAA10Y"), ("20年", "20Y", "AAAp20Y"))
STATES = {
    "ACTION_STRONG": "出手 · 一级强信号", "ACTION_STANDARD": "出手 · 常规精选",
    "IN_FLIGHT": "在途跟踪", "LOW_VOL_CARRY": "低波票息期", "ABSTAIN_GUARD": "分歧/高波观望期",
}
INK = "#1c1917"
MUTED = "#78716c"
BULL = "#b91c1c"
BEAR = "#147a53"
CELL = "padding:5px 3px;border-bottom:1px solid #e4e0d8;vertical-align:middle;"
TABLE = 'cellpadding="0" cellspacing="0" border="0"'


def _number(value):
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return number if isfinite(number) else None


@dataclass(frozen=True)
class StrictSignal:
    active: bool | None
    direction: str
    probability: float | None


def _strict_signals(report):
    market = {row["label"]: row for row in (report.get("market_snapshot") or {}).get("tenors", [])}
    baseline = (report.get("forecast_groups") or {}).get("baseline", {}).get("tenors", {})
    signals = {}
    for tenor, _, _ in TENORS:
        archived = market.get(tenor, {}).get("ensemble_prediction") or {}
        probs = baseline.get(tenor, {}).get("probabilities") or archived.get("probabilities") or {}
        bull, bear = _number(probs.get("看多")), _number(probs.get("看空"))
        if bull is None or bear is None:
            signals[tenor] = StrictSignal(None, "", None)
            continue
        direction = "看多" if bull >= bear else "看空"
        # Use the issued activation decision. A directional probability alone is not a strict signal.
        active = archived.get("is_active")
        if not isinstance(active, bool):
            active = {"看多": True, "看空": True, "震荡": False}.get(archived.get("threshold_prediction"))
        signals[tenor] = StrictSignal(active, direction, max(bull, bear))
    return signals


def _overview(signals):
    parts = []
    for direction in ("看多", "看空"):
        terms = [short for tenor, short, _ in TENORS
                 if signals[tenor].active and signals[tenor].direction == direction]
        if terms:
            parts.append("、".join(terms) + " " + direction)
    missing = [short for tenor, short, _ in TENORS if signals[tenor].active is None]
    if missing:
        parts.append("、".join(missing) + " 待核")
    return " / ".join(parts) or "四期限均观望"


def _span(text, color=INK):
    return f'<span style="color:{color};white-space:nowrap;">{escape(text)}</span>'


def _signal_parts(signal):
    if signal.probability is None:
        return "待核", "待核"
    probability = fmt_pct(signal.probability)
    color = BULL if signal.direction == "看多" else BEAR
    if signal.active:
        return f"{_span(signal.direction, color)}&nbsp;{probability}", f"{signal.direction} {probability}"
    tilt = signal.direction.replace("看", "偏")
    prefix = "待核·" if signal.active is None else ""
    label = "待核" if signal.active is None else "观望"
    return f"{prefix}{_span(tilt, color)}&nbsp;{probability}", f"{label}·{tilt} {probability}"


def _cell(content, numeric=False):
    align = "right" if numeric else "left"
    return f'<td align="{align}" style="{CELL}color:{INK};">{content}</td>'


def build_email_digest(report, reports, *, has_html_attachment=False, pdf_count=2):
    """Return matching HTML and plain-text summaries without reading presentation files."""
    dates = [("发报日", report_date(report)), ("估值日", report.get("valuation_date")),
             ("到期日", report.get("evaluation_end_date"))]
    editions = []
    for item in reports or [report]:
        key = (item.get("model_edition") or {}).get("key")
        name = EDITION_IDENTITIES[key][0] if key in EDITION_IDENTITIES else "主模型"
        editions.append((name, _strict_signals(item)))
    names = " / ".join(name for name, _ in editions)
    shadow = report.get("selective_shadow") or {}
    ready = shadow.get("status") == "ok"
    state = STATES.get(shadow.get("market_state"), "待核") if ready else "数据待补"
    ncd = {"verified": "已核验", "missing_fallback": "核验缺失，按纯曲线放行"}.get(
        shadow.get("ncd_status") if ready else None, "待核验")
    shadow_summary = f"{state} · 1Y 存单{ncd}"
    shadow_rows = {row["tenor"]: row for row in shadow.get("rows", [])} if ready else {}
    market = {row["label"]: row for row in (report.get("market_snapshot") or {}).get("tenors", [])}
    conclusions = [(name, _overview(signals)) for name, signals in editions]
    # checked_editions supplies the same ordering used by the two lines in each cell.
    order = "上 多模型<br>下 多种子" if len(editions) == 2 else escape(names)
    guide = ""
    if pdf_count:
        guide = (f"随信双版 PDF 各 2 页 A4（{names}），" if reports else "随信 PDF ")
        guide += "含严格方向散点图、20 日驱动拆解与曲线形态。"
    guide += "折叠审计附录见随附的主版本 HTML。" if has_html_attachment else "折叠审计附录见网页版日报。"

    lines = ["信用债策略日报 · " + names, " / ".join(f"{k} {v or '—'}" for k, v in dates),
             "主模型严格方向（基线）", *(f"{k}　{v}" for k, v in conclusions),
             "精选低频旁路　" + shadow_summary, "", "四期限摘要（1D / 5D / 20D，bp）"]
    rows = []
    for tenor, short, key in TENORS:
        quote = market.get(tenor, {})
        if quote.get("available") is False:
            quote = {}
        rating = "AAA+" if tenor == "20年" else "AAA"
        latest = fmt_yield(quote.get("latest_yield"))
        deltas = [_number(quote.get(f"change_{n}d_bp")) for n in (1, 5, 20)]
        changes = [fmt_bp(d).removesuffix(" bp") for d in deltas]
        moves = " / ".join(_span(value, BEAR if d and d > 0 else BULL if d and d < 0 else INK)
                           for value, d in zip(changes, deltas))
        strict = [_signal_parts(signals[tenor]) for _, signals in editions]
        side = shadow_rows.get(key, {})
        status = STATES.get(side.get("state"), "待核")
        if side.get("state") == "ABSTAIN_GUARD":
            status = "风控观望"
        if side.get("state") in ("ACTION_STRONG", "ACTION_STANDARD", "IN_FLIGHT"):
            direction = (side.get("flight") or {}).get("direction") if side["state"] == "IN_FLIGHT" else side.get("direction")
            if direction in (1, -1):
                status += " · " + ("看空" if direction == 1 else "看多")
        snr = _number(side.get("snr"))
        strength = f"SNR {snr:.2f}" if snr is not None else "SNR —"
        rows.append("<tr>" + _cell(f"<strong>{short}</strong><br>{rating}") + _cell(latest, True)
                    + _cell(moves, True) + _cell("<br>".join(markup for markup, _ in strict))
                    + _cell(f"{escape(status)}<br>{_span(strength)}") + "</tr>")
        by_edition = " / ".join(f"{name} {pair[1]}" for (name, _), pair in zip(editions, strict))
        lines.append(f"{short} {rating}　{latest}　{' / '.join(changes)} bp　{by_edition}　{status} {strength}")
    lines.extend(["", guide])

    date_cells = "".join(f'<td width="33%" style="padding:0 3px;color:{MUTED};font-size:11px;">{key}<br>'
                         f'<strong style="color:{INK};font-size:13px;">{escape(str(value or "—"))}</strong></td>'
                         for key, value in dates)
    summary_rows = "".join(f'<tr><td style="padding:2px 8px 2px 0;color:#44403c;">{name}</td>'
                           f'<td style="padding:2px 0;color:{INK};">{escape(summary)}</td></tr>'
                           for name, summary in conclusions)
    headings = [("期限", 11, "left"), ("最新收益率", 17, "right"), ("1D / 5D / 20D<br>（bp）", 23, "right"),
                (f"基线严格信号<br>{order}", 28, "left"), ("精选旁路<br>状态 / SNR", 21, "left")]
    headers = "".join(f'<th scope="col" width="{width}%" align="{align}" bgcolor="#faf8f5" '
                      f'style="{CELL}background-color:#faf8f5;color:#44403c;font-size:11px;">{label}</th>'
                      for label, width, align in headings)
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="format-detection" content="telephone=no,date=no,address=no,email=no"></head>
<body style="margin:0;padding:0;background-color:#f3f1ec;">
<table role="presentation" width="100%" {TABLE} bgcolor="#f3f1ec" style="width:100%;background-color:#f3f1ec;">
<tr><td align="center" style="padding:3px;">
<!--[if mso]><table role="presentation" width="680" align="center" cellpadding="0" cellspacing="0" border="0"><tr><td><![endif]-->
<table role="presentation" width="100%" align="center" {TABLE} bgcolor="#ffffff" style="width:100%;max-width:680px;background-color:#ffffff;border:1px solid #e4e0d8;border-top:3px solid #1c1917;font-family:Arial,'Microsoft YaHei',sans-serif;font-size:13px;line-height:1.45;color:#1c1917;">
<tr><td style="padding:10px 10px 6px;color:#1c1917;"><strong style="font-size:20px;">信用债策略日报</strong>&nbsp;&nbsp;
<span style="font-size:12px;color:#78716c;">{escape(names)}</span></td></tr>
<tr><td style="padding:0 7px 8px;"><table role="presentation" width="100%" {TABLE}><tr>{date_cells}</tr></table></td></tr>
<tr><td style="padding:0 8px 10px;"><table role="presentation" width="100%" {TABLE} bgcolor="#faf8f5" style="background-color:#faf8f5;border-left:4px solid #9a6b38;">
<tr><td style="padding:8px 10px;color:#1c1917;"><strong>主模型严格方向（基线）</strong>&nbsp;<span style="font-size:11px;color:#78716c;">偏多、偏空为观望</span>
<table role="presentation" {TABLE}>{summary_rows}</table>
<strong>精选低频旁路</strong>&nbsp;&nbsp;{escape(shadow_summary)}</td></tr></table></td></tr>
<tr><td style="padding:0 7px 8px;"><table width="100%" {TABLE} aria-label="四期限摘要" style="width:100%;table-layout:fixed;border-collapse:collapse;border-top:1px solid #1c1917;font-size:12px;">
<thead><tr>{headers}</tr></thead><tbody>{''.join(rows)}</tbody></table></td></tr>
<tr><td bgcolor="#faf8f5" style="padding:9px 10px;background-color:#faf8f5;color:#44403c;font-size:12px;"><strong>附件导览</strong>&nbsp;&nbsp;{escape(guide)}</td></tr>
</table><!--[if mso]></td></tr></table><![endif]-->
</td></tr></table></body></html>"""
    return html, "\n".join(lines)
