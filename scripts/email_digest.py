"""Compact email-safe presentation of the issued multi-model report and selective signals."""
from __future__ import annotations

from html import escape
from itertools import pairwise
from math import isfinite
import re

from creditbond_ai.institutional_daily_report import _drift_digest, _h1_digest, _h5_digest, _shadow_ncd_note
from daily_report_utils import fmt_bp, fmt_pct, fmt_yield, report_date


TENORS = (("3年", "3Y", "AAA3Y"), ("5年", "5Y", "AAA5Y"),
          ("10年", "10Y", "AAA10Y"), ("20年", "20Y", "AAAp20Y"))
STATES = {"ACTION_STRONG": "明确出手 · 一级强信号", "ACTION_STANDARD": "明确出手 · 常规精选",
          "IN_FLIGHT": "在途跟踪", "LOW_VOL_CARRY": "低波票息期", "ABSTAIN_GUARD": "分歧/高波观望期"}
INK, BULL, BEAR = "#1c1917", "#b91c1c", "#147a53"
TABLE = 'width="100%" cellpadding="0" cellspacing="0" border="0"'
CELL = "padding:5px 4px;border-bottom:1px solid #e4e0d8;vertical-align:top;"
UNSET = "待核"


def _number(value):
    try:
        n = float(value)
    except (ValueError, TypeError):
        return None
    return n if isfinite(n) else None


def _diff(long, short, scale=1):
    a, b = _number(long), _number(short)
    return (a - b) * scale if a is not None and b is not None else None


def _component(bp):
    value = _number(bp)
    return f"{value:+.2f} bp" if value is not None else "—"


def _markup(text, *, color_moves=False):
    # Escape at the individual text boundary. Only a direction word or a signed change is colored.
    pattern = r"(看多|看空|偏多|偏空|[+-]\d+(?:\.\d+)?)" if color_moves else r"(看多|看空|偏多|偏空)"
    pieces = re.split(pattern, text)
    for i, value in enumerate(pieces):
        if i % 2:
            color = BULL if value in ("看多", "偏多") or value.startswith("-") else BEAR
            pieces[i] = f'<span style="color:{color};">{escape(value)}</span>'
        else:
            pieces[i] = escape(value).replace("\n", "<br>")
    return "".join(pieces)


def _table(title, headers, widths, rows, *, notes=(), moves=()):
    """Render rows and optional full-width tenor notes in HTML and text from one set of strings."""
    heading = "".join(
        f'<th scope="col" width="{width}%" align="left" bgcolor="#faf8f5" '
        f'style="{CELL}background-color:#faf8f5;color:#44403c;font-size:11px;">{_markup(name)}</th>'
        for name, width in zip(headers, widths, strict=True))
    body, plain = [], [title, " | ".join(h.replace("\n", " ") for h in headers)]
    for i, row in enumerate(rows):
        body.append("<tr>" + "".join(f'<td style="{CELL}color:{INK};">{_markup(v, color_moves=j in moves)}</td>'
                                     for j, v in enumerate(row)) + "</tr>")
        plain.append(" | ".join(v.replace("\n", " · ") for v in row))
        if notes:
            note = notes[i]
            body.append(f'<tr><td colspan="{len(headers)}" style="{CELL}color:#78716c;font-size:11px;">'
                        f'{_markup(note)}</td></tr>')
            plain.append("  " + note)
    html = (f'<tr><td style="padding:7px 8px 2px;"><strong style="font-size:14px;color:{INK};">{escape(title)}</strong>'
            f'<table {TABLE} aria-label="{escape(title)}" style="width:100%;table-layout:fixed;border-collapse:collapse;'
            f'border-top:1px solid {INK};font-size:12px;overflow-wrap:anywhere;word-break:break-word;">'
            f'<thead><tr>{heading}</tr></thead><tbody>{"".join(body)}</tbody></table></td></tr>')
    return html, "\n".join(plain)


def _strict(term, baseline):
    issued = term.get("ensemble_prediction") or {}
    probs = baseline.get("probabilities") or issued.get("probabilities") or {}
    bull, bear, neutral = (_number(probs.get(k)) for k in ("看多", "看空", "震荡"))
    if bull is None or bear is None:
        return None, None, UNSET
    direction = "看多" if bull >= bear else "看空"
    p = max(bull, bear)
    active = issued.get("is_active")
    if not isinstance(active, bool):
        active = {"看多": True, "看空": True, "震荡": False}.get(issued.get("threshold_prediction"))
    status = {True: "已激活", False: "观望", None: "激活待核"}[active]
    margin = f"较震荡 {(p - neutral) * 100:+.1f}pp" if neutral is not None else "震荡优势待核"
    tilt = direction if active else direction.replace("看", "偏")
    return active, direction, f"{status} · {tilt} {fmt_pct(p)}\n{margin}"


def _group_note(groups, tenor, base_direction):
    sides = [{"收益率下行": "看多", "收益率上行": "看空"}.get(
        groups.get(group, {}).get("tenors", {}).get(tenor, {}).get("direction"), UNSET)
        for group in ("recent_fit", "formula_residual")]
    labels = f"近期拟合 {sides[0]} / 公式纠错 {sides[1]}"
    if UNSET in sides or base_direction is None:
        return labels + " · 一致性待核"
    return labels + (" · 三组方向一致" if all(x == base_direction for x in sides) else " · 三组方向分化")


def _shadow_summary(shadow):
    if shadow.get("status") != "ok":
        return f"旁路数据待补（{shadow.get('reason') or '未取得当期结果'}） · 1Y 存单待核验 · 结算记录待核"
    record = (shadow.get("statistics") or {}).get("primary") or {}
    n = record.get("n")
    book = "回放" if shadow.get("mode") == "replay" else "前瞻"
    if n == 0:
        settled = "累计非零结算 0 笔，胜率待首笔结算"
    elif n is not None:
        settled = f"累计非零结算 {n} 笔，胜率 {fmt_pct(record.get('win_rate'))}"
    else:
        settled = "累计结算待核"
    ncd = shadow.get("ncd_status")
    ncd_status = {"verified": "已核验", "missing_fallback": "缺失，按纯曲线放行"}.get(ncd, "待核验")
    reason = _shadow_ncd_note(shadow) if ncd in ("verified", "missing_fallback") else "无当期回执"
    return (f"{STATES.get(shadow.get('market_state'), UNSET)} · 1Y 存单{ncd_status}（{reason}）\n"
            f"{book}{settled} · 近 {record.get('recent_sessions') or 60} 个开市日 {record.get('recent_n', '—')} 笔")


def _shadow_detail(label, side):
    if not side:
        return (label + "\n待核", "未取得公式结果", "历史分位待核", "旁路本期未出具结果")
    state = STATES.get(side.get("state"), UNSET)
    if side.get("state") == "IN_FLIGHT":
        flight = side.get("flight") or {}
        origin = {-1: "看多", 1: "看空"}.get(flight.get("direction"), UNSET)
        state += f"\n{origin} 第 {flight.get('day', '—')}/5 日，已兑现 {fmt_bp(flight.get('directed_bp'))}"
        if flight.get("warning"):
            state += " · 动能衰减预警"
    tilt = {-1: "公式偏多", 1: "公式偏空", 0: "公式持平"}.get(side.get("direction"), "公式待核")
    agreement = side.get("agreement_count")
    consensus = f"{agreement}/4 同向" if agreement is not None else "共振待核"
    forecast = f"{tilt} · {consensus}\n预计 {fmt_bp(side.get('pred_bp'))}"
    snr, cutoff = _number(side.get("snr")), _number(side.get("threshold20"))
    score = f"SNR {snr:.2f}" if snr is not None else "SNR —"
    threshold = "80%线待核" if snr is None or cutoff is None else f"{'已达' if snr >= cutoff else '未达'}80%线 {cutoff:.2f}"
    score += f"\n历史 {fmt_pct(side.get('snr_pct'))}\n{threshold}"
    reasons = side.get("reasons")
    note = "；".join(reasons) if reasons else ("无否决" if reasons == [] else "原因待核")
    return label + "\n" + state, forecast, score, note


def _slopes(quotes):
    slopes = []
    for a, b in pairwise(quotes):
        level = _diff(b.get("latest_yield"), a.get("latest_yield"), 100)
        change = _diff(b.get("change_20d_bp"), a.get("change_20d_bp"))
        move = "20日变化待核"
        if level is not None and change is not None:
            change = round(change, 1)
            move = "20日持平 0.0 bp" if not change else f"20日{'变陡' if change > 0 else '变平'} {abs(change):.1f} bp"
        slopes.append(fmt_bp(level) + "\n" + move)
    return slopes


def build_email_digest(report, reports, *, has_html_attachment=False, pdf_count=1):
    """Render only the primary multi-model JSON. Accepted HTML/PDF contents are never body inputs."""
    primary_key = (report.get("model_edition") or {}).get("key")
    if primary_key not in (None, "multi_model") or any(
        (r.get("model_edition") or {}).get("key") != "multi_model" for r in reports or ()
    ):
        raise ValueError("邮件摘要只接受当期多模型版。")
    title = "信用债策略日报 · 多模型版"
    dates = [("发报日", report_date(report)), ("估值日", report.get("valuation_date")), ("到期日", report.get("evaluation_end_date"))]
    groups = report.get("forecast_groups") or {}
    baseline = (groups.get("baseline") or {}).get("tenors") or {}
    market = {t.get("label"): t for t in (report.get("market_snapshot") or {}).get("tenors", [])}
    shadow = report.get("selective_shadow") or {}
    shadow_rows = {s.get("tenor"): s for s in shadow.get("rows", [])} if shadow.get("status") == "ok" else {}
    quotes, terms, alternatives, shadow_table, drivers = [], [], [], [], []
    statuses = []
    for term, short, key in TENORS:
        label = f"{short} {'AAA+' if short == '20Y' else 'AAA'}"
        data = market.get(term, {})
        quote = {} if data.get("available") is False else data
        quotes.append(quote)
        active, direction, signal = _strict(data, baseline.get(term, {}))
        if active:
            statuses.append(f"{short} {direction}已激活")
        elif active is None:
            statuses.append(f"{short} 待核")
        alternatives.append(_group_note(groups, term, direction))
        side = shadow_rows.get(key, {})
        changes = " / ".join(fmt_bp(quote.get(f"change_{n}d_bp")).removesuffix(" bp") for n in (1, 5, 20))
        spread = side.get("spread_bp") if _number(quote.get("spread_latest_bp")) is None else quote["spread_latest_bp"]
        terms.append((label + "\n" + fmt_yield(quote.get("latest_yield")), changes,
                      f"{fmt_bp(spread)}\n{fmt_pct(side.get('spread_pct60'))} / {fmt_pct(side.get('spread_pct250'))}", signal))
        shadow_table.append(_shadow_detail(label, side))
        net, credit = quote.get("change_20d_bp"), quote.get("spread_change_20d_bp")
        drivers.append((label, _component(_diff(net, credit)), _component(credit), _component(net)))

    if 0 < len(statuses) < len(TENORS):
        statuses.append(f"其余 {len(TENORS) - len(statuses)} 个期限观望")
    strict = "、".join(statuses) or "四期限均观望"
    side_summary = _shadow_summary(shadow)
    governance = report.get("model_governance") or {}
    h5, theta = _h5_digest(report, [q for q in quotes if q])
    drift = _drift_digest(governance)[1]
    action = (governance.get("retrain_decision") or {}).get("action") or "建议待核"
    sections = [
        _table("四期限行情与主模型", ("期限 / 收益率", "1D / 5D / 20D\n（bp）", "信用利差\n60 / 250 日分位", "基线严格信号"),
               (20, 22, 27, 31), terms, notes=alternatives, moves=(1,)),
        _table("精选低频旁路明细", ("期限 / 状态", "公式方向 / 共振", "SNR / 历史分位", "拦截 / 否决原因"),
               (23, 26, 24, 27), shadow_table),
        _table("20 日变动驱动拆解", ("期限", "国债利率端", "信用利差端", "净变动"), (25, 25, 25, 25), drivers, moves=(1, 2, 3)),
        _table("曲线斜率", ("5Y-3Y", "10Y-5Y", "20Y-10Y"), (33, 33, 34), [_slopes(quotes)]),
        _table("复盘与模型治理", ("项目", "最新记录"), (22, 78),
               [("H5 结算", f"{h5} · {theta}"), ("H1 复盘", _h1_digest(report)),
                ("数据漂移", drift), ("建议动作", action)]),
    ]
    guide = "随信附多模型版 2 页 A4 PDF（含严格方向散点图、驱动拆解图与曲线形态）。" if pdf_count else ""
    if has_html_attachment:
        guide += "随附多模型版 HTML 含折叠审计附录。"
    elif guide:
        guide += "折叠审计附录见网页版日报。"
    plain = [title, " / ".join(f"{k} {v or '—'}" for k, v in dates), f"主模型严格方向　{strict}", f"精选低频旁路　{side_summary}"]
    plain.extend(t for _, t in sections)
    if guide:
        plain.append(guide)
    date_cells = "".join(f'<td width="33%" style="padding:0 3px;color:#78716c;font-size:11px;">{key}<br>'
                         f'<strong style="color:{INK};font-size:13px;">{escape(str(value or "—"))}</strong></td>' for key, value in dates)
    guide_row = (f'<tr><td bgcolor="#faf8f5" style="padding:8px 10px;color:#44403c;background-color:#faf8f5;font-size:12px;">'
                 f'<strong>附件导览</strong>&nbsp;&nbsp;{escape(guide)}</td></tr>') if guide else ""
    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><meta name="format-detection" content="telephone=no,date=no,address=no,email=no"></head>
<body style="margin:0;padding:0;background-color:#f3f1ec;"><table role="presentation" {TABLE} bgcolor="#f3f1ec" style="width:100%;background-color:#f3f1ec;"><tr><td align="center" style="padding:3px;">
<!--[if mso]><table role="presentation" width="680" align="center" cellpadding="0" cellspacing="0" border="0"><tr><td><![endif]-->
<table role="presentation" {TABLE} align="center" bgcolor="#ffffff" style="width:100%;max-width:680px;background-color:#ffffff;border:1px solid #e4e0d8;border-top:3px solid #1c1917;font-family:Arial,'Microsoft YaHei',sans-serif;font-size:13px;line-height:1.45;color:#1c1917;">
<tr><td style="padding:10px 10px 6px;"><strong style="font-size:19px;">{title}</strong></td></tr>
<tr><td style="padding:0 7px 8px;"><table role="presentation" {TABLE}><tr>{date_cells}</tr></table></td></tr>
<tr><td style="padding:0 8px 5px;"><table role="presentation" {TABLE} bgcolor="#faf8f5" style="background-color:#faf8f5;border-left:4px solid #9a6b38;">
<tr><td style="padding:6px 9px 2px;"><strong>主模型严格方向</strong>&nbsp;&nbsp;{_markup(strict)}</td></tr>
<tr><td style="padding:2px 9px 6px;overflow-wrap:anywhere;"><strong>精选低频旁路</strong>&nbsp;&nbsp;{_markup(side_summary)}</td></tr></table></td></tr>
{''.join(h for h, _ in sections)}{guide_row}</table><!--[if mso]></td></tr></table><![endif]--></td></tr></table></body></html>"""
    return html, "\n\n".join(plain)
