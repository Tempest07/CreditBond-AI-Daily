"""Compact email-safe presentation of the issued multi-model report and selective signals."""
from __future__ import annotations

from html import escape
from itertools import pairwise
from math import isfinite
import re

from creditbond_ai.email_charts import CHARTS
from creditbond_ai.institutional_daily_report import _drift_digest, _h1_digest, _h5_digest, _shadow_ncd_note
from daily_report_utils import fmt_bp, fmt_pct, fmt_yield, report_date


TENORS = (("3年", "3Y", "AAA3Y"), ("5年", "5Y", "AAA5Y"),
          ("10年", "10Y", "AAA10Y"), ("20年", "20Y", "AAAp20Y"))
STATES = {"ACTION_STRONG": "明确出手 · 一级强信号", "ACTION_STANDARD": "明确出手 · 常规精选",
          "IN_FLIGHT": "在途跟踪", "LOW_VOL_CARRY": "低波票息期", "ABSTAIN_GUARD": "分歧/高波观望期"}
INK, BULL, BEAR = "#1c1917", "#b91c1c", "#147a53"
UNSET = "待核"
GOLD, SOFT, LINE, MUTED = "#9a6b38", "#faf8f5", "#e7e5e0", "#78716c"
SMALL = f"font-size:11px;color:{MUTED};"
FIXED = "width:100%;table-layout:fixed;overflow-wrap:anywhere;word-break:break-word;"
TABLE = 'width="100%" cellpadding="0" cellspacing="0" border="0"'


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


def _layout(rows, style="", label=""):
    name = f' aria-label="{escape(label)}"' if label else ""
    return f'<table role="presentation"{name} {TABLE} style="{FIXED}{style}">{rows}</table>'


def _row(content, style=""):
    return f'<tr><td style="{style}">{content}</td></tr>'


def _gap(height):
    return f'<tr aria-hidden="true"><td height="{height}" style="height:{height}px;font-size:0;line-height:{height}px;">&nbsp;</td></tr>'


def _badge(label, *, color="#44403c", fill="#ffffff", border=LINE):
    return (f'<span style="display:inline-block;background-color:{fill};border:1px solid {border};'
            f'border-radius:4px;padding:2px 5px;color:{color};font-size:11px;font-weight:600;">{escape(label)}</span>')


def _card(content, *, fill=SOFT, border="", padding="14px"):
    return _layout(_row(content, f"padding:{padding};"), f"background-color:{fill};border:1px solid {LINE};border-radius:6px;{border}")


def _title(number, title, legend):
    return _layout(f'<tr><td width="52%" style="font-size:15px;font-weight:bold;">'
                   f'<span style="color:{GOLD};">{number}</span>&nbsp;&nbsp;{title}</td>'
                   f'<td align="right" style="{SMALL}">{legend}</td></tr>')


def _data_table(label, headers, rows, widths, right=(), *, padding="5px 3px", rules=True):
    def cells(values, tag):
        result = []
        for i, (value, width) in enumerate(zip(values, widths, strict=True)):
            align = "right" if i in right else "left"
            header = tag == "th"
            style = (f"vertical-align:top;text-align:{align};padding:{padding};"
                     + (f"border-bottom:1px solid {LINE};" if rules else "")
                     + (f"color:{MUTED};font-size:11px;font-weight:500;" if header else f"color:{INK};"))
            scope = ' scope="col"' if header else ""
            result.append(f'<{tag}{scope} width="{width}%" align="{align}" style="{style}">{value}</{tag}>')
        return "<tr>" + "".join(result) + "</tr>"
    return (f'<table {TABLE} aria-label="{escape(label)}" style="{FIXED}border-collapse:collapse;'
            + ("border-top:1.5px solid #1c1917;" if rules else "")
            + f'font-size:12px;"><thead>{cells(headers, "th")}</thead><tbody>'
            + "".join(cells(row, "td") for row in rows) + "</tbody></table>")


def _chart(sources, key, alt, fallback):
    src = sources.get(key)
    if src not in (f"cid:{CHARTS[key]}", f"email_chart_{key}.png", f"./email_chart_{key}.png"):
        return fallback
    return f'<img src="{escape(src)}" width="100%" alt="{escape(alt)}" style="display:block;width:100%;height:auto;border:0;">'


def _bar(parts, label, height):
    segments = []
    for fraction, color, tick in parts:
        if fraction <= 0:
            continue
        width = f"{fraction * 100:.8f}".rstrip("0").rstrip(".") + "%"
        stroke = "border-left:1px solid #78716c;" if tick else ""
        segments.append(f'<td width="{width}" height="{height}" bgcolor="{color}" style="width:{width};'
                        f'background-color:{color};height:{height}px;line-height:{height}px;font-size:0;{stroke}">&nbsp;</td>')
    return _layout("<tr>" + "".join(segments) + "</tr>", "border-collapse:collapse;", label=label)


def _signal_colors(active, direction):
    if active and direction == "看多":
        return BULL, "#fef2f2", "#c83232"
    if active and direction == "看空":
        return BEAR, "#ecfdf5", "#16855a"
    return MUTED, "#ffffff", "#d6d3cc"


def _symbol(active, direction):
    if active is None or direction is None:
        return "—"
    if direction == "看多":
        return "▲" if active else "△"
    return "▼" if active else "▽"


def _numeric_text(text, color):
    return f'<span style="color:{color};">{escape(text)}</span>'


def _legend_row(keys):
    return _row("&nbsp;&nbsp;".join(_numeric_text(name, color) for name, color in keys),
                "padding-top:4px;font-size:11px;")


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


def _shadow_status(shadow):
    if shadow.get("status") != "ok":
        return ("旁路数据待补", str(shadow.get("reason") or "未取得当期结果"),
                "待核验", "无当期回执", "结算记录待核", "近 60 个开市日笔数待核")
    record = (shadow.get("statistics") or {}).get("primary") or {}
    n = record.get("n")
    if n == 0:
        settled = "0 笔（待首笔结算）"
    elif n is not None:
        settled = f"累计非零结算 {n} 笔，胜率 {fmt_pct(record.get('win_rate'))}"
    else:
        settled = "累计结算待核"
    ncd = shadow.get("ncd_status")
    ncd_status = {"verified": "已核验", "missing_fallback": "缺失，按纯曲线放行"}.get(ncd, "待核验")
    reason = _shadow_ncd_note(shadow) if ncd in ("verified", "missing_fallback") else "无当期回执"
    mode = "离线回放" if shadow.get("mode") == "replay" else "前瞻观察"
    recent = f"近 {record.get('recent_sessions') or 60} 个开市日 {record.get('recent_n', '—')} 笔"
    return STATES.get(shadow.get("market_state"), UNSET), mode, ncd_status, reason, settled, recent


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
    if side.get("state") == "ABSTAIN_GUARD":
        state = "高波观望" if "高波动" in note else "分歧观望"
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


def _tenor_card(label, term, groups, quote, side, decision):
    active, direction, signal = decision
    probs = groups.get("baseline", {}).get("tenors", {}).get(term, {}).get("probabilities") or (
        quote.get("ensemble_prediction") or {}).get("probabilities") or {}
    color, fill, border = _signal_colors(active, direction)
    state = direction + "已激活" if active else ("未激活" if active is False else UNSET)
    symbol = _symbol(active, direction)
    heading = _layout(f'<tr><td width="63%" style="font-size:15px;"><strong>{term}　{label.split()[1]}</strong>'
                      f'&nbsp;&nbsp;<strong>{fmt_yield(quote.get("latest_yield"))}</strong></td>'
                      f'<td align="right">{_badge(symbol+" "+state, color=color, fill=fill, border=border)}</td></tr>')
    directions = (("看多", "#c83232", BULL, "left"), ("看空", "#16855a", BEAR, "center"),
                  ("震荡", "#d6d3d1", MUTED, "right"))
    values = [_number(probs.get(k)) for k, *_ in directions]
    bars = ""
    if all(p is not None and 0 <= p <= 1 for p in values) and abs(sum(values) - 1) < 1e-5:
        bars = _bar([(p, bar, False) for p, (_, bar, _, _) in zip(values, directions)], "基线三类概率", 6)
    counts = [f"{k[-1] if k != '震荡' else '震'} {fmt_pct(p)}" for p, (k, *_) in zip(values, directions)]
    numbers = _layout("<tr>" + "".join(f'<td align="{align}" style="padding-top:3px;color:{ink};font-size:12px;">{v}</td>'
                                        for v, (_, _, ink, align) in zip(counts, directions)) + "</tr>")
    group_rows = []
    plain = [f"{label}　{fmt_yield(quote.get('latest_yield'))}　{signal.replace(chr(10), ' · ')}",
             " / ".join(counts), "模型组 | 方向 | 上行 | 下行 | 震荡"]
    for key, name in (("baseline", "基线模型"), ("recent_fit", "近期拟合模型"), ("formula_residual", "公式估计＋模型纠错")):
        entry = groups.get(key, {}).get("tenors", {}).get(term, {})
        group_p = entry.get("probabilities") or (probs if key == "baseline" else {})
        known_side = direction if key == "baseline" and direction is not None else UNSET
        side_name = {"收益率上行": "看空", "收益率下行": "看多", "震荡": "震荡"}.get(entry.get("direction"), known_side)
        ps = [fmt_pct(group_p.get(k)) for k in ("看空", "看多", "震荡")]
        group_rows.append((name, _markup(side_name), *ps))
        plain.append(" | ".join((name, side_name, *ps)))
    group_table = _data_table(f"{label}三组方向与概率", ("模型组", "方向", "上行", "下行", "震荡"),
                              group_rows, (34, 14, 18, 17, 17), (2, 3, 4), rules=False, padding="3px 2px")
    note = _group_note(groups, term, direction)
    strict_note = signal.split("\n")[-1] if direction else UNSET
    changes = [fmt_bp(quote.get(f"change_{n}d_bp")).removesuffix(" bp") for n in (1, 5, 20)]
    move_line = "　".join(f"{n}D {v}" for n, v in zip((1, 5, 20), changes)) + " bp"
    level = quote.get("spread_latest_bp") if _number(quote.get("spread_latest_bp")) is not None else side.get("spread_bp")
    spread = (f"信用利差 {fmt_bp(level)}　60/250日分位 "
              f"{fmt_pct(side.get('spread_pct60'))} / {fmt_pct(side.get('spread_pct250'))}")
    contents = _layout(_row(heading) + _gap(10) + _row(bars + numbers) + _gap(7) + _row(group_table)
                       + _row(_markup(note.split(" · ")[-1]) + "&nbsp;·&nbsp;" + escape(strict_note), SMALL)
                       + _gap(8) + _row(_markup(move_line, color_moves=True) + "<br>" + escape(spread),
                                       "padding-top:8px;border-top:1px solid #f0ede7;font-size:12px;"))
    plain.extend((note, move_line, spread))
    hero_cap = (f'<td width="25%" align="center" style="padding:0 2px;"><table {TABLE} role="presentation" '
                f'style="{FIXED}background-color:{fill};border:1px solid {border};border-radius:4px;"><tr><td align="center" '
                f'style="padding:4px 1px;color:{color};font-size:11px;"><strong>{label.split()[0]}</strong><br>'
                f'{symbol}&nbsp;{fmt_pct(probs.get(direction))}</td></tr></table></td>')
    return _card(contents, fill="#ffffff", border=f"border-top:3px solid {border};", padding="12px 14px"), "\n".join(plain), hero_cap


def _snr_bar(side):
    pct = _number(side.get("snr_pct"))
    if pct is None or not 0 <= pct <= 1:
        return ""
    # The last fifth begins at the P80 line irrespective of the current percentile.
    bounds = sorted({0., pct, .8, 1.})
    parts = [(b-a, GOLD if a < pct else "#e4e0d8", a == .8) for a, b in pairwise(bounds)]
    bar = _bar(parts, "SNR 历史分位与 80% 出手线", 4)
    return _layout(_row(bar, "padding-top:4px;"))


def _shadow_row(label, side):
    term_state, forecast, score, reason = _shadow_detail(label, side)
    state_text = term_state.split("\n")[1:]
    state, *trail = state_text or [UNSET]
    state_chip = _badge(state, fill="#fbf6ec", color="#925e18", border="#e8d6b3")
    status_cell = "<strong>" + label + "</strong><br>" + state_chip
    if trail:
        status_cell += "<br>" + _markup("\n".join(trail))
    cutoff, snr = _number(side.get("threshold20")), _number(side.get("snr"))
    distance = f"还差 {cutoff-snr:.2f}" if snr is not None and cutoff is not None and snr < cutoff else ""
    score += "\n" + distance if distance else ""
    return ((status_cell, _markup(forecast), _markup(score) + _snr_bar(side), _markup(reason)),
            f"{label}　{' · '.join(state_text)} | {forecast.replace(chr(10), ' · ')} | {score.replace(chr(10), ' · ')} | {reason}")


def _slopes_cards(headers, slopes):
    cells = []
    for name, text in zip(headers, slopes, strict=True):
        level, move = text.split("\n")
        color = GOLD if "变陡" in move else BEAR if "变平" in move else MUTED
        inner = _layout(_row(f'<strong>{name}</strong><br>{escape(level)}<br>{_numeric_text(move, color)}',
                             "padding:6px 4px;font-size:11px;"),
                        f"border:1px solid {LINE};border-radius:4px;background-color:#ffffff;")
        cells.append(f'<td width="33%" style="padding:0 2px;vertical-align:top;">{inner}</td>')
    return _layout("<tr>" + "".join(cells) + "</tr>")


def build_email_digest(report, reports, *, has_html_attachment=False, pdf_count=1, chart_sources=None):
    """Render the issued JSON; only explicit, known CID or preview PNG names can become images."""
    primary_key = (report.get("model_edition") or {}).get("key")
    if primary_key not in (None, "multi_model") or any(
        (r.get("model_edition") or {}).get("key") != "multi_model" for r in reports or ()
    ):
        raise ValueError("邮件摘要只接受当期多模型版。")
    sources = chart_sources or {}
    dates = (("发报日", report_date(report)), ("估值日", report.get("valuation_date")), ("到期日", report.get("evaluation_end_date")))
    dates_text = " · ".join(f"{k} {v or '—'}" for k, v in dates)
    title = "信用债策略日报 · 多模型版"
    header = _layout(_row('<strong style="font-size:22px;">信用债策略日报</strong>&nbsp;&nbsp;'
                          + _badge("多模型版", fill=SOFT))
                     + _row(escape(dates_text), f"padding:8px 0 12px;border-bottom:1px solid {LINE};{SMALL}"))
    groups = report.get("forecast_groups") or {}
    market = {t.get("label"): t for t in (report.get("market_snapshot") or {}).get("tenors", [])}
    shadow = report.get("selective_shadow") or {}
    shadow_rows = {s.get("tenor"): s for s in shadow.get("rows", [])} if shadow.get("status") == "ok" else {}
    cards, term_texts, caps = [], [], []
    shadow_html, shadow_text = [], []
    quotes, drivers, statuses = [], [], []
    for term, short, key in TENORS:
        label = f"{short} {'AAA+' if short == '20Y' else 'AAA'}"
        data = market.get(term, {})
        quote = {} if data.get("available") is False else data
        quotes.append(quote)
        side = shadow_rows.get(key, {})
        decision = _strict(data, groups.get("baseline", {}).get("tenors", {}).get(term, {}))
        active, direction, _ = decision
        if active:
            statuses.append(f"{short} {direction}已激活")
        elif active is None:
            statuses.append(f"{short} 待核")
        card, text, cap = _tenor_card(label, term, groups, quote, side, decision)
        cards.append(_row(card))
        term_texts.append(text)
        caps.append(cap)
        shadow_row, shadow_line = _shadow_row(label, side)
        shadow_html.append(shadow_row)
        shadow_text.append(shadow_line)
        net, credit = quote.get("change_20d_bp"), quote.get("spread_change_20d_bp")
        drivers.append((label, _component(_diff(net, credit)), _component(credit), _component(net)))

    if 0 < len(statuses) < len(TENORS):
        statuses.append(f"其余 {len(TENORS) - len(statuses)} 个期限观望")
    strict = "、".join(statuses) or "严格方向观望"
    main_state, mode, ncd, receipt, settlement, recent = _shadow_status(shadow)
    short_state = {"ABSTAIN_GUARD": "观望", "LOW_VOL_CARRY": "低波票息", "IN_FLIGHT": "在途跟踪",
                   "ACTION_STANDARD": "常规出手", "ACTION_STRONG": "强信号出手"}.get(shadow.get("market_state"), UNSET)
    if shadow.get("status") != "ok":
        short_state = UNSET
    headline = f"{strict} · 精选旁路{short_state}"
    hero = _card(_layout(_row("今日综合结论", f"font-size:11px;font-weight:bold;color:{GOLD};") + _gap(6)
                         + _row(_markup(headline), f"font-size:19px;color:{INK};font-weight:bold;")
                         + _gap(12) + _row(_layout("<tr>" + "".join(caps) + "</tr>"))),
                 border=f"border-left:4px solid {GOLD};", padding="14px 16px")
    legend = _numeric_text("▲ 看多", BULL) + " · " + _numeric_text("▼ 看空", BEAR) + " · 实心已激活"
    scatter = _chart(sources, "scatter", "严格方向信号门槛散点图：四期限方向概率与相对震荡优势",
                     f'<span style="{SMALL}">各期限方向概率、相对震荡优势与激活状态见下方卡片。</span>')
    section1 = (_row(_title("01", "严格方向信号门槛", legend)) + _gap(10) + _row(scatter)
                + _gap(12) + _gap(10).join(cards))

    strip_cells = []
    columns = (("主轨状态", main_state, mode), ("1Y 存单核验", ncd, receipt),
               ("前瞻累计结算" if shadow.get("mode") != "replay" else "回放累计结算", settlement, recent))
    for index, (heading, value, sub) in enumerate(columns):
        divider = f"border-right:1px solid {LINE};" if index < len(columns) - 1 else ""
        strip_cells.append(f'<td width="33%" style="vertical-align:top;padding:8px 6px;{divider}"><span style="{SMALL}">{heading}</span>'
                           f'<br><strong>{escape(value)}</strong><br><span style="{SMALL}">{escape(sub)}</span></td>')
    strip = _layout("<tr>" + "".join(strip_cells) + "</tr>", f"background-color:{SOFT};border:1px solid {LINE};")
    side_badge = _badge(f"旁路{short_state} · 存单{ncd}", color="#925e18", fill="#fbf6ec", border="#e8d6b3")
    side_table = _data_table("精选低频旁路明细", ("期限 / 状态", "公式方向 / 共振", "SNR / 分位", "拦截 / 否决原因"),
                             shadow_html, (22, 26, 23, 29), (2,), padding="8px 6px")
    section2 = _row(_title("02", "精选低频信号", side_badge)) + _gap(10) + _row(strip) + _gap(12) + _row(side_table)

    driver_headers = ("期限", "国债利率端", "信用利差端", "净变动")
    driver_table = _data_table("20 日变动驱动拆解", driver_headers,
                               [(r[0], *(_markup(v, color_moves=True) for v in r[1:])) for r in drivers],
                               (25, 25, 25, 25), (1, 2, 3))
    driver_chart = _chart(sources, "drivers", "近20日各期限国债利率端、信用利差端和净变动（bp）", driver_table)
    curve_note = f'<span style="{SMALL}">当期收益率见期限卡；券种间利差与 20 日陡平变化如下。</span>'
    curve_chart = _chart(sources, "curve", "四期限信用收益率截面：20日前与当期估值", curve_note)
    slopes = _slopes(quotes)
    slope_names = ("5Y-3Y", "10Y-5Y", "20Y-10Y")
    driver_keys = (("■ 国债利率端", "#57534e"), ("■ 信用利差端", "#c27803"), ("● 净变动", INK))
    curve_keys = (("━ 当日实线", INK), ("┄ 20日前虚线", MUTED))
    driver_card = _card(_layout(_row("<strong>20日变动拆解</strong>") + _legend_row(driver_keys)
                                + _gap(8) + _row(driver_chart)))
    curve_card = _card(_layout(_row("<strong>曲线形态与期限利差</strong>") + _legend_row(curve_keys)
                               + _gap(8) + _row(curve_chart)
                               + _gap(8) + _row(_slopes_cards(slope_names, slopes))))
    governance = report.get("model_governance") or {}
    h5, theta = _h5_digest(report, [q for q in quotes if q])
    h1 = _h1_digest(report)
    drift = _drift_digest(governance)[1]
    action = (governance.get("retrain_decision") or {}).get("action") or "建议待核"
    h5_line = f"H5 结算　{h5} · {theta}"
    h1_line = "H1 复盘　" + h1
    review = _card(_layout(_row("<strong>信号复盘</strong>") + _gap(6) + _row(escape(h5_line)) + _row(escape(h1_line))))
    drift_level = (governance.get("data_drift") or {}).get("status")
    drift_badge = _badge(drift_level or "漂移待核", color="#925e18", fill="#fbf6ec", border="#e8d6b3")
    drift_detail = drift.removeprefix(drift_level or "").strip(" ·")
    gov_card = _card(_layout(_row("<strong>模型治理</strong>&nbsp;&nbsp;" + drift_badge) + _gap(6)
                             + _row(escape(drift_detail)) + _row(escape(action))), border="border-left:3px solid #b45309;")
    section3 = (_row(_title("03", "驱动拆解与曲线形态", "近 20 日 · bp")) + _gap(10) + _row(driver_card) + _gap(10)
                + _row(curve_card) + _gap(10) + _row(review) + _gap(10) + _row(gov_card))
    guide = "随信附多模型版 2 页 A4 PDF（打印与归档）。" if pdf_count else ""
    guide += "展开 12 模型成员明细与 Top 12 漂移特征请查看网页版日报。"
    if has_html_attachment:
        guide += "本期随附多模型版 HTML。"
    footer = _row(escape(guide), f"padding-top:12px;border-top:1px solid {LINE};font-size:12px;color:#44403c;")
    content = _layout(_gap(20) + _row(header) + _gap(20) + _row(hero) + _gap(22) + section1
                      + _gap(22) + section2 + _gap(22) + section3 + _gap(20) + footer + _gap(20))
    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="format-detection" content="telephone=no,date=no,address=no,email=no"></head>
<body style="margin:0;padding:0;background-color:#f3f1ec;"><table role="presentation" {TABLE} bgcolor="#f3f1ec" style="width:100%;background-color:#f3f1ec;"><tr><td align="center" style="padding:18px 10px;">
<!--[if mso]><table role="presentation" width="680" align="center" cellpadding="0" cellspacing="0" border="0"><tr><td><![endif]-->
<table role="presentation" {TABLE} align="center" bgcolor="#ffffff" style="width:100%;max-width:680px;background-color:#ffffff;border:1px solid #e4e0d8;border-top:3px solid #1c1917;color:#1c1917;font-family:Arial,'Microsoft YaHei',sans-serif;font-size:13px;line-height:1.5;">
<tr><td style="padding:0 20px;">{content}</td></tr></table><!--[if mso]></td></tr></table><![endif]--></td></tr></table></body></html>"""
    plain = [title, dates_text, "今日综合结论　" + headline, "01　严格方向信号门槛", *term_texts,
             "02　精选低频信号", f"主轨 {main_state}（{mode}） · 1Y 存单{ncd}（{receipt}）\n{settlement} · {recent}",
             "\n".join(shadow_text), "03　驱动拆解与曲线形态",
             "20日变动拆解（bp） · 暖灰柱为国债利率端，古铜柱为信用利差端，圆点为净变动\n"
             + " | ".join(driver_headers) + "\n" + "\n".join(" | ".join(r) for r in drivers),
             "曲线形态与期限利差 · 当日实线 / 20日前虚线\n"
             + "\n".join(k + "　" + v.replace("\n", " · ") for k, v in zip(slope_names, slopes)),
             h5_line + "\n" + h1_line, "模型治理　" + drift + "\n" + action, guide]
    return html, "\n\n".join(plain)
