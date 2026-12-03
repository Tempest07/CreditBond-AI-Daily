"""Reader-facing projections of the forecast groups actually issued in each edition."""
from __future__ import annotations

from html import escape
import math
import re

from .model_editions import EDITION_IDENTITIES, MULTI_MODEL_EDITION
from .forecast_groups import COMMON_GROUPS, FORMULA_RESIDUAL, GROUP_NAMES, groups_for_edition


# Reports archived before the formula group's introduction shared these two groups.
GROUPS = {key: GROUP_NAMES[key] for key in COMMON_GROUPS}
TENORS = ("3年", "5年", "10年", "20年")
CLASSES = ("看空", "看多", "震荡")
START = "<!-- forecast-comparison:start -->"
END = "<!-- forecast-comparison:end -->"


def edition_key(report: dict) -> str:
    key = (report.get("model_edition") or {}).get("key")
    if key not in EDITION_IDENTITIES:
        raise ValueError("报告缺少有效的模型版本。")
    return key


def checked_editions(reports: list[dict], primary: dict, *, require_current: bool = False) -> list[dict]:
    keys = [edition_key(r) for r in reports]
    expected = {MULTI_MODEL_EDITION} if require_current else set(EDITION_IDENTITIES)
    if len(keys) != len(expected) or set(keys) != expected or edition_key(primary) not in expected:
        raise ValueError("当期只接受一份多模型版日报。" if require_current else "历史双版日报须完整且每版仅一份。")
    for field in ("valuation_date", "signal_date", "evaluation_end_date", "features_sha256"):
        if not primary.get(field) or any(r.get(field) != primary[field] for r in reports):
            raise ValueError(f"日报的 {field} 不一致或缺失。")
    if next(r for r in reports if edition_key(r) == edition_key(primary)) != primary:
        raise ValueError("主报告与同版报告原件不一致。")
    for report in reports:
        _group_keys(report, require_current=require_current)
    return sorted(reports, key=lambda r: list(EDITION_IDENTITIES).index(edition_key(r)))


def _group_keys(report: dict, *, require_current: bool = False) -> tuple[str, ...]:
    expected = groups_for_edition(edition_key(report))
    actual = set(report.get("forecast_groups") or {})
    if actual == set(expected):
        return expected
    if not require_current and actual == set(COMMON_GROUPS):
        return COMMON_GROUPS
    raise ValueError(f"{EDITION_IDENTITIES[edition_key(report)][0]}的模型组缺失或不符。")


def comparison_title(reports: list[dict]) -> str:
    if any(FORMULA_RESIDUAL in _group_keys(report) for report in reports):
        return "五个交易日预测对照"
    return "基线模型与近期拟合模型"


def _rows(report: dict):
    groups = report["forecast_groups"]
    keys = _group_keys(report)
    for group_key in keys:
        name = GROUP_NAMES[group_key]
        group = groups[group_key]
        if group["display_name"] != name or set(group["tenors"]) != set(TENORS):
            raise ValueError(f"{name}的名称或期限与日报约定不符。")
    for tenor in TENORS:
        rating = "AAA+" if tenor == "20年" else "AAA"
        threshold = None
        for group_key in keys:
            name = GROUP_NAMES[group_key]
            value = groups[group_key]["tenors"][tenor]
            if value["target_col"] != f"中债中短期票据到期收益率({rating}):{tenor}":
                raise ValueError(f"{name}的{tenor}预测对象不符。")
            if set(value["probabilities"]) != set(CLASSES):
                raise ValueError(f"{name}的{tenor}概率类别不完整。")
            probs = [float(value["probabilities"][label]) for label in CLASSES]
            theta = float(value["theta_bp"])
            if not (all(0 <= p <= 1 for p in probs) and abs(sum(probs) - 1) < 1e-5
                    and math.isfinite(theta) and theta > 0):
                raise ValueError(f"{name}的{tenor}概率或基点门槛无效。")
            if threshold is not None and abs(theta - threshold) > 1e-7:
                raise ValueError(f"同一期限{tenor}的明显行情门槛不一致。")
            threshold = theta
            direction = value["direction"]
            if direction != ("收益率上行" if probs[0] >= probs[1] else "收益率下行"):
                raise ValueError(f"{name}的{tenor}方向与上/下行概率不符。")
            yield tenor, name, direction, theta, probs


def _direction_result(key: str, stats: dict, *, percentage: bool, settled: bool = False) -> str:
    name = GROUP_NAMES[key]
    n, hits = stats["direction_n"], stats["direction_hits"]
    if not (isinstance(n, int) and isinstance(hits, int) and 0 <= hits <= n):
        raise ValueError(f"{name}的到期方向记录无效。")
    if n:
        return f"{name} {hits}/{n}" + (f"（{hits/n:.1%}）" if percentage else "")
    if settled or stats.get("class_n"):
        return f"{name}到期收益率均持平"
    return f"{name}尚无到期记录"


def _record_text(report: dict) -> str:
    history = report.get("forecast_comparison_history")
    if history is None:
        return "已到期方向记录待提供"
    parts = []
    class_results = []
    keys = _group_keys(report)
    three_groups = FORMULA_RESIDUAL in keys
    for key in keys:
        name = GROUP_NAMES[key]
        stats = history[key]
        n = stats["direction_n"]
        total = stats.get("class_n", 0)
        if not isinstance(total, int) or total < 0:
            raise ValueError(f"{name}的到期三类样本数无效。")
        parts.append(_direction_result(key, stats, percentage=three_groups))
        if total:
            correct, brier = stats.get("class_hits"), stats.get("brier")
            if not (isinstance(correct, int) and 0 <= correct <= total and n <= total
                    and isinstance(brier, (int, float)) and 0 <= brier <= 2):
                raise ValueError(f"{name}的到期三类命中或概率误差无效。")
            class_results.append(f"{name} {correct}/{total}，误差 {brier:.4f}")
    label = "累计实发方向正确率（命中/可评）" if three_groups else "已到期收益率方向猜对数 / 可评分期限数："
    direction = label + "，".join(parts) + "。"
    if three_groups:
        comparable = report.get("forecast_comparison_comparable_history")
        if comparable is not None:
            if not any(comparable[k]["direction_n"] or comparable[k].get("class_n") for k in keys):
                direction += "\n三组共同实发的日报尚无到期记录。"
            else:
                results = [_direction_result(k, comparable[k], percentage=True) for k in keys]
                direction += "\n三组共同实发期间的方向正确率 " + "，".join(results) + "。"
        latest = report.get("forecast_comparison_latest_issues", [])
        for issue in latest:
            groups = issue["groups"]
            if set(groups) not in (set(COMMON_GROUPS), set(keys)):
                raise ValueError("最近到期日报的实发模型组不符。")
            results = [_direction_result(k, groups[k], percentage=True, settled=True) for k in keys if k in groups]
            receipt = f"（回执 {issue['message_id']}）" if len(latest) > 1 else ""
            direction += (f"\n最近到期实发 {issue['signal_date']}{receipt}，{issue['evaluation_end_date']} 收盘验收。"
                          + "，".join(results) + "。")
    if not class_results:
        return direction
    return (direction + "\n按三类中概率最高的一项计分，" + "。".join(class_results)
            + "。三项概率的平均误差用 Brier 分数衡量，越低越好。")


def _window_text(report: dict) -> str:
    return (f"估值起点 {report['valuation_date']} 日终，{report['signal_date']} 算第一个交易日，"
            f"到 {report['evaluation_end_date']} 第五个交易日日终验收。")


def comparison_text(reports: list[dict]) -> str:
    lines = [comparison_title(reports), _window_text(reports[0])]
    for report in reports:
        lines.append(EDITION_IDENTITIES[edition_key(report)][0])
        for tenor, name, direction, theta, probs in _rows(report):
            lines.append(f"{tenor} {name} {direction}，明显上行 {probs[0]:.1%}，"
                         f"明显下行 {probs[1]:.1%}，震荡 {probs[2]:.1%}（门槛 {theta:g} bp）。")
        lines.append(_record_text(report))
    return "\n".join(lines)


def comparison_markdown(report: dict) -> str:
    if FORMULA_RESIDUAL in _group_keys(report):
        rows = ["## " + comparison_title([report]), "",
                "各格依次为收益率方向及明显上行 / 明显下行 / 震荡的概率。", "",
                "| 期限 | " + " | ".join(GROUP_NAMES[k] for k in _group_keys(report)) + " |",
                "|---|---|---|---|"]
        by_tenor = {tenor: [] for tenor in TENORS}
        for tenor, _, direction, _, probabilities in _rows(report):
            by_tenor[tenor].append(direction + " " + " / ".join(f"{p:.2%}" for p in probabilities))
        rows.extend(f"| {tenor} | " + " | ".join(cells) + " |" for tenor, cells in by_tenor.items())
        rows.extend(["", _record_text(report)])
    else:
        rows = ["## " + comparison_title([report]), "",
                "| 模型 | 期限 | 收益率方向 | 明显上行 | 明显下行 | 震荡 |",
                "|---|---|---|---:|---:|---:|"]
        for group in report["forecast_groups"].values():
            for tenor, term in group["tenors"].items():
                probabilities = term["probabilities"]
                rows.append(f"| {group['display_name']} | {tenor} | {term['direction']} | "
                            + " | ".join(f"{probabilities[k]:.2%}" for k in CLASSES) + " |")
    return "\n".join(rows)


def _three_group_table(report: dict) -> str:
    keys = _group_keys(report)
    head = "".join(f'<th scope="col">{GROUP_NAMES[k]}</th>' for k in keys)
    by_tenor = {tenor: [] for tenor in TENORS}
    for tenor, _, direction, theta, probabilities in _rows(report):
        cells = by_tenor[tenor]
        if not cells:
            cells.append(f'<th scope="row">{tenor}<br><small>{theta:g} bp</small></th>')
        values = " / ".join(f"{p:.1%}" for p in probabilities)
        cells.append(f"<td><strong>{direction}</strong><br>{values}</td>")
    body = "".join(f"<tr>{''.join(cells)}</tr>" for cells in by_tenor.values())
    return ('<div class="forecast-scroll"><table class="three-forecast-groups">'
            '<caption>各格依次为明显上行 / 明显下行 / 震荡的概率</caption>'
            f'<thead><tr><th scope="col">期限 / 门槛</th>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


def comparison_section(reports: list[dict]) -> str:
    tables = []
    for report in reports:
        name = EDITION_IDENTITIES[edition_key(report)][0]
        record = "<br>".join(escape(line) for line in _record_text(report).splitlines())
        if FORMULA_RESIDUAL in _group_keys(report):
            tables.append(f"<h3>{name}</h3>{_three_group_table(report)}<p>{record}</p>")
            continue
        body = []
        for tenor, method, direction, theta, probabilities in _rows(report):
            cells = [tenor, method, direction, *(f"{p:.1%}" for p in probabilities), f"{theta:g}"]
            body.append("<tr>" + "".join(f"<td>{escape(s)}</td>" for s in cells) + "</tr>")
        headers = ("期限", "模型", "收益率方向", "明显上行", "明显下行", "震荡", "门槛(bp)")
        head = "".join(f'<th scope="col">{s}</th>' for s in headers)
        tables.append(f"<h3>{name}</h3><div class=\"forecast-scroll\"><table><thead><tr>{head}</tr></thead>"
                      f"<tbody>{''.join(body)}</tbody></table></div><p>{record}</p>")
    title = comparison_title(reports)
    aria = "五个交易日预测对照" if title == "五个交易日预测对照" else "两组模型五日预测"
    return (START + f'<section class="forecast-comparison" aria-label="{aria}">'
            f'<h2>{title}</h2>'
            f'<p>{escape(_window_text(reports[0]))}</p>'
            '<p>方向取上行和下行概率较高的一侧。变动幅度超过该期限门槛算明显上行或下行，'
            '其余算震荡。3、5、10年为AAA中短期票据，20年为AAA+中短期票据。</p>'
            + "".join(tables) + "</section>" + END)


def tenor_comparison_tables(report: dict) -> dict[str, str]:
    """Show each issued group's five-day probabilities beside its tenor chart."""
    rows = {tenor: [] for tenor in TENORS}
    for tenor, name, direction, _, probabilities in _rows(report):
        cells = [f'<th scope="row">{escape(name)}</th>', f"<td>{escape(direction)}</td>"]
        cells.extend(f"<td>{p:.1%}</td>" for p in probabilities)
        rows[tenor].append("<tr>" + "".join(cells) + "</tr>")
    headers = "".join(f'<th scope="col">{s}</th>' for s in ("模型", "收益率方向", "明显上行", "明显下行", "震荡"))
    return {tenor: ('<table class="forecast-detail"><caption>未来五个交易日</caption>'
                    f"<thead><tr>{headers}</tr></thead><tbody>{''.join(values)}</tbody></table>")
            for tenor, values in rows.items()}


STYLE = """<style id="forecast-comparison-style">
.forecast-comparison {background:#fff;color:#182f40;padding:16px clamp(10px,4vw,48px);font:14px/1.55 "Microsoft YaHei","Segoe UI",sans-serif}
.forecast-comparison h2,.forecast-comparison h3 {color:#122e46; margin:0.5em 0}
.forecast-comparison p {margin:0.45em 0;color:#344859}
.forecast-comparison table {border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
.forecast-comparison th,.forecast-comparison td {text-align:right;border-bottom:1px solid #d1dce4;padding:5px 6px;white-space:nowrap}
.forecast-comparison th {background:#eaf1f5;color:#233b4f;font-weight:600}
.forecast-comparison th:nth-child(-n+3),.forecast-comparison td:nth-child(-n+3) {text-align:left}
.forecast-comparison tbody tr:nth-child(4n+3),.forecast-comparison tbody tr:nth-child(4n) {background:#f5f8fa}
.forecast-scroll {overflow-x:auto}
.forecast-comparison .three-forecast-groups caption {text-align:left;color:#344859;padding:3px 0}
.forecast-comparison .three-forecast-groups :is(th,td) {text-align:left;vertical-align:top}
.forecast-comparison .three-forecast-groups tbody th {font-weight:600}
.forecast-detail {width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
.forecast-detail caption {text-align:left;color:#122e46;font-weight:700;padding:7px 0 3px}
.forecast-detail th,.forecast-detail td {padding:4px 5px;text-align:right;white-space:nowrap}
.forecast-detail th:first-child,.forecast-detail th:nth-child(2),.forecast-detail td:nth-child(2) {text-align:left}
@media (max-width:600px) {.forecast-comparison {padding:10px 8px;font-size:12px}.forecast-comparison td,.forecast-comparison th {white-space:normal;padding:4px 2px}}
@media print {.forecast-comparison {break-inside:avoid;padding:4mm 0;font-size:9pt}.forecast-comparison table {display:table}.forecast-scroll {overflow:visible}}
@media print {.masthead .forecast-comparison ~ .signal-tape {display:none}}
</style>"""


def _insert(html_text: str, reports: list[dict]) -> str:
    section = comparison_section(reports)
    if START in html_text:
        before, _, rest = html_text.partition(START)
        if rest.count(END) != 1 or START in rest:
            raise ValueError("日报对照区域损坏，无法生成完整正文。")
        return before + section + rest.split(END, 1)[1]
    if "</head>" in html_text:
        html_text = html_text.replace("</head>", STYLE + "</head>", 1)
    else:
        section = STYLE + section
    anchor = '<div class="executive">'
    if anchor in html_text:
        html_text = html_text.replace("<h2>核心结论</h2>", "<h2>基线模型核心结论</h2>", 1)
        html_text = html_text.replace("<h1>", "<h1>基线模型判断 · ", 1)
        return html_text.replace(anchor, section + anchor, 1)
    match = re.search(r"<(?:main|body)\b[^>]*>", html_text, re.I)
    if not match:
        raise ValueError("报告未包含可用的 HTML 主体。")
    return html_text[:match.end()] + section + html_text[match.end():]


def add_comparison_html(html_text: str, report: dict) -> str:
    if "forecast_groups" not in report:
        return html_text
    return _insert(html_text, [report])


def add_editions_html(html_text: str, reports: list[dict]) -> str:
    return _insert(html_text, reports)


def check_edition_html(html_text: str, report: dict) -> None:
    if html_text.count(START) != 1 or comparison_section([report]) not in html_text:
        raise ValueError("单架构 HTML 对照表与报告 JSON 不一致。")
    if FORMULA_RESIDUAL in _group_keys(report) and report.get("market_snapshot", {}).get("tenors"):
        expected = tenor_comparison_tables(report)
        cards = re.findall(r'<article class="exhibit">(.*?)</article>', html_text, re.S)
        terms = [row["label"] for row in report["market_snapshot"]["tenors"]]
        if (len(cards) != len(TENORS) or len(terms) != len(TENORS) or set(terms) != set(TENORS)
                or any(expected[tenor] not in card for tenor, card in zip(terms, cards))):
            raise ValueError("多模型版期限图下的实发概率与报告 JSON 不一致。")
