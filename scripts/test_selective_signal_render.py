import json
import re
from contextlib import ExitStack
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import pandas as pd

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from creditbond_ai import daily


class ReportDOM(HTMLParser):
    """Parse the actual HTML report (including HTML void elements) with the standard library."""
    def __init__(self, markup):
        super().__init__()
        self.root = ET.Element("document")
        self.stack = [self.root]
        self.feed(markup)
        self.close()

    def handle_starttag(self, tag, attrs):
        node = ET.SubElement(self.stack[-1], tag, dict(attrs))
        if tag not in {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
                       "param", "source", "track", "wbr"}:
            self.stack.append(node)

    def handle_endtag(self, tag):
        if self.stack[-1].tag == tag:
            self.stack.pop()

    def handle_data(self, data):
        parent = self.stack[-1]
        if len(parent):
            parent[-1].tail = (parent[-1].tail or "") + data
        else:
            parent.text = (parent.text or "") + data


def by_class(node, css_class, tag=None):
    return [child for child in node.iter(tag) if css_class in child.get("class", "").split()]


def words(node):
    return " ".join("".join(node.itertext()).split())


def titled_text(node):
    return " ".join([words(node), *(tag.get("title", "") for tag in node.iter())])


def svg_points(node):
    return [tuple(map(float, pair.split(","))) for pair in node.get("points").split()]


def sample_report():
    """Construct four distinct market snapshots; no replay ledger or reference HTML is required."""
    tenors, predictions = [], []
    for label, level, net, spread, bear, bull in (
        ("3年", 1.74, 9., 12.7, .58, .15),
        ("5年", 1.85, 13., 14.5, .46, .22),
        ("10年", 2.07, 9., 12., .48, .19),
        ("20年", 2.27, 5., 6., .49, .20),
    ):
        probs = {"看空": bear, "看多": bull, "震荡": 1.0 - bear - bull}
        target = f"中债中短期票据到期收益率({'AAA+' if label == '20年' else 'AAA'}):{label}"
        tenors.append(dict(label=label, credit_col=target, latest_yield=level, change_1d_bp=2.,
                           change_5d_bp=4., change_20d_bp=net, spread_change_20d_bp=spread,
                           spread_latest_bp=51., latest_date="2026-11-27",
                           ensemble_prediction=dict(probabilities=probs, model_count=3, is_active=bear >= .55)))
        for architecture in ("gru", "tcn", "transformer"):
            predictions.append(dict(ok=True, model_dir=f"models/{architecture}/{label}",
                                    result=dict(target_col=target, probabilities=probs, prediction="看空",
                                                prediction_date="2026-11-27", horizon_days=5)))
    shadow = sample()
    shadow["market_state"] = "ABSTAIN_GUARD"
    return dict(signal_date="2026-11-30", valuation_date="2026-11-27", evaluation_end_date="2026-12-04",
                model_edition={"key": "multi_model"}, predictions=predictions, selective_shadow=shadow,
                market_snapshot={"tenors": tenors})


def report_dom(report):
    with tempfile.TemporaryDirectory() as temp:
        html = Path(temp) / "report.html"
        daily.write_daily_html(report, html)
        return ReportDOM(html.read_text(encoding="utf-8")).root


def sample():
    states = ["ACTION_STRONG", "IN_FLIGHT", "LOW_VOL_CARRY", "ABSTAIN_GUARD"]
    result = {
        "status": "ok", "mode": "forward", "market_state": states[0],
        "ncd_status": "missing_fallback", "evaluation_end_date": "2026-12-09",
        "statistics": {"primary": {"correct": 3, "n": 4, "win_rate": 0.75, "recent_n": 4}},
        "rows": [],
    }
    for tenor, state in zip(["AAA3Y", "AAA5Y", "AAA10Y", "AAAp20Y"], states):
        result["rows"].append({
            "tenor": tenor, "state": state, "direction": -1, "pred_bp": -2.0,
            "snr": 2.1, "snr_pct": 0.90, "spread_bp": 40.5, "spread_pct60": 0.75,
            "spread_pct250": 0.60, "agreement_count": 4,
            "reasons": ["高波动一票否决"] if state == "ABSTAIN_GUARD" else [],
        })
    result["rows"][1]["flight"] = {
        "direction": 1, "signal_date": "2026-12-02", "valuation_date": "2026-12-01",
        "evaluation_end_date": "2026-12-08", "day": 2, "directed_bp": -2.2, "warning": True,
    }
    return result


class SelectiveShadowReportTest(unittest.TestCase):
    def test_issued_groups_bind_to_visible_term_cards_and_settlement_table_in_both_editions(self):
        from creditbond_ai.forecast_comparison_view import add_editions_html, check_edition_html, tenor_comparison_tables
        from scripts.test_forecast_comparison_delivery import report_for

        reports, pages = [], []
        with tempfile.TemporaryDirectory() as tmp:
            for key in ("multi_model", "single_model_multi_seed"):
                report = {**sample_report(), **report_for(key)}
                stats = {"direction_n": 3, "direction_hits": 2, "class_n": 4, "class_hits": 1, "brier": .6123}
                for group in report["forecast_groups"]:
                    report["forecast_comparison_history"][group] = stats.copy()
                report["forecast_comparison_comparable_history"] = report["forecast_comparison_history"]
                report["forecast_comparison_latest_issues"] = [{
                    "signal_date": "2026-11-24", "evaluation_end_date": "2026-11-30",
                    "groups": {group: stats for group in report["forecast_groups"]},
                }]
                path = Path(tmp) / f"{key}.html"
                daily.write_daily_html(report, path)
                html = path.read_text(encoding="utf8")
                check_edition_html(html, report)
                first, second = by_class(ReportDOM(html).root, "sheet")
                expected = tenor_comparison_tables(report)
                self.assertEqual(len(by_class(first, "forecast-detail", "table")), 4)
                for term in expected:
                    self.assertEqual(html.count(expected[term]), list(expected.values()).count(expected[term]))
                rows = by_class(second, "issued-record")[0].findall(".//tbody/tr")
                self.assertEqual(len(rows), 3 if key == "multi_model" else 2)
                self.assertIn("2026-11-24", words(second))
                for row in rows:
                    self.assertEqual([words(cell) for cell in row][1:],
                                     ["2/3（66.7%）", "1/4", "0.6123", "2/3（66.7%）", "2/3（66.7%）"])
                self.assertEqual("公式估计＋模型纠错" in words(first), key == "multi_model")
                reports.append(report)
                pages.append(html)
        combined = ReportDOM(add_editions_html(pages[0], reports)).root
        section, = by_class(combined, "forecast-comparison")
        self.assertEqual([words(h) for h in section.findall("h3")], ["多模型版", "单模型多种子版"])
        self.assertFalse(any(section in details.iter() for details in combined.iter("details")))

    def test_both_renderers_show_state_exposure_and_actual_denominator(self):
        shadow = sample()
        for status in ["ACTION_STRONG", "ACTION_STANDARD"]:
            shadow["rows"][0]["state"] = status
            shadow["rows"][2].update(agreement_count=3, down_count=3, up_count=1)
            shadow["rows"][3].update(direction=1, pred_bp=2.0)
            report = {"selective_shadow": shadow}
            with tempfile.TemporaryDirectory() as tmp:
                for writer in (daily.write_daily_html, daily.write_daily_markdown):
                    path = Path(tmp) / writer.__name__
                    writer(report, path)
                    rendered = path.read_text(encoding="utf-8")
                    for needle in ["精选低频信号（旁路观察）", "3Y", "5Y", "10Y", "20Y（AAA+）",
                                   "常规精选" if status == "ACTION_STANDARD" else "一级强信号",
                                   "已兑现 -2.2 bp", "2026-12-08", "核验缺失，按纯曲线放行",
                                   "75.0%（3/4）", "90.0%", "低波票息期", "动能衰减预警", "高波动一票否决"]:
                        self.assertIn(needle, rendered)
                    if writer == daily.write_daily_html:
                        page = ReportDOM(rendered).root
                        section, = by_class(page, "shadow-section", "section")
                        self.assertIn("精选低频信号", words(section))
                        self.assertIn("旁路观察", words(section))
                        self.assertIn("1Y 存单", words(section))
                        self.assertIn("前瞻实盘", words(page))
                        self.assertRegex(titled_text(section), r"近 60 (?:个开市)?日 4 笔")
                        strip, = by_class(section, "shadow-strip")
                        self.assertIn("1Y 存单", words(strip))
                        self.assertIn("75.0%（3/4）", words(strip))
                        header = section.findall(".//thead/tr/th")
                        rows = section.findall(".//tbody/tr")
                        self.assertEqual(len(rows),4)
                        for tr in rows:
                            self.assertIsNotNone(tr.find('th[@scope="row"]'))
                            for index in (3,5):
                                self.assertIn("number", header[index].get("class", "").split())
                                self.assertIn("number", tr[index].get("class", "").split())
                            tick, = by_class(tr[3], "shadow-tick")
                            self.assertEqual(tick.get("title"),"80% 出手线")
                            self.assertIn("60日 75.0% / 250日 60.0%", words(tr[5]))
                        self.assertIn("看多", words(rows[0][2]))
                        self.assertIn("预计 -2.0 bp · 到期 2026-12-09", words(rows[0][2]))
                        self.assertIn("在途第 2/5 日 · 看空", words(rows[1][2]))
                        self.assertIn("公式偏多 · 3多1空", words(rows[2][2]))
                        self.assertIn("公式偏空 · 4/4 同向", words(rows[3][2]))
                    else:
                        for needle in ("看空 · 第 2/5 天", "1Y 存单 核验缺失，按纯曲线放行","75.0% / 60.0%"):
                            self.assertIn(needle,rendered)

    def test_two_sheets_keep_member_probabilities_movements_and_audit(self):
        report = sample_report()
        page = report_dom(report)
        first, second = by_class(page, "sheet")
        hero, = by_class(first, "strict-hero")
        self.assertIn("3年激活看空", words(hero))
        self.assertIn("精选旁路观望", words(hero))
        self.assertFalse(by_class(first, "shadow-section"))
        shadow, = by_class(second, "shadow-section", "section")
        self.assertIsNotNone(shadow.find('.//h2[@id="shadow-heading"]'))
        panel, = by_class(first, "threshold-chart")
        chart, = panel.findall(".//svg")
        self.assertEqual(chart.get("viewbox"), "0 0 880 330")
        markers = by_class(chart, "strict-point", "polygon")
        self.assertEqual(len(markers), 4)
        self.assertIn("严格方向信号区", words(chart))
        deck, = by_class(first, "term-cards")
        cards = by_class(deck, "term-card")
        tenors = report["market_snapshot"]["tenors"]
        self.assertEqual(len(cards), 4)
        values, pins = [], []
        for card, marker, tenor in zip(cards, markers, tenors):
            text = words(card)
            ensemble = tenor["ensemble_prediction"]
            self.assertIn(tenor["label"], text)
            self.assertIn("AAA+" if tenor["label"] == "20年" else "AAA", text)
            self.assertIn(f"{tenor['latest_yield']:.4f}%", text)
            self.assertIn("看空已激活" if ensemble["is_active"] else "未激活", text)
            self.assertFalse(card.findall(".//svg"))
            probabilities = ensemble["probabilities"]
            dominant = max(("看多", "看空"), key=probabilities.get)
            p = probabilities[dominant]
            margin = p - probabilities["震荡"]
            title = words(marker.find("title"))
            self.assertIn(tenor["label"]+" "+dominant, title)
            self.assertIn(f"{p:.1%}", title)
            self.assertIn(f"{margin*100:+.1f}pp", title)
            self.assertEqual(marker.get("fill").lower() == "#ffffff", not ensemble["is_active"])
            values.append((p, margin))
            triangle = svg_points(marker)
            self.assertEqual(len(triangle), 3)
            self.assertEqual(triangle[0][1], triangle[1][1])
            self.assertGreater(triangle[2][1], triangle[0][1])
            pins.append(tuple(sum(point[i] for point in triangle) / 3 for i in (0, 1)))
            positions = [text.index(f"{probabilities[side]:.1%}") for side in ["看多", "看空", "震荡"]]
            self.assertEqual(positions, sorted(positions))
            for days in (1, 5, 20):
                self.assertIn(f"{tenor[f'change_{days}d_bp']:+.1f}", text)
            self.assertIn(f"{tenor['spread_latest_bp']:.1f}", text)
        # With these odds all four triangles point down. Both their
        # centroids and the SVG axes must follow the two independently computed variables.
        for axis in (0, 1):
            a, b = values[0][axis], values[1][axis]
            intercept, scale = pins[0][axis], (pins[1][axis] - pins[0][axis]) / (b - a)
            self.assertGreater(scale if axis == 0 else -scale, 0)
            for datum, pin in zip(values, pins):
                self.assertAlmostEqual(pin[axis], intercept + scale * (datum[axis] - a), delta=0.2)
        drivers, = by_class(second, "drivers-grid")
        self.assertEqual(len(drivers), 4)
        self.assertEqual(sorted(svg.get("viewbox") for svg in drivers.iter("svg")),
                         ["0 0 380 116", "0 0 380 192"])
        self.assertIn("H5", words(drivers))
        self.assertIn("H1", words(drivers))
        audit, = by_class(page, "audit-appendix", "details")
        self.assertNotIn("open", audit.attrib)
        self.assertTrue(words(audit.find("summary")))
        self.assertNotIn(audit, first.iter())
        self.assertNotIn(audit, second.iter())
        model_table, = by_class(audit, "model-table", "table")
        self.assertEqual(len(model_table.findall("tbody/tr")), len(report["predictions"]))
        self.assertEqual(len(report["predictions"]), 12)
        for header in model_table.findall("thead/tr/th"):
            if words(header) in {"看空", "看多", "震荡", "历史准确率", "宏观 F1"}:
                self.assertIn("number", header.get("class", "").split())
        drift_table, = [table for table in audit.iter("table") if "偏移标准差" in words(table)]
        for header in drift_table.findall("thead/tr/th")[1:]:
            self.assertIn("number", header.get("class", "").split())

    def test_reference_stylesheet_offline_utilities_and_screen_mobile_print_grids(self):
        pattern = rb"<style\b[^>]*>(.*?)</style>"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "report.html"
            daily.write_daily_html(sample_report(), path)
            raw = path.read_bytes()
        styles = re.findall(pattern, raw, re.S | re.I)
        # Frozen SHA-256 of the approved Version A <style>, excluding the outer tags.
        original, = [style for style in styles if sha256(style).hexdigest() ==
                     "71880f66f121b689bb59eb302c37b8337984be1cddfca1696cea71accd578c67"]
        page = ReportDOM(raw.decode("utf-8")).root
        # SVG namespace URLs and license notices are metadata, not network loads.
        for node in page.iter():
            for name in ("src", "srcset", "poster"):
                self.assertNotIn(name, node.attrib)
            if node.tag == "link":
                self.assertNotIn("stylesheet", node.get("rel", "").lower())
        self.assertNotRegex(b"".join(styles), rb"(?i)@import\s|url\(\s*['\"]?(?:https?:)?//")
        for script in page.iter("script"):
            self.assertNotRegex(words(script), r"\b(?:fetch\s*\(|XMLHttpRequest|WebSocket|importScripts\s*\()")
        bento, = by_class(page, "bento-4")
        self.assertEqual(len(bento), 4)
        self.assertEqual(bento, by_class(page, "drivers-grid")[0])
        self.assertTrue({"grid", "grid-cols-1", "md:grid-cols-2", "print:grid-cols-2"} <= set(bento.get("class").split()))
        strip, = by_class(page, "shadow-strip")
        self.assertTrue({"grid-cols-1", "sm:grid-cols-3"} <= set(strip.get("class").split()))
        slope, = by_class(bento, "slope-strip")
        self.assertIn("grid-cols-3", slope.get("class").split())
        compat = b"".join(style for style in styles if style != original).decode("utf-8")
        for media in (r"@media\s*\(min-width:\s*640px\)", r"@media\s*\(min-width:\s*768px\)", r"@media\s+print"):
            self.assertRegex(compat, media)
        for selector in (r".sm\:grid-cols-3", r".md\:grid-cols-2", r".print\:grid-cols-2"):
            self.assertIn(selector, compat)

    def test_scatter_labels_remain_inside_frame_and_separate_at_overlapping_odds(self):
        report = sample_report()
        for row in report["market_snapshot"]["tenors"]:
            row["ensemble_prediction"].update(probabilities={"看空": .58, "看多": .15, "震荡": .27})
        panel, = by_class(report_dom(report), "threshold-chart")
        chart, = panel.findall(".//svg")
        marker_groups = by_class(chart, "scatter-hit", "g")
        self.assertEqual(len(marker_groups), 4)
        self.assertTrue(all(group.get("data-tip") and group.find("polygon/title") is not None for group in marker_groups))
        boxes = []
        for group in chart.iter("g"):
            rect = group.find('rect[@class="strict-label"]')
            if rect is None:
                continue
            x, y = map(float, re.fullmatch(r"translate\(([\d.]+),\s*([\d.]+)\)", group.get("transform")).groups())
            right, bottom = x + float(rect.get("width")), y + float(rect.get("height"))
            self.assertTrue(0 <= x < right <= 880 and 0 <= y < bottom <= 330)
            for a,b,c,d in boxes:
                self.assertFalse(x < c and a < right and y < d and b < bottom)
            boxes.append((x,y,right,bottom))
        self.assertEqual(len(boxes), 4)

    def test_skip_or_error_does_not_show_spurious_signal(self):
        with tempfile.TemporaryDirectory() as tmp:
            for writer in (daily.write_daily_html, daily.write_daily_markdown):
                path = Path(tmp) / writer.__name__
                writer({}, path)
                disabled = path.read_text(encoding="utf-8")
                if writer == daily.write_daily_html:
                    self.assertNotIn('id="shadow-heading"', disabled)
                    page = ReportDOM(disabled).root
                    cards = by_class(page, "term-card")
                    self.assertEqual(len(cards), 4)
                    for card in cards:
                        self.assertFalse(card.findall(".//polyline"))
                        self.assertIn("数据待补", words(card))
                        self.assertNotIn("0.0%", words(card))
                    chart, = by_class(page, "threshold-chart")
                    self.assertFalse(by_class(chart, "strict-point"))
                    self.assertIn("暂无完整期限概率", words(chart))
                    drivers, = by_class(page, "drivers-grid")
                    self.assertIn("暂无", words(drivers))
                    disabled = disabled.split("<body>", 1)[1]
                self.assertNotIn("精选低频信号（旁路观察）", disabled)
                writer({"selective_shadow": {"status": "error", "reason": "<script>伪造</script>"}}, path)
                rendered = path.read_text(encoding="utf-8")
                self.assertIn("旁路本期未出具结果", rendered)
                self.assertNotIn("<script>伪造</script>", rendered)

    def test_drivers_reconcile_to_credit_moves_and_adjacent_curve_slopes(self):
        report = sample_report()
        page = report_dom(report)
        drivers, = by_class(page, "drivers-grid")
        plots = {svg.get("viewbox"): svg for svg in drivers.iter("svg")}
        waterfall = plots["0 0 380 192"]
        curve = plots["0 0 380 116"]
        components = [words(t) for t in waterfall.iter("title")]
        point_labels = [words(t) for t in curve.iter("title")]
        tenors = report["market_snapshot"]["tenors"]
        for tenor in tenors:
            label = tenor["label"].replace("年", "Y")
            net = tenor["change_20d_bp"]
            spread = tenor["spread_change_20d_bp"]
            gov = net - spread
            group, = [text for text in components if text.startswith(label + " ")]
            self.assertIn(f"国债 {gov:+.2f} bp", group)
            self.assertIn(f"信用利差 {spread:+.2f} bp", group)
            self.assertIn(f"净变动 {net:+.2f} bp", group)
            current_yield = tenor["latest_yield"]
            self.assertIn(f"{label} 当日 V {current_yield:.4f}%", point_labels)
            self.assertIn(f"{label} 20日前 {current_yield-net/100:.4f}%", point_labels)
        slopes, = by_class(drivers, "slope-strip")
        self.assertEqual(len(slopes), 3)
        for cell, short, long in zip(slopes, tenors, tenors[1:]):
            spread = (long["latest_yield"] - short["latest_yield"]) * 100
            change = long["change_20d_bp"] - short["change_20d_bp"]
            self.assertIn(f"{spread:.1f}", words(cell))
            self.assertIn("变陡" if change > 0 else "变平", titled_text(cell))
            self.assertIn(f"{abs(change):.1f}", words(cell))

    def test_missing_credit_component_or_yield_endpoint_stays_missing(self):
        report = sample_report()
        tenors = report["market_snapshot"]["tenors"]
        tenors[1].pop("spread_change_20d_bp")
        tenors[2].pop("change_20d_bp")
        tenors[2].pop("latest_yield")
        tenors[3]["ensemble_prediction"]["probabilities"] = {"看空": 0.6, "看多": 0.4}
        first, second = by_class(report_dom(report), "sheet")
        pin_labels = [words(p) for p in by_class(first, "strict-point")]
        self.assertEqual(len(pin_labels), 3)
        self.assertFalse(any("20年" in s for s in pin_labels))
        drivers, = by_class(second, "drivers-grid")
        plots = {svg.get("viewbox"): svg for svg in drivers.iter("svg")}
        curve = plots["0 0 380 116"]
        waterfall = plots["0 0 380 192"]
        components = [words(t) for t in waterfall.iter("title")]
        five, = [s for s in components if s.startswith("5Y ")]
        self.assertIn("净变动", five)
        self.assertIn(f"{tenors[1]['change_20d_bp']:+.2f} bp", five)
        self.assertNotIn(f"国债 {tenors[1]['change_20d_bp']:+.2f} bp", five)
        self.assertNotIn("利差 +0.00", five)
        known_points = [words(p) for p in curve.iter("circle")]
        self.assertEqual(len(known_points), 6)
        self.assertFalse(any(s.startswith("10Y ") for s in known_points))
        x_by_term = {words(p).split()[0]: p.get("cx") for p in curve.iter("circle")}
        self.assertFalse(any(line.get("x1") == x_by_term["5Y"] and line.get("x2") == x_by_term["20Y"]
                             for line in curve.iter("line")))
        for shape in (*curve.iter("polygon"), *curve.iter("polyline")):
            xs = {x for x, _ in svg_points(shape)}
            self.assertFalse({float(x_by_term["5Y"]), float(x_by_term["20Y"])} <= xs)
        slopes, = by_class(drivers, "slope-strip")
        for cell in list(slopes)[1:]:
            self.assertNotRegex(titled_text(cell), r"变陡|变平")

    def test_driver_zero_axis_tracks_observed_signed_range(self):
        from creditbond_ai.institutional_daily_report import _driver_bars

        def geometry(tenors):
            dom = ReportDOM(_driver_bars(tenors)).root
            origin, = [node for node in dom.iter("text") if words(node) == "0 bp"]
            return float(origin.get("x")), [float(rect.get("width")) for rect in dom.iter("rect")]

        zero, _ = geometry(sample_report()["market_snapshot"]["tenors"])
        self.assertTrue(.30 <= zero / 380 <= .35)
        positive, widths = geometry([dict(label="3年", change_20d_bp=15.0, spread_change_20d_bp=10.0)])
        self.assertLess(positive, zero)
        self.assertAlmostEqual(widths[1] / widths[0], 2)
        negative, widths = geometry([dict(label="3年", change_20d_bp=-15.0, spread_change_20d_bp=-10.0)])
        self.assertGreater(negative, zero)
        self.assertAlmostEqual(widths[1] / widths[0], 2)
        flat, widths = geometry([dict(label="3年", change_20d_bp=0, spread_change_20d_bp=0)])
        self.assertTrue(positive < flat < negative)
        self.assertEqual(widths, [0, 0])
        self.assertEqual(geometry([dict(label="3年")]), (flat, []))
        _, widths = geometry([dict(label="3年", spread_change_20d_bp=6)])
        self.assertEqual(len(widths), 1)
        self.assertGreater(widths[0], 0)

    def test_curve_uses_readable_ticks_and_labels_observed_current_points(self):
        from creditbond_ai.institutional_daily_report import _curve_section

        tenors = sample_report()["market_snapshot"]["tenors"]
        dom = ReportDOM(_curve_section(tenors)).root
        ticks = [words(t) for t in by_class(dom, "axis-label", "text") if words(t).endswith("%")]
        self.assertEqual(ticks, ["2.40%", "2.20%", "2.00%", "1.80%", "1.60%"])
        labels = by_class(dom, "curve-value", "text")
        self.assertEqual([words(t) for t in labels], [f"{row['latest_yield']:.2f}%" for row in tenors])
        for tag in labels:
            current_point, = [c for c in dom.iter("circle")
                              if c.get("cx") == tag.get("x") and "当日 V" in words(c)]
            self.assertLess(float(tag.get("y")), float(current_point.get("cy")))
        flat = ReportDOM(_curve_section([dict(label="3年", latest_yield=0, change_20d_bp=0),
                                         dict(label="5年")])).root
        self.assertEqual([words(t) for t in by_class(flat, "curve-value", "text")], ["0.00%"])

    def test_strict_chart_expands_for_bullish_activation_and_negative_advantage(self):
        report = sample_report()
        tenors = report["market_snapshot"]["tenors"]
        tenors[0]["ensemble_prediction"].update(
            probabilities={"看多": .71, "看空": .11, "震荡": .18}, is_active=True)
        tenors[1]["ensemble_prediction"].update(
            probabilities={"看多": .20, "看空": .25, "震荡": .55}, is_active=False)
        first, _ = by_class(report_dom(report), "sheet")
        chart, = by_class(first, "threshold-chart")
        points = by_class(chart, "strict-point")
        self.assertIn("3年 看多 71.0% · 优势 +53.0pp", words(points[0]))
        self.assertNotEqual(points[0].get("fill").lower(), "#ffffff")
        self.assertIn("5年 看空 25.0% · 优势 -30.0pp", words(points[1]))
        self.assertEqual(points[1].get("fill").lower(), "#ffffff")
        labels = [words(t) for t in chart.iter("text")]
        x_ticks = [float(t[:-1]) for t in labels if re.fullmatch(r"[\d.]+%", t)]
        self.assertIn("优势(pp)", labels)
        y_ticks = [float(t) for t in labels if re.fullmatch(r"[+-]?[\d.]+", t)]
        self.assertGreaterEqual(max(x_ticks), 71)
        self.assertGreaterEqual(max(y_ticks), 53)
        self.assertLessEqual(min(y_ticks), -30)

    def test_legacy_h5_settlements_only_display_hits_when_all_hit_flags_exist(self):
        legacy = {"horizon_days": 5, "tenor_label": "5年", "realized_change_bp": 1.5}
        known = dict(legacy, tenor_label="3年", model_class_hit=True)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "legacy.html"
            for second, expected in [(legacy, "本期结算 2 笔"), (dict(legacy, model_class_hit=False), "本期命中 1/2")]:
                with self.subTest(expected=expected):
                    gov = {"latest_multi_horizon_evaluations": [dict(known, horizon_days=1), known, second]}
                    daily.write_daily_html({"model_governance": gov}, path)
                    page = ReportDOM(path.read_text(encoding="utf8")).root
                    drivers, = by_class(page, "drivers-grid")
                    self.assertIn(expected, words(drivers))
                    if "model_class_hit" not in second:
                        self.assertNotIn("本期命中", words(drivers))
                    appendix, = by_class(page, "audit-appendix", "details")
                    change, = [header for header in appendix.iter("th") if words(header) == "收益率变化"]
                    self.assertIn("number", change.get("class", "").split())

    def test_offline_sample_with_no_settlements_has_no_fabricated_hit_rate(self):
        from creditbond_ai.institutional_daily_report import selective_shadow_section

        shadow = sample()
        shadow.update(mode="replay", ncd_status="verified")
        shadow["statistics"]["primary"] = {"correct": 0, "n": 0, "win_rate": None, "recent_n": 0}
        for markdown in (False, True):
            rendered = selective_shadow_section({"selective_shadow": shadow}, markdown=markdown)
            if markdown:
                self.assertIn("离线回放样张", rendered)
            self.assertIn("归档终值已核验", rendered)
            self.assertIn("回放账本累计", rendered)
            self.assertNotIn("前瞻累计", rendered)
            self.assertIn("待首笔非零结算（0 笔）", rendered)

    def test_daily_entry_point_checks_gate_after_inference_and_respects_switch(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as mocks:
            root = Path(tmp)
            paths = daily.build_daily_paths(root)
            paths.processed_dir.mkdir(parents=True)
            paths.availability_ledger_path.write_text("data_date\n", encoding="utf8")
            features = pd.DataFrame({"date": ["2026-12-02"]})
            prediction = {"feature_spec_version": daily.PREVIOUS_CLOSE_VERSION, "prediction_date": "2026-12-02"}
            calls = []
            model = root / "model"
            def predict(**kwargs):
                calls.append("predict")
                prediction.update(features_sha256=daily._file_sha256(kwargs["data_path"]), scaled_window_sha256="test-window")
                return prediction
            def gate(features_path, raw_dir, ledger, valuation_date):
                calls.append("gate")
                return {"passed": True, "observation_store_compared": True,
                        "features_sha256": daily._file_sha256(features_path)}
            def run(report, out_dir, **kwargs):
                self.assertEqual(report["predictions"][0]["result"], prediction)
                self.assertEqual(kwargs["gate"]["features_sha256"], report["features_sha256"])
                self.assertFalse(kwargs["fetch_ncd"])
                self.assertEqual(out_dir, root)
                calls.append("shadow")
                private = sample()
                private["rows"][0].update(ncd_yield_pct=1.234, features={"vendor_quote": 1.234},
                                          curve_receipts={"private": 1.234}, credit_yield_pct=1.234)
                return private
            for key, value in {
                "edb_raw_to_point_in_time_wide": {}, "build_previous_close_table": (features, {}),
                "build_market_snapshot": {}, "find_model_dirs": [model], "_model_history_stats": {},
            }.items():
                mocks.enter_context(patch.object(daily, key, return_value=value))
            mocks.enter_context(patch.object(daily, "predict_latest", side_effect=predict))
            mocks.enter_context(patch("creditbond_ai.macro_receipts.import_verified_receipts"))
            live = mocks.enter_context(patch("creditbond_ai.previous_close_gate.validate_live_window", side_effect=gate))
            shadow = mocks.enter_context(patch("creditbond_ai.selective_signal.run_selective_shadow", side_effect=run))
            kwargs = dict(config_path=ROOT / "configs/dm_master_indicators.csv", out_dir=root,
                          signal_date="2026-12-03", skip_fetch=True, signal_reflection=False, model_governance=False)
            report = daily.run_daily_dm_update(**kwargs)
            self.assertEqual(calls, ["predict", "gate", "shadow"])
            self.assertEqual(report["selective_shadow"], sample())
            self.assertEqual(json.loads(paths.json_report_path.read_bytes())["selective_shadow"], sample())
            self.assertIn("精选低频信号", paths.html_report_path.read_text(encoding="utf8"))
            calls.clear()
            disabled = daily.run_daily_dm_update(**kwargs, selective_shadow=False)
            self.assertEqual(calls, ["predict"])
            self.assertNotIn("selective_shadow", disabled)
            with patch.object(daily, "predict_latest", side_effect=RuntimeError("main prediction failed")):
                with self.assertRaisesRegex(RuntimeError, "main prediction failed"):
                    daily.run_daily_dm_update(**kwargs)
            self.assertEqual(live.call_count, 1)
            live.side_effect = None
            live.return_value = {"passed": True, "observation_store_compared": True, "features_sha256": "changed"}
            failed_gate = daily.run_daily_dm_update(**kwargs)
            self.assertEqual(failed_gate["selective_shadow"]["status"], "error")
            self.assertEqual(shadow.call_count, 1)
            live.side_effect = gate
            with patch.object(daily, "predict_latest", return_value=dict(prediction, features_sha256="wrong")):
                unbound = daily.run_daily_dm_update(**kwargs)
            self.assertEqual(unbound["selective_shadow"]["status"], "error")
            self.assertEqual(shadow.call_count, 1)
            shadow.side_effect = RuntimeError("sidecar inaccessible")
            failed_sidecar = daily.run_daily_dm_update(**kwargs)
            self.assertEqual(failed_sidecar["predictions"], report["predictions"])
            self.assertEqual(failed_sidecar["selective_shadow"]["reason"], "sidecar inaccessible")
            self.assertIn("旁路本期未出具结果", paths.markdown_report_path.read_text(encoding="utf8"))


if __name__ == "__main__":
    unittest.main()
