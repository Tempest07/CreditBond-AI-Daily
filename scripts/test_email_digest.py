"""Projection of the multi-model forecast, market close and selective ledger into email."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from email_digest import build_email_digest
from test_selective_signal_render import ReportDOM, words


def sample():
    terms = ["3年", "5年", "10年", "20年"]
    ids = ["AAA3Y", "AAA5Y", "AAA10Y", "AAAp20Y"]
    probs = {"看多": .62, "看空": .23, "震荡": .15}
    market = [{"label": tenor, "latest_yield": 2 + i / 10, "change_1d_bp": -1, "change_5d_bp": 2,
               "change_20d_bp": 5 + i, "spread_latest_bp": 53, "spread_change_20d_bp": 7,
               "ensemble_prediction": {"is_active": not i, "probabilities": probs}}
              for i, tenor in enumerate(terms)]
    rows = [{"tenor": key, "direction": 1, "pred_bp": 2, "agreement_count": 4, "snr": 1.2, "snr_pct": .79,
             "threshold20": 1.2, "spread_pct60": .85, "spread_pct250": .99, "state": state, "reasons": []}
            for key, state in zip(ids, ["ACTION_STRONG", "IN_FLIGHT", "LOW_VOL_CARRY", "ABSTAIN_GUARD"])]
    rows[0]["ncd_receipt"] = {"first_seen_time": "2026-12-03T07:50:11+08:00"}
    rows[1]["flight"] = {"direction": -1, "day": 3, "directed_bp": 1.6, "warning": True}
    rows[3]["reasons"] = ["高波动一票否决", "1Y存单5日逆风否决"]
    groups = {key: {"tenors": {t: {"probabilities": probs, "direction": direction} for t in terms}}
              for key, direction in (("baseline", "收益率下行"), ("recent_fit", "收益率下行"),
                                     ("formula_residual", "收益率上行"))}
    return {"model_edition": {"key": "multi_model"}, "signal_date": "2026-12-03", "valuation_date": "2026-12-02",
            "evaluation_end_date": "2026-12-09", "market_snapshot": {"tenors": market}, "forecast_groups": groups,
            "selective_shadow": {"status": "ok", "market_state": "ACTION_STRONG", "rows": rows,
                                 "ncd_status": "verified", "statistics": {"primary": {"n": 4, "correct": 3,
                                 "win_rate": .75, "recent_n": 2, "recent_sessions": 60}}},
            "model_governance": {"latest_h5_evaluations": [{"horizon_days": 5, "model_class_hit": True}],
                                 "data_drift": {"status": "显著漂移","top_features": [
                                     {"feature": "利差偏离", "mean_shift_z": 2}, {"feature": "波动20日", "mean_shift_z": -5}]},
                                 "retrain_decision": {"action": "训练候选并观察"}},
            "daily_reflection": {"summary": {"pending_count": 3}}}


class MultiModelEmailDigest(unittest.TestCase):
    def test_same_trade_information_in_both_forms(self):
        report = sample()
        markup, plain = build_email_digest(report, [report])
        dom = ReportDOM(markup).root
        tables = {t.get("aria-label"): t for t in dom.iter("table") if t.get("aria-label")}
        for text in (words(dom), plain):
            for value in ("信用债策略日报", "多模型版", "2026-12-02", "2026-12-03", "2026-12-09",
                          "3Y 看多已激活", "其余 3 个期限观望", "收件日 2026-12-03", "累计非零结算 4 笔",
                          "胜率 75.0%", "60 个开市日 2 笔", "20Y AAA+", "2.3000%", "85.0% / 99.0%",
                          "较震荡 +47.0pp", "近期拟合模型", "公式估计＋模型纠错", "三组方向分化",
                          "公式偏空 · 4/4 同向", "预计 +2.0 bp", "已达80%线 1.20", "79.0%",
                          "看多 第 3/5 日", "动能衰减预警", "高波动一票否决", "1Y存单5日逆风否决",
                          "-2.00 bp", "+7.00 bp", "+5.00 bp", "+10.0 bp", "20日变陡 1.0 bp",
                          "本期命中 1/1", "待复盘 3 笔", "显著漂移", "-5.00σ", "波动20日", "训练候选并观察",
                          "随信附多模型版 2 页 A4 PDF", "Top 12 漂移特征"):
                self.assertIn(value, text)
            self.assertNotIn("单模型", text)
        self.assertIn("20 日变动驱动拆解", tables)
        self.assertNotIn("随附多模型版 HTML", plain)
        self.assertIn("随附多模型版 HTML", build_email_digest(report, [report], has_html_attachment=True)[1])

    def test_card_numeric_order_colors_and_widths(self):
        report = sample()
        p = {"看多": .17654321, "看空": .61234567, "震荡": .21111112}
        term = report["forecast_groups"]["recent_fit"]["tenors"]["3年"]
        term.update(direction="收益率上行", probabilities=p)
        report["forecast_groups"]["baseline"]["tenors"]["3年"].update(direction="收益率上行", probabilities=p)
        report["selective_shadow"]["rows"][2].update(snr=.8, threshold20=1.2)
        markup, plain = build_email_digest(report, [report])
        dom = ReportDOM(markup).root
        tables = [t for t in dom.iter("table") if t.get("aria-label")]
        bars = [t for t in tables if t.get("aria-label") == "基线三类概率"]
        self.assertEqual(len(bars), 4)
        self.assertEqual([(c.get("width"), c.get("bgcolor"), c.get("height")) for c in bars[0].iter("td")],
                         [("17.654321%", "#c83232", "6"), ("61.234567%", "#16855a", "6"), ("21.111112%", "#d6d3d1", "6")])
        groups = [t for t in tables if t.get("aria-label", "").endswith("三组方向与概率")]
        self.assertEqual(len(groups), 4)
        members = [list(row.iter("td")) for row in groups[0].find("tbody")]
        self.assertEqual([words(c) for c in members[1]], ["近期拟合模型", "看空", "61.2%", "17.7%", "21.1%"])
        for cells in members:
            self.assertTrue(all(c.get("align") == "right" for c in cells[2:]))
        shadow_bars = [t for t in tables if t.get("aria-label") == "SNR 历史分位与 80% 出手线"]
        self.assertEqual(len(shadow_bars), 4)
        segments = list(shadow_bars[0].iter("td"))
        self.assertEqual([cell.get("width") for cell in segments], ["79%", "1%", "20%"])
        self.assertEqual(segments[0].get("bgcolor"), "#9a6b38")
        self.assertIn("border-left:", segments[-1].get("style"))
        for text in (words(dom), plain):
            self.assertIn("未达80%线 1.20", text)
            self.assertIn("还差 0.40", text)
        self.assertIn("▼ 看空已激活", words(dom))

    def test_chart_sources_are_optional_and_local_or_cid_only(self):
        report = sample()
        names = ("scatter", "drivers", "curve")
        empty_html, expected_plain = build_email_digest(report, [report])
        self.assertNotIn("<img", empty_html)
        for sources, expected in [
            ({name: f"cid:creditbond-{name}" for name in names}, [f"cid:creditbond-{name}" for name in names]),
            ({name: f"email_chart_{name}.png" for name in names}, [f"email_chart_{name}.png" for name in names]),
            ({"curve": "./email_chart_curve.png", "drivers": "data:image/png;base64,AAAA",
              "scatter": "https://example.invalid/s.png"}, ["./email_chart_curve.png"]),
        ]:
            with self.subTest(expected=expected):
                html, plain = build_email_digest(report, [report], chart_sources=sources)
                self.assertEqual(plain, expected_plain)
                self.assertNotRegex(html.lower(), r"<style|<svg|var\(\s*--|data-tailwind-version|data:image|flex|grid")
                self.assertNotIn("example.invalid", html)
                for key in ("国债利率端", "信用利差端", "净变动", "当日实线", "20日前虚线"):
                    self.assertIn(key, html)
                    self.assertIn(key, plain)
                imgs = list(ReportDOM(html).root.iter("img"))
                self.assertEqual([img.get("src") for img in imgs], expected)
                for img in imgs:
                    self.assertTrue(img.get("alt"))
                    self.assertEqual(img.get("width"), "100%")
                    self.assertIn("width:100%;height:auto;border:0", img.get("style"))

    def test_missing_spread_leaves_net_and_does_not_make_up_government_contribution(self):
        report = sample()
        terms = report["market_snapshot"]["tenors"]
        del terms[0]["spread_change_20d_bp"]
        terms[1]["available"] = False
        report["selective_shadow"] = {"status": "error", "reason": "收件待核 <img>"}
        markup, plain = build_email_digest(report, [report])
        self.assertIn("3Y AAA | — | — | +5.00 bp", plain)
        self.assertIn("20日变化待核", plain)
        self.assertIn("1Y 存单待核验", plain)
        self.assertNotIn("0 笔", plain)
        self.assertNotIn("<img", markup)
        self.assertIn("收件待核 &lt;img&gt;", markup)

    def test_ncd_fallback_and_unknown_counts(self):
        report = sample()
        shadow = report["selective_shadow"]
        shadow["ncd_status"] = "missing_fallback"
        shadow["rows"][0]["ncd_receipt"]["missing_dates"] = ["2026-12-02"]
        shadow["statistics"]["primary"] = {"n": 0, "recent_n": 0}
        markup, plain = build_email_digest(report, [report])
        for text in (markup, plain):
            self.assertIn("缺失，按纯曲线放行", text)
            self.assertIn("五日窗口缺 1 个收盘值", text)
            self.assertIn("0 笔（待首笔结算）", text)
        shadow["statistics"].clear()
        self.assertIn("累计结算待核", build_email_digest(report, [report])[1])

    def test_shadow_badges_dividers_and_meter_spacing(self):
        report = sample()
        rows = report["selective_shadow"]["rows"]
        rows[2].update(state="ABSTAIN_GUARD", reasons=["四期限方向分化"], snr_pct=None)
        html, plain = build_email_digest(report, [report])
        dom = ReportDOM(html).root
        detail = dom.find(".//table[@aria-label='精选低频旁路明细']/tbody")
        self.assertEqual([row.findtext("td/span") for row in detail][-2:], ["分歧观望", "高波观望"])
        self.assertIn("分歧观望", plain)
        self.assertIn("高波观望", plain)
        for tr, data in zip(detail, rows, strict=True):
            meter = tr[2].find(".//td[@style='padding-top:4px;']/table[@aria-label='SNR 历史分位与 80% 出手线']")
            self.assertEqual(meter is not None, data["snr_pct"] is not None)
        strip = next(tr for tr in dom.iter("tr") if tr.findtext("td/span") == "主轨状态")
        self.assertEqual(["border-right:1px solid #e7e5e0;" in td.get("style") for td in strip],
                         [True, True, False])

    def test_wrong_edition_is_never_used(self):
        report = sample()
        retired = {"model_edition": {"key":"single_model_multi_seed"}}
        for primary, reports in ((retired, []), (report, [report, retired])):
            with self.subTest(primary=primary.get("model_edition")), self.assertRaises(ValueError):
                build_email_digest(primary, reports)

    def test_strict_activation_is_read_from_the_issued_decision(self):
        report = sample()
        for term in report["market_snapshot"]["tenors"]:
            term["ensemble_prediction"]["is_active"] = False
        shadow = report["selective_shadow"]
        del shadow["ncd_status"]
        shadow["statistics"].clear()
        _, plain = build_email_digest(report, [report])
        self.assertIn("严格方向观望", plain)
        self.assertIn("观望 · 偏多 62.0%", plain)
        self.assertIn("1Y 存单待核验", plain)
        self.assertIn("累计结算待核", plain)
        self.assertNotIn("已核验", plain)
        self.assertNotIn("结算 0 笔", plain)


if __name__ == "__main__":
    unittest.main()
