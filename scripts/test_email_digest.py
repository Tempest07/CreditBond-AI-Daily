"""Projection of the multi-model forecast, market close and selective ledger into email."""
from pathlib import Path
import re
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
        self.assertEqual(list(tables), ["四期限行情与主模型", "精选低频旁路明细", "20 日变动驱动拆解", "曲线斜率", "复盘与模型治理"])
        for text in (words(dom), plain):
            for value in ("信用债策略日报 · 多模型版", "2026-12-02", "2026-12-03", "2026-12-09",
                          "3Y 看多已激活", "其余 3 个期限观望", "收件日 2026-12-03", "累计非零结算 4 笔",
                          "胜率 75.0%", "60 个开市日 2 笔", "20Y AAA+", "2.3000%", "85.0% / 99.0%",
                          "较震荡 +47.0pp", "近期拟合 看多 / 公式纠错 看空", "三组方向分化",
                          "公式偏空 · 4/4 同向", "预计 +2.0 bp", "已达80%线 1.20", "79.0%",
                          "看多 第 3/5 日", "动能衰减预警", "高波动一票否决", "1Y存单5日逆风否决",
                          "-2.00 bp", "+7.00 bp", "+5.00 bp", "+10.0 bp", "20日变陡 1.0 bp",
                          "本期命中 1/1", "待复盘 3 笔", "显著漂移 -5.00σ", "波动20日", "训练候选并观察",
                          "随信附多模型版 2 页 A4 PDF"):
                self.assertIn(value, text)
            self.assertNotIn("单模型", text)
        self.assertNotRegex(markup.lower(), r"<style|<svg|var\(\s*--|data-tailwind-version|display\s*:\s*(?:inline-)?(?:flex|grid)")
        for node in dom.iter():
            if re.search(r"(?:^|;)\s*color\s*:\s*#(?:b91c1c|147a53)", node.get("style", ""), re.I):
                self.assertRegex(words(node), r"^(?:看多|看空|偏多|偏空|[+-]\d+(?:\.\d+)?)$")
        self.assertNotIn("随附多模型版 HTML", plain)
        self.assertIn("随附多模型版 HTML", build_email_digest(report, [report], has_html_attachment=True)[1])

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
            self.assertIn("胜率待首笔结算", text)
        shadow["statistics"].clear()
        self.assertIn("累计结算待核", build_email_digest(report, [report])[1])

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
        self.assertIn("四期限均观望", plain)
        self.assertIn("观望 · 偏多 62.0%", plain)
        self.assertIn("1Y 存单待核验", plain)
        self.assertIn("累计结算待核", plain)
        self.assertNotIn("已核验", plain)
        self.assertNotIn("结算 0 笔", plain)


if __name__ == "__main__":
    unittest.main()
