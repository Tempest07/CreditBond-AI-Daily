"""Verify the paired reader report through the delivery and archive entry points."""
import argparse
import base64
from contextlib import redirect_stdout
import copy
from datetime import datetime
import hashlib
import io
import json
import re
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).absolute().parent))
import publish_daily_site as site
import send_daily_report_resend as mail
from creditbond_ai.forecast_comparison_view import (
    EDITION_IDENTITIES, TENORS, add_comparison_html, check_edition_html, checked_editions,
    comparison_markdown, comparison_section, comparison_text, tenor_comparison_tables,
)
from creditbond_ai.forecast_groups import COMMON_GROUPS, FORMULA_RESIDUAL, GROUP_NAMES, groups_for_edition

ORIGINAL = '<html><head></head><body><h1>市场判断</h1><div class="executive"><h2>核心结论</h2></div></body></html>'


def report_for(key):
    report = {"signal_date": "2026-12-01", "valuation_date": "2026-11-30", "evaluation_end_date": "2026-12-07",
              "features_sha256": "acceptance-test", "model_edition": {"key": key}, "forecast_groups": {},
              "forecast_comparison_history": {}}
    for index, group_key in enumerate(groups_for_edition(key)):
        display = GROUP_NAMES[group_key]
        terms = {}
        for tenor in TENORS:
            up = (.2, .6, .45)[index]
            rating = "AAA+" if tenor == "20年" else "AAA"
            terms[tenor] = {"target_col": f"中债中短期票据到期收益率({rating}):{tenor}", "theta_bp": 3,
                            "direction": "收益率上行" if up > .3 else "收益率下行",
                            "probabilities": {"看空": up, "看多": .3, "震荡": 1 - up - .3}}
        report["forecast_groups"][group_key] = {"display_name": display, "tenors": terms}
        report["forecast_comparison_history"][group_key] = {"direction_n": 3 * index, "direction_hits": 2 * index}
    return report


class PairedPresentation(unittest.TestCase):
    def test_settled_probabilities_remain_visible_when_ordinary_directions_tie(self):
        report = report_for("multi_model")
        report["forecast_comparison_history"] = {
            "baseline": {"direction_n": 0, "direction_hits": 0, "class_n": 4, "class_hits": 2, "brier": .51119},
            "recent_fit": {"direction_n": 0, "direction_hits": 0, "class_n": 4, "class_hits": 3, "brier": .39991},
            FORMULA_RESIDUAL: {"direction_n": 0, "direction_hits": 0, "class_n": 4, "class_hits": 1, "brier": .5612},
        }
        for view in [comparison_text([report]), comparison_section([report])]:
            self.assertIn("到期收益率均持平", view)
            self.assertNotIn("尚无到期记录", view)
            self.assertIn("基线模型 2/4，误差 0.5112", view)
            self.assertIn("近期拟合模型 3/4，误差 0.3999", view)
        report["forecast_comparison_history"]["recent_fit"]["brier"] = float("nan")
        with self.assertRaises(ValueError):
            comparison_text([report])

    def test_each_chart_names_its_groups_and_actual_probabilities(self):
        from creditbond_ai.institutional_daily_report import _term_exhibits
        report = report_for("multi_model")
        report["market_snapshot"] = {"tenors": [{"label": term} for term in TENORS]}
        report["forecast_groups"]["recent_fit"]["tenors"]["20年"]["probabilities"] = {
            "看空": .77, "看多": .13, "震荡": .10}
        full_html = add_comparison_html(ORIGINAL.replace("</body>", _term_exhibits(report) + "</body>"), report)
        check_edition_html(full_html, report)
        with self.assertRaisesRegex(ValueError, "期限图"):
            check_edition_html(full_html.replace("<td>77.0%</td>", "<td>77.1%</td>"), report)
        exhibits = _term_exhibits(report).split('<article class="exhibit">')[1:]
        self.assertEqual(len(exhibits), 4)
        for exhibit in exhibits:
            self.assertEqual(exhibit.count('class="forecast-detail"'), 1)
            self.assertIn('<th scope="row">基线模型</th><td>收益率下行</td><td>20.0%</td>', exhibit)
            self.assertIn('<th scope="row">近期拟合模型</th><td>收益率上行</td>', exhibit)
            self.assertIn('<th scope="row">公式估计＋模型纠错</th><td>收益率上行</td><td>45.0%</td>', exhibit)
            self.assertIn("基线模型严格口径", exhibit)
        self.assertNotIn("77.0%", exhibits[0])
        self.assertIn("<td>77.0%</td><td>13.0%</td><td>10.0%</td>", exhibits[3])
        del report["forecast_groups"]
        self.assertNotIn("forecast-detail", _term_exhibits(report))
        single = report_for("single_model_multi_seed")
        self.assertNotIn(GROUP_NAMES[FORMULA_RESIDUAL], comparison_markdown(single))
        for table in tenor_comparison_tables(single).values():
            self.assertNotIn(GROUP_NAMES[FORMULA_RESIDUAL], table)

    def setUp(self):
        self.enterContext(patch.dict(mail.os.environ, {"RESEND_TO": "configured@example.test"}))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.reports = {}
        self.files = {}
        receipts = []
        for key in EDITION_IDENTITIES:
            root = self.root / key
            root.mkdir()
            report = report_for(key)
            paths = [root / f"report.{kind}" for kind in ("json", "html", "pdf")]
            paths[0].write_text(json.dumps(report, ensure_ascii=False), encoding="utf8")
            paths[1].write_text(add_comparison_html(ORIGINAL, report), encoding="utf8")
            paths[2].write_bytes(b"%PDF-" + key.encode())
            self.reports[key] = report
            self.files[key] = paths
            receipts.append({path.suffix[1:]: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})
        self.primary = self.reports["single_model_multi_seed"]
        self.primary_paths = self.files["single_model_multi_seed"]
        self.state = self.root / "processed"
        self.state.mkdir()
        live = {key: self.primary[key] for key in ("signal_date", "features_sha256", "valuation_date")}
        (self.state / "previous_close_delivery.json").write_text(json.dumps(dict(live, editions=receipts)), encoding="utf8")
        (self.state / "previous_close_live_gate.json").write_text(
            json.dumps(dict(live, feature_spec_version="dm-previous-close-v2", passed=True, observation_store_compared=True)),
            encoding="utf8")
        self.args = argparse.Namespace(
            json_report=self.primary_paths[0], report=self.primary_paths[1], edition_json=[v[0] for v in self.files.values()],
            pdf=[v[2] for v in self.files.values()], from_email="sender@example.com", to="reader@example.com",
            subject="", dry_run=True, attach_html=False, receipt_out=self.root / "provider.json", api_key_env="MOCK_RESEND",
        )

    @patch("send_daily_report_resend.urllib.request.urlopen")
    def test_recipient_secret_produces_one_request_for_all_readers(self, transport):
        setting = "reader2@example.test, reader1@example.test\r\n\nreader2@example.test"
        with patch.dict(mail.os.environ, {"RESEND_TO": setting}), patch.object(sys, "argv", ["sender"]):
            self.args.to = mail.parse_args().to
        payload = mail.build_payload(self.args)
        response = transport.return_value.__enter__.return_value
        response.status = 200
        response.read.return_value = b'{"id":"simulated"}'
        self.assertTrue(mail.send_with_resend("test-key", payload)["ok"])
        transport.assert_called_once()
        body = json.loads(transport.call_args.args[0].data)
        self.assertEqual(body["to"], ["reader1@example.test", "reader2@example.test"])
        self.assertEqual(len(body["attachments"]), 2)
        self.assertNotIn("reader1@example.test", json.dumps(mail.safe_payload(payload)))

    def test_recipient_list_validation_and_limit(self):
        addresses = [f"reader{i}@example.test" for i in range(50)]
        self.assertEqual(len(mail.parse_recipients(",".join(addresses))), 50)
        for invalid in ("alice@example.test,missing-domain", "alice@example.test\nBcc: bob@example.test",
                        ",".join(addresses + ["extra@example.test"])):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                mail.parse_recipients(invalid)

    def test_digest_replaces_web_body_without_changing_attachments(self):
        html_file = self.primary_paths[1]
        page_only = '<style data-tailwind-version="3.4.17">.layout{display:grid}</style>'
        page_only += '<svg><title>WEB_ONLY_SENTINEL</title></svg>'
        original = html_file.read_text(encoding="utf8")
        html_file.write_text(original.replace("</body>", page_only + "</body>"), encoding="utf8")
        for attach_html in (False, True):
            with self.subTest(attach_html=attach_html):
                self.args.attach_html = attach_html
                payload = mail.build_payload(self.args)
                self.assertEqual(payload["to"], ["reader@example.com"])
                expected = self.args.pdf + ([html_file] if attach_html else [])
                actual = [base64.b64decode(a["content"], validate=True) for a in payload["attachments"]]
                self.assertEqual(actual, [p.read_bytes() for p in expected])
                html, plain = payload["html"], payload["text"]
                self.assertNotRegex(html.lower(), r"<style|<svg|var\(\s*--|data-tailwind-version|display\s*:\s*(?:inline-)?(?:flex|grid)")
                self.assertNotRegex(plain, r"</?(?:html|table|td|span|style|svg)\b")
                for body in (html, plain):
                    self.assertNotIn("WEB_ONLY_SENTINEL", body)
                    for name, _detail in EDITION_IDENTITIES.values():
                        self.assertIn(name, body)
                    for field in ("signal_date", "valuation_date", "evaluation_end_date"):
                        self.assertIn(self.primary[field], body)
                    self.assertIn("PDF", body)
                    if attach_html:
                        self.assertIn("HTML", body)
                    else:
                        self.assertNotRegex(body, r"随信.{0,15}HTML|HTML\s*附件")
                self.assertIn("<table", html.lower())
                for name in GROUP_NAMES.values():
                    self.assertIn(name, payload["subject"])
        self.assertEqual(add_comparison_html(original, self.primary), original)

    def _digest_inputs(self):
        snapshots = []
        for key, report in self.reports.items():
            tenors = []
            for index, term in enumerate(TENORS):
                # Opposite, active 3Y calls in the two editions; all other tenors observe.
                bear = .61 if key == "multi_model" else .15
                bull = .20 if key == "multi_model" else .65
                if index:
                    bear, bull = .40, .25
                probs = {"看空": bear, "看多": bull, "震荡": 1 - bear - bull}
                baseline = report["forecast_groups"]["baseline"]["tenors"][term]
                baseline.update(probabilities=probs, direction="收益率上行" if bear > bull else "收益率下行")
                tenors.append({"label": term, "available": True, "latest_yield": 1.2345 + index,
                               "change_1d_bp": -1.1 - index, "change_5d_bp": 2.2 + index,
                               "change_20d_bp": -3.3 - index,
                               "ensemble_prediction": {"probabilities": probs, "is_active": index == 0}})
            report["market_snapshot"] = {"tenors": tenors}
            states = ("ACTION_STRONG", "IN_FLIGHT", "LOW_VOL_CARRY", "ABSTAIN_GUARD")
            rows = [{"tenor": tenor, "state": state, "snr": 1.26 + i, "direction": -1,
                     "flight": {"direction": -1, "day": 2}} for i, (tenor, state) in enumerate(zip(
                         ("AAA3Y", "AAA5Y", "AAA10Y", "AAAp20Y"), states))]
            report["selective_shadow"] = {"status": "ok", "market_state": "ACTION_STRONG",
                                          "ncd_status": "verified", "rows": rows}
            snapshots.append(report)
        return snapshots

    def test_digest_shows_four_tenors_strict_probabilities_and_shadow(self):
        from email_digest import build_email_digest

        editions = self._digest_inputs()
        html, plain = build_email_digest(self.primary, editions)
        from test_selective_signal_render import ReportDOM, words
        dom = ReportDOM(html).root
        for node in dom.iter():
            style = node.get("style", "")
            if re.search(r"(?:^|;)\s*color\s*:\s*#(?:b91c1c|147a53)\b", style, re.I):
                self.assertRegex(words(node), r"^(?:看多|看空|偏多|偏空|[+-]\d+(?:\.\d+)?(?:\s*bp)?)$")

        table_rows = {}
        for row in dom.iter("tr"):
            cells = [cell for cell in row if cell.tag in ("td", "th")]
            if len(cells) == 5:
                table_rows[words(cells[0])] = [words(cell) for cell in cells]
        for index, (tenor, state) in enumerate(zip(TENORS, ("强信号", "在途", "票息", "观望"))):
            term = tenor.replace("年", "Y")
            cells, = [cells for label, cells in table_rows.items() if label.startswith(term)]
            self.assertIn(f"{1.2345 + index:.4f}%", cells[1])
            for value in (f"{-1.1 - index:.1f}", f"+{2.2 + index:.1f}", f"{-3.3 - index:.1f}"):
                self.assertIn(value, cells[2])
            self.assertIn(state, cells[4])
            self.assertIn(f"{1.26 + index:.2f}", cells[4])
            if not index:
                self.assertRegex(cells[3], r"61(?:\.0)?%")
                self.assertRegex(cells[3], r"65(?:\.0)?%")
            else:
                self.assertRegex(cells[3], r"40(?:\.0)?%")
            for value in (term, f"{1.2345 + index:.4f}%", state, f"{1.26 + index:.2f}"):
                self.assertIn(value, plain)
        for body in (html, plain):
            for label in ("存单", "已核验", "SNR", "看多", "看空", "AAA+"):
                self.assertIn(label, body)
            self.assertNotRegex(body, r"(?i)\b(?:none|nan)\b")
        self.assertRegex(plain, r"多模型版[^\n]{0,60}看空")
        self.assertRegex(plain, r"单模型多种子版[^\n]{0,60}看多")

    def test_digest_respects_stored_strict_decisions(self):
        from email_digest import build_email_digest

        editions = self._digest_inputs()
        for report in editions:
            for term in report["market_snapshot"]["tenors"]:
                term["ensemble_prediction"]["is_active"] = False
        _, plain = build_email_digest(self.primary, editions)
        # Even an apparently qualifying 65% is inactive in the frozen signal ledger.
        self.assertRegex(plain, r"单模型多种子版[^\n]{0,60}(?:观望|未激活|无有效方向|无激活)")
        for report in editions:
            for term in report["market_snapshot"]["tenors"]:
                del term["ensemble_prediction"]["is_active"]
        _, plain = build_email_digest(self.primary, editions)
        self.assertRegex(plain, r"待核|待补|缺失|未提供|暂无")

    def test_digest_distinguishes_ncd_fallback_from_unavailable_shadow(self):
        from email_digest import build_email_digest

        editions = self._digest_inputs()
        for report in editions:
            report["selective_shadow"]["ncd_status"] = "missing_fallback"
            del report["market_snapshot"]["tenors"][0]["latest_yield"]
            report["market_snapshot"]["tenors"][1]["change_1d_bp"] = None
        html, plain = build_email_digest(self.primary, editions)
        for body in (html, plain):
            self.assertRegex(body, r"缺失|放行")
            self.assertNotIn("已核验", body)
            self.assertNotIn("1.2345%", body)
            self.assertNotRegex(body, r"(?i)\b(?:none|nan)\b")
        for report in editions:
            report["selective_shadow"] = {"status": "error"}
        html, plain = build_email_digest(self.primary, editions)
        for body in (html, plain):
            self.assertRegex(body, r"待补|未提供|未核验|未取得|缺失|不可用|异常|未就绪|暂无")
            self.assertNotIn("已核验", body)

    def test_missing_group_term_architecture_or_wrong_window_stops(self):
        bad = copy.deepcopy(self.primary)
        del bad["forecast_groups"]["recent_fit"]
        with self.assertRaises(ValueError):
            add_comparison_html(ORIGINAL, bad)
        bad = copy.deepcopy(self.primary)
        del bad["forecast_groups"]["baseline"]["tenors"]["20年"]
        with self.assertRaises(ValueError):
            add_comparison_html(ORIGINAL, bad)
        bad = copy.deepcopy(self.reports["multi_model"])
        bad["evaluation_end_date"] = "2026-12-08"
        with self.assertRaises(ValueError):
            checked_editions([bad, self.primary], self.primary)
        self.args.edition_json.pop()
        with self.assertRaises(ValueError):
            mail.build_payload(self.args)

    def test_archived_two_group_report_renders_but_cannot_be_sent_as_current(self):
        archived = copy.deepcopy(self.reports["multi_model"])
        del archived["forecast_groups"][FORMULA_RESIDUAL]
        del archived["forecast_comparison_history"][FORMULA_RESIDUAL]
        self.assertNotIn(GROUP_NAMES[FORMULA_RESIDUAL], add_comparison_html(ORIGINAL, archived))
        with self.assertRaises(ValueError):
            checked_editions([archived, self.primary], self.primary, require_current=True)
        wrong = copy.deepcopy(self.primary)
        wrong["forecast_groups"][FORMULA_RESIDUAL] = self.reports["multi_model"]["forecast_groups"][FORMULA_RESIDUAL]
        with self.assertRaises(ValueError):
            add_comparison_html(ORIGINAL, wrong)
        wrong = copy.deepcopy(self.reports["multi_model"])
        wrong["forecast_groups"][FORMULA_RESIDUAL]["tenors"]["5年"]["theta_bp"] += 1
        with self.assertRaisesRegex(ValueError, "门槛"):
            add_comparison_html(ORIGINAL, wrong)

    def test_three_group_history_compares_only_coissued_forecasts_and_shows_last_issue(self):
        multi = self.reports["multi_model"]
        multi["forecast_comparison_history"]["baseline"] = {"direction_hits": 7, "direction_n": 11}
        latest = {"baseline": {"direction_hits": 2, "direction_n": 3},
                  "recent_fit": {"direction_hits": 3, "direction_n": 3},
                  FORMULA_RESIDUAL: {"direction_hits": 1, "direction_n": 3}}
        multi["forecast_comparison_comparable_history"] = latest
        multi["forecast_comparison_latest_issues"] = [
            {"signal_date": "2026-12-02", "evaluation_end_date": "2026-12-08", "message_id": "accepted", "groups": latest},
        ]
        for text in comparison_text([multi]), comparison_section([multi]), comparison_markdown(multi):
            self.assertIn("基线模型 7/11（63.6%）", text)
            self.assertIn("三组共同实发期间的方向正确率 基线模型 2/3（66.7%）", text)
            self.assertIn("最近到期实发 2026-12-02，2026-12-08 收盘验收", text)
            self.assertIn("公式估计＋模型纠错 1/3（33.3%）", text)
        # Prior issues predate the third model. Keep their realized groups and denominators.
        multi["forecast_comparison_latest_issues"][0]["groups"] = {k: latest[k] for k in COMMON_GROUPS}
        multi["forecast_comparison_comparable_history"] = {k: {"direction_hits": 0, "direction_n": 0} for k in latest}
        text = comparison_text([multi])
        self.assertIn("三组共同实发的日报尚无到期记录", text)
        last_line = next(line for line in text.splitlines() if line.startswith("最近到期实发"))
        self.assertNotIn(GROUP_NAMES[FORMULA_RESIDUAL], last_line)

    @patch("send_daily_report_resend.datetime")
    def test_live_gate_binds_both_json_and_both_attachments(self, clock):
        clock.now.return_value = datetime.fromisoformat("2026-12-01T08:00:00+08:00")
        self.args.dry_run = False
        self.assertEqual(len(mail.build_payload(self.args)["attachments"]), 2)
        first, second = self.args.pdf
        for invalid in ([], [first], [first, first], [first, second, first]):
            self.args.pdf = invalid
            with self.subTest(pdfs=invalid), self.assertRaises(ValueError):
                mail.build_payload(self.args)
        self.args.pdf = [second, first]
        self.assertEqual(len(mail.build_payload(self.args)["attachments"]), 2)
        original = second.read_bytes()
        second.write_bytes(original + b"changed")
        with self.assertRaises(ValueError):
            mail.build_payload(self.args)
        second.write_bytes(original)
        self.args.edition_json[0].write_text(self.args.edition_json[0].read_text(encoding="utf8") + " ", encoding="utf8")
        with self.assertRaises(ValueError):
            mail.build_payload(self.args)

    def test_site_links_preserve_originals_and_legacy_archives(self):
        site_args = argparse.Namespace(json_report=self.primary_paths[0], html_report=self.primary_paths[1],
                                      pdf=self.primary_paths[2], out_dir=self.root / "site",
                                      edition_files=list(self.files.values()))
        with patch.object(site, "parse_args", return_value=site_args), redirect_stdout(io.StringIO()):
            self.assertEqual(site.main(), 0)
        day = self.primary["signal_date"]
        index = (site_args.out_dir / "index.html").read_text(encoding="utf8")
        for folder in ("latest", f"history/{day}"):
            dest = site_args.out_dir / folder
            manifest = json.loads((dest / "editions.json").read_text(encoding="utf8"))
            for key, paths in self.files.items():
                for path in paths:
                    kind = path.suffix[1:]
                    link = manifest["editions"][key]["files"][kind]
                    self.assertIn(f'latest/{link}', index)
                    self.assertEqual(path.read_bytes(), (dest / link).read_bytes())
            self.assertEqual((dest / "report.json").read_bytes(), self.primary_paths[0].read_bytes())
        site_args.edition_files = list(self.files.values())[:1]
        with patch.object(site, "parse_args", return_value=site_args), self.assertRaises(ValueError):
            site.main()
        legacy = {"signal_date": "2026-11-30", "valuation_date": "2026-11-27", "evaluation_end_date": "2026-12-04"}
        old = self.root / "legacy.json"
        old.write_text(json.dumps(legacy), encoding="utf8")
        self.assertEqual(add_comparison_html(ORIGINAL, legacy), ORIGINAL)
        site_args.json_report, site_args.edition_files = old, []
        with patch.object(site, "parse_args", return_value=site_args), redirect_stdout(io.StringIO()):
            self.assertEqual(site.main(), 0)
        self.assertEqual((site_args.out_dir / "history/2026-11-30/report.json").read_bytes(), old.read_bytes())
        self.assertTrue((site_args.out_dir / f"history/{day}/editions.json").exists())

    @patch("send_daily_report_resend.send_with_resend")
    def test_receipt_requires_provider_acceptance_and_id(self, transport):
        def prepare(out_dir, artifacts):
            self.assertEqual(out_dir, self.root)
            for item in artifacts:
                self.assertEqual([item[k] for k in ("json", "html", "pdf")], self.files[item["key"]])
            return {"artifacts": {item["key"]: item["sha256"] for item in artifacts}}

        with (patch.object(mail, "parse_args", return_value=self.args),
              patch.object(mail, "datetime") as clock,
              patch("creditbond_ai.paired_delivery.prepare_delivery", side_effect=prepare) as seal,
              patch("creditbond_ai.paired_delivery.confirm_delivery") as confirm,
              patch.dict(mail.os.environ, {"MOCK_RESEND": "test"}), redirect_stdout(io.StringIO())):
            clock.now.return_value = datetime.fromisoformat("2026-12-01T08:00:00+08:00")
            self.assertEqual(mail.main(), 0)
            transport.assert_not_called()
            seal.assert_not_called()
            confirm.assert_not_called()
            self.assertFalse(self.args.receipt_out.exists())
            self.args.dry_run = False
            self.args.pdf.reverse()
            transport.return_value = {"ok": False, "status": 429, "response": {}}
            self.assertNotEqual(mail.main(), 0)
            self.assertFalse(self.args.receipt_out.exists())
            transport.return_value = {"ok": True, "status": 200, "response": {}}
            with self.assertRaises(ValueError):
                mail.main()
            self.assertFalse(self.args.receipt_out.exists())
            confirm.assert_not_called()
            transport.return_value = {"ok": True, "status": 200, "response": {"id": "accepted-id"}}
            self.assertEqual(mail.main(), 0)
            receipt = json.loads(self.args.receipt_out.read_text(encoding="utf8"))
            self.assertEqual((receipt["id"], receipt["signal_date"]), ("accepted-id", "2026-12-01"))
            self.assertEqual(receipt["pdf_sha256"], [hashlib.sha256(path.read_bytes()).hexdigest() for path in self.args.pdf])
            self.assertEqual(confirm.call_args.kwargs["provider_receipt"], receipt)
            self.args.receipt_out = None
            self.assertEqual(mail.main(), 0)
            self.assertEqual(len(list(self.state.glob("paired_provider_*.json"))), 1)
            seal.side_effect = lambda *_: {"artifacts": {}}
            before = transport.call_count
            with self.assertRaises(ValueError):
                mail.main()
            self.assertEqual(transport.call_count, before)


if __name__ == "__main__":
    unittest.main()
