"""Verify the paired reader report through the delivery and archive entry points."""
import argparse
from contextlib import redirect_stdout
import copy
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).absolute().parent))
import publish_daily_site as site
import send_daily_report_resend as mail
from creditbond_ai.forecast_comparison_view import (
    EDITION_IDENTITIES, START, TENORS, add_comparison_html, check_edition_html, checked_editions,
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

    def test_reader_sees_all_architectures_and_four_tenors_in_text_and_html(self):
        payload = mail.build_payload(self.args)
        self.assertEqual(payload["html"].count(START), 1)
        self.assertEqual((len(payload["attachments"]), payload["to"]), (2, ["reader@example.com"]))
        for name, _detail in EDITION_IDENTITIES.values():
            self.assertIn(name, payload["html"])
            self.assertIn(name, payload["text"])
        for key, name in GROUP_NAMES.items():
            self.assertIn(name, payload["subject"])
            for tenor in TENORS:
                self.assertEqual(payload["text"].count(f"{tenor} {name} 收益率"), 1 if key == FORMULA_RESIDUAL else 2)
        single_section = payload["html"].split("<h3>单模型多种子版</h3>", 1)[1].split("</section>", 1)[0]
        self.assertNotIn(GROUP_NAMES[FORMULA_RESIDUAL], single_section)
        self.assertIn("基线模型尚无到期记录", payload["html"])
        self.assertIn("近期拟合模型 2/3", payload["text"])
        self.assertIn("明显上行 20.0%，明显下行 30.0%，震荡 50.0%", payload["text"])
        self.assertIn("AAA+中短期票据", payload["html"])
        html = self.primary_paths[1].read_text(encoding="utf8")
        self.assertEqual(add_comparison_html(html, self.primary), html)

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
