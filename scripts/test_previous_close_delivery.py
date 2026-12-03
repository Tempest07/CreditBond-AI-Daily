from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from pypdf import PdfWriter

sys.path.insert(0, str(Path(__file__).absolute().parent))
import run_cloud_daily_report as cloud
import send_daily_report_resend as sender
from send_daily_report_resend import send_with_resend, validate_issued_artifacts


class PreviousCloseDelivery(unittest.TestCase):
    def test_missing_recipient_blocks_live_cloud_and_explicit_sender_before_io(self):
        for blank in (None, "", "  "):
            with self.subTest(value=blank), patch.dict(os.environ):
                os.environ.pop("RESEND_TO", None)
                if blank is not None:
                    os.environ["RESEND_TO"] = blank
                with (patch.object(sys, "argv", ["sender", "--to", "explicit@example.test"]),
                      patch.object(sender, "send_with_resend") as transport,
                      self.assertRaisesRegex(ValueError, "RESEND_TO")):
                    sender.main()
                transport.assert_not_called()
                with (patch.object(sys, "argv", ["cloud", "--today", "2026-11-30"]),
                      patch.object(cloud, "run") as run, self.assertRaisesRegex(ValueError, "RESEND_TO")):
                    cloud.main()
                run.assert_not_called()

    def test_recipient_selection_and_offline_modes(self):
        with patch.dict(os.environ, {"RESEND_TO": "configured@example.test"}):
            with patch.object(sys, "argv", ["sender"]):
                self.assertEqual(sender.parse_args().to, "configured@example.test")
            with patch.object(sys, "argv", ["sender", "--to", "explicit@example.test"]):
                self.assertEqual(sender.parse_args().to, "explicit@example.test")
        with patch.dict(os.environ, {"RESEND_TO": ""}):
            for flag in ("--skip-email", "--dry-run-email"):
                with (self.subTest(flag=flag), patch.object(sys, "argv", ["cloud", "--today", "2026-11-30", flag]),
                      patch.object(cloud, "load_production_models", side_effect=FileNotFoundError("fixture manifest")),
                      self.assertRaisesRegex(FileNotFoundError, "fixture manifest")):
                    cloud.main()

    @patch("send_daily_report_resend.urllib.request.urlopen")
    def test_retry_reuses_same_key_after_regenerating_report(self, transport):
        response = transport.return_value.__enter__.return_value
        response.status = 200
        response.read.return_value = b'{"id":"test"}'
        payload = {"to": ["user@example.com"], "tags": [{"name": "report_date", "value": "2026_11_30"}]}
        def key_after_send(body):
            send_with_resend("mock", body)
            return transport.call_args.args[0].get_header("Idempotency-key")
        original = key_after_send(payload)
        self.assertTrue(original)
        self.assertEqual(original, key_after_send({**payload, "html": "regenerated"}))
        self.assertNotEqual(original, key_after_send({**payload, "tags": [{"name": "report_date", "value": "2026_12_01"}]}))

    @patch("send_daily_report_resend.datetime")
    def test_received_report_and_verified_attachments(self, clock):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "processed"
            state.mkdir()
            reports = root / "reports_multi_model"
            reports.mkdir()
            json_path, html, pdf = (reports / name for name in ("report.json", "report.html", "report.pdf"))
            clock.now.return_value = datetime(2026, 11, 30, 8, tzinfo=timezone(timedelta(hours=8)))
            day = "2026-11-30"
            report = {"model_edition": {"key": "multi_model"}, "signal_date": day, "valuation_date": "2026-11-27", "features_sha256": "test-hash"}
            json_path.write_text(json.dumps(report), encoding="utf8")
            html.write_text("report", encoding="utf8")
            writer = PdfWriter()
            for _ in range(2):
                writer.add_blank_page(595.28, 841.89)
            writer.write(pdf)
            edition = {path.suffix[1:]: hashlib.sha256(path.read_bytes()).hexdigest() for path in (json_path, html, pdf)}
            receipt = {**report, "edition_keys": ["multi_model"], "editions": [edition]}
            (state / "previous_close_delivery.json").write_text(json.dumps(receipt), encoding="utf8")
            live = {**report, "passed": True, "observation_store_compared": True, "feature_spec_version": "dm-previous-close-v2"}
            (state / "previous_close_live_gate.json").write_text(json.dumps(live), encoding="utf8")
            validate_issued_artifacts(report, json_path, html, [pdf])
            with self.assertRaises(ValueError):
                validate_issued_artifacts({**report, "signal_date": "2020-01-01"}, json_path, html, [pdf])
            pdf.write_bytes(b"stale pdf")
            with self.assertRaises(ValueError):
                validate_issued_artifacts(report, json_path, html, [pdf])
            html.write_text("stale", encoding="utf8")
            with self.assertRaises(ValueError):
                validate_issued_artifacts(report, json_path, html, [])


if __name__ == "__main__":
    unittest.main()
