from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).absolute().parent))
from send_daily_report_resend import send_with_resend, validate_issued_artifacts


class PreviousCloseDelivery(unittest.TestCase):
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
            report = {"signal_date": day, "valuation_date": "2026-11-27", "features_sha256": "test-hash"}
            json_path.write_text(json.dumps(report), encoding="utf8")
            html.write_text("report", encoding="utf8")
            pdf.write_bytes(b"verified pdf")
            edition = {path.suffix[1:]: hashlib.sha256(path.read_bytes()).hexdigest() for path in (json_path, html, pdf)}
            receipt = {**report, "editions": [edition, {k: "other-edition" for k in edition}]}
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
