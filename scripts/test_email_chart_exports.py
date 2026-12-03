"""Verify that a retry can only sign and preview charts from the current PDF rendering."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_cloud_daily_report as cloud
from preview_daily_email import save_preview


class EmailChartExportTests(unittest.TestCase):
    def test_export_hashes_the_rendered_sources_and_drops_previous_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / "reports_multi_model"
            report.mkdir()
            json_path = report / "report.json"
            html_path = report / "report.html"
            pdf = root / "report.pdf"
            json_path.write_bytes(b"issued JSON")
            html_path.write_bytes(b"issued HTML")
            charts = report / "email_charts"
            charts.mkdir()
            (charts / "email_chart_curve.png").write_bytes(b"another issue")

            def render(args):
                def arg(flag):
                    return Path(args[args.index(flag) + 1])

                self.assertNotEqual(arg("--html-report"), html_path)
                html_path.write_bytes(b"concurrent refresh")
                self.assertEqual(arg("--html-report").read_bytes(), b"issued HTML")
                arg("--out").write_bytes(b"accepted PDF")
                stage = arg("--email-chart-dir")
                stage.mkdir()
                (stage / "email_chart_drivers.png").write_bytes(b"issued drivers")

            with patch.object(cloud, "run", side_effect=render) as renderer:
                edition, received = cloud.export_issue_files(json_path, html_path, pdf)
            renderer.assert_called_once()
            self.assertEqual(edition["html"], hashlib.sha256(b"issued HTML").hexdigest())
            self.assertEqual(edition["pdf"], cloud.file_sha256(pdf))
            self.assertEqual(received, {"drivers": cloud.file_sha256(charts / "email_chart_drivers.png")})
            self.assertFalse((charts / "email_chart_curve.png").exists())
            with patch.object(cloud, "run", side_effect=RuntimeError("PDF validation failed")):
                with self.assertRaisesRegex(RuntimeError, "PDF validation"):
                    cloud.export_issue_files(json_path, html_path, pdf)
            self.assertEqual(pdf.read_bytes(), b"accepted PDF")
            self.assertEqual((charts / "email_chart_drivers.png").read_bytes(), b"issued drivers")

    def test_preview_uses_exact_inline_bytes_and_removes_stale_chart(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output / "email_chart_curve.png").write_bytes(b"old")
            payload = {"html": '<img src="cid:creditbond-drivers">', "text": "plain text",
                       "attachments": [{"filename": "report.pdf", "content": "JVBERg=="},
                                       {"content_id": "creditbond-drivers", "content": "Y2hhcnQ="}]}
            html = save_preview(payload, output)
            self.assertEqual(html.read_text(encoding="utf-8"), '<img src="email_chart_drivers.png">')
            self.assertEqual((output / "email_chart_drivers.png").read_bytes(), b"chart")
            self.assertEqual((output / "email_body_preview.txt").read_text(encoding="utf-8"), "plain text")
            self.assertFalse((output / "email_chart_curve.png").exists())
