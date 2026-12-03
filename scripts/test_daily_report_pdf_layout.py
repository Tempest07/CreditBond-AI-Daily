import subprocess
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch

from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen.canvas import Canvas

sys.path.insert(0, str(Path(__file__).absolute().parent))
import build_daily_report_pdf as exporter


META = '<meta content="one-page" name="creditbond-report-layout">'
TWO_PAGE = META.replace("one-page", "two-page")
DATE = "2026-11-30"
DATE_META = f'<meta name="creditbond-signal-date" content="{DATE}">'
PAGE_ONE = f"发报日 {DATE}\n严格方向信号门槛\n3Y / 5Y / 10Y / 20Y\n看多 58.1%"
PAGE_TWO = "驱动拆解、曲线形态与风控\n信用利差 +2.4 bp\n信号复盘\n模型治理"


def pdf_payload(*pages):
    """A genuine Unicode PDF, including valid xrefs and extractable Chinese text."""
    output = BytesIO()
    pdf = Canvas(output, pagesize=A4)
    pdf.setKeywords("x" * 11000)  # Also exercise the exporter's existing file size guard.
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    for page in pages:
        pdf.setFont("STSong-Light", 12)
        for index, line in enumerate(page.splitlines()):
            pdf.drawString(40, 800 - index * 24, line)
        pdf.showPage()
    pdf.save()
    return output.getvalue()


class DailyReportPDFLayoutTest(unittest.TestCase):
    def test_two_page_marker_preserves_source_and_declared_date(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "source.html", Path(tmp) / "print.html"
            source.write_bytes(f'<html><head>{TWO_PAGE}{DATE_META}\r\n<style>@page{{margin:14mm}}</style></head></html>'.encode("utf-8-sig"))
            layout = exporter._prepare_print_html(source, target)
            self.assertEqual((layout.layout, layout.signal_date), ("two-page", DATE))
            self.assertEqual(source.read_bytes(), target.read_bytes())
    def test_marked_html_keeps_its_print_css_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "source.html", Path(tmp) / "print.html"
            html = f'<html><HEAD>{META}\r\n<style>@page {{size:A4;margin:12mm}}</style></HEAD><body></body></html>'
            source.write_bytes(html.encode("utf-8-sig"))
            self.assertTrue(exporter.make_print_html(source, target))
            self.assertEqual(target.read_bytes(), source.read_bytes())

    def test_only_active_head_marker_selects_one_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "source.html", Path(tmp) / "print.html"
            for head, body in [("", META), (f"<!--{META}-->", ""), (f"<script>'{META}'</script>", ""),
                               (f"<template>{META}</template>", ""), (META.replace("one-page", "other"), "")]:
                with self.subTest(head=head, body=body):
                    source.write_text(f"<html><head>{head}</head><body>{body}</body></html>", encoding="utf-8")
                    self.assertFalse(exporter.make_print_html(source, target))
                    self.assertIn('id="creditbond-ai-pdf-print"', target.read_text(encoding="utf-8"))

    def test_browser_output_page_count_and_integrity_for_each_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "source.html", Path(tmp) / "report.pdf"
            for head, count, expected_error in [
                (META, 0, "恰好 1 页"), (META, 1, ""), (META, 2, "恰好 1 页"),
                ("", 1, "至少 2 页"), ("", 2, ""), ("", 3, ""),
            ]:
                with self.subTest(head=head, count=count):
                    source.write_text(f"<html><head>{head}</head><body>Report</body></html>", encoding="utf-8")
                    payload = b"%PDF-1.4\n/Type /Pages\n" + b"/Type /Page\n" * count + bytes(10_000)
                    def print_report(browser, document, candidate, *, capture_charts):
                        self.assertFalse(capture_charts)
                        candidate.write_bytes(payload)
                        return {}

                    with patch.object(exporter, "find_browser", return_value=Path("browser")), \
                         patch.object(exporter, "_render_in_browser", side_effect=print_report):
                        if expected_error:
                            with self.assertRaisesRegex(RuntimeError, expected_error):
                                exporter.render_pdf_with_browser(source, target)
                        else:
                            self.assertEqual(exporter.render_pdf_with_browser(source, target), target)
                            self.assertEqual(target.read_bytes(), payload)

    def test_real_pdf_semantic_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "report.pdf"
            for pages, error in [
                ((PAGE_ONE, PAGE_TWO), ""),
                ((PAGE_ONE + "\n在途：原发报 2026-11-27", PAGE_TWO), ""),
                ((PAGE_ONE,), "恰好 2 页"),
                ((PAGE_ONE, PAGE_TWO, ""), "恰好 2 页"),
                ((PAGE_ONE, ""), "第 2 页"),
                ((PAGE_TWO, PAGE_ONE), "第 1 页"),
                ((PAGE_ONE, "驱动拆解 曲线形态 信号复盘 模型治理 2 / 2"), "量化数据"),
                ((PAGE_ONE, PAGE_TWO + "\nERR_FILE_NOT_FOUND"), "浏览器错误"),
                ((PAGE_ONE.replace("20Y", "120Y"), PAGE_TWO), "缺少 20 年"),
                ((PAGE_ONE.replace(DATE, "2026-12-01") + "\n估值日 " + DATE, PAGE_TWO), "正文发报日"),
                ((PAGE_ONE, PAGE_TWO.replace("信号复盘", "信号监测")), "第 2 页"),
            ]:
                with self.subTest(pages=pages):
                    pdf.write_bytes(pdf_payload(*pages))
                    if error:
                        with self.assertRaisesRegex(RuntimeError, error):
                            exporter._validate_two_page_pdf(pdf, DATE)
                    else:
                        exporter._validate_two_page_pdf(pdf, DATE)

    def test_two_page_export_never_overwrites_a_valid_pdf_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "source.html", Path(tmp) / "report.pdf"
            verified = pdf_payload(PAGE_ONE, PAGE_TWO)
            target.write_bytes(verified)
            for meta, expected_date, pages, error in [
                ("", None, (), "有效的 ISO 发报日"),
                (DATE_META.replace(DATE, "2026-11-31"), None, (), "有效的 ISO 发报日"),
                (DATE_META, "2026-12-01", (), "JSON 发报日"),
                (DATE_META, None, (PAGE_ONE, ""), "第 2 页"),
                (DATE_META, DATE, (PAGE_ONE, PAGE_TWO), ""),
            ]:
                with self.subTest(meta=meta, expected_date=expected_date, error=error):
                    source.write_text(f"<html><head>{TWO_PAGE}{meta}</head></html>", encoding="utf-8")
                    payload = pdf_payload(*pages) if pages else b""
                    def print_report(browser, document, candidate, *, capture_charts):
                        self.assertTrue(pages, "Invalid input must fail before printing")
                        self.assertNotEqual(candidate, target)
                        candidate.write_bytes(payload)
                        return {}

                    with patch.object(exporter, "find_browser", return_value=Path("browser")), \
                         patch.object(exporter, "_render_in_browser", side_effect=print_report):
                        if error:
                            with self.assertRaisesRegex(RuntimeError, error):
                                exporter.render_pdf_with_browser(source, target, expected_signal_date=expected_date)
                            self.assertEqual(target.read_bytes(), verified)
                        else:
                            exporter.render_pdf_with_browser(source, target, expected_signal_date=expected_date)
                            self.assertEqual(target.read_bytes(), payload)
                    self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["report.pdf", "source.html"])

    def test_same_retina_page_captures_screen_charts_then_prints_the_pdf(self):
        html = Path("report.html").absolute()
        pdf = Path("report.pdf")
        with patch("playwright.sync_api.sync_playwright") as driver:
            launch = driver.return_value.__enter__.return_value.chromium.launch
            browser = launch.return_value
            page = browser.new_page.return_value
            phase = []
            charts = {name: MagicMock() for name in exporter._CHART_CAPTURE}
            for name, chart in charts.items():
                chart.count.return_value = int(name != "drivers")
                def capture(*, type, scale, style, animations, name=name):
                    self.assertEqual((type, scale), ("png", "device"))
                    self.assertIn("#ffffff" if name == "scatter" else "#faf8f5", style)
                    phase.append(name)
                    return name.encode()
                chart.screenshot.side_effect = capture
            page.locator.side_effect = [charts[name] for name in exporter._CHART_CAPTURE]
            page.emulate_media.side_effect = lambda **kwargs: phase.append(kwargs["media"])
            page.pdf.side_effect = lambda **kwargs: phase.append("pdf")

            images = exporter._render_in_browser(Path("browser"), html, pdf, capture_charts=True)
            self.assertEqual(images, {"scatter": b"scatter", "curve": b"curve"})
            self.assertEqual(phase, ["scatter", "curve", "print", "pdf"])
            launch.assert_called_once()
            browser.new_page.assert_called_once()
            self.assertEqual(browser.new_page.call_args.kwargs["device_scale_factor"], 2)
            page.goto.assert_called_once_with(html.as_uri(), wait_until="load")
            page.pdf.assert_called_once_with(path=pdf, format="A4", prefer_css_page_size=True,
                                             print_background=True, display_header_footer=False)
            browser.close.assert_called_once()

    def test_only_validated_edition_replaces_charts_and_clears_absent_previous_chart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, pdf, charts = root / "report.html", root / "issued.pdf", root / "charts"
            source.write_text(f"<html><head>{TWO_PAGE}{DATE_META}</head></html>", encoding="utf-8")
            charts.mkdir()
            for key in exporter._CHART_CAPTURE:
                (charts / f"email_chart_{key}.png").write_bytes(b"previous")
            def render(browser, document, candidate, *, capture_charts):
                self.assertTrue(capture_charts)
                candidate.write_bytes(payload)
                return {"scatter": b"new scatter", "drivers": b"new drivers"}

            with patch.object(exporter, "find_browser", return_value=Path("browser")), \
                 patch.object(exporter, "_render_in_browser", side_effect=render):
                payload = pdf_payload(PAGE_ONE, "")
                with self.assertRaisesRegex(RuntimeError, "第 2 页"):
                    exporter.render_pdf_with_browser(source, pdf, email_chart_dir=charts)
                self.assertFalse(pdf.exists())
                self.assertEqual([f.read_bytes() for f in charts.iterdir()], [b"previous"] * 3)
                payload = pdf_payload(PAGE_ONE, PAGE_TWO)
                exporter.render_pdf_with_browser(source, pdf, email_chart_dir=charts)
                self.assertEqual(pdf.read_bytes(), payload)
                self.assertEqual({f.name: f.read_bytes() for f in charts.iterdir()},
                                 {"email_chart_scatter.png": b"new scatter", "email_chart_drivers.png": b"new drivers"})

    def test_printed_edition_must_contain_all_four_issued_group_rows(self):
        names = ("基线模型", "近期拟合模型", "公式估计＋模型纠错")
        rows = "\n".join(f"{name} 收益率下行" for _ in range(4) for name in names)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.pdf"
            path.write_bytes(pdf_payload(PAGE_ONE + "\n" + rows, PAGE_TWO))
            exporter._validate_two_page_pdf(path, DATE, names)
            path.write_bytes(pdf_payload(PAGE_ONE + "\n" + rows.rsplit("\n", 1)[0], PAGE_TWO))
            with self.assertRaisesRegex(RuntimeError, "公式估计＋模型纠错"):
                exporter._validate_two_page_pdf(path, DATE, names)

    def test_fallback_extractor_preserves_blank_final_page_and_fails_closed(self):
        with patch.dict(sys.modules, {"pypdf": None}):
            with patch.object(exporter.shutil, "which", return_value="pdftotext"), \
                 patch.object(exporter.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, b"one\f\f")):
                self.assertEqual(exporter._extract_pdf_pages(Path("unused.pdf")), ["one", ""])
            with patch.object(exporter.shutil, "which", return_value=None):
                with self.assertRaisesRegex(RuntimeError, "pypdf 或 pdftotext"):
                    exporter._extract_pdf_pages(Path("unused.pdf"))

if __name__ == "__main__":
    unittest.main()
