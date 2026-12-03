from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from unicodedata import normalize

from daily_report_utils import ROOT, report_date, resolve_path


if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from creditbond_ai.forecast_comparison_view import check_edition_html


DEFAULT_JSON = "data/dm_daily_master_curve_2020/reports/daily_dm_update_report.json"
DEFAULT_HTML = "data/dm_daily_master_curve_2020/reports/daily_dm_update_report.html"


def configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render the full HTML daily report to PDF.")
    parser.add_argument("--json-report", default=DEFAULT_JSON, help="Used for report date fallback.")
    parser.add_argument("--html-report", default=DEFAULT_HTML, help="Full HTML daily report to render.")
    parser.add_argument("--out", default="")
    parser.add_argument("--email-chart-dir", type=Path, help="Export the three inline email charts alongside the PDF.")
    return parser.parse_args()


def _read_report(json_report: Path) -> dict:
    if not json_report.exists():
        return {}
    report = json.loads(json_report.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("日报 JSON 应为单个报告对象")
    return report


def read_report_date(json_report: Path) -> str:
    try:
        return report_date(_read_report(json_report)) or "latest"
    except json.JSONDecodeError:
        return "latest"


def find_browser() -> Path | None:
    env_candidates = [os.environ.get("CHROME_PATH"), os.environ.get("EDGE_PATH")]
    path_candidates = [
        shutil.which("chrome"),
        shutil.which("chrome.exe"),
        shutil.which("msedge"),
        shutil.which("msedge.exe"),
        "C:/Program Files/Google/Chrome/Application/chrome.exe",
        "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
        "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
        "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    ]
    for candidate in env_candidates + path_candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if path.exists():
            return path
    return None


class _ReportLayoutParser(HTMLParser):
    """Recognize the report's own layout declaration in its HTML head."""

    def __init__(self) -> None:
        super().__init__()
        self.in_head = False
        self.inert_depth = 0
        self.layout = "legacy"
        self.signal_date = ""

    def handle_starttag(self, tag, attrs):
        if tag == "head":
            self.in_head = True
        elif tag in {"template", "noscript"}:
            self.inert_depth += 1
        elif tag == "meta" and self.in_head and not self.inert_depth:
            values = dict(attrs)
            content = values.get("content") or ""
            if values.get("name") == "creditbond-report-layout" and content in {"one-page", "two-page"}:
                if self.layout not in {"legacy", content}:
                    raise ValueError("HTML 含互相冲突的日报版式声明")
                self.layout = content
            elif values.get("name") == "creditbond-signal-date":
                if self.signal_date and self.signal_date != content:
                    raise ValueError("HTML 含互相冲突的发报日期")
                self.signal_date = content

    def handle_endtag(self, tag):
        if tag == "head":
            self.in_head = False
        elif tag in {"template", "noscript"} and self.inert_depth:
            self.inert_depth -= 1


def _prepare_print_html(source_html: Path, target_html: Path) -> _ReportLayoutParser:
    source = source_html.read_bytes()
    html = source.decode("utf-8")
    layout = _ReportLayoutParser()
    layout.feed(html)
    layout.close()
    if layout.layout != "legacy":
        target_html.write_bytes(source)
        return layout
    print_css = """
  <style id="creditbond-ai-pdf-print">
    @page { size: A4; margin: 8mm; }
    html, body {
      background: #ffffff !important;
      -webkit-print-color-adjust: exact;
      print-color-adjust: exact;
    }
    .wrap { width: 100% !important; max-width: none !important; }
    .top { border-bottom: 1px solid #dfe5ea !important; }
    .hero {
      padding: 10px 0 9px !important;
      display: grid !important;
      grid-template-columns: minmax(0, 1fr) 210px !important;
      gap: 12px !important;
      align-items: stretch !important;
    }
    h1 { font-size: 23px !important; line-height: 1.18 !important; }
    .eyebrow { font-size: 11px !important; margin-bottom: 4px !important; }
    .hero p { font-size: 11.5px !important; line-height: 1.45 !important; margin-top: 6px !important; }
    .signal-box { padding: 10px 12px !important; }
    .signal-label { font-size: 10.5px !important; }
    .signal-value { font-size: 22px !important; }
    .muted { font-size: 11px !important; line-height: 1.45 !important; }
    .main { padding: 10px 0 0 !important; gap: 8px !important; }
    .section { padding: 11px !important; border-radius: 6px !important; box-shadow: none !important; }
    .section h2 { font-size: 14px !important; margin-bottom: 8px !important; }
    .takeaway { font-size: 11.5px !important; line-height: 1.5 !important; }
    .meta-grid { grid-template-columns: repeat(4, minmax(0, 1fr)) !important; gap: 7px !important; margin-top: 9px !important; }
    .metric { padding: 7px 8px !important; border-top-width: 2px !important; }
    .metric span { font-size: 9.5px !important; }
    .metric strong { font-size: 12px !important; }
    .term-grid { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; gap: 8px !important; }
    .model-grid { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; gap: 8px !important; }
    .history-grid { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; gap: 8px !important; }
    .term-card, .model-block { padding: 10px !important; border-radius: 6px !important; box-shadow: none !important; }
    .term-head h3 { font-size: 15px !important; }
    .model-head h3 { font-size: 12px !important; }
    .pill { font-size: 10px !important; min-width: 44px !important; padding: 3px 7px !important; }
    .spark-wrap { margin: 7px 0 !important; }
    .spark-wrap svg { height: 92px !important; }
    .spark-dates { font-size: 9.5px !important; }
    .term-metrics { grid-template-columns: repeat(4, minmax(0, 1fr)) !important; gap: 5px !important; }
    .term-metrics div { padding: 6px !important; }
    .term-metrics span { font-size: 9px !important; }
    .term-metrics strong { font-size: 10.5px !important; }
    .spread-line, .ensemble-probs { margin-top: 7px !important; padding: 7px !important; font-size: 10.5px !important; }
    .prob-list { gap: 6px !important; }
    .prob-row { grid-template-columns: 34px 1fr 42px !important; gap: 6px !important; font-size: 10.5px !important; }
    .prob-track { height: 7px !important; }
    .history-card { padding: 8px !important; font-size: 10.5px !important; box-shadow: none !important; }
    .history-card strong { font-size: 11.5px !important; }
    .note, .file-list { font-size: 10.5px !important; line-height: 1.5 !important; }
    .term-card, .model-block, .metric, .history-row {
      break-inside: avoid;
      page-break-inside: avoid;
    }
  </style>
"""
    if "</head>" in html:
        html = html.replace("</head>", f"{print_css}</head>", 1)
    else:
        html = f"<!doctype html><html><head>{print_css}</head><body>{html}</body></html>"
    target_html.write_text(html, encoding="utf-8")
    return layout


def make_print_html(source_html: Path, target_html: Path) -> bool:
    """Prepare browser input and return whether its own CSS requires one page."""
    return _prepare_print_html(source_html, target_html).layout == "one-page"


def _extract_pdf_pages(path: Path) -> list[str]:
    """Read the rendered pages in PDF order; fail closed without a text extractor."""
    try:
        from pypdf import PdfReader
        return [page.extract_text() or "" for page in PdfReader(path).pages]
    except Exception as exc:
        # A Poppler installation also works on hosts without the Python PDF package.
        fallback = shutil.which("pdftotext")
        if not fallback:
            raise RuntimeError("无法提取 PDF 正文，请检查文件并安装 pypdf 或 pdftotext") from exc
    result = subprocess.run(
        [fallback, "-enc", "UTF-8", str(path), "-"], capture_output=True, timeout=30, check=False
    )
    if result.returncode:
        raise RuntimeError(f"pdftotext 无法读取 PDF 正文，退出码 {result.returncode}")
    pages = result.stdout.decode("utf-8").split("\f")
    if pages and not pages[-1].strip():
        pages.pop()  # Poppler ends the last page, including a blank one, with FF.
    return pages


def _validate_two_page_pdf(path: Path, signal_date: str, group_names: tuple[str, ...] = ()) -> None:
    pages = ["".join(normalize("NFKC", page).split()) for page in _extract_pdf_pages(path)]
    if len(pages) != 2:
        raise RuntimeError(f"PDF 分页验收失败，模板要求恰好 2 页，实得 {len(pages)} 页")
    expected_headings = (("严格方向信号门槛",), ("驱动拆解", "曲线形态", "信号复盘", "模型治理"))
    browser_error = re.compile(
        r"(?:chrome|edge)-error://|ERR_[A-Z_]+|about:blank|file:///|"
        r"thissitecan.tbereached|yourfilecouldn.tbeaccessed|"
        r"无法访问此(?:网站|页面|文件)|无法访问您的文件|找不到文件", re.I
    )
    for index, (page, headings) in enumerate(zip(pages, expected_headings), 1):
        if browser_error.search(page):
            raise RuntimeError(f"PDF 第 {index} 页含浏览器错误页文字")
        if not all(heading in page for heading in headings):
            raise RuntimeError(f"PDF 第 {index} 页缺少日报正文或章节")
        # A page composed only of titles, running headers and footers is not a report.
        if not re.search(r"[+-]?\d+(?:\.\d+)?(?:%|bp)", page, re.I):
            raise RuntimeError(f"PDF 第 {index} 页缺少量化数据正文")
    issued = re.search(r"(?<!原)发报(?:日期|日)?[:：]?(\d{4}-\d{2}-\d{2})(?!\d)", pages[0])
    if not issued or issued.group(1) != signal_date:
        raise RuntimeError(f"PDF 正文发报日与预期 {signal_date} 不符")
    for tenor in (3, 5, 10, 20):
        if not re.search(rf"(?<!\d){tenor}(?:年|Y)", pages[0], re.I):
            raise RuntimeError(f"PDF 第一页缺少 {tenor} 年期限正文")
    for name in group_names:
        label = re.escape(normalize("NFKC", name))
        if len(re.findall(label + r"收益率(?:上行|下行)", pages[0])) != 4:
            raise RuntimeError(f"PDF 四期限卡片缺少实发模型组：{name}")


# Match the report's three actual charts, excluding the tiny SVGs in its legend and appendix.
_CHART_CAPTURE = {
    "scatter": (".threshold-chart > svg", 880, "#ffffff"),
    "drivers": ('svg[aria-labelledby="driver-title"]', 760, "#faf8f5"),
    "curve": ('svg[aria-labelledby="curve-title"]', 760, "#faf8f5"),
}


def _render_in_browser(browser: Path, document: Path, candidate: Path, *, capture_charts: bool) -> dict[str, bytes]:
    from playwright.sync_api import sync_playwright

    images = {}
    with sync_playwright() as playwright:
        chromium = playwright.chromium.launch(executable_path=str(browser))
        try:
            page = chromium.new_page(viewport={"width": 1200, "height": 950}, device_scale_factor=2)
            page.goto(document.as_uri(), wait_until="load")
            page.evaluate("document.fonts.ready.then(() => true)")
            if capture_charts:
                for key, (selector, width, background) in _CHART_CAPTURE.items():
                    chart = page.locator(selector)
                    if chart.count() == 0:
                        continue
                    # The two narrow PDF cards need full-width images in email. Playwright
                    # removes this temporary screen stylesheet before printing the same page.
                    style = (".drivers-grid { grid-template-columns: minmax(0, 1fr) !important; }"
                             f"{selector} {{ width:{width}px !important; max-width:100% !important; "
                             f"height:auto !important; background-color:{background} !important; }}")
                    images[key] = chart.screenshot(type="png", scale="device", style=style, animations="disabled")
            page.emulate_media(media="print")
            page.pdf(path=candidate, format="A4", prefer_css_page_size=True, print_background=True,
                     display_header_footer=False)
        finally:
            chromium.close()
    return images


def _replace_bytes(path: Path, payload: bytes) -> None:
    stream = tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    staged = Path(stream.name)
    try:
        with stream:
            stream.write(payload)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def render_pdf_with_browser(html_report: Path, out_path: Path, *, expected_signal_date: str | None = None,
                            group_names: tuple[str, ...] = (), email_chart_dir: Path | None = None) -> Path:
    browser = find_browser()
    if browser is None:
        raise RuntimeError("找不到 Chrome 或 Edge，无法把完整 HTML 日报渲染为 PDF。")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="creditbond_ai_pdf_") as tmp:
        tmp_dir = Path(tmp)
        print_html = tmp_dir / "daily_report_print.html"
        candidate = tmp_dir / "browser_output.pdf"
        layout = _prepare_print_html(html_report, print_html)
        if layout.layout == "two-page":
            try:
                if date.fromisoformat(layout.signal_date).isoformat() != layout.signal_date:
                    raise ValueError
            except ValueError as exc:
                raise RuntimeError("双页 HTML 缺少有效的 ISO 发报日 creditbond-signal-date") from exc
            if expected_signal_date is not None and layout.signal_date != expected_signal_date:
                raise RuntimeError(f"HTML 发报日 {layout.signal_date} 与 JSON 发报日 {expected_signal_date} 不符")
        if email_chart_dir is not None and layout.layout != "two-page":
            raise ValueError("邮件图表需要双页日报模板。")
        images = _render_in_browser(browser, print_html, candidate, capture_charts=email_chart_dir is not None)
        payload = candidate.read_bytes() if candidate.exists() else b""
        if len(payload) < 10_000 or payload[:5] != b"%PDF-":
            raise RuntimeError(f"PDF 未正常生成或文件过小：{out_path}")
        if layout.layout == "two-page":
            _validate_two_page_pdf(candidate, layout.signal_date, group_names)
        else:
            page_count = len(re.findall(rb"/Type\s*/Page\b", payload))
            one_page = layout.layout == "one-page"
            if (one_page and page_count != 1) or (not one_page and page_count < 2):
                expected = "恰好 1 页" if one_page else "至少 2 页"
                raise RuntimeError(f"PDF 分页验收失败，模板要求{expected}，实得 {page_count} 页：{out_path}")

    # Publish only after the PDF has passed its date, layout and semantic checks.
    if email_chart_dir is not None:
        email_chart_dir.mkdir(parents=True, exist_ok=True)
        for key in _CHART_CAPTURE:
            target = email_chart_dir / f"email_chart_{key}.png"
            if key in images:
                _replace_bytes(target, images[key])
            else:
                target.unlink(missing_ok=True)
    _replace_bytes(out_path, payload)
    return out_path


def main() -> int:
    configure_console_encoding()
    args = parse_args()
    html_report = resolve_path(args.html_report)
    json_report = resolve_path(args.json_report)
    if not html_report.exists():
        raise FileNotFoundError(f"找不到 HTML 日报：{html_report}")
    report = _read_report(json_report)
    if "forecast_groups" in report:
        check_edition_html(html_report.read_text(encoding="utf-8"), report)
    date_text = report_date(report) or "latest"
    out = resolve_path(args.out) if args.out else ROOT / "output" / "daily_reports" / f"creditbond_ai_daily_{date_text}.pdf"
    groups = tuple(group["display_name"] for group in report.get("forecast_groups", {}).values())
    chart_dir = resolve_path(args.email_chart_dir) if args.email_chart_dir is not None else None
    if chart_dir is not None and (report.get("model_edition") or {}).get("key") != "multi_model":
        raise ValueError("内嵌图仅从多模型版日报生成。")
    path = render_pdf_with_browser(html_report, out, expected_signal_date=report.get("signal_date"),
                                   group_names=groups, email_chart_dir=chart_dir)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
