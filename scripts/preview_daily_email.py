"""Save the email's actual HTML/text and inline PNGs for local visual review."""
from __future__ import annotations

import argparse
import base64
from pathlib import Path

from playwright.sync_api import sync_playwright

from build_daily_report_pdf import find_browser
from send_daily_report_resend import build_payload
from creditbond_ai.email_charts import CHARTS


def save_preview(payload: dict, output: Path) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    body = payload["html"]
    inline = {item["content_id"]: item for item in payload["attachments"] if "content_id" in item}
    for key, cid in CHARTS.items():
        target = output / f"email_chart_{key}.png"
        if cid in inline:
            target.write_bytes(base64.b64decode(inline[cid]["content"], validate=True))
            body = body.replace(f'src="cid:{cid}"', f'src="{target.name}"')
        else:
            target.unlink(missing_ok=True)
    html = output / "email_body_preview.html"
    html.write_text(body, encoding="utf-8")
    (output / "email_body_preview.txt").write_text(payload["text"], encoding="utf-8")
    return html


def verify_and_capture(html: Path) -> None:
    executable = find_browser()
    if executable is None:
        raise RuntimeError("找不到用于邮件预览的 Chrome 或 Edge。")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=str(executable))
        try:
            page = browser.new_page(device_scale_factor=1)
            for width in (375, 680):
                page.set_viewport_size({"width": width, "height": 850})
                page.goto(html.resolve().as_uri(), wait_until="load")
                page.evaluate("document.fonts.ready.then(() => true)")
                page.evaluate("Promise.all([...document.images].map(image => image.decode()))")
                actual_width = page.evaluate("document.documentElement.scrollWidth")
                if actual_width > width:
                    raise ValueError(f"邮件在 {width}px 视口溢出至 {actual_width}px。")
                page.screenshot(path=html.with_name(f"email_body_preview_{width}.png"), full_page=True)
                print(f"{width}px viewport: content {actual_width}px")
        finally:
            browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-report", type=Path, required=True)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    report = args.json_report.resolve()
    payload = build_payload(argparse.Namespace(
        report=report.with_suffix(".html"), json_report=report, edition_json=[report], pdf=[args.pdf.resolve()],
        attach_html=False, dry_run=True, to="preview@example.invalid", from_email="preview@example.invalid",
        subject="",
    ))
    verify_and_capture(save_preview(payload, args.out_dir))
