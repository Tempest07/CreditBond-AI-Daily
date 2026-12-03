from __future__ import annotations

import argparse
import base64
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.request
from email import policy
from email.utils import parseaddr
from html.parser import HTMLParser
from pathlib import Path
from uuid import uuid4

from daily_report_utils import ROOT, load_report, report_date, resolve_path

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from creditbond_ai.forecast_comparison_view import (
    START, END, add_editions_html, check_edition_html, checked_editions, comparison_text, edition_key,
)
from creditbond_ai.forecast_groups import FORMULA_RESIDUAL, GROUP_NAMES


RESEND_ENDPOINT = "https://api.resend.com/emails"
DEFAULT_JSON = "data/dm_daily_master_curve_2020/reports/daily_dm_update_report.json"
DEFAULT_HTML = "data/dm_daily_master_curve_2020/reports/daily_dm_update_report.html"
DAILY_REPORT_FROM = "Daily_Report@tempest07.com"


class TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if text:
            self.parts.append(text)

    def text(self) -> str:
        return "\n".join(self.parts)


def configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Send the full HTML credit-bond daily report through Resend.")
    parser.add_argument("--to", default=os.environ.get("RESEND_TO", ""))
    parser.add_argument("--from-email", default=os.environ.get("RESEND_FROM", ""))
    parser.add_argument("--subject", default="")
    parser.add_argument("--json-report", default=DEFAULT_JSON)
    parser.add_argument("--edition-json", action="append", default=[], help="Accepted report JSON for each edition.")
    parser.add_argument("--receipt-out", help="Atomically store the provider's successful acceptance receipt.")
    parser.add_argument("--report", default=DEFAULT_HTML, help="Full HTML report used as the email body.")
    parser.add_argument("--pdf", action="append", default=[], help="PDF report to attach; repeat for multiple files.")
    parser.add_argument("--attach-html", action="store_true", help="Attach the full HTML report as a file as well.")
    parser.add_argument("--api-key-env", default="RESEND_API_KEY")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _attachment(path: Path, data: bytes) -> dict:
    return {
        "filename": path.name,
        "content": base64.b64encode(data).decode("ascii"),
    }


def _inject_email_css(html: str) -> str:
    css = """
  <style id="creditbond-ai-email-overrides">
    body { margin: 0 !important; }
    table { border-collapse: collapse; }
    img, svg { max-width: 100%; }
    .wrap { width: min(1080px, calc(100% - 24px)) !important; }
  </style>
"""
    if "</head>" in html:
        return html.replace("</head>", f"{css}</head>", 1)
    return f"<!doctype html><html><head><meta charset=\"utf-8\">{css}</head><body>{html}</body></html>"


def _plain_text_from_html(html: str) -> str:
    no_style = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", "", html, flags=re.IGNORECASE | re.DOTALL)
    parser = TextExtractor()
    parser.feed(no_style)
    lines = [line.strip() for line in parser.text().splitlines() if line.strip()]
    return "\n".join(lines[:120])


def _canonical_sender_address(from_email: str) -> str:
    """Move the Tempest07 sender to the requested stable address."""
    _, address = parseaddr(from_email)
    if not address or not address.lower().endswith("@tempest07.com"):
        return from_email
    return DAILY_REPORT_FROM


def parse_recipients(value: str) -> list[str]:
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    if not lines:
        return []
    header = policy.default.header_factory("To", ",".join(lines))
    if header.defects or any(group.display_name is not None for group in header.groups):
        raise ValueError("RESEND_TO 格式无效，请每行填一个邮箱，或用英文逗号分隔。")
    distinct = {}
    for address in header.addresses:
        if not address.username or not address.domain:
            raise ValueError("RESEND_TO 中有不完整的邮箱地址。")
        distinct.setdefault(address.addr_spec.casefold(), str(address))
    if not 1 <= len(distinct) <= 50:
        raise ValueError("RESEND_TO 需要 1 至 50 个不同的收件邮箱。")
    return [distinct[key] for key in sorted(distinct)]


def build_payload(args: argparse.Namespace, *, accepted_artifacts: list[dict] | None = None) -> dict:
    recipients = parse_recipients(args.to)
    if not args.dry_run and not (os.environ.get("RESEND_TO", "").strip() and recipients):
        raise ValueError("正式发件需要非空 RESEND_TO 和收件地址。")
    report_path = resolve_path(args.report)
    json_path = resolve_path(args.json_report)
    if not report_path.exists():
        raise FileNotFoundError(f"找不到日报 HTML：{report_path}")
    if not json_path.exists():
        raise FileNotFoundError(f"找不到日报 JSON：{json_path}")
    if not args.from_email:
        raise ValueError("缺少发件地址：请设置 RESEND_FROM，或传入 --from-email。")

    edition_paths = [resolve_path(v) for v in args.edition_json]
    pdf_paths = [resolve_path(v) for v in args.pdf]
    edition_html = {p: report_path if p == json_path else p.with_suffix(".html") for p in edition_paths}
    # Use the same bytes for acceptance, rendering, attachments and the provider receipt.
    snapshot = {p: p.read_bytes() for p in dict.fromkeys([json_path, report_path, *edition_paths, *edition_html.values(), *pdf_paths])}
    report = json.loads(snapshot[json_path])
    reports = []
    edition_reports = {p: json.loads(snapshot[p]) for p in edition_paths}
    if edition_paths or "forecast_groups" in report:
        reports = checked_editions([edition_reports[p] for p in edition_paths], report, require_current=True)
        for p in edition_paths:
            check_edition_html(snapshot[edition_html[p]].decode("utf8"), edition_reports[p])
        if len(pdf_paths) != 2 or any(p.suffix.lower() != ".pdf" for p in pdf_paths):
            raise ValueError("同一期日报必须附两份 PDF，每架构一份。")
    if not args.dry_run:
        if not reports:
            raise ValueError("正式发件需提供两种架构当期全部模型组的日报。")
        receipt_editions = validate_issued_artifacts(report, json_path, report_path, pdf_paths, edition_paths, snapshot=snapshot)
        pdf_by_hash = {hashlib.sha256(snapshot[p]).hexdigest(): p for p in pdf_paths}
        for p in edition_paths:
            json_hash = hashlib.sha256(snapshot[p]).hexdigest()
            accepted = next(entry for entry in receipt_editions if entry["json"] == json_hash)
            html_file = edition_html[p]
            if hashlib.sha256(snapshot[html_file]).hexdigest() != accepted["html"]:
                raise ValueError("报告 JSON 与同版 HTML 未通过同一项验收。")
            if accepted_artifacts is not None:
                accepted_artifacts.append({"key": edition_key(edition_reports[p]), "json": p, "html": html_file,
                                           "pdf": pdf_by_hash[accepted["pdf"]], "sha256": accepted})
    date_text = report_date(report)
    report_html = snapshot[report_path].decode("utf-8")
    subject = args.subject or f"信用债AI日报 {date_text}"
    if reports:
        report_html = add_editions_html(report_html, reports)
        body_context = report_html.split(START, 1)[0] + report_html.split(END, 1)[1]
        plain_text = comparison_text(reports) + "\n\n" + _plain_text_from_html(body_context)
        if "基线模型" not in subject or "近期拟合模型" not in subject:
            subject += "｜基线模型与近期拟合模型"
        if GROUP_NAMES[FORMULA_RESIDUAL] not in subject:
            subject += "｜多模型版另含" + GROUP_NAMES[FORMULA_RESIDUAL]
    else:
        plain_text = _plain_text_from_html(report_html)
    report_html = _inject_email_css(report_html)
    attachments = [_attachment(p, snapshot[p]) for p in pdf_paths]
    if args.attach_html:
        attachments.append(_attachment(report_path, snapshot[report_path]))

    return {
        "from": _canonical_sender_address(args.from_email),
        "to": recipients,
        "subject": subject,
        "text": plain_text,
        "html": report_html,
        "attachments": attachments,
        "tags": [
            {"name": "project", "value": "creditbond_ai"},
            {"name": "report_date", "value": date_text.replace("-", "_")},
        ],
    }


def validate_issued_artifacts(report: dict, json_path: Path, html_path: Path, pdfs: list[Path],
                             edition_paths: list[Path] | None = None, *, snapshot: dict[Path, bytes] | None = None) -> list[dict]:
    """Bind manual and scheduled sends to the same two-edition acceptance receipt."""
    from creditbond_ai.interbank_calendar import is_interbank_trading_day, previous_interbank_trading_day

    def digest(path: Path) -> str:
        return hashlib.sha256(snapshot[path] if snapshot is not None else path.read_bytes()).hexdigest()

    signal_day = datetime.now(timezone(timedelta(hours=8))).date()
    today = signal_day.isoformat()
    state = json_path.parent.parent / "processed"
    receipt = load_report(state / "previous_close_delivery.json")
    live = load_report(state / "previous_close_live_gate.json")
    if (not is_interbank_trading_day(signal_day) or live["valuation_date"] != previous_interbank_trading_day(signal_day).isoformat()
            or report.get("signal_date") != today or receipt["signal_date"] != today
            or not live["passed"] or not live["observation_store_compared"]
            or live["feature_spec_version"] != "dm-previous-close-v2"
            or report.get("valuation_date") != live["valuation_date"] or receipt["valuation_date"] != live["valuation_date"]
            or report.get("features_sha256") != live["features_sha256"] or receipt["features_sha256"] != live["features_sha256"]):
        raise ValueError("待发送日报日期或数据与当期前收盘验收回执不符。")
    editions = receipt["editions"]
    json_hash = digest(json_path)
    html_hash = digest(html_path)
    if len(editions) != 2 or not any(e["json"] == json_hash and e["html"] == html_hash for e in editions):
        raise ValueError("邮件正文和报告与双版验收回执不符。")
    if any(digest(path) not in {e["pdf"] for e in editions} for path in pdfs):
        raise ValueError("邮件PDF附件与双版验收回执不符。")
    if edition_paths is not None:
        for paths, kind in ((edition_paths, "json"), (pdfs, "pdf")):
            accepted = {e[kind] for e in editions}
            observed = {digest(path) for path in paths}
            if len(paths) != 2 or len(accepted) != 2 or observed != accepted:
                raise ValueError(f"邮件需要两份各自通过验收的 {kind.upper()} 原件。")
    return editions


def send_with_resend(api_key: str, payload: dict) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    issue = next(tag["value"] for tag in payload["tags"] if tag["name"] == "report_date")
    recipients = sorted(address.strip().casefold() for address in payload["to"])
    recipient_hash = hashlib.sha256("\n".join(recipients).encode("utf-8")).hexdigest()
    idempotency_key = f"creditbond-daily/{issue}/{recipient_hash}"
    if os.environ.get("CREDITBOND_REISSUE_MAIN_RUN") == "47025770574":
        if issue != "2026_12_03":
            raise ValueError("本次补发仅限 2026-12-03。")
        idempotency_key = "creditbond-supplement/2026-12-03/47025770574"
    request = urllib.request.Request(
        RESEND_ENDPOINT,
        data=data,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "creditbond-ai-resend-client/1.0",
            "Idempotency-Key": idempotency_key,
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read().decode("utf-8", errors="replace")
            return {
                "ok": 200 <= response.status < 300,
                "status": response.status,
                "response": json.loads(body) if body else {},
            }
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = {"raw": body}
        return {"ok": False, "status": exc.code, "response": parsed}


def safe_payload(payload: dict) -> dict:
    safe = {k: v for k, v in payload.items() if k not in {"attachments", "html", "to"}}
    safe["recipient_count"] = len(payload["to"])
    html_body = str(payload.get("html", ""))
    safe["html"] = f"<html body hidden in dry-run; {len(html_body)} chars>"
    safe["attachments"] = [{"filename": item["filename"], "content": "<base64 hidden>"} for item in payload.get("attachments", [])]
    return safe


def attached_pdf_sha256(payload: dict) -> list[str]:
    pdf_hashes = [
        hashlib.sha256(base64.b64decode(item["content"], validate=True)).hexdigest()
        for item in payload["attachments"] if Path(item["filename"]).suffix.lower() == ".pdf"
    ]
    if len(pdf_hashes) != 2 or len(set(pdf_hashes)) != 2:
        raise ValueError("发件回执需要实际邮件中的两份独立 PDF。")
    return pdf_hashes


def write_acceptance(path: Path, result: dict, payload: dict) -> dict:
    issue = next(tag["value"] for tag in payload["tags"] if tag["name"] == "report_date")
    receipt = {
        "id": result["response"]["id"],
        "status": result["status"],
        "signal_date": issue.replace("_", "-"),
        "accepted_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "payload_sha256": hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest(),
        "pdf_sha256": attached_pdf_sha256(payload),
    }
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        temp_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf8")
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)
    return receipt


def main() -> int:
    configure_console_encoding()
    args = parse_args()
    artifacts = []
    payload = build_payload(args, accepted_artifacts=artifacts)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "payload": safe_payload(payload)}, ensure_ascii=False, indent=2))
        return 0

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise ValueError(f"缺少 Resend API Key：请先设置环境变量 {args.api_key_env}。")
    from creditbond_ai.paired_delivery import confirm_delivery, prepare_delivery

    out_dir = resolve_path(args.json_report).parent.parent
    receipt_path = (resolve_path(args.receipt_out) if args.receipt_out
                    else out_dir / "processed" / f"paired_provider_{uuid4().hex}.json")
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    prepared = prepare_delivery(out_dir, artifacts)
    expected = {item["key"]: {kind: item["sha256"][kind] for kind in ("json", "html", "pdf")} for item in artifacts}
    if (prepared["artifacts"] != expected
            or sorted(attached_pdf_sha256(payload)) != sorted(entry["pdf"] for entry in expected.values())):
        raise ValueError("封存的实发预测、已验收的报告及邮件附件不一致。")
    result = send_with_resend(api_key, payload)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result.get("ok"):
        return 2
    message_id = (result.get("response") or {}).get("id")
    if not isinstance(message_id, str) or not message_id.strip():
        raise ValueError("Resend 未返回有效邮件 ID，无法确认发件。")
    accepted = write_acceptance(receipt_path, result, payload)
    confirm_delivery(out_dir, prepared, message_id, provider_receipt=accepted)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        raise SystemExit(1)
