from __future__ import annotations

import argparse
import base64
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
from io import BytesIO
from email import policy
from email.utils import parseaddr
from pathlib import Path
from uuid import uuid4

from daily_report_utils import ROOT, load_report, report_date, resolve_path

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from creditbond_ai.email_charts import CHARTS
from creditbond_ai.forecast_comparison_view import (
    check_edition_html, checked_editions, edition_key,
)
from creditbond_ai.forecast_groups import FORMULA_RESIDUAL, GROUP_NAMES
from creditbond_ai.model_editions import MULTI_MODEL_EDITION
from email_digest import build_email_digest


RESEND_ENDPOINT = "https://api.resend.com/emails"
DEFAULT_JSON = "data/dm_daily_master_curve_2020/reports_multi_model/daily_dm_update_report.json"
DEFAULT_HTML = "data/dm_daily_master_curve_2020/reports_multi_model/daily_dm_update_report.html"
DAILY_REPORT_FROM = "Daily_Report@tempest07.com"


def configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Send the credit-bond email digest and validated reports through Resend.")
    parser.add_argument("--to", default=os.environ.get("RESEND_TO", ""))
    parser.add_argument("--from-email", default=os.environ.get("RESEND_FROM", ""))
    parser.add_argument("--subject", default="")
    parser.add_argument("--json-report", default=DEFAULT_JSON)
    parser.add_argument("--edition-json", action="append", default=[], help="Accepted report JSON for each edition.")
    parser.add_argument("--receipt-out", help="Atomically store the provider's successful acceptance receipt.")
    parser.add_argument("--report", default=DEFAULT_HTML, help="Full HTML report used for edition validation and optional attachment.")
    parser.add_argument("--pdf", action="append", default=[], help="Accepted two-page multi-model PDF.")
    parser.add_argument("--attach-html", action="store_true", help="Attach the full HTML report as a file as well.")
    parser.add_argument("--api-key-env", default="RESEND_API_KEY")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _attachment(path: Path, data: bytes) -> dict:
    return {
        "filename": path.name,
        "content": base64.b64encode(data).decode("ascii"),
    }


def _inline_charts(report: dict, json_path: Path, html_path: Path, pdf: Path,
                   snapshot: dict[Path, bytes]) -> dict[str, dict]:
    """Read the PNGs recorded in the delivery receipt for this specific report."""
    receipt_path = json_path.parent.parent / "processed" / "previous_close_delivery.json"
    try:
        receipt = load_report(receipt_path)
    except FileNotFoundError:
        return {}
    chart_hashes = receipt.get("email_charts")
    if not chart_hashes:
        return {}
    report_files = {"json": json_path, "html": html_path, "pdf": pdf}
    hashes = {kind: hashlib.sha256(snapshot[path]).hexdigest() for kind, path in report_files.items()}
    issue_fields = ("signal_date", "valuation_date", "features_sha256")
    if (receipt.get("edition_keys") != [MULTI_MODEL_EDITION] or receipt.get("editions") != [hashes]
            or any(receipt.get(field) != report[field] for field in issue_fields)):
        return {}
    inline = {}
    for key, content_id in CHARTS.items():
        if key not in chart_hashes:
            continue
        path = html_path.parent / "email_charts" / f"email_chart_{key}.png"
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            continue
        if not data.startswith(b"\x89PNG\r\n\x1a\n") or hashlib.sha256(data).hexdigest() != chart_hashes[key]:
            raise ValueError(f"邮件图表 {key} 的 PNG 原件与本期验收回执不符。")
        inline[key] = {**_attachment(path, data), "content_id": content_id, "content_type": "image/png"}
    return inline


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
    if edition_paths and edition_paths != [json_path]:
        raise ValueError("发件只接受多模型版主报告的同一份 JSON 原件。")
    if len(pdf_paths) != 1 or pdf_paths[0].suffix.lower() != ".pdf":
        raise ValueError("同一期日报须附一份多模型版 PDF。")
    pdf = pdf_paths[0]
    snapshot = {p: p.read_bytes() for p in (json_path, report_path, pdf)}
    report = json.loads(snapshot[json_path])
    reports = checked_editions([report], report, require_current=True)
    check_edition_html(snapshot[report_path].decode("utf8"), report)
    if not args.dry_run:
        accepted, = validate_issued_artifacts(report, json_path, report_path, pdf_paths, snapshot=snapshot)
        if accepted_artifacts is not None:
            accepted_artifacts.append({"key": MULTI_MODEL_EDITION, "json": json_path, "html": report_path,
                                       "pdf": pdf, "sha256": accepted})
    date_text = report_date(report)
    subject = args.subject or f"信用债AI日报 {date_text}"
    for label in ("多模型版", GROUP_NAMES["baseline"], GROUP_NAMES["recent_fit"], GROUP_NAMES[FORMULA_RESIDUAL]):
        if label not in subject:
            subject += "｜" + label
    inline = _inline_charts(report, json_path, report_path, pdf, snapshot)
    report_html, plain_text = build_email_digest(
        report, reports, has_html_attachment=args.attach_html, pdf_count=len(pdf_paths),
        chart_sources={key: "cid:" + item["content_id"] for key, item in inline.items()},
    )
    attachments = [_attachment(p, snapshot[p]) for p in pdf_paths]
    if args.attach_html:
        attachments.append(_attachment(report_path, snapshot[report_path]))
    attachments.extend(inline.values())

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
    """Bind the exact multi-model attachment bytes to the current accepted issue."""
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
    if (edition_key(report) != MULTI_MODEL_EDITION or receipt.get("edition_keys") != [MULTI_MODEL_EDITION]
            or len(editions) != 1 or len(pdfs) != 1 or pdfs[0].suffix.lower() != ".pdf"):
        raise ValueError("当期发件须有单独验收的一份多模型版 PDF。")
    if edition_paths is not None and edition_paths != [json_path]:
        raise ValueError("附件 JSON 与多模型版主报告不一致。")
    pdf = pdfs[0]
    if editions[0] != {"json": digest(json_path), "html": digest(html_path), "pdf": digest(pdf)}:
        raise ValueError("多模型版 JSON、HTML 或 PDF 与当期验收哈希不符。")
    from pypdf import PdfReader
    pages = PdfReader(BytesIO(snapshot[pdf]) if snapshot is not None else pdf).pages
    if len(pages) != 2 or any(abs(float(p.mediabox.width) - 595.28) > 2
                              or abs(float(p.mediabox.height) - 841.89) > 2 for p in pages):
        raise ValueError("多模型版 PDF 必须为两页 A4。")
    return editions


def send_with_resend(api_key: str, payload: dict) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    issue = next(tag["value"] for tag in payload["tags"] if tag["name"] == "report_date")
    recipients = sorted(address.strip().casefold() for address in payload["to"])
    recipient_hash = hashlib.sha256("\n".join(recipients).encode("utf-8")).hexdigest()
    idempotency_key = f"creditbond-daily/{issue}/{recipient_hash}"
    if os.environ.get("CREDITBOND_REISSUE_MAIN_RUN") == "47061485356":
        if issue != "2026_12_03" or {item["content_id"] for item in payload["attachments"] if "content_id" in item} != set(CHARTS.values()):
            raise ValueError("本次补发须为 12 月 3 日的验收原件，并包含三张 CID 图。")
        idempotency_key = "creditbond-supplement/2026-12-03/47061485356/updated-to"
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
    if len(pdf_hashes) != 1:
        raise ValueError("发件回执需要实际邮件中的唯一多模型版 PDF。")
    return pdf_hashes


def write_acceptance(path: Path, result: dict, payload: dict) -> dict:
    issue = next(tag["value"] for tag in payload["tags"] if tag["name"] == "report_date")
    receipt = {
        "id": result["response"]["id"],
        "status": result["status"],
        "signal_date": issue.replace("_", "-"),
        "accepted_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "payload_sha256": hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest(),
        "edition_keys": [MULTI_MODEL_EDITION],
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
