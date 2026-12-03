from __future__ import annotations

import argparse
import hashlib
import html
import json
import shutil
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from daily_report_utils import (
    ROOT,
    fmt_bp,
    fmt_prob,
    fmt_yield,
    load_report,
    report_date,
    resolve_path,
    signal_tone,
    summary,
    tenor_rows,
)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from creditbond_ai.forecast_comparison_view import STYLE, check_edition_html, checked_editions, comparison_section, edition_key
from creditbond_ai.model_editions import EDITION_IDENTITIES, MULTI_MODEL_EDITION, SINGLE_MODEL_MULTI_SEED_EDITION


DEFAULT_JSON = "data/dm_daily_master_curve_2020/reports_multi_model/daily_dm_update_report.json"
DEFAULT_HTML = "data/dm_daily_master_curve_2020/reports_multi_model/daily_dm_update_report.html"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a static Cloudflare Pages-ready site from daily report outputs.")
    parser.add_argument("--json-report", default=DEFAULT_JSON)
    parser.add_argument("--html-report", default=DEFAULT_HTML)
    parser.add_argument("--pdf", default="")
    parser.add_argument("--edition-files", metavar=("JSON", "HTML", "PDF"), nargs=3, action="append", default=[],
                        help="Accepted JSON, HTML and PDF for the published edition.")
    parser.add_argument("--out-dir", default="output/site")
    return parser.parse_args()


def copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def badge(signal: str) -> str:
    tone = signal_tone(signal)
    return f'<span class="badge {tone}">{html.escape(signal)}</span>'


def build_index(report: dict, has_pdf: bool) -> str:
    date_text = report_date(report)
    window = ""
    if report.get("signal_date") and report.get("evaluation_end_date"):
        window = (f"<p>估值起点 {html.escape(report['valuation_date'])} 日终，"
                  f"第五个交易日 {html.escape(report['evaluation_end_date'])} 日终。</p>")
    s = summary(report)
    row_html = []
    for row in tenor_rows(report):
        row_html.append(
            f"""
            <tr>
              <td>{html.escape(row['label'])}</td>
              <td>{html.escape(row['latest_date'])}</td>
              <td>{badge(row['signal'])}</td>
              <td>{html.escape(row['strict_signal'])}</td>
              <td>{fmt_yield(row['latest_yield'])}</td>
              <td>{fmt_bp(row['change_1d_bp'])}</td>
              <td>{fmt_bp(row['change_5d_bp'])}</td>
              <td>{fmt_bp(row['change_20d_bp'])}</td>
              <td>{fmt_prob(row['prob_bearish'])}</td>
              <td>{fmt_prob(row['prob_bullish'])}</td>
              <td>{fmt_prob(row['prob_range'])}</td>
            </tr>
            """
        )
    pdf_link = '<a class="button" href="report.pdf">下载 PDF</a>' if has_pdf else ""
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>信用债 AI 日报</title>
  <style>
    :root {{
      --ink:#17202a; --muted:#667789; --line:#dde5ec; --back:#f5f7f8; --paper:#fff;
      --red:#c74343; --red-soft:#f8dddd; --green:#238a62; --green-soft:#dff2e9; --gold:#b7812f; --gold-soft:#f8edda;
    }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; background:var(--back); color:var(--ink); font-family:"Microsoft YaHei","Segoe UI",Arial,sans-serif; }}
    .wrap {{ width:min(1080px, calc(100% - 32px)); margin:0 auto; }}
    header {{ background:var(--paper); border-bottom:1px solid var(--line); padding:32px 0 24px; }}
    .eyebrow {{ color:#2f6f9f; font-weight:800; margin-bottom:8px; }}
    h1 {{ margin:0; font-size:34px; letter-spacing:0; }}
    .summary {{ margin-top:16px; display:grid; grid-template-columns:minmax(0,1fr) 220px; gap:18px; align-items:stretch; }}
    .summary p {{ margin:0; color:var(--muted); line-height:1.8; }}
    .signal-card {{ border:1px solid var(--line); border-radius:8px; padding:16px; background:#fbfcfd; }}
    .signal-card span {{ display:block; color:var(--muted); font-size:13px; margin-bottom:6px; }}
    .signal-card strong {{ font-size:26px; color:var(--gold); }}
    main {{ padding:22px 0 42px; }}
    .actions {{ display:flex; flex-wrap:wrap; gap:10px; margin-bottom:16px; }}
    .button {{ display:inline-flex; align-items:center; justify-content:center; min-height:38px; padding:0 14px; border-radius:7px; border:1px solid #2f6f9f; color:#2f6f9f; background:#fff; text-decoration:none; font-weight:800; }}
    section {{ background:var(--paper); border:1px solid var(--line); border-radius:8px; padding:18px; margin-bottom:16px; }}
    h2 {{ margin:0 0 12px; font-size:20px; }}
    table {{ width:100%; border-collapse:collapse; font-size:14px; }}
    th,td {{ padding:10px 8px; border-bottom:1px solid var(--line); text-align:left; white-space:nowrap; }}
    th {{ color:var(--muted); font-size:12px; background:#f1f5f7; }}
    .badge {{ display:inline-flex; min-width:72px; justify-content:center; border-radius:999px; padding:5px 10px; font-weight:900; }}
    .badge.bullish {{ color:var(--red); background:var(--red-soft); }}
    .badge.bearish {{ color:var(--green); background:var(--green-soft); }}
    .badge.range,.badge.neutral {{ color:var(--gold); background:var(--gold-soft); }}
    .footer {{ color:var(--muted); font-size:12px; line-height:1.7; }}
    @media (max-width:760px) {{
      .summary {{ grid-template-columns:1fr; }}
      h1 {{ font-size:26px; }}
      table {{ display:block; overflow:auto; }}
    }}
  </style>
</head>
<body>
  <header>
    <div class="wrap">
      <div class="eyebrow">CreditBond AI</div>
      <h1>信用债 AI 日报</h1>
      <div class="summary">
        <p>{html.escape(s['plain'])}</p>
        <div class="signal-card"><span>综合方向</span><strong>{html.escape(s['direction'])}</strong></div>
      </div>
    </div>
  </header>
  <main class="wrap">
    <div class="actions">
      <a class="button" href="report.html">打开完整 HTML 日报</a>
      {pdf_link}
      <a class="button" href="report.json">查看 JSON</a>
    </div>
    <section>
      <h2>{html.escape(date_text)} 四期限信号</h2>
      {window}
      <table>
        <thead><tr><th>期限</th><th>数据日</th><th>展示信号</th><th>严格信号</th><th>收益率</th><th>1日</th><th>5日</th><th>20日</th><th>看空</th><th>看多</th><th>震荡</th></tr></thead>
        <tbody>{''.join(row_html)}</tbody>
      </table>
    </section>
    <p class="footer">本页由每日自动任务生成。展示口径用于阅读，不能替代人工风控和投资决策。</p>
  </main>
</body>
</html>
"""


def edition_index(reports, archive, prefix):
    date_text = archive["signal_date"]
    links = []
    for obj in reports:
        key = edition_key(obj)
        name = EDITION_IDENTITIES[key][0]
        targets = archive["editions"][key]["files"]
        actions = " · ".join(f'<a href="{prefix}{targets[kind]}">{label}</a>'
                             for kind, label in (("html", "完整日报"), ("pdf", "PDF"), ("json", "预测 JSON")))
        links.append(f"<p><strong>{name}</strong>　{actions}</p>")
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>信用债 AI 日报 · {html.escape(date_text)}</title>{STYLE}
<style>body{{margin:auto;max-width:1000px;padding:15px;color:#182f40;font-family:"Microsoft YaHei",sans-serif}}a{{color:#155b83}}h1{{font-size:1.6rem}}nav{{padding-left:10px}}</style>
</head><body><h1>{html.escape(date_text)} 信用债 AI 日报</h1><nav>{''.join(links)}</nav>
<main>{comparison_section(reports)}</main></body></html>"""


def publish_editions(args, primary, primary_files, out_dir, date_text):
    editions = {}
    objects = []
    # The roster is declared by the acceptance receipt, not inferred from available files.
    receipt_path = primary_files["json"].parent.parent / "processed" / "previous_close_delivery.json"
    accepted = load_report(receipt_path) if receipt_path.is_file() else None
    current = accepted is not None and "edition_keys" in accepted
    if date.fromisoformat(date_text) >= datetime.now(timezone(timedelta(hours=8))).date() and not current:
        raise ValueError("当期站点发布需要多模型版验收回执。")
    if current and accepted["edition_keys"] != [MULTI_MODEL_EDITION]:
        raise ValueError("站点验收回执的当期版本清单无效。")
    bundles = args.edition_files
    if current and not bundles and primary_files["pdf"]:
        bundles = [(primary_files["json"], primary_files["html"], primary_files["pdf"])]
    for bundle in bundles:
        paths = dict(zip(("json", "html", "pdf"), map(resolve_path, bundle), strict=True))
        content = {kind: path.read_bytes() for kind, path in paths.items()}
        obj = json.loads(content["json"])
        key = edition_key(obj)
        check_edition_html(content["html"].decode("utf8"), obj)
        hashes = {kind: hashlib.sha256(data).hexdigest() for kind, data in content.items()}
        editions[key] = (content, hashes)
        objects.append(obj)
    reports = checked_editions(objects, primary, require_current=current)
    main_key = edition_key(primary)
    if any(not path or path.read_bytes() != editions[main_key][0][kind] for kind, path in primary_files.items()):
        raise ValueError("站点默认入口与主架构的原件不一致。")
    if accepted is not None:
        entries = accepted.get("editions", [])
        if (accepted.get("signal_date") != date_text or accepted.get("valuation_date") != primary["valuation_date"]
                or accepted.get("features_sha256") != primary["features_sha256"] or len(entries) != len(reports)
                or any(hashes not in entries for _, hashes in editions.values())):
            raise ValueError("站点原件的日期或哈希与验收回执不符。")

    archive = {"signal_date": date_text, "valuation_date": primary["valuation_date"],
               "evaluation_end_date": primary["evaluation_end_date"], "features_sha256": primary["features_sha256"],
               "primary": main_key, "editions": {}}
    for key, (content, hashes) in editions.items():
        targets = {kind: f"{key}/report.{kind}" for kind in content}
        archive["editions"][key] = {"display_name": EDITION_IDENTITIES[key][0], "files": targets, "sha256": hashes}
    latest = out_dir / "latest"
    history = out_dir / "history" / date_text
    prior = history / "editions.json"
    same_archive = not prior.exists() or load_report(prior) == archive
    if not current and not same_archive:
        raise ValueError("历史导入与同日已签发的站点归档不符。")
    directories = [history] if same_archive else []
    # An archive import never promotes a retired edition or rolls the current site back.
    site_manifest = out_dir / "site_manifest.json"
    promote = current and (not site_manifest.exists() or
                           date.fromisoformat(load_report(site_manifest)["date"]) <= date.fromisoformat(date_text))
    if promote:
        directories.append(latest)
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        for key, (content, _) in editions.items():
            edition_dir = directory / key
            edition_dir.mkdir(exist_ok=True)
            for kind, data in content.items():
                (edition_dir / f"report.{kind}").write_bytes(data)
        for kind, data in editions[main_key][0].items():
            (directory / f"report.{kind}").write_bytes(data)
        (directory / "editions.json").write_text(json.dumps(archive, ensure_ascii=False, indent=2), encoding="utf8")
    if history in directories:
        (history / "index.html").write_text(edition_index(reports, archive, ""), encoding="utf8")
    if not promote:
        return
    for kind in ("html", "pdf", "json"):
        (latest / SINGLE_MODEL_MULTI_SEED_EDITION / f"report.{kind}").unlink(missing_ok=True)
    manifest = {"date": date_text, "latest_html": "latest/report.html", "latest_pdf": "latest/report.pdf",
                "latest_json": "latest/report.json", "editions_manifest": "latest/editions.json",
                "archive_manifest": f"history/{date_text}/editions.json"}
    (out_dir / "site_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    (out_dir / "index.html").write_text(edition_index(reports, archive, "latest/"), encoding="utf8")


def main() -> int:
    args = parse_args()
    report = load_report(args.json_report)
    date_text = report_date(report)
    out_dir = resolve_path(args.out_dir)
    html_report = resolve_path(args.html_report)
    json_report = resolve_path(args.json_report)
    pdf = resolve_path(args.pdf) if args.pdf else None
    if args.edition_files or "forecast_groups" in report:
        if not report.get("forecast_groups"):
            raise ValueError("站点日报缺少已验收的模型组。")
        publish_editions(args, report, {"json": json_report, "html": html_report, "pdf": pdf}, out_dir, date_text)
        print(out_dir)
        return 0

    # Older, ungrouped exports remain available by date. They cannot replace a live
    # index, the latest publication or a signed historical edition.
    history_dir = out_dir / "history" / date_text
    if (date.fromisoformat(date_text) >= datetime.now(timezone(timedelta(hours=8))).date()
            or (history_dir / "editions.json").exists()):
        raise ValueError("无模型组历史报告不能覆盖当前日报或已验收的版本归档。")
    copy_if_exists(html_report, history_dir / "report.html")
    copy_if_exists(json_report, history_dir / "report.json")
    has_pdf = bool(pdf and copy_if_exists(pdf, history_dir / "report.pdf"))
    (history_dir / "index.html").write_text(build_index(report, has_pdf), encoding="utf8")
    print(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
