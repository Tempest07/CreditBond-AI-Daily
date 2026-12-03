from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).absolute().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from creditbond_ai.interbank_calendar import is_interbank_trading_day, previous_interbank_trading_day, interbank_session_offset
from creditbond_ai.previous_close import PREVIOUS_CLOSE_VERSION, CURVE_IDS
REQUIRED_TENORS = ("3年", "5年", "10年", "20年")


def normalize_model_path(value: str | Path) -> str:
    return str(value).replace("\\", "/").strip().rstrip("/").lower()


def configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the cloud-friendly daily credit-bond AI report pipeline.")
    parser.add_argument("--today", default=datetime.now(timezone(timedelta(hours=8))).date().isoformat())
    parser.add_argument("--production-models", default="configs/production_models.json")
    parser.add_argument("--out-dir", default="data/dm_daily_master_curve_2020")
    parser.add_argument("--site-dir", default="output/site")
    parser.add_argument("--pdf-dir", default="output/daily_reports")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    parser.add_argument("--start-date", default="2020-01-01")
    parser.add_argument("--full-refresh", action="store_true")
    parser.add_argument("--skip-fetch", action="store_true")
    parser.add_argument("--skip-email", action="store_true")
    parser.add_argument("--dry-run-email", action="store_true")
    parser.add_argument("--canonical-golden", default="configs/previous_close_golden_2026-09-03.json")
    return parser.parse_args()


def load_production_models(manifest_path: str | Path) -> tuple[dict, list[dict]]:
    path = Path(manifest_path)
    if not path.is_absolute():
        path = ROOT / path
    manifest = json.loads(path.read_text(encoding="utf-8"))
    editions = manifest.get("editions") or []
    if manifest.get("mode") != "parallel" or len(editions) != 2:
        raise ValueError("生产模型清单必须配置两个并行版本。")
    required_files = ("model.pt", "scaler.joblib", "feature_cols.txt", "metrics.json")
    missing = []
    seen_keys = set()
    for edition in editions:
        key = str(edition.get("key", ""))
        model_dirs = [str(item).strip() for item in edition.get("models", []) if str(item).strip()]
        if key not in {"multi_model", "single_model_multi_seed"} or key in seen_keys:
            raise ValueError(f"生产模型版本无效或重复：{key}")
        seen_keys.add(key)
        if len(model_dirs) != 12 or len(set(model_dirs)) != 12:
            raise ValueError(f"{edition.get('display_name')} 必须包含 12 个不重复模型。")
        target_groups = {
            target: [item for item in model_dirs if f"curve_2020_{target}_h5" in item]
            for target in ("AAA3Y", "AAA5Y", "AAA10Y", "AAAp20Y")
        }
        if any(len(items) != 3 for items in target_groups.values()):
            raise ValueError(f"{edition.get('display_name')} 必须为四个期限各配置 3 个成员。")
        if key == "multi_model":
            for target, items in target_groups.items():
                architectures = {Path(item).name for item in items}
                if architectures != {"gru", "tcn", "transformer"}:
                    raise ValueError(f"多模型版 {target} 必须由 GRU、TCN、Transformer 组成。")
        if key == "single_model_multi_seed":
            for target, items in target_groups.items():
                if {Path(item).name for item in items} != {"tcn"}:
                    raise ValueError(f"单模型多种子版 {target} 必须全部使用 TCN。")
                seeds = {next((part for part in Path(item).parts if part.startswith("new_tcn_seed")), "") for item in items}
                if seeds != {"new_tcn_seed2025", "new_tcn_seed2026", "new_tcn_seed2027"}:
                    raise ValueError(f"单模型多种子版 {target} 的三个随机种子不完整。")
        for model_dir in model_dirs:
            resolved = ROOT / model_dir
            for filename in required_files:
                artifact = resolved / filename
                if not artifact.is_file() or artifact.stat().st_size <= 0:
                    missing.append(str(artifact))
    if missing:
        raise FileNotFoundError("生产模型产物缺失：" + "；".join(missing))
    labels = "、".join(str(item.get("display_name")) for item in editions)
    print(f"生产模型清单通过：{labels}并行，共 24 个模型，启用日 {manifest.get('activated_on')}。")
    return manifest, editions


def run(cmd: list[str]) -> None:
    print("运行：", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_previous_close_report(report: dict, signal_day: date, input_hash: str) -> None:
    valuation = previous_interbank_trading_day(signal_day)
    target = valuation.isoformat()
    expected = {"run_date":signal_day.isoformat(),"signal_date":signal_day.isoformat(),
                "data_end":target,"end_date":target,"valuation_date":target,
                "evaluation_end_date":interbank_session_offset(valuation,5).isoformat(),
                "feature_spec_version":PREVIOUS_CLOSE_VERSION,"features_sha256":input_hash}
    for field,value in expected.items():
        if report.get(field) != value:
            raise ValueError(f"实发门禁：{field} 应为 {value}，实际为 {report.get(field)}")
    audit = report["canonical_report"]
    witnesses = audit["input_curves"]
    if set(witnesses) != set(CURVE_IDS) or audit["valuation_date"] != target:
        raise ValueError("日终输入来源不完整。")
    for source in witnesses.values():
        if source["valuation_date"] != target or not np.isclose(
            source["value"], source["raw_latest_value"], rtol=0, atol=1e-10
        ) or not np.isfinite(source["value"]):
            raise ValueError(f"{source['column']}与{target}原始日终不一致。")
    by_col={s["column"]:s["value"] for s in witnesses.values()}
    for term in report["market_snapshot"]["tenors"]:
        if term["latest_date"] != target or not np.isclose(
            term["latest_yield"], by_col[term["credit_col"]], rtol=0, atol=1e-10
        ):
            raise ValueError(f"{term['label']} 展示值与实际日终不一致。")
    for member in report["predictions"]:
        result=member["result"]
        if (result.get("feature_spec_version")!=PREVIOUS_CLOSE_VERSION or result["prediction_date"]!=target or
                result.get("features_sha256")!=input_hash or not result.get("scaled_window_sha256")):
            raise ValueError(f"成员预测未绑定到{target}的日终输入。")


def validate_report_has_model_data(
    json_report: Path,
    expected_model_count: int,
    expected_edition: str,
    expected_model_dirs: list[str],
) -> None:
    report = json.loads(json_report.read_text(encoding="utf-8"))
    tenors = {
        str(item.get("label", "")): item
        for item in (report.get("market_snapshot") or {}).get("tenors", [])
    }
    issues: list[str] = []
    for label in REQUIRED_TENORS:
        tenor = tenors.get(label)
        if not tenor:
            issues.append(f"{label} 期限没有出现在 market_snapshot。")
            continue
        if not tenor.get("available"):
            issues.append(f"{label} 期限没有可用收益率曲线数据。")
        ensemble = tenor.get("ensemble_prediction") or {}
        if int(ensemble.get("model_count") or 0) != 3:
            issues.append(f"{label} 期限的集成成员数不是 3。")

    ok_predictions = [item for item in report.get("predictions", []) if item.get("ok")]
    if not ok_predictions:
        issues.append("全部模型预测均失败。")
    if len(ok_predictions) != expected_model_count:
        issues.append(f"有效模型数为 {len(ok_predictions)}，预期为 {expected_model_count}。")
    actual_model_dirs = {normalize_model_path(item.get("model_dir", "")) for item in ok_predictions}
    if actual_model_dirs != {normalize_model_path(item) for item in expected_model_dirs}:
        issues.append("日报模型路径集合与生产清单不一致。")
    actual_edition = (report.get("model_edition") or {}).get("key")
    if actual_edition != expected_edition:
        issues.append(f"日报模型版本为 {actual_edition}，生产清单要求 {expected_edition}。")
    prediction_by_path = {
        normalize_model_path(item.get("model_dir", "")): item.get("result", {})
        for item in ok_predictions
    }
    prediction_dates = {str(item.get("result", {}).get("prediction_date", "")) for item in ok_predictions}
    if len(prediction_dates) != 1:
        issues.append("同一版本的成员预测日期不一致。")
    for label, tenor in tenors.items():
        ensemble = tenor.get("ensemble_prediction") or {}
        member_paths = [normalize_model_path(item) for item in ensemble.get("model_dirs", [])]
        member_results = [prediction_by_path.get(item) for item in member_paths]
        if any(item is None for item in member_results):
            issues.append(f"{label} 集成引用了本版以外的模型。")
            continue
        probability_keys = list((ensemble.get("probabilities") or {}).keys())
        if len(probability_keys) != 3:
            issues.append(f"{label} 集成概率不是三分类。")
            continue
        member_probabilities = np.asarray(
            [[float(item["probabilities"][key]) for key in probability_keys] for item in member_results]
        )
        if (member_probabilities.shape != (3, 3) or len(set(member_paths)) != 3
                or not np.isfinite(member_probabilities).all()
                or (member_probabilities < 0).any() or (member_probabilities > 1).any()
                or not np.allclose(member_probabilities.sum(axis=1), 1, rtol=0, atol=1e-6)):
            issues.append(f"{label} 的三个成员及其三类概率校验失败。")
            continue
        expected_probabilities = member_probabilities.mean(axis=0)
        actual_probabilities = np.asarray(
            [float(ensemble["probabilities"][key]) for key in probability_keys],
            dtype=float,
        )
        if not np.allclose(expected_probabilities, actual_probabilities, rtol=0, atol=1e-12):
            issues.append(f"{label} 集成概率不是本版三个成员的等权均值。")

    if not issues:
        print(f"日报数据校验通过：{len(ok_predictions)} 个模型预测可用，四个期限曲线均可用。")
        return

    print("日报数据校验失败，以下是关键诊断信息：")
    print(f"- 特征形状：{report.get('features_shape')}")
    print(f"- 数据范围：{report.get('data_start')} 至 {report.get('data_end')}")
    print(f"- 可用模型预测数：{len(ok_predictions)} / {len(report.get('predictions', []))}")
    curve_rows = [row for row in report.get("fetch", []) if row.get("source") == "curve_func"]
    print(f"- 曲线抓取记录数：{len(curve_rows)}")
    for row in curve_rows:
        print(
            "  曲线："
            f"{row.get('curve_name')} term={row.get('curve_term')} "
            f"new_rows={row.get('new_rows')} total_rows={row.get('total_rows')} "
            f"file={row.get('output_file')}"
        )
    if not curve_rows:
        print("- 没有任何 curve_func 抓取记录，请检查配置是否被云端正确读取。")
    for item in report.get("predictions", []):
        if not item.get("ok"):
            print(f"  模型失败：{item.get('model_dir')} -> {item.get('error')}")
    raise RuntimeError("日报缺少曲线或模型数据，已停止发送空日报：" + "；".join(issues))


def main() -> int:
    configure_console_encoding()
    args = parse_args()
    today = date.fromisoformat(args.today)
    if not is_interbank_trading_day(today):
        print(f"{today.isoformat()} 不是交易日，跳过日报。")
        return 0

    data_end = previous_interbank_trading_day(today)
    recipient = os.environ.get("RESEND_TO", "").strip()
    if not (args.skip_email or args.dry_run_email) and not recipient:
        raise ValueError("正式发件需要非空 RESEND_TO。")
    production_manifest, editions = load_production_models(args.production_models)
    if production_manifest.get("feature_spec_version") != PREVIOUS_CLOSE_VERSION:
        raise ValueError("所选模型清单未配置前一交易日收盘推理协议。")
    out_dir = Path(args.out_dir)
    artifacts = []
    reports = []
    canonical_hashes: list[str] = []
    for index, edition in enumerate(editions):
        model_dirs = [str(item) for item in edition["models"]]
        report_dir = out_dir / str(edition["report_dir"])
        json_report = report_dir / "daily_dm_update_report.json"
        html_report = report_dir / "daily_dm_update_report.html"
        pdf_path = ROOT / args.pdf_dir / (
            f"creditbond_ai_daily_{today.isoformat()}_{edition['key']}.pdf"
        )
        daily_cmd = [
            sys.executable,
            "-m",
            "creditbond_ai.cli",
            "daily-dm-update",
            "--no-selective-shadow",
            "--config",
            "configs/dm_master_indicators.csv",
            "--out-dir",
            str(out_dir),
            "--report-dir",
            str(report_dir),
            "--end-date",
            data_end.isoformat(),
            "--signal-date",
            today.isoformat(),
            "--model-ready-max-missing-ratio",
            "0.2",
            "--fallback-release-lag-days",
            "20",
            "--release-ledger",
            "configs/dm_checkpoint_release_ledger.csv",
            "--device",
            args.device,
            "--timeout",
            "60",
        ]
        if args.start_date:
            daily_cmd += ["--start-date", args.start_date]
        if args.full_refresh:
            daily_cmd.append("--full-refresh")
        if args.skip_fetch or index > 0:
            daily_cmd.append("--skip-fetch")
        for model_dir in model_dirs:
            daily_cmd += ["--model-dir", model_dir]
        run(daily_cmd)
        validate_report_has_model_data(
            json_report,
            expected_model_count=len(model_dirs),
            expected_edition=str(edition["key"]),
            expected_model_dirs=model_dirs,
        )
        canonical_path = out_dir / "processed" / "dm_features_latest.csv"
        report_payload = json.loads(json_report.read_text(encoding="utf-8"))
        if Path(report_payload.get("features_path", "")) != canonical_path:
            raise RuntimeError(f"日报没有读取标准输入：{report_payload.get('features_path')}")
        canonical_hashes.append(file_sha256(canonical_path))
        validate_previous_close_report(report_payload, today, canonical_hashes[-1])
        if index == 0:
            run(
                [
                    sys.executable,
                    "scripts/validate_canonical_input.py",
                    "--canonical",
                    str(canonical_path),
                    "--reference",
                    args.canonical_golden,
                    "--production-models",
                    args.production_models,
                    "--device",
                    args.device,
                    "--out",
                    str(out_dir / "processed" / "canonical_input_gate.json"),
                ]
            )
        reports.append(report_payload)
        artifacts.append(
            {
                "key": edition["key"],
                "display_name": edition["display_name"],
                "json": json_report,
                "html": html_report,
                "pdf": pdf_path,
            }
        )

    if len(set(canonical_hashes)) != 1:
        raise RuntimeError("两个并行版本使用的标准输入文件不一致。")

    from creditbond_ai.previous_close_gate import validate_live_window
    live_gate = validate_live_window(canonical_path,out_dir/"raw",out_dir/"processed/dm_availability_ledger.csv",
                                     data_end.isoformat())
    if (not live_gate["passed"] or not live_gate["observation_store_compared"]
            or live_gate["features_sha256"] != canonical_hashes[0]):
        raise RuntimeError("发件门禁与两版实际推理使用的输入文件不一致。")
    (out_dir/"processed/previous_close_live_gate.json").write_text(
        json.dumps(live_gate,ensure_ascii=False,indent=2),encoding="utf8")
    from creditbond_ai.daily import _run_gated_selective_shadow, write_daily_html, write_daily_markdown
    from creditbond_ai.daily_groups import attach_forecast_groups
    from creditbond_ai.paired_delivery import matured_summary

    attach_forecast_groups(reports, canonical_path, root=ROOT)
    history = matured_summary(out_dir, today.isoformat(), canonical_path, live_gate=live_gate)
    # Both editions share the same market input. Lock the sidecar only after the paired checks.
    if os.environ.get("CREDITBOND_SHADOW_STATE_READY") == "0":
        shadow = {"status": "error", "reason": "旁路私有种子或历史账本未恢复。"}
    else:
        shadow = _run_gated_selective_shadow(reports[0], out_dir, fetch_ncd=not args.skip_fetch, gate=live_gate)
    for item, report in zip(artifacts, reports, strict=True):
        report["selective_shadow"] = shadow
        report["forecast_comparison_history"] = history["editions"][item["key"]]
        report["forecast_comparison_comparable_history"] = history["comparable_editions"][item["key"]]
        report["forecast_comparison_latest_issues"] = history["latest_issues"][item["key"]]
        item["json"].write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
        write_daily_html(report, item["html"])
        write_daily_markdown(report, report["markdown_report_path"])
        run([sys.executable, "scripts/build_daily_report_pdf.py",
             "--json-report", str(item["json"]), "--html-report", str(item["html"]), "--out", str(item["pdf"])])

    delivery = {
        "signal_date": today.isoformat(), "valuation_date": data_end.isoformat(),
        "features_sha256": canonical_hashes[0],
        "editions": [
            {kind: file_sha256(item[kind]) for kind in ("json", "html", "pdf")}
            for item in artifacts
        ],
    }
    (out_dir / "processed/previous_close_delivery.json").write_text(
        json.dumps(delivery, indent=2), encoding="utf8"
    )
    primary_key = str(production_manifest.get("email_primary"))
    primary = next((item for item in artifacts if item["key"] == primary_key), None)
    if primary is None:
        raise ValueError(f"找不到邮件主版本：{primary_key}")
    site_cmd = [
            sys.executable,
            "scripts/publish_daily_site.py",
            "--json-report",
            str(primary["json"]),
            "--html-report",
            str(primary["html"]),
            "--pdf",
            str(primary["pdf"]),
            "--out-dir",
            args.site_dir,
        ]
    for item in artifacts:
        site_cmd += ["--edition-files", str(item["json"]), str(item["html"]), str(item["pdf"])]
    run(site_cmd)

    if not args.skip_email:
        email_cmd = [
            sys.executable,
            "scripts/send_daily_report_resend.py",
            "--to",
            recipient,
            "--json-report",
            str(primary["json"]),
            "--report",
            str(primary["html"]),
            "--subject",
            f"信用债AI日报 {today.isoformat()}（估值截至{data_end.isoformat()}）",
        ]
        for item in artifacts:
            email_cmd += ["--pdf", str(item["pdf"]), "--edition-json", str(item["json"])]
        if args.dry_run_email:
            email_cmd.append("--dry-run")
        run(email_cmd)

    print("双模型日报完成：")
    for item in artifacts:
        print(f"- {item['display_name']} HTML={item['html']} PDF={item['pdf']}")
    print(f"- SITE={ROOT / args.site_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
