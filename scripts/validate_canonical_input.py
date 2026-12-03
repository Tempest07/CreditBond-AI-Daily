from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).absolute().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from creditbond_ai.data import load_scaler, load_wide_dataset
from creditbond_ai.model_editions import MULTI_MODEL_EDITION
from creditbond_ai.predict import predict_latest, read_previous_close_features
from creditbond_ai.previous_close import PREVIOUS_CLOSE_VERSION


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate canonical features against the frozen training input.")
    parser.add_argument("--canonical", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--production-models", default="configs/production_models.json")
    parser.add_argument("--edition", choices=[MULTI_MODEL_EDITION], help="Validate just the daily production edition.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    parser.add_argument("--out", required=True)
    parser.add_argument("--probability-atol", type=float)
    parser.add_argument("--feature-atol", type=float, default=1e-10)
    parser.add_argument("--require-full-history", action="store_true")
    return parser.parse_args()


def _semantic_hash(frame, columns: list[str]) -> str:
    digest = hashlib.sha256()
    dates = frame["date"].dt.strftime("%Y-%m-%d").tolist()
    values = frame[columns].astype(np.float64).to_numpy()
    digest.update("\n".join(dates).encode("utf-8"))
    digest.update("\0".join(columns).encode("utf-8"))
    digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def _probability_vector(result: dict) -> np.ndarray:
    return np.asarray(list(result["probabilities"].values()), dtype=np.float64)


def _normalize_path(value: str | Path) -> str:
    return str(value).replace("\\", "/").strip().rstrip("/").lower()


def _feature_digest(frame, columns):
    # Quantize only the raw-value digest. Member inputs have a separate exact
    # little-endian float32 digest after the installed scaler is applied.
    values = frame[columns].to_numpy(dtype=np.float64)
    scaled = np.rint(values * 1e8)
    if not np.isfinite(scaled).all() or np.abs(scaled).max() >= 2**63:
        raise ValueError("金本窗口存在缺失、非有限或越界数值。")
    return hashlib.sha256(scaled.astype("<i8").tobytes(order="C")).hexdigest()


def previous_close_receipt(data_path, model_entries, cutoff, device, expected_width=None):
    import torch

    data = Path(data_path).read_bytes()
    frame = read_previous_close_features(data)
    if cutoff is not None:
        frame = frame[frame.date <= cutoff]
    frame = frame.tail(60)
    if len(frame) != 60:
        raise ValueError("金本比较需要完整60日窗口。")
    dates = frame.date.dt.strftime("%Y-%m-%d").tolist()
    columns = sorted(c for c in frame if c != "date")
    input_sha = hashlib.sha256(data).hexdigest()
    models = []
    for edition, directory in model_entries:
        checkpoint_path = directory / "model.pt"
        scaler_path = directory / "scaler.joblib"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        cols = checkpoint["feature_cols"]
        if expected_width is not None and expected_width != len(cols):
            raise ValueError(f"{directory} 与清单指定的{expected_width}列契约不匹配。")
        saved_cols = (directory / "feature_cols.txt").read_text(encoding="utf-8-sig").splitlines()
        if saved_cols != list(cols):
            raise ValueError(f"{directory} 的字段顺序与检查点不一致。")
        prediction = predict_latest(directory, data_path, device_name=device,
                                    inference_feature_spec_version=PREVIOUS_CLOSE_VERSION, valuation_date=dates[-1])
        if prediction["features_sha256"] != input_sha:
            raise ValueError("金本校验期间标准输入发生变化。")
        models.append({
            "edition": edition, "model_dir": directory.as_posix(),
            "feature_count": len(cols), "checkpoint_feature_spec_version": checkpoint.get("feature_spec_version"),
            "model_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
            "scaler_sha256": hashlib.sha256(scaler_path.read_bytes()).hexdigest(),
            "feature_order_sha256": hashlib.sha256("\n".join(cols).encode()).hexdigest(),
            "scaled_window_sha256": prediction["scaled_window_sha256"],
            "probabilities": _probability_vector(prediction).tolist(),
        })
    return {"format": "previous-close-reference-v1", "feature_spec_version": PREVIOUS_CLOSE_VERSION,
            "device": device, "dates": dates, "feature_count": len(columns),
            "feature_schema_sha256": hashlib.sha256("\n".join(columns).encode()).hexdigest(),
            "quantized_features_sha256": _feature_digest(frame, columns), "models": models}


def validate_previous_close(args, manifest, entries, errors):
    from creditbond_ai.training import choose_device

    device = choose_device(args.device).type
    width = manifest.get("checkpoint_feature_count")
    reference_path = Path(args.reference)
    if reference_path.suffix.lower() == ".json":
        if args.require_full_history:
            raise ValueError("压缩金本仅覆盖固定的60日窗口。")
        reference = json.loads(reference_path.read_text(encoding="utf-8-sig"))
        if reference["device"] != device:
            raise ValueError(f"金本在{reference['device']}生成，实际验证后端为{device}。")
    else:
        if args.require_full_history:
            reference_frame = read_previous_close_features(reference_path.read_bytes())
            canonical_frame = read_previous_close_features(Path(args.canonical).read_bytes())
            history = canonical_frame[canonical_frame.date <= reference_frame.date.max()]
            columns = sorted(c for c in reference_frame if c != "date")
            if (history.date.tolist() != reference_frame.date.tolist()
                    or _feature_digest(history, columns) != _feature_digest(reference_frame, columns)):
                errors.append("完整历史日期或特征值不符。")
        reference = previous_close_receipt(reference_path, entries, None, device, width)
    out = previous_close_receipt(args.canonical, entries, reference["dates"][-1], device, width)
    for key in ("format", "feature_spec_version", "dates", "feature_count", "feature_schema_sha256", "quantized_features_sha256"):
        if reference[key] != out[key]:
            errors.append(f"前收盘金本的 {key} 不符。")
    gold = [item for item in reference["models"] if not args.edition or item["edition"] == args.edition]
    reference_models = {item["model_dir"]: item for item in gold}
    if set(reference_models) != {item["model_dir"] for item in out["models"]} or len(gold) != len(entries):
        errors.append("金本与所选版本的成员清单不一致。")
    # CPU math libraries on different machines may differ by a few ulps.
    atol = args.probability_atol if args.probability_atol is not None else 2e-5
    max_delta = 0.0
    for member in out["models"]:
        expected = reference_models.get(member["model_dir"])
        if expected is None:
            continue
        for key in ("edition", "feature_count", "checkpoint_feature_spec_version", "model_sha256",
                    "scaler_sha256", "feature_order_sha256", "scaled_window_sha256"):
            if member[key] != expected[key]:
                errors.append(f"{member['model_dir']} 的 {key} 不符。")
        actual, gold = [np.asarray(item["probabilities"]) for item in (member, expected)]
        delta = float(np.max(np.abs(actual - gold)))
        max_delta = max(max_delta, delta)
        if not np.isfinite(delta) or delta > atol or np.argmax(actual) != np.argmax(gold):
            errors.append(f"{member['model_dir']} 同后端金本概率或最大概率类别不符。")
    out.update(passed=not errors, canonical=str(args.canonical), reference=str(reference_path),
               comparison_cutoff=reference["dates"][-1], checkpoint_count=len(out["models"]),
               max_probability_abs_diff=max_delta, probability_atol=atol, errors=errors)
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in out.items() if k not in ("models", "dates")}, ensure_ascii=False, indent=2))
    return 0 if out["passed"] else 2


def main() -> int:
    args = parse_args()
    manifest = json.loads(Path(args.production_models).read_text(encoding="utf-8"))
    editions = manifest.get("editions") or []
    errors: list[str] = []
    if manifest.get("mode") != "parallel" or len(editions) != 2:
        errors.append("生产清单必须是两个版本并行。")

    model_entries: list[tuple[str, Path]] = []
    seen_paths: set[str] = set()
    for edition in editions:
        paths = [Path(item) for item in edition.get("models", [])]
        if len(paths) != 12:
            errors.append(f"{edition.get('display_name')} 不是 12 个 checkpoint。")
        for path in paths:
            key = _normalize_path(path)
            if key in seen_paths:
                errors.append(f"checkpoint 重复：{path}")
            seen_paths.add(key)
            model_entries.append((str(edition.get("key", "")), path))
    if len(model_entries) != 24:
        errors.append(f"checkpoint 总数为 {len(model_entries)}，预期 24。")
    if args.edition:
        model_entries = [(key, path) for key, path in model_entries if key == args.edition]
        if len(model_entries) != 12:
            errors.append("每日多模型版必须具有 12 个 checkpoint。")

    if manifest.get("feature_spec_version") == PREVIOUS_CLOSE_VERSION:
        return validate_previous_close(args, manifest, model_entries, errors)
    if args.probability_atol is None:
        args.probability_atol = 1e-7

    canonical = load_wide_dataset(args.canonical).replace([np.inf, -np.inf], np.nan).ffill().dropna(how="any")
    reference = load_wide_dataset(args.reference).replace([np.inf, -np.inf], np.nan).ffill().dropna(how="any")
    comparison_cutoff = reference["date"].max()
    canonical_comparison = canonical[canonical["date"] <= comparison_cutoff].reset_index(drop=True)
    reference_comparison = reference[reference["date"] <= comparison_cutoff].reset_index(drop=True)
    model_reports: list[dict] = []
    all_feature_cols: list[str] = []
    max_feature_diff = 0.0
    max_scaled_diff = 0.0
    max_probability_diff = 0.0

    for edition_key, model_dir in model_entries:
        checkpoint_path = model_dir / "model.pt"
        scaler_path = model_dir / "scaler.joblib"
        if not checkpoint_path.exists() or not scaler_path.exists():
            errors.append(f"checkpoint 文件不完整：{model_dir}")
            continue
        import torch

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        feature_cols = list(checkpoint["feature_cols"])
        all_feature_cols.extend(feature_cols)
        missing = [column for column in feature_cols if column not in canonical.columns or column not in reference.columns]
        if missing:
            errors.append(f"{model_dir} 缺少 {len(missing)} 个字段。")
            continue
        if len(feature_cols) != 108 or int(checkpoint.get("window", 0)) != 60 or int(checkpoint.get("horizon", 0)) != 5:
            errors.append(f"{model_dir} 的 108列/60日/H5 契约不匹配。")
        if canonical_comparison["date"].iloc[-60:].tolist() != reference_comparison["date"].iloc[-60:].tolist():
            errors.append(f"{model_dir} 的 latest-60 日期不一致。")

        if args.require_full_history:
            if canonical_comparison["date"].tolist() != reference_comparison["date"].tolist():
                errors.append(f"{model_dir} 的完整历史日期不一致。")
                continue
            canonical_values = canonical_comparison[feature_cols].astype(float).to_numpy()
            reference_values = reference_comparison[feature_cols].astype(float).to_numpy()
        else:
            canonical_values = canonical_comparison[feature_cols].astype(float).to_numpy()[-60:]
            reference_values = reference_comparison[feature_cols].astype(float).to_numpy()[-60:]
        feature_diff = float(np.max(np.abs(canonical_values - reference_values)))
        max_feature_diff = max(max_feature_diff, feature_diff)
        scaler = load_scaler(scaler_path)
        canonical_scaled = scaler.transform(canonical_values).astype(np.float32)[-60:]
        reference_scaled = scaler.transform(reference_values).astype(np.float32)[-60:]
        scaled_diff = float(np.max(np.abs(canonical_scaled - reference_scaled)))
        max_scaled_diff = max(max_scaled_diff, scaled_diff)
        if feature_diff > args.feature_atol:
            errors.append(f"{model_dir} 特征最大差 {feature_diff} 超过门槛。")
        if not np.array_equal(canonical_scaled, reference_scaled):
            errors.append(f"{model_dir} 的 latest-60 scaled float32 张量不一致。")

        with tempfile.TemporaryDirectory(prefix="canonical-gate-") as temp_dir:
            canonical_cutoff_path = Path(temp_dir) / "canonical.csv"
            reference_cutoff_path = Path(temp_dir) / "reference.csv"
            canonical_comparison.to_csv(canonical_cutoff_path, index=False, encoding="utf-8-sig")
            reference_comparison.to_csv(reference_cutoff_path, index=False, encoding="utf-8-sig")
            canonical_prediction = predict_latest(model_dir, canonical_cutoff_path, device_name=args.device)
            reference_prediction = predict_latest(model_dir, reference_cutoff_path, device_name=args.device)
        probability_diff = float(
            np.max(np.abs(_probability_vector(canonical_prediction) - _probability_vector(reference_prediction)))
        )
        max_probability_diff = max(max_probability_diff, probability_diff)
        if probability_diff > args.probability_atol:
            errors.append(f"{model_dir} 概率最大差 {probability_diff} 超过门槛。")
        if canonical_prediction["prediction_label"] != reference_prediction["prediction_label"]:
            errors.append(f"{model_dir} 的 argmax 发生变化。")
        model_reports.append(
            {
                "edition": edition_key,
                "model_dir": str(model_dir),
                "feature_count": len(feature_cols),
                "feature_max_abs_diff": feature_diff,
                "scaled_latest60_bitwise_equal": bool(np.array_equal(canonical_scaled, reference_scaled)),
                "probability_max_abs_diff": probability_diff,
                "argmax_equal": canonical_prediction["prediction_label"] == reference_prediction["prediction_label"],
            }
        )

    union_features = sorted(set(all_feature_cols))
    report = {
        "passed": not errors,
        "canonical": str(args.canonical),
        "reference": str(args.reference),
        "device": args.device,
        "canonical_shape": list(canonical.shape),
        "reference_shape": list(reference.shape),
        "latest60_date_range": [
            canonical_comparison["date"].iloc[-60].strftime("%Y-%m-%d"),
            canonical_comparison["date"].iloc[-1].strftime("%Y-%m-%d"),
        ],
        "comparison_cutoff": comparison_cutoff.strftime("%Y-%m-%d"),
        "checkpoint_count": len(model_reports),
        "checkpoint_feature_union_count": len(union_features),
        "comparison_scope": "full_history" if args.require_full_history else "latest_60",
        "checkpoint_input_semantic_hash": _semantic_hash(
            canonical_comparison if args.require_full_history else canonical_comparison.iloc[-60:],
            union_features,
        ),
        "max_feature_abs_diff": max_feature_diff,
        "max_scaled_latest60_abs_diff": max_scaled_diff,
        "max_probability_abs_diff": max_probability_diff,
        "probability_atol": args.probability_atol,
        "feature_atol": args.feature_atol,
        "errors": errors,
        "models": model_reports,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "models"}, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
