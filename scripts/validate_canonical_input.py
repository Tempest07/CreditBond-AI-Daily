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
from creditbond_ai.predict import predict_latest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate canonical features against the frozen training input.")
    parser.add_argument("--canonical", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--production-models", default="configs/production_models.json")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    parser.add_argument("--out", required=True)
    parser.add_argument("--probability-atol", type=float, default=1e-7)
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
