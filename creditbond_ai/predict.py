from __future__ import annotations

import json
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import load_scaler, load_wide_dataset
from .labels import ADVICE_CN, LABEL_NAMES_CN
from .model import build_model
from .canonical_features import FEATURE_SPEC_VERSION
from .interbank_calendar import interbank_trading_days
from .previous_close import PREVIOUS_CLOSE_VERSION
from .training import choose_device


def load_checkpoint(model_dir: str | Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    model_dir = Path(model_dir)
    checkpoint = torch.load(model_dir / "model.pt", map_location=device, weights_only=False)
    model = build_model(checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


def validate_previous_close_checkpoint(checkpoint: dict) -> None:
    """Check the two supported training layouts independently of the inference clock."""
    recorded = checkpoint.get("feature_spec_version")
    cols = checkpoint["feature_cols"]
    target = checkpoint["target_col"]
    legacy_spreads = {"AAA信用利差_20年", "AAA期限利差_20年减1年"}
    same_rating_spreads = {"AAA+信用利差_20年", "AAA+期限利差_20年减1年"}
    if recorded == PREVIOUS_CLOSE_VERSION:
        expected = 109
        valid_columns = (same_rating_spreads | {target}).issubset(cols) and legacy_spreads.isdisjoint(cols)
    elif recorded in (None, FEATURE_SPEC_VERSION):
        expected = 108
        valid_columns = legacy_spreads.issubset(cols) and (same_rating_spreads | {target}).isdisjoint(cols)
    else:
        raise ValueError(f"不支持的训练输入版本：{recorded}")
    if (not valid_columns or len(cols) != expected or len(set(cols)) != expected
            or int(checkpoint["model_config"]["input_size"]) != expected
            or (int(checkpoint["window"]), int(checkpoint["horizon"])) != (60, 5)):
        raise ValueError(f"模型的训练字段、60日窗口或五日目标与{expected}列契约不一致。")


def read_previous_close_features(content: bytes) -> pd.DataFrame:
    """The bytes parsed here are also the source of the prediction's file hash."""
    frame = pd.read_csv(io.BytesIO(content), encoding="utf-8-sig")
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="raise")
    dates = frame["date"]
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("日终输入估值日重复、缺失或乱序。")
    return frame


def scaled_window_hash(values: np.ndarray) -> str:
    return hashlib.sha256(values.astype("<f4", copy=False).tobytes(order="C")).hexdigest()


def predict_latest(
    model_dir: str | Path,
    data_path: str | Path,
    out_path: str | Path | None = None,
    device_name: str = "auto",
    *,
    inference_feature_spec_version: str | None = None,
    valuation_date: str | None = None,
) -> dict:
    device = choose_device(device_name)
    model, checkpoint = load_checkpoint(model_dir, device)
    scaler = load_scaler(Path(model_dir) / "scaler.joblib")

    feature_cols = checkpoint["feature_cols"]
    window = int(checkpoint["window"])
    horizon = int(checkpoint["horizon"])
    training_spec = checkpoint.get("feature_spec_version")
    inference_spec = inference_feature_spec_version or training_spec
    if inference_feature_spec_version not in (None, PREVIOUS_CLOSE_VERSION):
        raise ValueError(f"不支持的推理输入版本：{inference_feature_spec_version}")
    if inference_spec == PREVIOUS_CLOSE_VERSION:
        validate_previous_close_checkpoint(checkpoint)
        content = Path(data_path).read_bytes()
        df = read_previous_close_features(content)
        if valuation_date is not None:
            df = df.loc[df["date"] <= pd.Timestamp(valuation_date)]
        df = df.tail(window)
        dates = df["date"].dt.date.tolist()
        if (len(dates) != window or dates != interbank_trading_days(dates[0], dates[-1])
                or (valuation_date is not None and dates[-1].isoformat() != valuation_date)):
            raise ValueError("预测窗口须逐日覆盖截至指定估值日的60个银行间开市日。")
    else:
        if valuation_date is not None:
            raise ValueError("指定估值日回放需要前收盘输入协议。")
        df = load_wide_dataset(data_path).replace([np.inf, -np.inf], np.nan).ffill().dropna(how="any")
    missing = [col for col in feature_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Prediction data is missing feature columns: {missing}")
    if len(df) < window:
        raise ValueError(f"Need at least {window} rows, got {len(df)}.")

    X = df[feature_cols].astype(float).to_numpy()
    if not np.isfinite(X).all():
        raise ValueError("模型输入存在缺失或非有限数值。")
    X_scaled = scaler.transform(X).astype(np.float32)
    latest = torch.from_numpy(X_scaled[-window:][None, :, :]).float().to(device)
    with torch.no_grad():
        probs = torch.softmax(model(latest), dim=1).cpu().numpy()[0]
    pred_label = int(np.argmax(probs))
    last_date = pd.to_datetime(df["date"].iloc[-1]).strftime("%Y-%m-%d")

    result = {
        "prediction_date": last_date,
        "horizon_days": horizon,
        "target_col": checkpoint.get("target_col", ""),
        "prediction": LABEL_NAMES_CN[pred_label],
        "prediction_label": pred_label,
        "probabilities": {
            LABEL_NAMES_CN[0]: float(probs[0]),
            LABEL_NAMES_CN[1]: float(probs[1]),
            LABEL_NAMES_CN[2]: float(probs[2]),
        },
        "advice": ADVICE_CN[pred_label],
        "model_dir": str(Path(model_dir)),
    }
    if "theta" in checkpoint:
        result["theta_yield_percentage_points"] = float(checkpoint["theta"])
    if inference_spec == PREVIOUS_CLOSE_VERSION:
        result.update(
            feature_spec_version=inference_spec,
            checkpoint_feature_spec_version=training_spec,
            checkpoint_feature_count=len(feature_cols),
            features_sha256=hashlib.sha256(content).hexdigest(),
            scaled_window_sha256=scaled_window_hash(X_scaled[-window:]),
        )
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() == ".json":
            with out.open("w", encoding="utf-8") as fh:
                json.dump(result, fh, ensure_ascii=False, indent=2)
        else:
            pd.DataFrame([result]).to_csv(out, index=False, encoding="utf-8-sig")
    return result
