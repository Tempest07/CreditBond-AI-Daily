from __future__ import annotations

import re
from collections.abc import Iterable


MULTI_MODEL_EDITION = "multi_model"
SINGLE_MODEL_MULTI_SEED_EDITION = "single_model_multi_seed"

EDITION_IDENTITIES = {
    MULTI_MODEL_EDITION: ("多模型版", "GRU、TCN 与 Transformer 多架构集成"),
    SINGLE_MODEL_MULTI_SEED_EDITION: ("单模型多种子版", "同一 TCN 架构 · 多随机种子集成"),
}


def _architecture(model_path: str) -> str:
    parts = [part for part in re.split(r"[/\\]+", model_path.lower()) if part]
    for name in ("transformer", "gru", "tcn", "lstm"):
        if name in parts:
            return name
    return ""


def identify_model_edition(model_paths: Iterable[str]) -> str:
    paths = [str(path) for path in model_paths if str(path).strip()]
    architectures = [_architecture(path) for path in paths]
    seed_ids = {
        match.group(1)
        for path in paths
        for match in [re.search(r"seed[_-]?(\d+)", path, flags=re.IGNORECASE)]
        if match
    }
    if paths and all(name == "tcn" for name in architectures) and len(seed_ids) >= 2:
        return SINGLE_MODEL_MULTI_SEED_EDITION
    return MULTI_MODEL_EDITION


def edition_identity(model_paths: Iterable[str], edition_key: str | None = None) -> tuple[str, str, str]:
    key = edition_key if edition_key in EDITION_IDENTITIES else identify_model_edition(model_paths)
    display_name, detail = EDITION_IDENTITIES[key]
    return key, display_name, detail
