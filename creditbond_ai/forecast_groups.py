"""The ordered forecast groups readers receive in each daily edition."""
from .model_editions import MULTI_MODEL_EDITION, SINGLE_MODEL_MULTI_SEED_EDITION


COMMON_GROUPS = ("baseline", "recent_fit")
FORMULA_RESIDUAL = "formula_residual"
GROUP_NAMES = {
    "baseline": "基线模型",
    "recent_fit": "近期拟合模型",
    FORMULA_RESIDUAL: "公式估计＋模型纠错",
}


def groups_for_edition(edition_key: str) -> tuple[str, ...]:
    if edition_key == MULTI_MODEL_EDITION:
        return (*COMMON_GROUPS, FORMULA_RESIDUAL)
    if edition_key == SINGLE_MODEL_MULTI_SEED_EDITION:
        return COMMON_GROUPS
    raise ValueError(f"未知日报模型版本 {edition_key}")
