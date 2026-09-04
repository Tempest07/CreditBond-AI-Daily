from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).absolute().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from creditbond_ai.canonical_features import (
    CORE_CURVE_IDS,
    build_canonical_feature_table,
    map_core_updates_to_feature_dates,
)
from creditbond_ai.data import read_csv_auto


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the canonical point-in-time model feature table.")
    parser.add_argument("--features", default="data/dm_daily_master_curve_2020/processed/dm_features_business_latest.csv")
    parser.add_argument("--raw-dir", default="data/dm_daily_master_curve_2020/raw")
    parser.add_argument("--out", default="data/dm_daily_master_curve_2020/processed/dm_features_latest.csv")
    parser.add_argument("--audit-out", default="data/dm_daily_master_curve_2020/processed/dm_features_canonical_audit.json")
    parser.add_argument("--core-ids", default=",".join(CORE_CURVE_IDS))
    parser.add_argument("--min-core-updates", type=int, default=4)
    parser.add_argument("--fallback-release-lag-days", type=int, default=20)
    return parser.parse_args()


def map_publish_to_feature_dates(features, raw_dir: Path, core_ids: list[str]):
    """Compatibility wrapper for callers of the former standalone script."""
    return map_core_updates_to_feature_dates(features, raw_dir, core_ids)


def run(args: argparse.Namespace) -> dict:
    features = read_csv_auto(args.features)
    _, report = build_canonical_feature_table(
        features,
        raw_dir=args.raw_dir,
        output_path=args.out,
        audit_path=args.audit_out,
        core_ids=[item.strip() for item in str(args.core_ids).split(",") if item.strip()],
        min_core_updates=args.min_core_updates,
        fallback_release_lag_days=args.fallback_release_lag_days,
    )
    report["features"] = str(args.features)
    report["raw_dir"] = str(args.raw_dir)
    return report


def main() -> int:
    report = run(parse_args())
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
