#!/usr/bin/env python3
"""Step 1: standardize one or more raw daily summary CSVs into a single file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from pipeline.common import (
    COLUMNS_TO_STANDARDIZE,
    DATA_COLUMNS,
    TIME_FEATURES,
    RunConfig,
)


def _training_user_ids(cfg: RunConfig) -> set[float] | None:
    if cfg.user_splits_csv:
        from pipeline.user_splits import training_user_ids

        return training_user_ids(cfg.user_splits_path(), data_dir=cfg.data_dir)
    if cfg.assignments_csv:
        ap = cfg.assignments_path()
        if ap.is_file():
            assign = pd.read_csv(ap)
            return set(assign["id"].dropna().astype(float))
    return None


def standardize_frames(
    raw_paths: list[Path],
    *,
    user_col: str,
    date_col: str,
    valence_col: str,
    max_users: int | None = None,
    only_user_ids: set[float] | None = None,
) -> pd.DataFrame:
    names = [user_col, date_col] + DATA_COLUMNS + [valence_col]
    frames: list[pd.DataFrame] = []
    for path in raw_paths:
        df = pd.read_csv(path)
        # Keep first occurrence if raw export has duplicate headers
        df = df.loc[:, ~df.columns.duplicated()]
        missing = [c for c in names if c not in df.columns]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        frames.append(df[names].copy())

    data_df = pd.concat(frames, ignore_index=True)
    if only_user_ids is not None:
        data_df = data_df[data_df[user_col].isin(only_user_ids)]
        if data_df.empty:
            raise ValueError("No rows left after filtering to assignment user ids")
    elif max_users is not None:
        keep = data_df[user_col].dropna().unique()[:max_users]
        data_df = data_df[data_df[user_col].isin(keep)]

    for col in TIME_FEATURES:
        data_df[col] = data_df[col].clip(upper=24 * 60 * 60)
    data_df["steps_steps_total"] = data_df["steps_steps_total"].clip(upper=30000)
    data_df["location_distance"] = data_df["location_distance"].clip(upper=500000)

    scaler = StandardScaler()
    data_df[COLUMNS_TO_STANDARDIZE] = scaler.fit_transform(data_df[COLUMNS_TO_STANDARDIZE])
    return data_df


def run(cfg: RunConfig) -> Path:
    raw_paths = [cfg.data_dir / name for name in cfg.raw_csvs]
    for p in raw_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Raw CSV not found: {p}")

    out = cfg.standardized_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    only_ids = _training_user_ids(cfg)
    if only_ids is not None:
        src = cfg.user_splits_path().name if cfg.user_splits_csv else cfg.assignments_path().name
        print(f"[1_preprocess] restricting to {len(only_ids)} users from {src}")
    data_df = standardize_frames(
        raw_paths,
        user_col=cfg.user_col,
        date_col=cfg.date_col,
        valence_col=cfg.valence_col,
        max_users=cfg.max_users if only_ids is None else None,
        only_user_ids=only_ids,
    )
    data_df.to_csv(out, index=False)
    print(f"[1_preprocess] wrote {out} ({data_df[cfg.user_col].nunique()} users, {len(data_df)} rows)")
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pipeline step 1: standardize daily summaries")
    p.add_argument("--stamp", required=True)
    p.add_argument("--raw", required=True, help="Comma-separated basenames under data/daily_sum/")
    p.add_argument("--user-col", default="user")
    p.add_argument("--date-col", default="date_time")
    p.add_argument("--valence-col", default="emotions_valence_pred")
    p.add_argument("--max-users", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = RunConfig(
        stamp=args.stamp,
        raw_csvs=[s.strip() for s in args.raw.split(",") if s.strip()],
        assignments_csv="",
        user_col=args.user_col,
        date_col=args.date_col,
        valence_col=args.valence_col,
        max_users=args.max_users,
    )
    run(cfg)


if __name__ == "__main__":
    main()
