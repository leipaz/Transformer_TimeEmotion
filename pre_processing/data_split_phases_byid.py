#!/usr/bin/env python3
"""Split standardized daily summaries into HMM / transformer / classification CSVs by user id."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import setup_paths
from pipeline.common import PHASES, split_filename


def split_by_assignments(
    standardized_csv: str | Path,
    assignments_csv: str | Path | pd.DataFrame,
    stamp: str,
    *,
    user_col: str = "user",
    id_col: str = "id",
    phase_col: str = "phase",
    out_dir: str | Path | None = None,
) -> dict[str, Path]:
    """
    Write three CSVs under ``data/daily_sum/`` from an id→phase assignment file.

    Parameters
    ----------
    standardized_csv
        Estandarized daily summary (all users).
    assignments_csv
        Path to CSV with columns ``id`` and ``phase``, or an assignments DataFrame.
    """
    std_path = Path(standardized_csv)
    out_dir = Path(out_dir or setup_paths.project_path("data", "daily_sum"))

    df = pd.read_csv(std_path)
    if isinstance(assignments_csv, pd.DataFrame):
        assign = assignments_csv.copy()
        assign_path = Path("<assignments>")
    else:
        assign_path = Path(assignments_csv)
        assign = pd.read_csv(assign_path)

    for col in (id_col, phase_col):
        if col not in assign.columns:
            raise ValueError(f"Assignments file must contain '{col}': {assign_path}")

    uid_col = user_col if user_col in df.columns else id_col
    if uid_col not in df.columns and id_col in df.columns:
        uid_col = id_col
    if uid_col not in df.columns:
        raise ValueError(f"Standardized CSV needs '{user_col}' or '{id_col}': {std_path}")

    assign = assign.copy()
    assign[phase_col] = assign[phase_col].astype(str).str.strip().str.lower()
    bad = set(assign[phase_col].unique()) - PHASES
    if bad:
        raise ValueError(f"Invalid phase values {bad}; expected one of {sorted(PHASES)}")

    assign_ids = set(assign[id_col].dropna().unique())
    data_ids = set(df[uid_col].dropna().unique())
    missing = assign_ids - data_ids
    if missing:
        raise ValueError(f"{len(missing)} assignment ids not in standardized data (e.g. {list(missing)[:5]})")

    paths: dict[str, Path] = {}
    for phase in ("hmm", "trans", "class"):
        phase_ids = assign.loc[assign[phase_col] == phase, id_col].unique()
        part = df[df[uid_col].isin(phase_ids)].copy()
        out_path = out_dir / split_filename(phase, stamp)
        part.to_csv(out_path, index=False)
        paths[phase] = out_path
        print(f"[split_by_id] {phase}: {out_path} ({part[uid_col].nunique()} users, {len(part)} rows)")

    unassigned = data_ids - assign_ids
    if unassigned:
        print(f"[split_by_id] warning: {len(unassigned)} users in standardized CSV have no phase assignment")

    return paths


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Split standardized data by id/phase CSV")
    p.add_argument("--stamp", required=True, help="Run stamp (e.g. sim01) — included in output filenames")
    p.add_argument("--standardized", required=True, help="Path to standardized daily summary CSV")
    p.add_argument("--assignments", required=True, help="CSV with id, phase (hmm|trans|class)")
    p.add_argument("--user-col", default="user", help="User id column in standardized CSV")
    p.add_argument("--id-col", default="id", help="User id column in assignments CSV")
    p.add_argument("--phase-col", default="phase")
    p.add_argument("--out-dir", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    split_by_assignments(
        args.standardized,
        args.assignments,
        args.stamp,
        user_col=args.user_col,
        id_col=args.id_col,
        phase_col=args.phase_col,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
