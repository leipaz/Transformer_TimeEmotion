#!/usr/bin/env python3
"""Step 5: sliding-window posterior sequences for transformer (trans + class)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from pipeline.common import DATA_COLUMNS, RunConfig, STATE_COLUMNS


def generate_for_role(cfg: RunConfig, role: str) -> Path:
    norm_path = cfg.imputed_normalized_path(role)
    if not norm_path.is_file():
        raise FileNotFoundError(f"Run step 4 first; missing {norm_path}")

    cfg.posteriors_dir.mkdir(parents=True, exist_ok=True)
    question = cfg.valence_col
    previous = cfg.posterior_window

    df = pd.read_csv(norm_path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    expanded: list[pd.DataFrame] = []
    discarded: list[dict] = []

    for user_id in df["id"].unique():
        user_all = df[df["id"] == user_id].sort_values("date")
        group_counter = 0
        for current_date in user_all["date"].unique():
            date_range = pd.date_range(end=current_date, periods=previous, freq="D")
            prior = user_all[user_all["date"].isin(date_range)].copy()
            if len(prior) != previous:
                discarded.append(
                    {"id": user_id, "date": current_date, "dias_disponibles": len(prior)}
                )
                continue
            matching = user_all[user_all["date"] == current_date]
            if not matching.empty and not pd.isna(matching.iloc[0][question]):
                valence_value = matching.iloc[0][question]
            else:
                valence_value = -1
            prior["valence"] = valence_value
            prior["id_group"] = f"{user_id}_{str(group_counter).zfill(2)}"
            cols = [
                "date",
                "id",
                "id_group",
                *STATE_COLUMNS,
                "valence",
                *DATA_COLUMNS,
                question,
            ]
            expanded.append(prior[cols])
            group_counter += 1

    out_path = cfg.posterior_path(role)
    result = pd.concat(expanded, ignore_index=True)
    result["date_time_count"] = result.groupby("id_group").cumcount()
    result.to_csv(out_path, index=False)
    print(f"[5_posteriors] {role}: {out_path} ({len(result)} rows)")

    discard_path = str(out_path).replace(".csv", "_DESCARTADAS.csv")
    pd.DataFrame(discarded).to_csv(discard_path, index=False)
    print(f"[5_posteriors] discarded: {discard_path}")
    return out_path


def run(cfg: RunConfig) -> dict[str, Path]:
    return {role: generate_for_role(cfg, role) for role in ("trans", "class")}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pipeline step 5: posterior sequences")
    p.add_argument("--stamp", required=True)
    p.add_argument("--posterior-window", type=int, default=31)
    p.add_argument("--valence-col", default="emotions_valence_pred")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = RunConfig(
        stamp=args.stamp,
        raw_csvs=[],
        assignments_csv="",
        posterior_window=args.posterior_window,
        valence_col=args.valence_col,
    )
    run(cfg)


if __name__ == "__main__":
    main()
