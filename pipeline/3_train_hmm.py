#!/usr/bin/env python3
"""Step 3: train heterogeneous HMM on the HMM split and save with run stamp."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from HMM.pyhhmm.heterogeneous import HeterogeneousHMM
from HMM.src.utils import hmm_utils as hu
from HMM.src.utils.data_utils import df_to_list
from pipeline.common import CAT_COLUMNS, GAUSS_COLUMNS, RunConfig


def train_hmm(cfg: RunConfig, *, n_init: int = 2, n_iter: int = 50) -> Path:
    hmm_csv = cfg.split_path("hmm")
    if not hmm_csv.is_file():
        raise FileNotFoundError(f"HMM training split missing: {hmm_csv}. Run step 2 first.")

    df = pd.read_csv(hmm_csv)
    id_col = cfg.user_col if cfg.user_col in df.columns else "id"
    if id_col not in df.columns:
        raise ValueError(f"HMM split needs user column '{cfg.user_col}' or 'id'")

    data_columns = GAUSS_COLUMNS + CAT_COLUMNS
    train_seq = df_to_list(df, data_columns)
    print(f"[3_train_hmm] sequences: {len(train_seq)} users from {hmm_csv.name}")

    n_states = cfg.n_hmm_states
    n_g = len(GAUSS_COLUMNS)
    n_d = len(CAT_COLUMNS)
    n_d_features = [2, 3]

    hmm = HeterogeneousHMM(
        n_states=n_states,
        n_g_emissions=n_g,
        n_d_emissions=n_d,
        n_d_features=n_d_features,
        nr_no_train_de=1,
        state_no_train_de=5,
        covariance_type="diagonal",
        verbose=True,
    )
    hmm.B = [
        0.5 * np.ones((n_states, 2)),
        np.array(
            [
                [0.33, 0.33, 0.34],
                [0.33, 0.33, 0.34],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
            ]
        ),
    ]

    hmm, _ = hmm.train(
        train_seq,
        n_init=n_init,
        n_iter=n_iter,
        conv_thresh=0.001,
        conv_iter=5,
        plot_log_likelihood=False,
        n_processes=mp.cpu_count(),
        print_every=10,
    )

    out = cfg.hmm_model_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    hu.save_model(hmm, str(out))
    print(f"[3_train_hmm] saved {out}")
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pipeline step 3: train HMM")
    p.add_argument("--stamp", required=True)
    p.add_argument("--n-init", type=int, default=2)
    p.add_argument("--n-iter", type=int, default=50)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = RunConfig(stamp=args.stamp, raw_csvs=[], assignments_csv="")
    train_hmm(cfg, n_init=args.n_init, n_iter=args.n_iter)


if __name__ == "__main__":
    main()
