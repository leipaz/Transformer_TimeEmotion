#!/usr/bin/env python3
"""Step 3: train heterogeneous HMM on the HMM split and save with run stamp."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import setup_paths
from HMM.pyhhmm.heterogeneous import HeterogeneousHMM
from HMM.src.utils import hmm_utils as hu
from HMM.src.utils.data_utils import df_to_list
from HMM.pyhhmm.utils import concatenate_observation_sequences
from pipeline.common import CAT_COLUMNS, GAUSS_COLUMNS, RunConfig
from pipeline.training_log import (
    plot_hmm_training_curves,
    save_hmm_training_csv,
)


def _count_kmeans_observations(train_seq: list, n_gauss: int) -> int:
    """Rows with all Gaussian features non-NaN (required for HMM k-means init)."""
    x = concatenate_observation_sequences(train_seq, gidx=n_gauss)
    return 0 if x.size == 0 else len(x)


def _prepare_hmm_dataframe(df: pd.DataFrame, gauss_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    """Keep rows usable for HMM init/EM; fill discrete targets where missing."""
    out = df.copy()
    complete = out[gauss_cols].notna().all(axis=1)
    dropped = (~complete).sum()
    if dropped:
        print(f"[3_train_hmm] dropping {dropped} rows with incomplete Gaussian features")
    out = out.loc[complete].copy()
    for col in cat_cols:
        if col in out.columns:
            out[col] = out[col].fillna(0)
    return out


def _train_hmm_with_logs(
    hmm,
    train_seq,
    *,
    n_init: int,
    n_iter: int,
    conv_thresh: float,
    conv_iter: int,
    log_dir: Path,
):
    """Mirror ``HMM.train`` but persist per-iteration log-likelihood curves."""
    new_models = []
    final_log_likelihoods: list[float] = []
    csv_rows: list[dict] = []
    curves_by_init: dict[int, list[float]] = {}
    per_init_plot_paths: dict[int, Path] = {}

    for init in range(n_init):
        if hmm.verbose:
            print(f"Initialisation {init + 1}")
        n_model, log_curve = hmm._train(
            train_seq,
            n_processes=1,
            n_iter=n_iter,
            conv_thresh=conv_thresh,
            conv_iter=conv_iter,
            plot_log_likelihood=False,
            print_every=10,
            return_log_likelihoods=True,
        )
        new_models.append(n_model)
        init_idx = init + 1
        curves_by_init[init_idx] = log_curve
        per_init_plot_paths[init_idx] = log_dir / f"hmm_train_init{init_idx}.png"
        final_log_likelihoods.append(log_curve[-1] if log_curve else float("-inf"))

        prev_ll = None
        for it, ll in enumerate(log_curve, start=1):
            delta = 0.0 if prev_ll is None else ll - prev_ll
            csv_rows.append(
                {
                    "init": init_idx,
                    "iteration": it,
                    "log_likelihood": ll,
                    "delta": delta,
                }
            )
            prev_ll = ll

    best_index = final_log_likelihoods.index(max(final_log_likelihoods))
    hmm._update_model(new_models[best_index])

    log_dir.mkdir(parents=True, exist_ok=True)
    save_hmm_training_csv(csv_rows, log_dir / "hmm_train.csv")
    plot_hmm_training_curves(
        curves_by_init,
        log_dir / "hmm_train.png",
        per_init_paths=per_init_plot_paths,
    )
    print(f"[3_train_hmm] training logs -> {log_dir}")
    return hmm, max(final_log_likelihoods)


def install_pretrained_hmm(cfg: RunConfig) -> Path:
    """Copy an existing HMM pickle to this run's stamped model path (for smoke tests)."""
    src = Path(setup_paths.module_path) / cfg.pretrained_hmm_relpath
    if not src.is_file():
        raise FileNotFoundError(f"Pretrained HMM not found: {src}")
    out = cfg.hmm_model_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, out)
    print(f"[3_train_hmm] copied pretrained model {src.name} -> {out}")
    return out


def train_hmm(cfg: RunConfig, *, n_init: int = 2, n_iter: int = 50) -> Path:
    if cfg.use_pretrained_hmm:
        return install_pretrained_hmm(cfg)

    hmm_csv = cfg.split_path("hmm")
    if not hmm_csv.is_file():
        raise FileNotFoundError(f"HMM training split missing: {hmm_csv}. Run step 2 first.")

    df = pd.read_csv(hmm_csv)
    id_col = cfg.user_col if cfg.user_col in df.columns else "id"
    date_col = cfg.date_col if cfg.date_col in df.columns else "date"
    if id_col not in df.columns:
        raise ValueError(f"HMM split needs user column '{cfg.user_col}' or 'id'")
    if date_col not in df.columns:
        raise ValueError(f"HMM split needs date column '{cfg.date_col}' or 'date'")

    df = _prepare_hmm_dataframe(df, GAUSS_COLUMNS, CAT_COLUMNS)
    if df.empty:
        raise ValueError("No rows left for HMM training after removing incomplete Gaussian features.")

    data_columns = GAUSS_COLUMNS + CAT_COLUMNS
    train_seq = df_to_list(df, data_columns, id_column=id_col, date_column=date_col)
    print(f"[3_train_hmm] sequences: {len(train_seq)} users from {hmm_csv.name}")

    n_states = cfg.n_hmm_states
    n_kmeans_obs = _count_kmeans_observations(train_seq, len(GAUSS_COLUMNS))
    print(f"[3_train_hmm] complete Gaussian rows for k-means: {n_kmeans_obs}")
    if n_kmeans_obs < n_states:
        raise ValueError(
            f"HMM training needs at least {n_states} daily rows with all Gaussian "
            f"features non-NaN (got {n_kmeans_obs}). Assign users with more complete "
            f"sensor data to phase 'hmm', or re-run with --use-pretrained-hmm."
        )
    if n_kmeans_obs < cfg.min_hmm_train_obs:
        print(
            f"[3_train_hmm] warning: only {n_kmeans_obs} complete rows "
            f"(recommended >= {cfg.min_hmm_train_obs}); EM may be unstable. "
            f"For sim01 use --use-pretrained-hmm."
        )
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

    conv_thresh = 0.001
    conv_iter = 5
    if cfg.log_training:
        hmm, _ = _train_hmm_with_logs(
            hmm,
            train_seq,
            n_init=n_init,
            n_iter=n_iter,
            conv_thresh=conv_thresh,
            conv_iter=conv_iter,
            log_dir=cfg.hmm_log_dir(),
        )
    else:
        hmm, _ = hmm.train(
            train_seq,
            n_init=n_init,
            n_iter=n_iter,
            conv_thresh=conv_thresh,
            conv_iter=conv_iter,
            plot_log_likelihood=False,
            n_processes=1,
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
    p.add_argument("--user-col", default="user")
    p.add_argument("--date-col", default="date_time")
    p.add_argument("--n-init", type=int, default=2)
    p.add_argument("--n-iter", type=int, default=50)
    p.add_argument(
        "--use-pretrained-hmm",
        action="store_true",
        help="Skip training; copy HMM/models/hmm_7_states_valence_train_complete.p to stamped path",
    )
    p.add_argument(
        "--log-training",
        action="store_true",
        help="Write logs/{stamp}/hmm/ CSV + log-likelihood plots",
    )
    p.add_argument(
        "--no-log-training",
        dest="log_training",
        action="store_false",
        help="Disable HMM training logs (default)",
    )
    p.set_defaults(log_training=False)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = RunConfig(
        stamp=args.stamp,
        raw_csvs=[],
        assignments_csv="",
        user_col=args.user_col,
        date_col=args.date_col,
        use_pretrained_hmm=args.use_pretrained_hmm,
        log_training=args.log_training,
    )
    train_hmm(cfg, n_init=args.n_init, n_iter=args.n_iter)


if __name__ == "__main__":
    main()
