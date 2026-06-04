#!/usr/bin/env python3
"""Step 4: HMM imputation + log-normalized posteriors for trans and class splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from HMM.src.utils.data_utils import df_to_list
from HMM.src.utils.ts_dataset import TimeseriesDataset
from pipeline.common import DATA_COLUMNS, RunConfig


def impute_split(
    cfg: RunConfig,
    role: str,
) -> tuple[Path, Path]:
    input_csv = cfg.split_path(role)
    if not input_csv.is_file():
        raise FileNotFoundError(f"Split CSV missing: {input_csv}")

    if not cfg.hmm_model_path().is_file():
        raise FileNotFoundError(
            f"HMM model not found: {cfg.hmm_model_path()}. Run step 3_train_hmm first."
        )

    valence_col = cfg.valence_col
    data_valence = DATA_COLUMNS + [valence_col]
    df_train = pd.read_csv(input_csv)

    uid = cfg.user_col if cfg.user_col in df_train.columns else "id"
    date = cfg.date_col if cfg.date_col in df_train.columns else "date"
    if uid != "id":
        df_train = df_train.rename(columns={uid: "id"})
    if date != "date":
        df_train = df_train.rename(columns={date: "date"})

    df_train = df_train.sort_values(["id", "date"])
    if cfg.max_users is not None:
        keep = df_train["id"].unique()[: cfg.max_users]
        df_train = df_train[df_train["id"].isin(keep)]

    ids = df_train["id"].values
    dates = df_train["date"].values
    sequences = df_to_list(df_train, data_valence)
    hmm_path = str(cfg.hmm_model_path())
    pad_token = -1
    n_states = cfg.n_hmm_states
    state_columns = [f"p(s_{j}|x_t)" for j in range(n_states)]
    complete_seq = np.zeros((1, len(DATA_COLUMNS) + n_states + 1))

    for i, _seq in enumerate(sequences):
        seq_len = len(sequences[i])
        print(f"[4_impute] {role} user {i + 1}/{len(sequences)} len={seq_len}")
        hm_params = {"hmm_path": hmm_path, "pad_token": pad_token, "seq_len": seq_len}
        ts_data = TimeseriesDataset(sequences, hparams=hm_params, add_posteriors=True, log_probs=False)
        imp = ts_data[i]
        data_numpy = imp[0].numpy()
        target = sequences[i][:, -1]
        target_numpy = np.reshape(target, (-1, 1))
        complete_seq = np.vstack((complete_seq, np.hstack((data_numpy, target_numpy))))

    complete_seq = complete_seq[1:, :]
    dates_str = pd.to_datetime(dates).strftime("%Y-%m-%d").values.reshape(-1, 1)
    ids_imp = ids.reshape(-1, 1)
    cols = ["id", "date"] + DATA_COLUMNS + state_columns + [valence_col]
    stacked = np.hstack((ids_imp, dates_str, complete_seq))
    imputed_df = pd.DataFrame(stacked, columns=cols)

    probs_path = cfg.imputed_probs_path(role)
    imputed_df.to_csv(probs_path, index=False)
    print(f"[4_impute] wrote {probs_path}")

    prob_matrix = imputed_df[state_columns].values.astype(float) + 0.0001
    prob_matrix /= prob_matrix.sum(axis=1, keepdims=True)
    log_matrix = np.log(prob_matrix)
    partial = imputed_df.iloc[:, : 2 + len(DATA_COLUMNS)].values
    valences = imputed_df[[valence_col]].values
    normalized = np.hstack((partial, log_matrix, valences))
    norm_path = cfg.imputed_normalized_path(role)
    pd.DataFrame(normalized, columns=cols).to_csv(norm_path, index=False)
    print(f"[4_impute] wrote {norm_path}")
    return probs_path, norm_path


def run(cfg: RunConfig) -> dict[str, tuple[Path, Path]]:
    results = {}
    for role in ("trans", "class"):
        results[role] = impute_split(cfg, role)
    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pipeline step 4: HMM imputation (trans + class)")
    p.add_argument("--stamp", required=True)
    p.add_argument("--valence-col", default="emotions_valence_pred")
    p.add_argument("--user-col", default="user")
    p.add_argument("--date-col", default="date_time")
    p.add_argument("--max-users", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = RunConfig(
        stamp=args.stamp,
        raw_csvs=[],
        assignments_csv="",
        user_col=args.user_col,
        date_col=args.date_col,
        valence_col=args.valence_col,
        max_users=args.max_users,
    )
    run(cfg)


if __name__ == "__main__":
    main()
