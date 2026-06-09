#!/usr/bin/env python3
"""Step 6: train 30+20 transformer on trans-phase posteriors (hidden-state decoder)."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from pipeline.cuda_config import apply_cuda_device_from_argv

apply_cuda_device_from_argv()

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from Transformer_timeseries.basic_functions import dataloaders, transformers
from pipeline.common import DATA_COLUMNS, RunConfig, STATE_COLUMNS
from pipeline.training_log import plot_transformer_loss

_ID_DATE_RENAME = {"user": "id", "date_time": "date"}

_MASK_RENAME = {
    "steps_steps_total": "steps_steps_total_missing",
    "location_distance": "location_distance_missing",
    "sleep_duration": "sleep_duration_missing",
    "app_usage_total": "app_usage_total_missing",
    "location_time_home": "location_time_home_missing",
    "location_clusters_count": "location_clusters_count_missing",
    "practiced_sport": "practiced_sport_missing",
    "emotions_valence_pred": "emotions_valence_pred_missing",
}


@dataclass
class TransformerTrainResult:
    model_path: Path
    dataset_path: Path
    train_loss: list[float]
    val_loss: list[float]
    model: nn.Module


def _require_posterior_window(cfg: RunConfig) -> None:
    need = cfg.transformer_seq_len
    got = cfg.posterior_window_trans
    if got < need:
        raise ValueError(
            f"Transformer 30+{cfg.transformer_dec_len} needs posterior-window-trans >= {need} "
            f"(got {got}). Re-run step 5 with --posterior-window-trans {need}."
        )


def prepare_transformer_dataset(cfg: RunConfig) -> Path:
    """Build PaddedValences CSV (posteriors + missing masks) for the trans split."""
    _require_posterior_window(cfg)

    posterior_path = cfg.posterior_path("trans")
    if not posterior_path.is_file():
        raise FileNotFoundError(f"Run step 5 first; missing {posterior_path}")

    trans_split = cfg.split_path("trans")
    if not trans_split.is_file():
        raise FileNotFoundError(f"Trans split missing: {trans_split}")

    out_path = cfg.transformer_dataset_path()
    if out_path.is_file():
        print(f"[6_train_transformer] dataset already exists: {out_path}")
        return out_path

    df_post = pd.read_csv(posterior_path)
    df_post["date"] = pd.to_datetime(df_post["date"], errors="coerce")

    df_std = pd.read_csv(trans_split)
    uid = cfg.user_col if cfg.user_col in df_std.columns else "id"
    date_col = cfg.date_col if cfg.date_col in df_std.columns else "date"

    id_date_rename = dict(_ID_DATE_RENAME)
    if uid not in ("id",) and uid not in id_date_rename:
        id_date_rename[uid] = "id"
    if date_col not in ("date",) and date_col not in id_date_rename:
        id_date_rename[date_col] = "date"

    feature_rename = {k: v for k, v in _MASK_RENAME.items() if k in df_std.columns}
    df_masks = df_std.rename(columns={**id_date_rename, **feature_rename})
    df_masks["date"] = pd.to_datetime(df_masks["date"], errors="coerce")
    mask_cols = list(feature_rename.values())
    df_masks = df_masks[["id", "date", *mask_cols]].drop_duplicates(subset=["id", "date"])

    question = cfg.valence_col
    df_post[question] = df_post[question].fillna(-1)

    merged = df_post.merge(df_masks, on=["id", "date"], how="left")
    keep_cols = (
        ["date", "id", "id_group"]
        + STATE_COLUMNS
        + ["valence"]
        + DATA_COLUMNS
        + [question]
        + mask_cols
    )
    merged = merged.reindex(columns=keep_cols)
    merged["date_time_count"] = merged.groupby("id_group").cumcount()

    cfg.posteriors_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False)
    print(f"[6_train_transformer] wrote dataset {out_path} ({len(merged)} rows)")
    return out_path


def train_transformer(cfg: RunConfig) -> TransformerTrainResult:
    """Train standard 30+20 hidden-state transformer; returns model and artifact paths."""
    _require_posterior_window(cfg)

    dataset_path = prepare_transformer_dataset(cfg)
    seq_len = cfg.transformer_seq_len
    enc_len = cfg.transformer_enc_len
    split = 0.7
    batch_size = cfg.transformer_batch_size

    torch.manual_seed(0)
    np.random.seed(0)

    groups_train, groups_val = dataloaders.Create_train_val_groups_probs_data_missingmask(
        str(dataset_path),
        seq_len,
        split=split,
        target=cfg.valence_col,
    )
    _, dataloader_train, _, dataloader_val = dataloaders.create_dataloaders_probs_data_missingmask(
        groups_train,
        groups_val,
        batch_size,
        seq_len,
        enc_len,
        data_dec="hidden_states",
    )

    input_dim = 7
    output_dim = 7
    d_model = 32
    nhead = 4
    num_layers = 3
    dim_feedforward = 128
    dropout = 0.3
    max_seq_len = seq_len

    model = transformers.Transformer_model3(
        input_dim,
        output_dim,
        max_seq_len,
        d_model,
        nhead,
        num_layers,
        dim_feedforward,
        dropout,
        logprob=True,
        prob=False,
    )

    log_dir = cfg.transformer_log_dir() if cfg.log_training else None
    checkpoint_dir = str(cfg.transformer_checkpoint_dir())
    experiment_name = f"transformer_30_20_{cfg.stamp}"

    model, train_loss, val_loss = transformers.train_model_HiddenStates(
        model,
        cfg.transformer_epochs,
        cfg.transformer_lr,
        max_seq_len,
        d_model,
        dataloader_train,
        dataloader_val,
        eval=False,
        patience=cfg.transformer_patience,
        checkpoint_dir=checkpoint_dir,
        log_training=cfg.log_training,
        log_dir=str(log_dir) if log_dir else None,
        experiment_name=experiment_name,
    )

    to_save = model.module if isinstance(model, nn.DataParallel) else model
    out_model = cfg.transformer_model_path()
    out_model.parent.mkdir(parents=True, exist_ok=True)
    torch.save(to_save.state_dict(), out_model)
    print(f"[6_train_transformer] saved model {out_model}")

    if not cfg.log_training:
        import setup_paths

        plot_dir = Path(
            setup_paths.project_path(
                "Transformer_timeseries", "train_transformer", "train_results"
            )
        )
        plot_dir.mkdir(parents=True, exist_ok=True)
        plot_transformer_loss(
            train_loss,
            val_loss,
            plot_dir / f"transformer_30_20_{cfg.stamp}_loss.png",
            title=experiment_name,
        )

    return TransformerTrainResult(
        model_path=out_model,
        dataset_path=dataset_path,
        train_loss=train_loss,
        val_loss=val_loss,
        model=model,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pipeline step 6: train 30+20 transformer")
    p.add_argument("--stamp", required=True)
    p.add_argument("--posterior-window-trans", type=int, default=50)
    p.add_argument("--valence-col", default="emotions_valence_pred")
    p.add_argument("--user-col", default="user")
    p.add_argument("--date-col", default="date_time")
    p.add_argument(
        "--log-training",
        action="store_true",
        help="Write logs/{stamp}/transformer/ (CSV, PNG, TensorBoard)",
    )
    p.add_argument("--no-log-training", dest="log_training", action="store_false")
    p.set_defaults(log_training=False)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument(
        "--cuda-device",
        default=None,
        help="GPU id(s) to use, e.g. 0 or 2 or 0,1",
    )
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
        posterior_window_trans=args.posterior_window_trans,
        log_training=args.log_training,
        transformer_epochs=args.epochs,
    )
    train_transformer(cfg)


if __name__ == "__main__":
    main()
