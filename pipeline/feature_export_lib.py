"""Export per-emotion feature matrices (7×7 posteriors, 7×d_model embeddings)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from Transformer_timeseries.basic_functions import transformers
from classification.basic_functions import metrics_plots
from pipeline.classification_lib import _load_transformer, prepare_classification_dataset
from pipeline.classification_tasks import ClassificationTask
from pipeline.common import STATE_COLUMNS, RunConfig

POSTERIOR_FMT = "posteriors"
EMBEDDING_FMT = "embeddings"
FEATURE_FORMATS = frozenset({POSTERIOR_FMT, EMBEDDING_FMT})


@dataclass
class FeatureExportResult:
    task: str
    n_samples: int
    posteriors_path: Path | None
    embeddings_path: Path | None
    npz_path: Path


def _pad_decoder_tensors(states: np.ndarray, enc_len: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Mirror ``MultiTemporalDataset_TestMetrics_paddingDec`` padding."""
    data_len = states.shape[0]
    dec_len = seq_len - enc_len
    dec_available = data_len - enc_len + 1
    enc = states[:enc_len]

    if dec_available < dec_len:
        pad_len = dec_len - dec_available
        dec = states[enc_len - 1 :]
        tgt = states[enc_len:]
        dec = np.concatenate([dec, np.zeros((pad_len, 7), dtype=states.dtype)], axis=0)
        tgt = np.concatenate([tgt, np.zeros((pad_len + 1, 7), dtype=states.dtype)], axis=0)
    else:
        dec = states[enc_len - 1 : seq_len - 1]
        tgt = states[enc_len:]

    return enc, dec, tgt


@torch.no_grad()
def _transformer_hidden_and_posteriors_batch(
    model: torch.nn.Module,
    enc_batch: np.ndarray,
    dec_batch: np.ndarray,
    tgt_batch: np.ndarray,
    max_seq_len: int,
    d_model: int,
    prediction_day: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched (posterior_seq, embedding_seq) per sample."""
    enc_t = torch.tensor(enc_batch, dtype=torch.float32)
    dec_t = torch.tensor(dec_batch, dtype=torch.float32)
    tgt_t = torch.tensor(tgt_batch, dtype=torch.float32)
    data = (enc_t, dec_t, tgt_t)

    output_3days_numpy, _, enc_numpy = metrics_plots.obtain_output_NDays_perbatch_skewed(
        data, model, max_seq_len, d_model
    )
    if prediction_day == 0:
        dec_post = np.expand_dims(output_3days_numpy[:, 0, :], axis=1)
    else:
        dec_post = output_3days_numpy[:, : prediction_day + 1, :]
    posterior_seqs = np.concatenate((enc_numpy, dec_post), axis=1)

    batch_size = enc_t.size(0)
    x = model.input_embedding(enc_t)
    pos_embed = transformers.positional_encoding(max_seq_len, d_model, batch_size).to(
        device=x.device, dtype=x.dtype
    )
    enc_hidden = model.encoder((x + pos_embed[:, : enc_t.size(1), :]).transpose(0, 1)).transpose(0, 1)

    dec_emb = model.input_embedding(dec_t)
    dec_emb = dec_emb + pos_embed[:, enc_t.size(1) : enc_t.size(1) + dec_t.size(1), :]
    tgt_mask = torch.triu(
        torch.ones((dec_t.size(1), dec_t.size(1)), device=dec_t.device) * float("-inf"),
        diagonal=1,
    )
    dec_hidden = model.decoder(
        dec_emb.transpose(0, 1), enc_hidden.transpose(0, 1), tgt_mask=tgt_mask
    ).transpose(0, 1)

    if prediction_day == 0:
        dec_emb_seq = dec_hidden[:, :1, :]
    else:
        dec_emb_seq = dec_hidden[:, : prediction_day + 1, :]
    embedding_seqs = torch.cat((enc_hidden, dec_emb_seq), dim=1).cpu().numpy()

    return posterior_seqs, embedding_seqs


def _last_n_days(matrix: np.ndarray, n_prev: int) -> np.ndarray:
    if matrix.shape[0] < n_prev:
        raise ValueError(f"need at least {n_prev} timesteps, got {matrix.shape[0]}")
    return matrix[-n_prev:, :]


def _posterior_column_names(n_prev: int) -> list[str]:
    cols: list[str] = []
    for d in range(n_prev):
        for s in range(7):
            cols.append(f"p_d{d}_s{s}")
    return cols


def _embedding_column_names(n_prev: int, d_model: int) -> list[str]:
    cols: list[str] = []
    for d in range(n_prev):
        for j in range(d_model):
            cols.append(f"e_d{d}_{j}")
    return cols


def _resolve_input_dataset(cfg: RunConfig, task: ClassificationTask, input_csv: str | None) -> Path:
    if input_csv:
        p = Path(input_csv)
        if not p.is_file():
            p = cfg.data_dir / input_csv
        if not p.is_file():
            raise FileNotFoundError(f"feature input dataset not found: {input_csv}")
        return p
    return prepare_classification_dataset(cfg, task)


def export_emotion_features(
    cfg: RunConfig,
    task: ClassificationTask,
    *,
    formats: tuple[str, ...],
    input_csv: str | None = None,
) -> FeatureExportResult:
    """One row per registered emotion: last N days × 7 posteriors and/or N × d_model embeddings."""
    unknown = set(formats) - FEATURE_FORMATS
    if unknown:
        raise ValueError(f"unknown feature formats {unknown}; use posteriors, embeddings")

    dataset_path = _resolve_input_dataset(cfg, task, input_csv)
    model, max_seq_len, d_model = _load_transformer(cfg)

    window_size = cfg.posterior_window_class or task.default_window
    n_prev = cfg.classification_n_prev_days
    enc_len = cfg.transformer_enc_len
    seq_len = cfg.transformer_seq_len
    target_col = task.target_col if task.target_col in pd.read_csv(dataset_path, nrows=0).columns else "valence"

    df = pd.read_csv(dataset_path)
    if "id" not in df.columns:
        raise ValueError(f"{dataset_path} must contain column 'id'")
    if "date" not in df.columns:
        raise ValueError(f"{dataset_path} must contain column 'date'")
    for col in STATE_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"{dataset_path} missing state column {col}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.sort_values(["id", "date"]).reset_index(drop=True)

    rows_meta: list[dict] = []
    window_enc: list[np.ndarray] = []
    window_dec: list[np.ndarray] = []
    window_tgt: list[np.ndarray] = []
    targets: list[int] = []
    batch_size = 32

    for user_id, user_df in df.groupby("id", sort=False):
        user_df = user_df.reset_index(drop=True)
        for end_idx in range(len(user_df)):
            raw_y = user_df.iloc[end_idx][target_col]
            if pd.isna(raw_y) or float(raw_y) < 0:
                continue
            y, valid = task.transform_labels(np.array([raw_y]))
            if not valid[0]:
                continue

            start_idx = end_idx - window_size + 1
            if start_idx < 0:
                continue
            window = user_df.iloc[start_idx : end_idx + 1]
            if len(window) < window_size:
                continue

            states = window[STATE_COLUMNS].to_numpy(dtype=np.float32)
            enc, dec, tgt = _pad_decoder_tensors(states, enc_len, seq_len)
            rows_meta.append(
                {
                    "user_id": user_id,
                    "date": user_df.iloc[end_idx]["date"],
                    "target": int(y[0]),
                }
            )
            window_enc.append(enc)
            window_dec.append(dec)
            window_tgt.append(tgt)
            targets.append(int(y[0]))

    if not rows_meta:
        raise ValueError(f"No valid emotion rows found in {dataset_path} for task '{task.name}'")

    posterior_blocks: list[np.ndarray] = []
    embedding_blocks: list[np.ndarray] = []
    n_samples = len(rows_meta)
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        enc_b = np.stack(window_enc[start:end], axis=0)
        dec_b = np.stack(window_dec[start:end], axis=0)
        tgt_b = np.stack(window_tgt[start:end], axis=0)
        post_seqs, emb_seqs = _transformer_hidden_and_posteriors_batch(
            model,
            enc_b,
            dec_b,
            tgt_b,
            max_seq_len,
            d_model,
            cfg.classification_prediction_day,
        )
        for i in range(end - start):
            if POSTERIOR_FMT in formats:
                posterior_blocks.append(_last_n_days(post_seqs[i], n_prev))
            if EMBEDDING_FMT in formats:
                embedding_blocks.append(_last_n_days(emb_seqs[i], n_prev))
        if (start // batch_size) % 20 == 0:
            print(f"[8_features] processed {end}/{n_samples} windows")

    out_dir = cfg.feature_export_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_df = pd.DataFrame(rows_meta)
    posteriors_path: Path | None = None
    embeddings_path: Path | None = None

    if POSTERIOR_FMT in formats:
        post_arr = np.stack(posterior_blocks, axis=0)
        flat = post_arr.reshape(len(rows_meta), n_prev * 7)
        post_df = pd.concat(
            [meta_df, pd.DataFrame(flat, columns=_posterior_column_names(n_prev))],
            axis=1,
        )
        posteriors_path = cfg.feature_db_path(task.name, POSTERIOR_FMT)
        post_df.to_csv(posteriors_path, index=False)
        print(f"[8_features] posteriors {post_arr.shape} -> {posteriors_path}")

    if EMBEDDING_FMT in formats:
        emb_arr = np.stack(embedding_blocks, axis=0)
        flat = emb_arr.reshape(len(rows_meta), n_prev * d_model)
        emb_df = pd.concat(
            [meta_df, pd.DataFrame(flat, columns=_embedding_column_names(n_prev, d_model))],
            axis=1,
        )
        embeddings_path = cfg.feature_db_path(task.name, EMBEDDING_FMT)
        emb_df.to_csv(embeddings_path, index=False)
        print(f"[8_features] embeddings {emb_arr.shape} -> {embeddings_path}")

    npz_path = cfg.feature_db_npz_path(task.name)
    npz_payload: dict[str, np.ndarray] = {
        "user_id": meta_df["user_id"].to_numpy(),
        "date": meta_df["date"].astype(str).to_numpy(),
        "target": np.asarray(targets, dtype=np.int64),
    }
    if POSTERIOR_FMT in formats:
        npz_payload["posteriors_7x7"] = np.stack(posterior_blocks, axis=0)
    if EMBEDDING_FMT in formats:
        npz_payload["embeddings_7xd"] = np.stack(embedding_blocks, axis=0)
    np.savez_compressed(npz_path, **npz_payload)
    print(f"[8_features] npz -> {npz_path} ({len(rows_meta)} samples)")

    return FeatureExportResult(
        task=task.name,
        n_samples=len(rows_meta),
        posteriors_path=posteriors_path,
        embeddings_path=embeddings_path,
        npz_path=npz_path,
    )
