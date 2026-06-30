"""Export posteriors/embeddings for each row in tasks/*.csv event tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.classification_lib import _load_transformer
from pipeline.common import STATE_COLUMNS, RunConfig
from pipeline.feature_export_lib import (
    EMBEDDING_FMT,
    POSTERIOR_FMT,
    FeatureExportResult,
    _embedding_column_names,
    _last_n_days,
    _pad_decoder_tensors,
    _posterior_column_names,
    _transformer_hidden_and_posteriors_batch,
)
from pipeline.task_event_specs import TaskEventSpec
from pipeline.user_splits import user_ids_with_flag


def _tasks_dir(cfg: RunConfig) -> Path:
    return cfg.data_dir / "tasks"


def _load_one_events_table(
    cfg: RunConfig,
    spec: TaskEventSpec,
    *,
    events_csv: str,
    user_split_flag: str | None,
) -> pd.DataFrame:
    path = _tasks_dir(cfg) / events_csv
    if not path.is_file():
        raise FileNotFoundError(f"Events table not found: {path}")

    df = pd.read_csv(path)
    uid = spec.user_col if spec.user_col in df.columns else "user"
    dcol = spec.date_col if spec.date_col in df.columns else "date_time"
    if uid not in df.columns:
        raise ValueError(f"{path} missing user column")
    if dcol not in df.columns:
        raise ValueError(f"{path} missing date column ({dcol})")

    out = df.rename(columns={uid: "user", dcol: "date"}).copy()
    out["user"] = pd.to_numeric(out["user"], errors="coerce")
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["user", "date"])

    if user_split_flag:
        allowed = user_ids_with_flag(user_split_flag, data_dir=cfg.data_dir)
        before = len(out)
        out = out[out["user"].isin(allowed)]
        print(
            f"[8_events] {events_csv} ∩ {user_split_flag}=1: "
            f"{out['user'].nunique()} users, {len(out)}/{before} events"
        )
    return out


def load_events_table(cfg: RunConfig, spec: TaskEventSpec) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    if spec.events_csv:
        parts.append(
            _load_one_events_table(
                cfg, spec, events_csv=spec.events_csv, user_split_flag=spec.user_split_flag
            )
        )
    for events_csv, user_split_flag in spec.extra_events:
        parts.append(
            _load_one_events_table(cfg, spec, events_csv=events_csv, user_split_flag=user_split_flag)
        )
    if not parts:
        raise ValueError(f"TaskEventSpec '{spec.name}' has no events tables configured")

    events = parts[0] if len(parts) == 1 else pd.concat(parts, ignore_index=True)
    if len(parts) > 1:
        events = events.drop_duplicates(subset=["user", "date"], keep="first")
        print(f"[8_events] {spec.name}: {len(events)} unique user-date events")
    return events


def _load_class_timelines(cfg: RunConfig) -> dict[float, pd.DataFrame]:
    path = cfg.imputed_normalized_path("class")
    if not path.is_file():
        raise FileNotFoundError(f"Run step 4 first; missing {path}")

    df = pd.read_csv(path)
    if "id" not in df.columns:
        raise ValueError(f"{path} must contain column 'id'")
    for col in STATE_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"{path} missing {col}")

    df = df.rename(columns={"id": "user"})
    df["user"] = pd.to_numeric(df["user"], errors="coerce")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["user", "date"])

    timelines: dict[float, pd.DataFrame] = {}
    for user_id, grp in df.groupby("user", sort=False):
        timelines[float(user_id)] = grp.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    print(f"[8_events] class timelines: {len(timelines)} users from {path.name}")
    return timelines


def _states_for_event(
    timelines: dict[float, pd.DataFrame],
    user: float,
    event_date: pd.Timestamp,
    window_size: int,
) -> np.ndarray | None:
    user_df = timelines.get(float(user))
    if user_df is None:
        return None
    date_range = pd.date_range(end=event_date.normalize(), periods=window_size, freq="D")
    prior = user_df[user_df["date"].isin(date_range)].sort_values("date")
    if len(prior) != window_size:
        return None
    return prior[STATE_COLUMNS].to_numpy(dtype=np.float32)


def export_task_events(
    cfg: RunConfig,
    spec: TaskEventSpec,
    *,
    formats: tuple[str, ...],
) -> FeatureExportResult:
    """One export row per event in tasks/ CSV, with 7-day posteriors and/or embeddings."""
    events = load_events_table(cfg, spec)
    timelines = _load_class_timelines(cfg)
    model, max_seq_len, d_model = _load_transformer(cfg)

    window_size = cfg.posterior_window_class or 31
    n_prev = cfg.classification_n_prev_days
    enc_len = cfg.transformer_enc_len
    seq_len = cfg.transformer_seq_len
    batch_size = 32

    label_cols = [c for c in spec.label_columns if c in events.columns]
    missing_labels = set(spec.label_columns) - set(label_cols)
    if missing_labels:
        print(f"[8_events] warning: {spec.name} missing label columns {sorted(missing_labels)}")

    rows_meta: list[dict] = []
    window_enc: list[np.ndarray] = []
    window_dec: list[np.ndarray] = []
    window_tgt: list[np.ndarray] = []
    skipped = 0

    for row in events.itertuples(index=False):
        user = float(row.user)
        event_date = pd.Timestamp(row.date)
        states = _states_for_event(timelines, user, event_date, window_size)
        if states is None:
            skipped += 1
            continue

        enc, dec, tgt = _pad_decoder_tensors(states, enc_len, seq_len)
        meta: dict = {"user": user, "date": event_date}
        for col in label_cols:
            meta[col] = getattr(row, col)
        rows_meta.append(meta)
        window_enc.append(enc)
        window_dec.append(dec)
        window_tgt.append(tgt)

    if not rows_meta:
        raise ValueError(
            f"No events with a complete {window_size}-day posterior window for task '{spec.name}' "
            f"(skipped {skipped}/{len(events)})"
        )
    print(f"[8_events] {spec.name}: {len(rows_meta)} events with windows ({skipped} skipped)")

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
        if (start // batch_size) % 50 == 0:
            print(f"[8_events] {spec.name}: processed {end}/{n_samples}")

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
        posteriors_path = cfg.feature_db_path(spec.name, POSTERIOR_FMT)
        post_df.to_csv(posteriors_path, index=False)
        print(f"[8_events] posteriors {post_arr.shape} -> {posteriors_path}")

    if EMBEDDING_FMT in formats:
        emb_arr = np.stack(embedding_blocks, axis=0)
        flat = emb_arr.reshape(len(rows_meta), n_prev * d_model)
        emb_df = pd.concat(
            [meta_df, pd.DataFrame(flat, columns=_embedding_column_names(n_prev, d_model))],
            axis=1,
        )
        embeddings_path = cfg.feature_db_path(spec.name, EMBEDDING_FMT)
        emb_df.to_csv(embeddings_path, index=False)
        print(f"[8_events] embeddings {emb_arr.shape} -> {embeddings_path}")

    npz_path = cfg.feature_db_npz_path(spec.name)
    npz_payload: dict[str, np.ndarray] = {
        "user": meta_df["user"].to_numpy(),
        "date": meta_df["date"].astype(str).to_numpy(),
    }
    for col in label_cols:
        npz_payload[col] = meta_df[col].to_numpy()
    if POSTERIOR_FMT in formats:
        npz_payload["posteriors_7x7"] = np.stack(posterior_blocks, axis=0)
    if EMBEDDING_FMT in formats:
        npz_payload["embeddings_7xd"] = np.stack(embedding_blocks, axis=0)
    np.savez_compressed(npz_path, **npz_payload)
    print(f"[8_events] npz -> {npz_path}")

    return FeatureExportResult(
        task=spec.name,
        n_samples=len(rows_meta),
        posteriors_path=posteriors_path,
        embeddings_path=embeddings_path,
        npz_path=npz_path,
    )
