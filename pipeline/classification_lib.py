"""Build classification datasets and train sklearn/xgb models."""

from __future__ import annotations

import importlib
import multiprocessing
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from classification.basic_functions import dataloaders, metrics_plots
from Transformer_timeseries.basic_functions import transformers
from pipeline.classification_tasks import ClassificationTask
from pipeline.common import DATA_COLUMNS, RunConfig, STATE_COLUMNS
from pipeline.user_splits import user_ids_with_flag


def _task_user_ids(cfg: RunConfig, task: ClassificationTask) -> set[float] | None:
    if not task.user_split_flag:
        return None
    return user_ids_with_flag(
        task.user_split_flag,
        cfg.user_splits_csv or None,
        data_dir=cfg.data_dir,
    )


def _filter_df_by_users(df: pd.DataFrame, user_ids: set[float] | None) -> pd.DataFrame:
    if user_ids is None:
        return df
    if "id" not in df.columns:
        raise ValueError("dataset must contain column 'id' for user filtering")
    filtered = df[df["id"].isin(user_ids)].copy()
    print(f"[classification] filtered to {len(user_ids)} users -> {filtered['id'].nunique()} in data, {len(filtered)} rows")
    return filtered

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
    "score_phq9": "score_phq9_missing",
}


_XGB_PARAM_GRID = {
    "max_depth": [3, 5, 7],
    "learning_rate": [0.1, 0.01, 0.001],
    "n_estimators": [100, 200, 300],
    "subsample": [0.8, 0.9, 1.0],
    "colsample_bytree": [0.8, 0.9, 1.0],
}


def _xgb_gridsearch_worker(x_path: str, y_path: str, out_path: str) -> None:
    """Fresh process: no PyTorch CUDA context, XGBoost on CPU only."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import joblib as _joblib
    import numpy as _np
    import xgboost as xgb
    from sklearn.model_selection import GridSearchCV

    X_train = _np.load(x_path)
    y_train = _np.load(y_path)
    clf = GridSearchCV(
        estimator=xgb.XGBClassifier(tree_method="hist", device="cpu", n_jobs=1),
        param_grid=_XGB_PARAM_GRID,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
    ).fit(X_train, y_train)
    _joblib.dump(clf, out_path)


def _fit_xgb_in_subprocess(X_train: np.ndarray, y_train: np.ndarray):
    """Isolate XGBoost from PyTorch GPU context (same-process fit crashes on CUDA)."""
    with tempfile.TemporaryDirectory(prefix="xgb_fit_") as tmp:
        tmp_path = Path(tmp)
        x_path = str(tmp_path / "X.npy")
        y_path = str(tmp_path / "y.npy")
        out_path = str(tmp_path / "clf.joblib")
        np.save(x_path, X_train)
        np.save(y_path, y_train)

        ctx = multiprocessing.get_context("spawn")
        proc = ctx.Process(
            target=_xgb_gridsearch_worker,
            args=(x_path, y_path, out_path),
        )
        proc.start()
        proc.join()
        if proc.exitcode != 0:
            raise RuntimeError(f"XGBoost training subprocess failed (exit {proc.exitcode})")
        return joblib.load(out_path)


@dataclass
class ClassifierTrainResult:
    task: str
    classifier: str
    model_path: Path
    report_train: str
    report_val: str


def ensure_class_posteriors(cfg: RunConfig, task: ClassificationTask) -> Path:
    cfg.classification_target_col = task.target_col
    if cfg.posterior_window_class is None:
        cfg.posterior_window_class = task.default_window

    posterior_path = cfg.posterior_path("class", target_col=task.target_col)
    if posterior_path.is_file():
        return posterior_path

    step5 = importlib.import_module("pipeline.5_generate_posteriors")
    return step5.generate_for_role(cfg, "class")


def prepare_classification_dataset(cfg: RunConfig, task: ClassificationTask) -> Path:
    """PaddedValences CSV for class split (posteriors + missing masks)."""
    ensure_class_posteriors(cfg, task)

    posterior_path = cfg.posterior_path("class", target_col=task.target_col)
    class_split = cfg.split_path("class")
    out_path = cfg.classification_dataset_path(target_col=task.target_col, task_name=task.name)

    if out_path.is_file():
        print(f"[classification] dataset exists: {out_path}")
        return out_path

    df_post = pd.read_csv(posterior_path)
    df_post["date"] = pd.to_datetime(df_post["date"], errors="coerce")
    df_post = _filter_df_by_users(df_post, _task_user_ids(cfg, task))

    df_std = pd.read_csv(class_split)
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

    question = task.target_col
    if question in df_post.columns:
        df_post[question] = df_post[question].fillna(-1)

    merged = df_post.merge(df_masks, on=["id", "date"], how="left")
    keep_cols = (
        ["date", "id", "id_group"]
        + STATE_COLUMNS
        + ["valence"]
        + DATA_COLUMNS
        + ([question] if question in merged.columns else [])
        + mask_cols
    )
    merged = merged.reindex(columns=keep_cols)
    merged["date_time_count"] = merged.groupby("id_group").cumcount()

    cfg.posteriors_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False)
    print(f"[classification] wrote dataset {out_path} ({len(merged)} rows)")
    return out_path


def _load_transformer(cfg: RunConfig) -> tuple[nn.Module, int, int]:
    model_path = cfg.transformer_model_path()
    if not model_path.is_file():
        raise FileNotFoundError(f"Transformer not found: {model_path}. Run step 6 first.")

    input_dim = output_dim = 7
    d_model = 32
    nhead = 4
    num_layers = 3
    dim_feedforward = 128
    dropout = 0.3
    max_seq_len = cfg.transformer_seq_len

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
    try:
        state = torch.load(model_path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model, max_seq_len, d_model


def build_feature_matrix(
    cfg: RunConfig,
    task: ClassificationTask,
    dataset_path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Run transformer on posterior windows; return flat X and labels y."""
    model, max_seq_len, d_model = _load_transformer(cfg)

    seq_len = cfg.posterior_window_class or task.default_window
    enc_len = cfg.transformer_enc_len
    sequence_length = cfg.transformer_seq_len
    batch_size = 16

    groups_train, groups_val = dataloaders.Create_train_val_groups(
        str(dataset_path), seq_len, split=1.0, target="valence"
    )
    _, dataloader_train, _, _ = dataloaders.create_dataloaders_TestMetrics_paddingDec(
        groups_train,
        groups_val,
        batch_size,
        sequence_length,
        enc_len,
        include_labels=True,
        shuffle=False,
    )

    X, y = metrics_plots.get_dataset_from_transformer_selectinglastDay(
        dataloader_train, model, max_seq_len, d_model, day=cfg.classification_prediction_day
    )
    X = np.reshape(X, (X.shape[0], X.shape[1] * X.shape[2]))

    labels, valid = task.transform_labels(y)
    X = X[valid]
    labels = labels[valid]
    if len(np.unique(labels)) < 2:
        raise ValueError(f"Task '{task.name}' needs >= 2 classes after filtering; got {np.unique(labels)}")
    return X, labels


def split_and_save_xy(
    cfg: RunConfig,
    task: ClassificationTask,
    X: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_prev = cfg.classification_n_prev_days
    X = X[:, -7 * n_prev :]

    split_ratio = cfg.classification_train_split
    sss = StratifiedShuffleSplit(n_splits=1, test_size=(1 - split_ratio), random_state=0)
    train_idx, val_idx = next(sss.split(X, y))
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    cfg.train_val_sets_dir.mkdir(parents=True, exist_ok=True)
    np.save(cfg.classification_xy_path(task.name, "X", "train"), X_train)
    np.save(cfg.classification_xy_path(task.name, "y", "train"), y_train)
    np.save(cfg.classification_xy_path(task.name, "X", "val"), X_val)
    np.save(cfg.classification_xy_path(task.name, "y", "val"), y_val)
    print(
        f"[classification] saved XY {task.name}: train={len(y_train)} val={len(y_val)} "
        f"features={X_train.shape[1]}"
    )
    return X_train, X_val, y_train, y_val


def _fit_classifier(name: str, X_train: np.ndarray, y_train: np.ndarray):
    name = name.lower()
    if name == "mlp":
        param_grid = {
            "hidden_layer_sizes": [(10, 10, 10), (10, 10), (20, 20)],
            "activation": ["tanh", "relu"],
            "learning_rate": ["constant", "adaptive", "invscaling"],
            "solver": ["adam", "sgd"],
            "alpha": [0.01, 0.001, 0.0001, 0.00001],
        }
        return GridSearchCV(
            MLPClassifier(random_state=42, max_iter=10000),
            param_grid,
            scoring="f1_weighted",
            n_jobs=-1,
        ).fit(X_train, y_train)

    if name == "rf":
        param_grid = {
            "n_estimators": [5, 10, 20, 50, 100],
            "max_depth": [None, 5, 10, 20],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [4, 5, 6, 10],
            "max_features": ["sqrt", "log2"],
            "class_weight": ["balanced"],
        }
        return GridSearchCV(
            RandomForestClassifier(random_state=42),
            param_grid,
            scoring="f1_weighted",
            cv=10,
            n_jobs=-1,
        ).fit(X_train, y_train)

    if name == "svc":
        param_grid = {
            "C": [0.1, 1, 10],
            "kernel": ["linear", "rbf"],
            "gamma": [0.001, 0.01, 0.1, 1],
        }
        return GridSearchCV(
            SVC(probability=True),
            param_grid,
            cv=5,
            scoring="accuracy",
            n_jobs=-1,
        ).fit(X_train, y_train)

    if name == "xgb":
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return _fit_xgb_in_subprocess(X_train, y_train)

    raise ValueError(f"Unknown classifier '{name}'. Use: mlp, rf, svc, xgb")


def train_classifier(
    cfg: RunConfig,
    task: ClassificationTask,
    classifier: str,
    X_train: np.ndarray,
    X_val: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
) -> ClassifierTrainResult:
    clf = _fit_classifier(classifier, X_train, y_train)
    y_pred_tr = clf.predict(X_train)
    y_pred_val = clf.predict(X_val)

    report_tr = classification_report(y_train, y_pred_tr, zero_division=0)
    report_val = classification_report(y_val, y_pred_val, zero_division=0)
    print(f"\n=== {task.name} / {classifier} TRAIN ===\n{report_tr}")
    print(f"=== {task.name} / {classifier} VAL ===\n{report_val}")

    out_path = cfg.classifier_model_path(task.name, classifier)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf.best_estimator_, out_path)
    print(f"[classification] saved {out_path}")
    return ClassifierTrainResult(
        task=task.name,
        classifier=classifier,
        model_path=out_path,
        report_train=report_tr,
        report_val=report_val,
    )
