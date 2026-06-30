"""Shared config and paths for the numbered pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import setup_paths

DATA_COLUMNS = [
    "steps_steps_total",
    "location_distance",
    "sleep_duration",
    "app_usage_total",
    "location_time_home",
    "location_clusters_count",
    "practiced_sport",
]
GAUSS_COLUMNS = DATA_COLUMNS[:-1]
CAT_COLUMNS = ["practiced_sport", "emotions_valence_pred"]
TIME_FEATURES = ["sleep_duration", "app_usage_total", "location_time_home"]
# Numeric features to scale (same set as GAUSS_COLUMNS; do not append location_clusters_count twice)
COLUMNS_TO_STANDARDIZE = list(GAUSS_COLUMNS)
STATE_COLUMNS = [f"p(s_{i}|x_t)" for i in range(7)]

PHASES = frozenset({"hmm", "trans", "class"})


def split_basename(role: str, stamp: str) -> str:
    """e.g. daily_train_trans_standardized_sim01"""
    return f"daily_train_{role}_standardized_{stamp}"


def split_filename(role: str, stamp: str) -> str:
    return f"{split_basename(role, stamp)}.csv"


@dataclass
class RunConfig:
    """One experiment run; ``stamp`` appears in every generated artifact name."""

    stamp: str
    raw_csvs: list[str]
    assignments_csv: str = ""
    user_splits_csv: str = ""
    user_col: str = "user"
    date_col: str = "date_time"
    valence_col: str = "emotions_valence_pred"
    # Posterior lookback per downstream task (trans = transformer 30+20 → 50 days)
    posterior_window_trans: int = 50
    posterior_window_class: int | None = None  # classification: set when that task is defined
    n_hmm_states: int = 7
    max_users: int | None = None
    pretrained_hmm_relpath: str = "HMM/models/hmm_7_states_valence_train_complete.p"
    use_pretrained_hmm: bool = False
    log_training: bool = False
    min_hmm_train_obs: int = 100
    # Transformer 30+20: 30-day encoder, 20-day decoder (hidden states), one-step-ahead targets
    transformer_enc_len: int = 30
    transformer_dec_len: int = 20
    transformer_batch_size: int = 16
    transformer_epochs: int = 50
    transformer_lr: float = 0.001
    transformer_patience: int = 5
    # Classification (step 7): N-day posterior windows on class split
    classification_target_col: str | None = None
    classification_n_prev_days: int = 7
    classification_train_split: float = 0.8
    classification_prediction_day: int = 0
    feature_targets_csv: str = ""  # step 8: optional user+date+target from external DB
    models_root: str = ""  # e.g. models/pvqvae → hmm/, transformer/, classification/ under it
    data_dir: Path = field(default_factory=lambda: Path(setup_paths.project_path("data", "daily_sum")))
    logs_dir: Path = field(default_factory=lambda: Path(setup_paths.project_path("logs")))
    posteriors_dir: Path = field(
        default_factory=lambda: Path(setup_paths.project_path("data", "sequences_posteriors"))
    )
    models_dir: Path = field(default_factory=lambda: Path(setup_paths.project_path("HMM", "models")))
    transformer_models_dir: Path = field(
        default_factory=lambda: Path(setup_paths.project_path("Transformer_timeseries", "models"))
    )
    classification_models_dir: Path = field(
        default_factory=lambda: Path(setup_paths.project_path("classification", "models"))
    )
    train_val_sets_dir: Path = field(
        default_factory=lambda: Path(setup_paths.project_path("data", "train_val_sets"))
    )

    @property
    def transformer_seq_len(self) -> int:
        return self.transformer_enc_len + self.transformer_dec_len

    def models_base_dir(self) -> Path | None:
        if not self.models_root:
            return None
        return Path(setup_paths.project_path(self.models_root))

    def posterior_window_for(self, role: str) -> int:
        if role == "trans":
            return self.posterior_window_trans
        if role == "class":
            if self.posterior_window_class is None:
                raise ValueError(
                    "class posteriors are disabled (posterior_window_class is None). "
                    "Set --posterior-window-class when the classification task is defined."
                )
            return self.posterior_window_class
        raise ValueError(f"posterior windows not defined for role '{role}'")

    def standardized_path(self) -> Path:
        return self.data_dir / f"daily_summary_standardized_{self.stamp}.csv"

    def hmm_model_path(self) -> Path:
        if base := self.models_base_dir():
            return base / "hmm" / f"hmm_7_states_{self.stamp}.p"
        return self.models_dir / f"hmm_7_states_{self.stamp}.p"

    def split_path(self, role: str) -> Path:
        return self.data_dir / split_filename(role, self.stamp)

    def impute_stem(self, role: str) -> str:
        return split_basename(role, self.stamp)

    def imputed_probs_path(self, role: str) -> Path:
        return self.data_dir / f"{self.impute_stem(role)}_imp_probs_fechasseguidas.csv"

    def imputed_normalized_path(self, role: str) -> Path:
        return self.data_dir / f"{self.impute_stem(role)}_imp_normalizedprobs_log_fechasseguidas.csv"

    def classification_target(self) -> str:
        return self.classification_target_col or self.valence_col

    def posterior_path(self, role: str, target_col: str | None = None) -> Path:
        window = self.posterior_window_for(role)
        if target_col is not None:
            col = target_col
        elif role == "trans":
            col = self.valence_col
        else:
            col = self.classification_target()
        stem = f"{self.impute_stem(role)}_imp_normalizedprobs_log_fechasseguidas"
        name = f"posterior_log_dates_{window}prev_{stem}_{col}.csv"
        return self.posteriors_dir / name

    def posterior_discarded_path(self, role: str, target_col: str | None = None) -> Path:
        return Path(str(self.posterior_path(role, target_col=target_col)).replace(".csv", "_DESCARTADAS.csv"))

    def classification_dataset_path(
        self, target_col: str | None = None, *, task_name: str | None = None
    ) -> Path:
        if self.posterior_window_class is None:
            raise ValueError("posterior_window_class must be set for classification")
        window = self.posterior_window_class
        col = target_col or self.classification_target()
        stem = f"{self.impute_stem('class')}_imp_normalizedprobs_log_fechasseguidas"
        task_suffix = f"_{task_name}" if task_name else ""
        name = f"posterior_log_dates_{window}prev_{stem}_{col}_PaddedValences{task_suffix}.csv"
        return self.posteriors_dir / name

    def classification_xy_path(self, task: str, xy: str, split: str) -> Path:
        """e.g. sim01_emotion_X_train.npy"""
        return self.train_val_sets_dir / f"{self.stamp}_{task}_{xy}_{split}.npy"

    def classifier_model_path(self, task: str, classifier: str) -> Path:
        window = self.posterior_window_class or 31
        n_prev = self.classification_n_prev_days
        name = f"{classifier}_{task}_{window}prev_{n_prev}ahead_{self.stamp}.pkl"
        if base := self.models_base_dir():
            return base / "classification" / name
        return self.classification_models_dir / name

    def assignments_path(self) -> Path:
        p = Path(self.assignments_csv)
        return p if p.is_file() else self.data_dir / self.assignments_csv

    def user_splits_path(self) -> Path:
        from pipeline.user_splits import resolve_user_splits_path

        return resolve_user_splits_path(
            self.user_splits_csv or None,
            data_dir=self.data_dir,
        )

    def hmm_log_dir(self) -> Path:
        return self.logs_dir / self.stamp / "hmm"

    def transformer_log_dir(self) -> Path:
        return self.logs_dir / self.stamp / "transformer"

    def transformer_dataset_path(self) -> Path:
        window = self.posterior_window_trans
        stem = f"{self.impute_stem('trans')}_imp_normalizedprobs_log_fechasseguidas"
        name = (
            f"posterior_log_dates_{window}prev_{stem}_"
            f"{self.valence_col}_PaddedValences.csv"
        )
        return self.posteriors_dir / name

    def transformer_model_path(self) -> Path:
        name = f"transformer_30_20_hidden_{self.stamp}.pt"
        if base := self.models_base_dir():
            return base / "transformer" / name
        return self.transformer_models_dir / name

    def transformer_checkpoint_dir(self) -> Path:
        if base := self.models_base_dir():
            return base / "transformer" / "checkpoints" / self.stamp
        return self.transformer_models_dir / "checkpoints" / self.stamp

    def feature_export_dir(self) -> Path:
        return Path(setup_paths.project_path("data", "features_export", self.stamp))

    def feature_db_path(self, task: str, fmt: str) -> Path:
        n_prev = self.classification_n_prev_days
        return self.feature_export_dir() / f"{task}_{fmt}_{n_prev}prev_{self.stamp}.csv"

    def feature_db_npz_path(self, task: str) -> Path:
        n_prev = self.classification_n_prev_days
        return self.feature_export_dir() / f"{task}_features_{n_prev}prev_{self.stamp}.npz"

    def artifact_table(self) -> list[tuple[str, Path]]:
        """All generated paths for this stamp (for docs / dry-run checks)."""
        rows: list[tuple[str, Path]] = [
            ("1 standardized", self.standardized_path()),
            ("2 split hmm", self.split_path("hmm")),
            ("2 split trans", self.split_path("trans")),
            ("2 split class", self.split_path("class")),
            ("3 HMM model", self.hmm_model_path()),
        ]
        for role in ("trans", "class"):
            rows.append((f"4 impute probs ({role})", self.imputed_probs_path(role)))
            rows.append((f"4 impute norm ({role})", self.imputed_normalized_path(role)))
        rows.append((f"5 posterior (trans, w={self.posterior_window_trans})", self.posterior_path("trans")))
        rows.append(("5 discarded (trans)", self.posterior_discarded_path("trans")))
        if self.posterior_window_class is not None:
            w = self.posterior_window_class
            rows.append((f"5 posterior (class, w={w})", self.posterior_path("class")))
            rows.append(("5 discarded (class)", self.posterior_discarded_path("class")))
        rows.append(("6 transformer dataset", self.transformer_dataset_path()))
        rows.append(("6 transformer model", self.transformer_model_path()))
        return rows
