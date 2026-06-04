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
    assignments_csv: str
    user_col: str = "user"
    date_col: str = "date_time"
    valence_col: str = "emotions_valence_pred"
    posterior_window: int = 31
    n_hmm_states: int = 7
    max_users: int | None = None
    data_dir: Path = field(default_factory=lambda: Path(setup_paths.project_path("data", "daily_sum")))
    posteriors_dir: Path = field(
        default_factory=lambda: Path(setup_paths.project_path("data", "sequences_posteriors"))
    )
    models_dir: Path = field(default_factory=lambda: Path(setup_paths.project_path("HMM", "models")))

    def standardized_path(self) -> Path:
        return self.data_dir / f"daily_summary_standardized_{self.stamp}.csv"

    def hmm_model_path(self) -> Path:
        return self.models_dir / f"hmm_7_states_{self.stamp}.p"

    def split_path(self, role: str) -> Path:
        return self.data_dir / split_filename(role, self.stamp)

    def impute_stem(self, role: str) -> str:
        return split_basename(role, self.stamp)

    def imputed_probs_path(self, role: str) -> Path:
        return self.data_dir / f"{self.impute_stem(role)}_imp_probs_fechasseguidas.csv"

    def imputed_normalized_path(self, role: str) -> Path:
        return self.data_dir / f"{self.impute_stem(role)}_imp_normalizedprobs_log_fechasseguidas.csv"

    def posterior_path(self, role: str) -> Path:
        stem = f"{self.impute_stem(role)}_imp_normalizedprobs_log_fechasseguidas"
        name = f"posterior_log_dates_{self.posterior_window}prev_{stem}_{self.valence_col}.csv"
        return self.posteriors_dir / name

    def posterior_discarded_path(self, role: str) -> Path:
        return Path(str(self.posterior_path(role)).replace(".csv", "_DESCARTADAS.csv"))

    def assignments_path(self) -> Path:
        p = Path(self.assignments_csv)
        return p if p.is_file() else self.data_dir / self.assignments_csv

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
            rows.append((f"5 posterior ({role})", self.posterior_path(role)))
            rows.append((f"5 discarded ({role})", self.posterior_discarded_path(role)))
        return rows
