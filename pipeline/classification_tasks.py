"""Classification task definitions (emotion, PHQ9, ...)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ClassificationTask:
    name: str
    target_col: str
    default_window: int = 31
    binary_threshold: float | None = None  # e.g. PHQ9 > 10
    user_split_flag: str | None = None  # filter user_splits.csv column (emotion_inter, ...)
    # Step 8: if False, export every valid window; join target later via --feature-targets-csv
    require_target_in_export: bool = True

    def transform_labels(self, y):
        import numpy as np

        y = np.asarray(y, dtype=float)
        valid = y >= 0
        if self.binary_threshold is not None:
            labels = (y > self.binary_threshold).astype(int)
        else:
            labels = y.astype(int)
        return labels, valid


TASKS: dict[str, ClassificationTask] = {
    "emotion": ClassificationTask(
        name="emotion",
        target_col="emotions_valence_pred",
        default_window=31,
    ),
    "emotion_inter": ClassificationTask(
        name="emotion_inter",
        target_col="emotions_valence_pred",
        default_window=31,
        user_split_flag="emotion_inter",
    ),
    "emotion_intra": ClassificationTask(
        name="emotion_intra",
        target_col="emotions_valence_pred",
        default_window=31,
        user_split_flag="emotion_intra",
    ),
    "phq9": ClassificationTask(
        name="phq9",
        target_col="score_phq9",
        default_window=31,
        binary_threshold=10.0,
    ),
    "phq9_users": ClassificationTask(
        name="phq9_users",
        target_col="score_phq9",
        default_window=31,
        user_split_flag="phq9",
        require_target_in_export=False,
    ),
    "whodas_users": ClassificationTask(
        name="whodas_users",
        target_col="score_whodas",
        default_window=31,
        user_split_flag="whodas",
        require_target_in_export=False,
    ),
    "suicide_users": ClassificationTask(
        name="suicide_users",
        target_col="suicide",
        default_window=31,
        user_split_flag="suicide",
        require_target_in_export=False,
    ),
}


def get_task(name: str) -> ClassificationTask:
    key = name.strip().lower()
    if key not in TASKS:
        known = ", ".join(sorted(TASKS))
        raise ValueError(f"Unknown task '{name}'. Choose one of: {known}")
    return TASKS[key]
