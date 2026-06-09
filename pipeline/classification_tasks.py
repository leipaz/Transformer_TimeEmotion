"""Classification task definitions (emotion, PHQ9, ...)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ClassificationTask:
    name: str
    target_col: str
    default_window: int = 31
    binary_threshold: float | None = None  # e.g. PHQ9 > 10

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
    "phq9": ClassificationTask(
        name="phq9",
        target_col="score_phq9",
        default_window=31,
        binary_threshold=10.0,
    ),
}


def get_task(name: str) -> ClassificationTask:
    key = name.strip().lower()
    if key not in TASKS:
        known = ", ".join(sorted(TASKS))
        raise ValueError(f"Unknown task '{name}'. Choose one of: {known}")
    return TASKS[key]
