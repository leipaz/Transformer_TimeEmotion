"""Event-table driven feature export (one row per labelled event in data/daily_sum/tasks/)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TaskEventSpec:
    name: str
    events_csv: str | None
    user_split_flag: str | None
    label_columns: tuple[str, ...]
    date_col: str = "date_time"
    user_col: str = "user"
    # merge several event files (e.g. emotion inter + intra)
    extra_events: tuple[tuple[str, str | None], ...] = ()


EVENT_SPECS: dict[str, TaskEventSpec] = {
    "emotion_inter": TaskEventSpec(
        name="emotion_inter",
        events_csv="emotion_inter_split.csv",
        user_split_flag="emotion_inter",
        label_columns=("service", "emotions_valence_pred", "train", "eval", "test"),
    ),
    "emotion_intra": TaskEventSpec(
        name="emotion_intra",
        events_csv="emotion_intra_split.csv",
        user_split_flag="emotion_intra",
        label_columns=("service", "emotions_valence_pred", "train", "eval", "test"),
    ),
    "emotion_all": TaskEventSpec(
        name="emotion_all",
        events_csv=None,
        user_split_flag=None,
        label_columns=("service", "emotions_valence_pred", "train", "eval", "test"),
        extra_events=(
            ("emotion_inter_split.csv", "emotion_inter"),
            ("emotion_intra_split.csv", "emotion_intra"),
        ),
    ),
    "phq9": TaskEventSpec(
        name="phq9",
        events_csv="phq9_split.csv",
        user_split_flag="phq9",
        label_columns=(
            "service",
            "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9",
            "depression", "train", "eval", "test",
        ),
    ),
    "whodas": TaskEventSpec(
        name="whodas",
        events_csv="whodas_split.csv",
        user_split_flag="whodas",
        label_columns=(
            "service",
            "score_cognition", "score_mobility", "score_self_care",
            "score_getting_along", "score_household", "score_life_activities",
            "score_participation", "score_total", "disability",
            "train", "eval", "test",
        ),
    ),
    "suicide": TaskEventSpec(
        name="suicide",
        events_csv="data_suicide.csv",
        user_split_flag="suicide",
        date_col="date",
        label_columns=("attempt", "emergency", "hospital", "ideation", "self_harm"),
    ),
}


def get_event_spec(name: str) -> TaskEventSpec:
    key = name.strip().lower()
    if key not in EVENT_SPECS:
        known = ", ".join(sorted(EVENT_SPECS))
        raise ValueError(f"Unknown event task '{name}'. Choose one of: {known}")
    return EVENT_SPECS[key]


def is_event_task(name: str) -> bool:
    return name.strip().lower() in EVENT_SPECS
