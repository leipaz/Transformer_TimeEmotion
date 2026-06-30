"""Map ``metadata/proyect_vqvae/user_splits.csv`` to pipeline phases (hmm / trans / class)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import setup_paths
from pipeline.common import PHASES, split_filename

DEFAULT_USER_SPLITS = "metadata/proyect_vqvae/user_splits.csv"
USER_COL = "user"
CLASS_FLAG_COLUMNS = ("emotion_inter", "emotion_intra", "suicide", "phq9", "whodas")
ROLE_COLUMNS = ("hmm", "transformer", *CLASS_FLAG_COLUMNS)


def resolve_user_splits_path(
    path: str | Path | None = None,
    *,
    data_dir: Path | None = None,
) -> Path:
    if path:
        p = Path(path)
        if p.is_file():
            return p
        if data_dir is not None and (data_dir / p).is_file():
            return data_dir / p
        project = Path(setup_paths.project_path(p))
        if project.is_file():
            return project
        raise FileNotFoundError(f"user_splits not found: {path}")
    if data_dir is not None and (data_dir / "user_splits.csv").is_file():
        return data_dir / "user_splits.csv"
    default = Path(setup_paths.project_path(DEFAULT_USER_SPLITS))
    if default.is_file():
        return default
    raise FileNotFoundError(
        "user_splits.csv not found. Pass --user-splits or place it under data/daily_sum/"
    )


def _normalize_flags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    missing = [c for c in ROLE_COLUMNS if c not in out.columns]
    if missing:
        raise ValueError(f"user_splits missing columns {missing}")
    for col in ROLE_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(int)
    if USER_COL not in out.columns:
        raise ValueError(f"user_splits must contain '{USER_COL}'")
    return out


def user_splits_to_assignments(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert flag columns to ``id`` + ``phase`` rows.

    - ``hmm=1`` → phase ``hmm``
    - ``transformer=1`` → phase ``trans``
    - any of emotion_inter, emotion_intra, suicide, phq9, whodas → phase ``class``
    """
    df = _normalize_flags(df)
    class_flag = df[list(CLASS_FLAG_COLUMNS)].max(axis=1) > 0

    rows: list[dict[str, object]] = []
    for uid, hmm, trans, cls in zip(df[USER_COL], df["hmm"], df["transformer"], class_flag):
        active: list[str] = []
        if hmm:
            active.append("hmm")
        if trans:
            active.append("trans")
        if cls:
            active.append("class")
        if len(active) > 1:
            raise ValueError(f"user {uid} has multiple phases: {active}")
        if len(active) == 1:
            rows.append({"id": uid, "phase": active[0]})

    assign = pd.DataFrame(rows)
    if assign.empty:
        raise ValueError("user_splits produced no phase assignments")
    bad = set(assign["phase"].unique()) - PHASES
    if bad:
        raise ValueError(f"invalid phases {bad}")
    return assign


def load_assignments_from_user_splits(
    path: str | Path | None = None,
    *,
    data_dir: Path | None = None,
) -> pd.DataFrame:
    return user_splits_to_assignments(
        pd.read_csv(resolve_user_splits_path(path, data_dir=data_dir))
    )


def training_user_ids(
    path: str | Path | None = None,
    *,
    data_dir: Path | None = None,
) -> set[float]:
    assign = load_assignments_from_user_splits(path, data_dir=data_dir)
    return set(assign["id"].dropna().astype(float))


def user_ids_with_flag(
    flag: str,
    path: str | Path | None = None,
    *,
    data_dir: Path | None = None,
) -> set[float]:
    """Users with ``flag=1`` in user_splits (e.g. emotion_inter, emotion_intra)."""
    if flag not in CLASS_FLAG_COLUMNS:
        raise ValueError(f"Unknown user_splits flag '{flag}'; use one of {CLASS_FLAG_COLUMNS}")
    df = _normalize_flags(pd.read_csv(resolve_user_splits_path(path, data_dir=data_dir)))
    return set(df.loc[df[flag] == 1, USER_COL].dropna().astype(float))


def split_by_user_splits(
    standardized_csv: str | Path,
    user_splits_csv: str | Path,
    stamp: str,
    *,
    user_col: str = "user",
    id_col: str = "id",
    out_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Split standardized data using ``user_splits.csv`` flag columns."""
    from pre_processing.data_split_phases_byid import split_by_assignments

    splits_path = resolve_user_splits_path(user_splits_csv, data_dir=Path(standardized_csv).parent)
    assign = load_assignments_from_user_splits(splits_path, data_dir=Path(standardized_csv).parent)
    print(
        f"[user_splits] {splits_path.name}: "
        f"hmm={(assign['phase'] == 'hmm').sum()} "
        f"trans={(assign['phase'] == 'trans').sum()} "
        f"class={(assign['phase'] == 'class').sum()}"
    )
    return split_by_assignments(
        standardized_csv,
        assign,
        stamp,
        user_col=user_col,
        id_col=id_col,
        phase_col="phase",
        out_dir=out_dir,
    )
