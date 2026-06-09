#!/usr/bin/env python3
"""Step 7: N-day posterior windows → transformer features → train classifiers."""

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

from pipeline.classification_lib import (
    ClassifierTrainResult,
    build_feature_matrix,
    prepare_classification_dataset,
    split_and_save_xy,
    train_classifier,
)
from pipeline.classification_tasks import get_task
from pipeline.common import RunConfig

DEFAULT_CLASSIFIERS = ("xgb", "rf", "mlp", "svc")


@dataclass
class ClassificationRunResult:
    task: str
    dataset_path: Path
    classifiers: list[ClassifierTrainResult]


def train_classifiers_for_task(
    cfg: RunConfig,
    task_name: str,
    classifiers: tuple[str, ...],
) -> ClassificationRunResult:
    task = get_task(task_name)
    cfg.classification_target_col = task.target_col
    if cfg.posterior_window_class is None:
        cfg.posterior_window_class = task.default_window

    print(f"[7_classifiers] task={task.name} target={task.target_col} window={cfg.posterior_window_class}")

    dataset_path = prepare_classification_dataset(cfg, task)
    X, y = build_feature_matrix(cfg, task, dataset_path)
    X_train, X_val, y_train, y_val = split_and_save_xy(cfg, task, X, y)

    results: list[ClassifierTrainResult] = []
    for clf_name in classifiers:
        results.append(
            train_classifier(cfg, task, clf_name, X_train, X_val, y_train, y_val)
        )
    return ClassificationRunResult(task=task.name, dataset_path=dataset_path, classifiers=results)


def train_classifiers(
    cfg: RunConfig,
    tasks: tuple[str, ...],
    classifiers: tuple[str, ...],
) -> list[ClassificationRunResult]:
    return [train_classifiers_for_task(cfg, task_name, classifiers) for task_name in tasks]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pipeline step 7: train classifiers")
    p.add_argument("--stamp", required=True)
    p.add_argument(
        "--tasks",
        default="emotion",
        help="Comma-separated: emotion, phq9",
    )
    p.add_argument(
        "--classifiers",
        default=",".join(DEFAULT_CLASSIFIERS),
        help="Comma-separated: xgb, rf, mlp, svc",
    )
    p.add_argument("--posterior-window-class", type=int, default=31)
    p.add_argument("--target-col", default="", help="Override target column for all tasks")
    p.add_argument("--n-prev-days", type=int, default=7, help="Use last N days of 7-dim features")
    p.add_argument("--train-split", type=float, default=0.8)
    p.add_argument("--prediction-day", type=int, default=0)
    p.add_argument("--cuda-device", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    tasks = tuple(t.strip() for t in args.tasks.split(",") if t.strip())
    classifiers = tuple(c.strip() for c in args.classifiers.split(",") if c.strip())

    cfg = RunConfig(
        stamp=args.stamp,
        raw_csvs=[],
        assignments_csv="",
        posterior_window_class=args.posterior_window_class,
        classification_n_prev_days=args.n_prev_days,
        classification_train_split=args.train_split,
        classification_prediction_day=args.prediction_day,
    )
    if args.target_col:
        cfg.classification_target_col = args.target_col

    results = train_classifiers(cfg, tasks, classifiers)
    for run in results:
        print(f"[7_classifiers] done task={run.task} models={[r.model_path.name for r in run.classifiers]}")


if __name__ == "__main__":
    main()
