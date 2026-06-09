"""Train classifiers for emotion / PHQ9 via pipeline step 7."""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from pipeline.cuda_config import apply_cuda_device_from_argv

apply_cuda_device_from_argv()

from pipeline.common import RunConfig

_step7 = importlib.import_module("pipeline.7_train_classifiers")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train classifiers (emotion, phq9, ...)")
    p.add_argument("--stamp", required=True)
    p.add_argument("--tasks", default="emotion", help="emotion, phq9 or emotion,phq9")
    p.add_argument("--classifiers", default="xgb,rf,mlp,svc")
    p.add_argument("--posterior-window-class", type=int, default=31)
    p.add_argument("--n-prev-days", type=int, default=7)
    p.add_argument("--train-split", type=float, default=0.8)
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
    )
    _step7.train_classifiers(cfg, tasks, classifiers)


if __name__ == "__main__":
    main()
