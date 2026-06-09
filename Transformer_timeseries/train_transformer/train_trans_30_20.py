"""Train 30+20 hidden-state transformer (standalone or via pipeline step 6)."""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from pipeline.cuda_config import apply_cuda_device_from_argv

apply_cuda_device_from_argv()

from pipeline.common import RunConfig

_step6 = importlib.import_module("pipeline.6_train_transformer")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train transformer on hidden-state posteriors (30+20)")
    p.add_argument(
        "--stamp",
        default="",
        help="Pipeline run id (uses stamped paths from steps 4–5; recommended)",
    )
    p.add_argument("--posterior-window-trans", type=int, default=50)
    p.add_argument("--valence-col", default="emotions_valence_pred")
    p.add_argument("--user-col", default="user")
    p.add_argument("--date-col", default="date_time")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument(
        "--cuda-device",
        default=None,
        help="GPU id(s) to use, e.g. 0 or 2 or 0,1 (sets CUDA_VISIBLE_DEVICES)",
    )
    p.add_argument(
        "--log-training",
        action="store_true",
        help="Write logs/{stamp}/transformer/ (CSV, PNG, TensorBoard)",
    )
    p.add_argument("--no-log-training", dest="log_training", action="store_false")
    p.set_defaults(log_training=False)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.stamp:
        raise SystemExit(
            "Pass --stamp (e.g. sim01) so paths match the numbered pipeline. "
            "Or run: bash scripts/run_pipeline.sh --stamp sim01 --steps 6 ..."
        )

    cfg = RunConfig(
        stamp=args.stamp,
        raw_csvs=[],
        assignments_csv="",
        user_col=args.user_col,
        date_col=args.date_col,
        valence_col=args.valence_col,
        posterior_window_trans=args.posterior_window_trans,
        log_training=args.log_training,
        transformer_epochs=args.epochs,
    )
    result = _step6.train_transformer(cfg)
    print(f"model: {result.model_path}")
    print(f"dataset: {result.dataset_path}")


if __name__ == "__main__":
    main()
