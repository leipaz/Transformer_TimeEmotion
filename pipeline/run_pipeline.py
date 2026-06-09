#!/usr/bin/env python3
"""
End-to-end pipeline (pretrain + trans/class tasks):

  1_preprocess   → daily_summary_standardized_{stamp}.csv
  2_split        → daily_train_{hmm,trans,class}_standardized.csv (by id/phase CSV)
  3_train_hmm    → HMM/models/hmm_7_states_{stamp}.p
  4_impute       → daily_train_*_{stamp}_imp_normalizedprobs_log_fechasseguidas.csv
  5_posteriors   → data/sequences_posteriors/posterior_log_dates_*_{stamp}_*_.csv
  6_train_transformer → Transformer_timeseries/models/transformer_30_20_hidden_{stamp}.pt
  7_train_classifiers → classification/models/{clf}_{task}_{N}prev_{stamp}.pkl
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from pipeline.common import RunConfig
from pipeline.cuda_config import set_cuda_device

def _resolve_step(token: str) -> str:
    t = token.strip().lower()
    aliases = {
        "1": "1",
        "preprocess": "1",
        "1_preprocess": "1",
        "2": "2",
        "split": "2",
        "2_split": "2",
        "3": "3",
        "train_hmm": "3",
        "3_train_hmm": "3",
        "4": "4",
        "impute": "4",
        "4_impute": "4",
        "4_hmm_imputation": "4",
        "5": "5",
        "posteriors": "5",
        "5_posteriors": "5",
        "5_generate_posteriors": "5",
        "6": "6",
        "train_transformer": "6",
        "6_train_transformer": "6",
        "7": "7",
        "classifiers": "7",
        "train_classifiers": "7",
        "7_train_classifiers": "7",
    }
    if t not in aliases:
        raise ValueError(
            f"Unknown step '{token}'. Use 1-7 or preprocess,...,train_transformer,classifiers"
        )
    return aliases[t]


def _load_step(module_name: str):
    return importlib.import_module(f"pipeline.{module_name}")


def run_step2(cfg: RunConfig) -> None:
    from pre_processing.data_split_phases_byid import split_by_assignments

    std = cfg.standardized_path()
    if not std.is_file():
        raise FileNotFoundError(f"Run step 1 first; missing {std}")
    split_by_assignments(
        std,
        cfg.assignments_path(),
        cfg.stamp,
        user_col=cfg.user_col,
        id_col="id",
        phase_col="phase",
        out_dir=cfg.data_dir,
    )


def run_pipeline(
    cfg: RunConfig,
    steps: list[str],
    *,
    n_init: int,
    n_iter: int,
    classification_tasks: tuple[str, ...],
    classification_classifiers: tuple[str, ...],
) -> None:
    order = ["1", "2", "3", "4", "5", "6", "7"]
    for key in order:
        if key not in steps:
            continue
        if key == "1":
            _load_step("1_preprocess").run(cfg)
        elif key == "2":
            run_step2(cfg)
        elif key == "3":
            _load_step("3_train_hmm").train_hmm(cfg, n_init=n_init, n_iter=n_iter)
        elif key == "4":
            _load_step("4_hmm_imputation").run(cfg)
        elif key == "5":
            _load_step("5_generate_posteriors").run(cfg)
        elif key == "6":
            _load_step("6_train_transformer").train_transformer(cfg)
        elif key == "7":
            _load_step("7_train_classifiers").train_classifiers(
                cfg, classification_tasks, classification_classifiers
            )
    print("[pipeline] finished steps:", ",".join(steps))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Transformer_TimeEmotion numbered pipeline")
    p.add_argument("--stamp", required=True, help="Run id for HMM model and output filenames")
    p.add_argument("--raw", default="", help="Step 1: comma-separated raw CSV basenames in data/daily_sum/")
    p.add_argument("--assignments", default="", help="Step 2: CSV with id, phase (hmm|trans|class)")
    p.add_argument("--user-col", default="user")
    p.add_argument("--date-col", default="date_time")
    p.add_argument("--valence-col", default="emotions_valence_pred")
    p.add_argument(
        "--posterior-window-trans",
        type=int,
        default=50,
        help="Step 5: lookback days for trans split (30+20 transformer needs 50)",
    )
    p.add_argument(
        "--posterior-window-class",
        type=int,
        default=None,
        help="Step 5: lookback for class split; omit to skip (task-specific, TBD)",
    )
    p.add_argument("--max-users", type=int, default=None)
    p.add_argument(
        "--steps",
        default="1,2,3,4,5",
        help="Comma-separated: 1-7 or preprocess,...,train_transformer,classifiers",
    )
    p.add_argument("--n-init", type=int, default=2, help="HMM random restarts")
    p.add_argument("--n-iter", type=int, default=50, help="HMM EM iterations per init")
    p.add_argument(
        "--use-pretrained-hmm",
        action="store_true",
        help="Step 3: copy bundled HMM instead of training (recommended for sim01 / few users)",
    )
    p.add_argument("--transformer-epochs", type=int, default=50, help="Step 6: training epochs")
    p.add_argument(
        "--log-training",
        action="store_true",
        help="Steps 3+6: write logs/{stamp}/hmm/ and logs/{stamp}/transformer/",
    )
    p.add_argument(
        "--no-log-training",
        dest="log_training",
        action="store_false",
        help="Disable training logs (default)",
    )
    p.set_defaults(log_training=False)
    p.add_argument(
        "--cuda-device",
        default=None,
        help="Steps 6–7: GPU id(s), e.g. 0 or 2 (sets CUDA_VISIBLE_DEVICES)",
    )
    p.add_argument(
        "--classification-tasks",
        "--tasks",
        default="emotion",
        help="Step 7: comma-separated emotion, phq9",
    )
    p.add_argument(
        "--classifiers",
        default="xgb,rf,mlp,svc",
        help="Step 7: comma-separated xgb, rf, mlp, svc",
    )
    p.add_argument(
        "--classification-n-prev-days",
        type=int,
        default=7,
        help="Step 7: use last N days of transformer features (7 dims each)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    raw = [s.strip() for s in args.raw.split(",") if s.strip()]
    steps_in: list[str] = []
    for s in args.steps.split(","):
        if not s.strip():
            continue
        steps_in.append(_resolve_step(s))

    if "1" in steps_in or "2" in steps_in:
        if not args.assignments:
            raise SystemExit("--assignments is required for steps 1–2 (defines which user ids to load)")
    if "1" in steps_in:
        if not raw:
            raise SystemExit("--raw is required for step 1")

    if ("6" in steps_in or "7" in steps_in) and args.cuda_device is not None:
        visible = set_cuda_device(args.cuda_device)
        print(f"cuda-device={args.cuda_device} -> CUDA_VISIBLE_DEVICES={visible}")

    classification_tasks = tuple(
        t.strip() for t in args.classification_tasks.split(",") if t.strip()
    )
    classification_classifiers = tuple(
        c.strip() for c in args.classifiers.split(",") if c.strip()
    )

    cfg = RunConfig(
        stamp=args.stamp,
        raw_csvs=raw,
        assignments_csv=args.assignments,
        user_col=args.user_col,
        date_col=args.date_col,
        valence_col=args.valence_col,
        posterior_window_trans=args.posterior_window_trans,
        posterior_window_class=args.posterior_window_class,
        max_users=args.max_users,
        use_pretrained_hmm=args.use_pretrained_hmm,
        log_training=args.log_training,
        transformer_epochs=args.transformer_epochs,
        classification_n_prev_days=args.classification_n_prev_days,
    )

    if "7" in steps_in and cfg.posterior_window_class is None:
        cfg.posterior_window_class = 31

    print(f"stamp={cfg.stamp}")
    print(f"steps={steps_in}")
    print("Generated artifacts (this run):")
    for label, path in cfg.artifact_table():
        print(f"  {label}: {path}")

    run_pipeline(
        cfg,
        steps_in,
        n_init=args.n_init,
        n_iter=args.n_iter,
        classification_tasks=classification_tasks,
        classification_classifiers=classification_classifiers,
    )


if __name__ == "__main__":
    main()
