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
  8_export_features   → data/features_export/{stamp}/{task}_{posteriors|embeddings}_7prev_{stamp}.csv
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
        "8": "8",
        "export_features": "8",
        "features": "8",
        "8_export_features": "8",
    }
    if t not in aliases:
        raise ValueError(
            f"Unknown step '{token}'. Use 1-8 or preprocess,...,train_transformer,classifiers,export_features"
        )
    return aliases[t]


def _load_step(module_name: str):
    return importlib.import_module(f"pipeline.{module_name}")


def run_step2(cfg: RunConfig) -> None:
    std = cfg.standardized_path()
    if not std.is_file():
        raise FileNotFoundError(f"Run step 1 first; missing {std}")
    if cfg.user_splits_csv:
        from pipeline.user_splits import split_by_user_splits

        split_by_user_splits(
            std,
            cfg.user_splits_path(),
            cfg.stamp,
            user_col=cfg.user_col,
            out_dir=cfg.data_dir,
        )
        return
    from pre_processing.data_split_phases_byid import split_by_assignments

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
    feature_formats: tuple[str, ...] = ("posteriors", "embeddings"),
    feature_input_csv: str | None = None,
    feature_targets_csv: str | None = None,
) -> None:
    order = ["1", "2", "3", "4", "5", "6", "7", "8"]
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
        elif key == "8":
            _load_step("8_export_features").export_features(
                cfg,
                classification_tasks,
                feature_formats,
                input_csv=feature_input_csv,
                targets_csv=feature_targets_csv,
            )
    print("[pipeline] finished steps:", ",".join(steps))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Transformer_TimeEmotion numbered pipeline")
    p.add_argument("--stamp", required=True, help="Run id for HMM model and output filenames")
    p.add_argument("--raw", default="", help="Step 1: comma-separated raw CSV basenames in data/daily_sum/")
    p.add_argument("--assignments", default="", help="Step 2: CSV with id, phase (hmm|trans|class)")
    p.add_argument(
        "--user-splits",
        default="",
        help="Step 1–2: user_splits.csv (default: data/daily_sum/user_splits.csv if present)",
    )
    p.add_argument(
        "--models-dir",
        default="",
        help="Save HMM/transformer/classifier models under this folder (e.g. models/pvqvae)",
    )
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
        help="Steps 7–8: last N days of features (7 dims posteriors or d_model embeddings)",
    )
    p.add_argument(
        "--classification-prediction-day",
        type=int,
        default=0,
        help="Steps 7–8: decoder day included in transformer sequence",
    )
    p.add_argument(
        "--feature-formats",
        default="posteriors,embeddings",
        help="Step 8: posteriors (7×7), embeddings (7×d_model)",
    )
    p.add_argument(
        "--feature-input-csv",
        default="",
        help="Step 8: optional input CSV (PaddedValences); default builds from pipeline",
    )
    p.add_argument(
        "--feature-targets-csv",
        default="",
        help="Step 8: external user+date+target CSV to join (for phq9/whodas/...)",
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
        if not args.assignments and not args.user_splits:
            from pathlib import Path

            import setup_paths

            auto_splits = Path(setup_paths.project_path("data", "daily_sum", "user_splits.csv"))
            if auto_splits.is_file():
                args.user_splits = "user_splits.csv"
                print(f"[pipeline] using {auto_splits}")
            else:
                raise SystemExit(
                    "--user-splits or --assignments is required for steps 1–2 "
                    "(defines which users to load and their phase)"
                )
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
        user_splits_csv=args.user_splits,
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
        models_root=args.models_dir,
    )

    if "7" in steps_in and cfg.posterior_window_class is None:
        cfg.posterior_window_class = 31
    if "8" in steps_in and cfg.posterior_window_class is None:
        cfg.posterior_window_class = 31

    feature_formats = tuple(
        f.strip().lower() for f in args.feature_formats.split(",") if f.strip()
    )
    feature_input_csv = args.feature_input_csv or None
    feature_targets_csv = args.feature_targets_csv or None

    cfg.classification_prediction_day = args.classification_prediction_day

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
        feature_formats=feature_formats,
        feature_input_csv=feature_input_csv,
        feature_targets_csv=feature_targets_csv,
    )


if __name__ == "__main__":
    main()
