#!/usr/bin/env python3
"""Step 8 (optional): export 7-day feature DB per registered emotion (posteriors + embeddings)."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from pipeline.classification_tasks import get_task
from pipeline.common import RunConfig
from pipeline.feature_export_lib import (
    EMBEDDING_FMT,
    FEATURE_FORMATS,
    POSTERIOR_FMT,
    FeatureExportResult,
    export_emotion_features,
)
from pipeline.task_event_export_lib import export_task_events
from pipeline.task_event_specs import get_event_spec, is_event_task

DEFAULT_FORMATS = (POSTERIOR_FMT, EMBEDDING_FMT)


@dataclass
class FeatureExportRunResult:
    task: str
    exports: list[FeatureExportResult]


def export_features(
    cfg: RunConfig,
    tasks: tuple[str, ...],
    formats: tuple[str, ...],
    *,
    input_csv: str | None = None,
    targets_csv: str | None = None,
) -> list[FeatureExportRunResult]:
    results: list[FeatureExportRunResult] = []
    if cfg.posterior_window_class is None:
        cfg.posterior_window_class = 31

    for task_name in tasks:
        if is_event_task(task_name):
            spec = get_event_spec(task_name)
            print(
                f"[8_features] event task={spec.name} window={cfg.posterior_window_class} "
                f"n_prev={cfg.classification_n_prev_days} formats={formats}"
            )
            export = export_task_events(cfg, spec, formats=formats)
        else:
            task = get_task(task_name)
            cfg.classification_target_col = task.target_col
            print(
                f"[8_features] task={task.name} window={cfg.posterior_window_class} "
                f"n_prev={cfg.classification_n_prev_days} formats={formats} "
                f"require_target={task.require_target_in_export}"
            )
            export = export_emotion_features(
                cfg,
                task,
                formats=formats,
                input_csv=input_csv,
                targets_csv=targets_csv,
            )
        results.append(FeatureExportRunResult(task=task_name, exports=[export]))
    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pipeline step 8: export emotion feature database")
    p.add_argument("--stamp", required=True)
    p.add_argument("--tasks", default="emotion", help="Comma-separated: emotion, phq9")
    p.add_argument(
        "--feature-formats",
        default=",".join(DEFAULT_FORMATS),
        help="Comma-separated: posteriors (7×7), embeddings (7×d_model)",
    )
    p.add_argument(
        "--feature-input-csv",
        default="",
        help="Optional PaddedValences / posterior CSV (default: build from pipeline step 7 dataset)",
    )
    p.add_argument(
        "--feature-targets-csv",
        default="",
        help="Step 8: external user+date+target CSV to join (for phq9/whodas/...)",
    )
    p.add_argument("--posterior-window-class", type=int, default=31)
    p.add_argument("--classification-n-prev-days", type=int, default=7)
    p.add_argument("--classification-prediction-day", type=int, default=0)
    p.add_argument("--models-dir", default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    tasks = tuple(t.strip() for t in args.tasks.split(",") if t.strip())
    formats = tuple(f.strip().lower() for f in args.feature_formats.split(",") if f.strip())
    bad = set(formats) - FEATURE_FORMATS
    if bad:
        raise SystemExit(f"Unknown --feature-formats {bad}; use posteriors, embeddings")

    cfg = RunConfig(
        stamp=args.stamp,
        raw_csvs=[],
        posterior_window_class=args.posterior_window_class,
        classification_n_prev_days=args.classification_n_prev_days,
        classification_prediction_day=args.classification_prediction_day,
        models_root=args.models_dir,
        feature_targets_csv=args.feature_targets_csv,
    )
    input_csv = args.feature_input_csv or None
    targets_csv = args.feature_targets_csv or None
    export_features(cfg, tasks, formats, input_csv=input_csv, targets_csv=targets_csv)


if __name__ == "__main__":
    main()
