from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from ml_monitoring_simulator.data import FEATURE_COLUMNS, TARGET_COLUMN, generate_monitoring_frame
from ml_monitoring_simulator.model import (
    metrics_from_probabilities,
    select_decision_threshold,
    train_model,
)
from ml_monitoring_simulator.monitoring import build_monitoring_rows, generate_alerts


ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
REPORT_PATH = ARTIFACT_DIR / "monitoring_report.json"
BASELINE_MODEL_PATH = ARTIFACT_DIR / "baseline_model.joblib"
RETRAINED_MODEL_PATH = ARTIFACT_DIR / "retrained_model.joblib"


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_simulation(seed: int = 17, persist: bool = True) -> dict[str, Any]:
    frame = generate_monitoring_frame(seed=seed)
    train_frame = frame.loc[frame["month"] <= 6].copy()
    reference_frame = frame.loc[frame["month"].isin([7, 8])].copy()
    monitor_frame = frame.loc[frame["month"] >= 9].copy()
    holdout_frame = frame.loc[frame["month"].isin([11, 12])].copy()

    baseline_model = train_model(train_frame)
    if persist:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(baseline_model, BASELINE_MODEL_PATH)

    reference_probabilities = pd.Series(
        baseline_model.predict_proba(reference_frame[FEATURE_COLUMNS])[:, 1],
        index=reference_frame.index,
    )
    decision_threshold = select_decision_threshold(reference_frame[TARGET_COLUMN], reference_probabilities)
    reference_metrics = metrics_from_probabilities(
        reference_frame[TARGET_COLUMN],
        reference_probabilities,
        threshold=decision_threshold,
    )

    monthly_rows = build_monitoring_rows(
        baseline_model,
        reference_frame,
        monitor_frame,
        threshold=decision_threshold,
    )
    alerts = generate_alerts(reference_metrics, monthly_rows)

    report: dict[str, Any] = {
        "decision_threshold": decision_threshold,
        "reference_metrics": reference_metrics,
        "monthly_rows": monthly_rows,
        "alerts": alerts,
        "retraining_triggered": bool(alerts),
        "holdout_comparison": None,
    }

    if alerts:
        retraining_frame = frame.loc[frame["month"] <= 10].copy()
        retrained_model = train_model(retraining_frame)
        if persist:
            joblib.dump(retrained_model, RETRAINED_MODEL_PATH)

        baseline_holdout = pd.Series(
            baseline_model.predict_proba(holdout_frame[FEATURE_COLUMNS])[:, 1],
            index=holdout_frame.index,
        )
        retrained_holdout = pd.Series(
            retrained_model.predict_proba(holdout_frame[FEATURE_COLUMNS])[:, 1],
            index=holdout_frame.index,
        )
        baseline_metrics = metrics_from_probabilities(
            holdout_frame[TARGET_COLUMN],
            baseline_holdout,
            threshold=decision_threshold,
        )
        retrained_metrics = metrics_from_probabilities(
            holdout_frame[TARGET_COLUMN],
            retrained_holdout,
            threshold=decision_threshold,
        )

        report["holdout_comparison"] = {
            "baseline_metrics": baseline_metrics,
            "retrained_metrics": retrained_metrics,
            "delta_roc_auc": round(
                retrained_metrics["roc_auc"] - baseline_metrics["roc_auc"],
                4,
            ),
            "delta_f1": round(retrained_metrics["f1"] - baseline_metrics["f1"], 4),
        }

    if persist:
        _save_json(REPORT_PATH, report)
    return report


def load_report() -> dict[str, Any]:
    if REPORT_PATH.exists():
        return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    return run_simulation()


def main() -> None:
    report = run_simulation()
    print(f"Saved monitoring report to: {REPORT_PATH}")
    print(f"Alerts triggered: {len(report['alerts'])}")


if __name__ == "__main__":
    main()
