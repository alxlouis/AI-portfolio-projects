from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ml_monitoring_simulator.data import FEATURE_COLUMNS, TARGET_COLUMN
from ml_monitoring_simulator.model import metrics_from_probabilities


DRIFT_FEATURES = [
    "usage_hours_weekly",
    "support_tickets_30d",
    "payment_delay_days",
    "feature_adoption_pct",
    "nps_score",
]


def population_stability_index(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    breakpoints = np.unique(expected.quantile(quantiles).to_numpy())
    if len(breakpoints) < 3:
        minimum = float(expected.min())
        maximum = float(expected.max()) + 1e-6
        breakpoints = np.linspace(minimum, maximum, bins + 1)

    expected_bins = pd.cut(expected, bins=breakpoints, include_lowest=True, duplicates="drop")
    actual_bins = pd.cut(actual, bins=breakpoints, include_lowest=True, duplicates="drop")

    expected_share = expected_bins.value_counts(normalize=True, sort=False).clip(lower=0.0001)
    actual_share = actual_bins.value_counts(normalize=True, sort=False).clip(lower=0.0001)
    aligned = pd.concat([expected_share, actual_share], axis=1).fillna(0.0001)
    aligned.columns = ["expected", "actual"]
    psi = ((aligned["actual"] - aligned["expected"]) * np.log(aligned["actual"] / aligned["expected"])).sum()
    return round(float(psi), 4)


def evaluate_month(
    model: Any,
    reference_frame: pd.DataFrame,
    month_frame: pd.DataFrame,
    threshold: float,
) -> dict[str, Any]:
    probabilities = pd.Series(model.predict_proba(month_frame[FEATURE_COLUMNS])[:, 1], index=month_frame.index)
    metrics = metrics_from_probabilities(month_frame[TARGET_COLUMN], probabilities, threshold=threshold)
    drift_scores = {
        feature: population_stability_index(reference_frame[feature], month_frame[feature])
        for feature in DRIFT_FEATURES
    }
    return {
        "month": int(month_frame["month"].iloc[0]),
        "records": int(len(month_frame)),
        "max_psi": round(max(drift_scores.values()), 4),
        "drift_scores": drift_scores,
        **metrics,
    }


def build_monitoring_rows(
    model: Any,
    reference_frame: pd.DataFrame,
    monitor_frame: pd.DataFrame,
    threshold: float,
) -> list[dict[str, Any]]:
    rows = []
    for month in sorted(monitor_frame["month"].unique().tolist()):
        month_frame = monitor_frame.loc[monitor_frame["month"] == month].copy()
        rows.append(evaluate_month(model, reference_frame, month_frame, threshold=threshold))
    return rows


def generate_alerts(
    reference_metrics: dict[str, float],
    monthly_rows: list[dict[str, Any]],
    psi_threshold: float = 0.2,
    auc_drop_threshold: float = 0.08,
) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    for row in monthly_rows:
        reasons = []
        if row["max_psi"] >= psi_threshold:
            reasons.append(f"max PSI {row['max_psi']} exceeded threshold {psi_threshold}")
        if row["roc_auc"] <= reference_metrics["roc_auc"] - auc_drop_threshold:
            reasons.append(
                "ROC-AUC dropped from "
                f"{reference_metrics['roc_auc']} to {row['roc_auc']}"
            )
        if reasons:
            alerts.append(
                {
                    "month": row["month"],
                    "reasons": reasons,
                }
            )
    return alerts
