from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_monitoring_simulator.data import FEATURE_COLUMNS, TARGET_COLUMN


NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_spend",
    "usage_hours_weekly",
    "support_tickets_30d",
    "payment_delay_days",
    "feature_adoption_pct",
    "discount_rate",
    "nps_score",
]
CATEGORICAL_FEATURES = ["contract_type"]


def _build_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", _build_one_hot_encoder()),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=500)),
        ]
    )


def train_model(frame: pd.DataFrame) -> Pipeline:
    model = build_pipeline()
    model.fit(frame[FEATURE_COLUMNS], frame[TARGET_COLUMN])
    return model


def metrics_from_probabilities(y_true: pd.Series, probabilities: pd.Series, threshold: float = 0.5) -> dict[str, float]:
    scores = pd.Series(probabilities, dtype=float)
    predictions = (scores >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "f1": round(float(f1_score(y_true, predictions, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, predictions, zero_division=0)), 4),
    }


def select_decision_threshold(
    y_true: pd.Series,
    probabilities: pd.Series,
    candidate_thresholds: list[float] | None = None,
) -> float:
    thresholds = candidate_thresholds or [round(value, 2) for value in np.arange(0.25, 0.76, 0.05)]
    best_threshold = 0.5
    best_score = -1.0
    best_recall = -1.0

    for threshold in thresholds:
        scores = metrics_from_probabilities(y_true, probabilities, threshold=threshold)
        if scores["f1"] > best_score or (scores["f1"] == best_score and scores["recall"] > best_recall):
            best_threshold = threshold
            best_score = scores["f1"]
            best_recall = scores["recall"]

    return float(best_threshold)
