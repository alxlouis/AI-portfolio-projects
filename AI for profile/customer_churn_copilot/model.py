from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_spend",
    "support_tickets_90d",
    "last_login_days",
    "discount_rate",
    "nps_score",
    "usage_hours_weekly",
]
CATEGORICAL_FEATURES = ["contract_type", "payment_method", "region", "product_tier"]
TARGET_COLUMN = "churn"
ID_COLUMN = "customer_id"
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _build_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", _build_one_hot_encoder()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def candidate_builders() -> dict[str, Callable[[], Pipeline]]:
    return {
        "logistic_regression": lambda: Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", LogisticRegression(max_iter=600)),
            ]
        ),
        "random_forest": lambda: Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", RandomForestClassifier(n_estimators=260, max_depth=7, random_state=42)),
            ]
        ),
        "gradient_boosting": lambda: Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", GradientBoostingClassifier(random_state=42)),
            ]
        ),
    }


def metrics_from_probabilities(y_true: pd.Series, probabilities: Any, threshold: float = 0.5) -> dict[str, float]:
    scores = pd.Series(probabilities, dtype=float)
    predictions = (scores >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "f1": round(float(f1_score(y_true, predictions)), 4),
        "precision": round(float(precision_score(y_true, predictions)), 4),
        "recall": round(float(recall_score(y_true, predictions)), 4),
        "brier_score": round(float(brier_score_loss(y_true, scores)), 4),
    }


def evaluate_candidates(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[str, dict[str, dict[str, float]]]:
    metrics: dict[str, dict[str, float]] = {}
    best_name = ""
    best_auc = -1.0

    for model_name, builder in candidate_builders().items():
        model = builder()
        model.fit(x_train, y_train)
        probabilities = model.predict_proba(x_test)[:, 1]
        current_metrics = metrics_from_probabilities(y_test, probabilities)
        metrics[model_name] = current_metrics
        if current_metrics["roc_auc"] > best_auc:
            best_name = model_name
            best_auc = current_metrics["roc_auc"]

    return best_name, metrics


def fit_calibrated_model(
    best_model_name: str,
    x_train: pd.DataFrame,
    y_train: pd.Series,
) -> CalibratedClassifierCV:
    estimator = candidate_builders()[best_model_name]()
    calibrated_model = CalibratedClassifierCV(estimator=estimator, method="sigmoid", cv=3)
    calibrated_model.fit(x_train, y_train)
    return calibrated_model


def ranked_feature_importance(
    model: CalibratedClassifierCV,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    limit: int = 8,
) -> list[dict[str, float]]:
    result = permutation_importance(
        model,
        x_test,
        y_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=42,
    )
    rankings = sorted(
        zip(x_test.columns.tolist(), result.importances_mean.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )
    return [
        {"feature": feature, "importance": round(float(importance), 4)}
        for feature, importance in rankings[:limit]
    ]


def derive_risk_rules(training_frame: pd.DataFrame) -> list[dict[str, Any]]:
    base_rate = float(training_frame[TARGET_COLUMN].mean())
    rules: list[dict[str, Any]] = []

    numeric_thresholds = [
        ("support_tickets_90d", "gte", 0.75, "Support demand is elevated."),
        ("last_login_days", "gte", 0.75, "The account has gone quiet recently."),
        ("discount_rate", "gte", 0.80, "Heavy discounting can signal low stickiness."),
        ("usage_hours_weekly", "lte", 0.25, "Product engagement is below the healthy range."),
        ("tenure_months", "lte", 0.25, "This is still an early-tenure account."),
        ("nps_score", "lte", 0.25, "Satisfaction signals are weak."),
    ]

    for feature, operator, quantile, message in numeric_thresholds:
        threshold = float(training_frame[feature].quantile(quantile))
        if operator == "gte":
            mask = training_frame[feature] >= threshold
        else:
            mask = training_frame[feature] <= threshold
        lift = float(training_frame.loc[mask, TARGET_COLUMN].mean() - base_rate)
        if lift > 0.015:
            rules.append(
                {
                    "feature": feature,
                    "operator": operator,
                    "threshold": round(threshold, 4),
                    "weight": round(lift, 4),
                    "message": message,
                }
            )

    for feature in CATEGORICAL_FEATURES:
        grouped = training_frame.groupby(feature)[TARGET_COLUMN].mean().sort_values(ascending=False)
        for category, churn_rate in grouped.items():
            lift = float(churn_rate - base_rate)
            if lift > 0.04:
                rules.append(
                    {
                        "feature": feature,
                        "operator": "equals",
                        "threshold": category,
                        "weight": round(lift, 4),
                        "message": f"{category.replace('_', ' ').title()} accounts are over-indexing on churn.",
                    }
                )

    return sorted(rules, key=lambda rule: rule["weight"], reverse=True)


def summarize_risk_segments(probabilities: pd.Series) -> dict[str, int]:
    return {
        "low": int((probabilities < 0.25).sum()),
        "medium": int(((probabilities >= 0.25) & (probabilities < 0.5)).sum()),
        "high": int(((probabilities >= 0.5) & (probabilities < 0.75)).sum()),
        "critical": int((probabilities >= 0.75).sum()),
    }

