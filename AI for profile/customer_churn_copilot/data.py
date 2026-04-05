from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def generate_customer_frame(n_samples: int = 3200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    frame = pd.DataFrame(
        {
            "customer_id": [f"acct-{index:05d}" for index in range(n_samples)],
            "tenure_months": rng.integers(1, 60, size=n_samples),
            "monthly_spend": np.round(rng.normal(185, 55, size=n_samples).clip(39, 650), 2),
            "support_tickets_90d": rng.poisson(2.1, size=n_samples).clip(0, 12),
            "last_login_days": rng.integers(0, 35, size=n_samples),
            "discount_rate": np.round(rng.beta(1.6, 7.5, size=n_samples) * 0.55, 3),
            "contract_type": rng.choice(["monthly", "annual"], p=[0.62, 0.38], size=n_samples),
            "payment_method": rng.choice(
                ["credit_card", "bank_transfer", "invoice"],
                p=[0.56, 0.24, 0.20],
                size=n_samples,
            ),
            "region": rng.choice(
                ["north_america", "emea", "apac", "latam"],
                p=[0.38, 0.24, 0.22, 0.16],
                size=n_samples,
            ),
            "product_tier": rng.choice(
                ["basic", "pro", "enterprise"],
                p=[0.44, 0.38, 0.18],
                size=n_samples,
            ),
            "nps_score": rng.integers(-20, 81, size=n_samples),
            "usage_hours_weekly": np.round(rng.normal(6.2, 2.4, size=n_samples).clip(0.2, 22.0), 2),
        }
    )

    score = (
        -2.25
        - 0.032 * frame["tenure_months"]
        + 0.014 * frame["monthly_spend"]
        + 0.25 * frame["support_tickets_90d"]
        + 0.085 * frame["last_login_days"]
        + 4.2 * frame["discount_rate"]
        - 0.034 * frame["nps_score"]
        - 0.21 * frame["usage_hours_weekly"]
        + 0.75 * (frame["contract_type"] == "monthly").astype(float)
        + 0.28 * (frame["payment_method"] == "invoice").astype(float)
        + 0.18 * (frame["product_tier"] == "basic").astype(float)
        - 0.22 * (frame["product_tier"] == "enterprise").astype(float)
        + 0.14 * (frame["region"] == "latam").astype(float)
    )

    score += rng.normal(0.0, 0.45, size=n_samples)
    probabilities = _sigmoid(score.to_numpy())
    frame["churn"] = rng.binomial(1, probabilities)
    frame["account_health_score"] = np.round(
        100
        - frame["support_tickets_90d"] * 4.0
        - frame["last_login_days"] * 0.9
        + frame["usage_hours_weekly"] * 2.2
        + frame["nps_score"] * 0.15,
        1,
    ).clip(0, 100)
    return frame


def default_customer_payload() -> dict[str, object]:
    return {
        "customer_id": "acct-demo",
        "tenure_months": 4,
        "monthly_spend": 159.0,
        "support_tickets_90d": 5,
        "last_login_days": 14,
        "discount_rate": 0.18,
        "contract_type": "monthly",
        "payment_method": "invoice",
        "region": "emea",
        "product_tier": "pro",
        "nps_score": 11,
        "usage_hours_weekly": 3.5,
    }

