from __future__ import annotations

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "tenure_months",
    "monthly_spend",
    "usage_hours_weekly",
    "support_tickets_30d",
    "payment_delay_days",
    "feature_adoption_pct",
    "discount_rate",
    "nps_score",
    "contract_type",
]
TARGET_COLUMN = "churn"
TIME_COLUMN = "month"


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def generate_monitoring_frame(
    months: int = 12,
    customers_per_month: int = 320,
    seed: int = 17,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    for month in range(1, months + 1):
        drift_stage = max(month - 8, 0)
        monthly_probability = min(0.58 + drift_stage * 0.035, 0.76)
        contract_distribution = [monthly_probability, 1.0 - monthly_probability]

        for customer_index in range(customers_per_month):
            tenure_months = int(rng.integers(1, 60))
            monthly_spend = float(
                np.round(np.clip(rng.normal(215 - drift_stage * 11, 48), 49, 690), 2)
            )
            usage_hours_weekly = float(
                np.round(np.clip(rng.normal(8.6 - drift_stage * 0.85, 1.9), 0.2, 22.0), 2)
            )
            support_tickets_30d = int(rng.poisson(1.4 + drift_stage * 0.48))
            payment_delay_days = float(np.round(max(0.0, rng.normal(2.2 + drift_stage * 1.9, 1.7)), 2))
            feature_adoption_pct = float(
                np.round(np.clip(rng.normal(0.68 - drift_stage * 0.07, 0.12), 0.05, 0.98), 3)
            )
            discount_rate = float(np.round(rng.beta(1.7, 7.1) * 0.45, 3))
            nps_score = int(np.clip(rng.normal(43 - drift_stage * 5.0, 16), -100, 100))
            contract_type = str(rng.choice(["monthly", "annual"], p=contract_distribution))

            logit = (
                -2.15
                - 0.028 * tenure_months
                + 0.011 * monthly_spend
                - 0.24 * usage_hours_weekly
                + 0.22 * support_tickets_30d
                + 0.055 * payment_delay_days
                - 1.55 * feature_adoption_pct
                + 3.4 * discount_rate
                - 0.031 * nps_score
                + 0.66 * (contract_type == "monthly")
                + 0.12 * drift_stage * support_tickets_30d
                - 0.32 * drift_stage * feature_adoption_pct
            )
            logit += rng.normal(0.0, 0.35)
            churn_probability = float(_sigmoid(np.array([logit]))[0])
            churn = int(rng.binomial(1, churn_probability))

            rows.append(
                {
                    "month": month,
                    "cohort_id": f"m{month:02d}-{customer_index:04d}",
                    "tenure_months": tenure_months,
                    "monthly_spend": monthly_spend,
                    "usage_hours_weekly": usage_hours_weekly,
                    "support_tickets_30d": support_tickets_30d,
                    "payment_delay_days": payment_delay_days,
                    "feature_adoption_pct": feature_adoption_pct,
                    "discount_rate": discount_rate,
                    "nps_score": nps_score,
                    "contract_type": contract_type,
                    "churn": churn,
                }
            )

    return pd.DataFrame(rows)
