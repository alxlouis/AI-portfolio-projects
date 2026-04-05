from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    customer_id: str = Field(default="demo-account")
    tenure_months: int = Field(default=12, ge=0, le=120)
    monthly_spend: float = Field(default=199.0, ge=0.0, le=2000.0)
    support_tickets_90d: int = Field(default=2, ge=0, le=30)
    last_login_days: int = Field(default=4, ge=0, le=120)
    discount_rate: float = Field(default=0.05, ge=0.0, le=0.9)
    contract_type: Literal["monthly", "annual"] = "monthly"
    payment_method: Literal["credit_card", "bank_transfer", "invoice"] = "credit_card"
    region: Literal["north_america", "emea", "apac", "latam"] = "north_america"
    product_tier: Literal["basic", "pro", "enterprise"] = "pro"
    nps_score: int = Field(default=35, ge=-100, le=100)
    usage_hours_weekly: float = Field(default=5.2, ge=0.0, le=80.0)


class PredictionResponse(BaseModel):
    customer_id: str
    churn_probability: float
    risk_band: str
    top_drivers: list[dict[str, Any]]
    retention_actions: list[str]
    model_name: str


def model_to_dict(model: BaseModel) -> dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()

