from __future__ import annotations

from collections import OrderedDict
from typing import Any


ACTION_LIBRARY = {
    "support_tickets_90d": "Offer a proactive support recovery call and assign a named owner for open issues.",
    "last_login_days": "Trigger a reactivation playbook with onboarding reminders and value-based nudges.",
    "discount_rate": "Review discounting strategy and re-anchor the account on business outcomes instead of price alone.",
    "usage_hours_weekly": "Launch a feature adoption campaign with role-specific enablement and success milestones.",
    "tenure_months": "Prioritize early-life-cycle onboarding and a 30-day success plan.",
    "nps_score": "Ask for direct feedback and schedule a customer success follow-up to close the loop quickly.",
    "contract_type": "Test an annual conversion offer with price protection or bonus services.",
    "payment_method": "Reduce invoice friction by moving to autopay or a more reliable payment process.",
    "region": "Localize messaging and support coverage to match the account region.",
    "product_tier": "Review packaging fit and upgrade path so the account sees clearer product value.",
}


def risk_band(probability: float) -> str:
    if probability >= 0.75:
        return "critical"
    if probability >= 0.50:
        return "high"
    if probability >= 0.25:
        return "medium"
    return "low"


def _rule_applies(payload: dict[str, Any], rule: dict[str, Any]) -> bool:
    value = payload.get(rule["feature"])
    operator = rule["operator"]
    threshold = rule["threshold"]

    if operator == "gte":
        return value is not None and float(value) >= float(threshold)
    if operator == "lte":
        return value is not None and float(value) <= float(threshold)
    if operator == "equals":
        return value == threshold
    return False


def identify_risk_drivers(
    payload: dict[str, Any],
    rules: list[dict[str, Any]],
    limit: int = 3,
) -> list[dict[str, Any]]:
    matched = []
    for rule in rules:
        if _rule_applies(payload, rule):
            matched.append(
                {
                    "feature": rule["feature"],
                    "weight": round(float(rule["weight"]), 4),
                    "message": rule["message"],
                }
            )
    matched.sort(key=lambda item: item["weight"], reverse=True)
    return matched[:limit]


def retention_actions(drivers: list[dict[str, Any]]) -> list[str]:
    ordered_actions: OrderedDict[str, None] = OrderedDict()
    for driver in drivers:
        feature = driver["feature"]
        action = ACTION_LIBRARY.get(feature)
        if action:
            ordered_actions[action] = None
    if not ordered_actions:
        ordered_actions[
            "Keep the account on a light-touch success cadence and monitor for new engagement drops."
        ] = None
    return list(ordered_actions.keys())

