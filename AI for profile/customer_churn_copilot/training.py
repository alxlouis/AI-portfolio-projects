from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from customer_churn_copilot.copilot import risk_band
from customer_churn_copilot.data import generate_customer_frame
from customer_churn_copilot.model import (
    ALL_FEATURES,
    TARGET_COLUMN,
    derive_risk_rules,
    evaluate_candidates,
    fit_calibrated_model,
    metrics_from_probabilities,
    ranked_feature_importance,
    summarize_risk_segments,
)


ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "churn_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
DASHBOARD_PATH = ARTIFACT_DIR / "dashboard_snapshot.json"
MODEL_CARD_PATH = ARTIFACT_DIR / "model_card.md"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _render_model_card(bundle: dict[str, Any]) -> str:
    metrics = bundle["final_metrics"]
    candidate_metrics = bundle["candidate_metrics"]
    top_features = bundle["feature_importance"]
    lines = [
        "# Churn Model Card",
        "",
        "## Summary",
        f"- Selected model: `{bundle['best_model_name']}`",
        f"- Evaluation ROC-AUC: `{metrics['roc_auc']}`",
        f"- Evaluation F1: `{metrics['f1']}`",
        f"- Evaluation Brier Score: `{metrics['brier_score']}`",
        "",
        "## Candidate Models",
    ]
    for model_name, model_metrics in candidate_metrics.items():
        lines.append(
            f"- `{model_name}`: ROC-AUC `{model_metrics['roc_auc']}`, F1 `{model_metrics['f1']}`, Brier `{model_metrics['brier_score']}`"
        )
    lines.extend(
        [
            "",
            "## Top Risk Signals",
        ]
    )
    for row in top_features:
        lines.append(f"- `{row['feature']}` importance: `{row['importance']}`")
    lines.extend(
        [
            "",
            "## Limits and Responsible Use",
            "- This model is trained on synthetic data and should be adapted before production use.",
            "- Retention actions are guidance for customer success teams, not fully automated interventions.",
            "- Monitor calibration and fairness if the feature mix or customer segments change over time.",
        ]
    )
    return "\n".join(lines) + "\n"


def train_and_persist(seed: int = 42, persist: bool = True) -> dict[str, Any]:
    frame = generate_customer_frame(seed=seed)
    x = frame[ALL_FEATURES]
    y = frame[TARGET_COLUMN]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        stratify=y,
        random_state=seed,
    )

    best_model_name, candidate_metrics = evaluate_candidates(x_train, x_test, y_train, y_test)
    model = fit_calibrated_model(best_model_name, x_train, y_train)

    test_probabilities = model.predict_proba(x_test)[:, 1]
    final_metrics = metrics_from_probabilities(y_test, test_probabilities)
    feature_importance = ranked_feature_importance(model, x_test, y_test)
    risk_rules = derive_risk_rules(pd.concat([x_train, y_train], axis=1))

    full_probabilities = pd.Series(model.predict_proba(x)[:, 1], index=frame.index)
    segment_counts = summarize_risk_segments(full_probabilities)
    dashboard_snapshot = {
        "dataset_size": int(len(frame)),
        "churn_rate": round(float(frame[TARGET_COLUMN].mean()), 4),
        "segment_counts": segment_counts,
        "feature_importance": feature_importance,
        "candidate_metrics": candidate_metrics,
        "final_metrics": final_metrics,
    }

    bundle = {
        "model": model,
        "best_model_name": best_model_name,
        "candidate_metrics": candidate_metrics,
        "final_metrics": final_metrics,
        "feature_importance": feature_importance,
        "risk_rules": risk_rules,
        "dashboard_snapshot": dashboard_snapshot,
        "feature_names": ALL_FEATURES,
    }

    if persist:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, MODEL_PATH)
        _write_json(METRICS_PATH, {k: v for k, v in bundle.items() if k not in {"model"}})
        _write_json(DASHBOARD_PATH, dashboard_snapshot)
        MODEL_CARD_PATH.write_text(_render_model_card(bundle), encoding="utf-8")
    return bundle


def ensure_artifacts() -> dict[str, Any]:
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return train_and_persist()


def score_payload(payload: dict[str, Any]) -> dict[str, Any]:
    from customer_churn_copilot.copilot import identify_risk_drivers, retention_actions

    bundle = ensure_artifacts()
    frame = pd.DataFrame([payload], columns=bundle["feature_names"])
    probability = float(bundle["model"].predict_proba(frame)[0, 1])
    drivers = identify_risk_drivers(payload, bundle["risk_rules"])
    return {
        "customer_id": payload["customer_id"],
        "churn_probability": round(probability, 4),
        "risk_band": risk_band(probability),
        "top_drivers": drivers,
        "retention_actions": retention_actions(drivers),
        "model_name": bundle["best_model_name"],
    }


def load_dashboard_snapshot() -> dict[str, Any]:
    if DASHBOARD_PATH.exists():
        return json.loads(DASHBOARD_PATH.read_text(encoding="utf-8"))
    return ensure_artifacts()["dashboard_snapshot"]


def main() -> None:
    bundle = train_and_persist()
    print(f"Saved churn artifacts to: {ARTIFACT_DIR}")
    print(
        "Selected model: "
        f"{bundle['best_model_name']} with ROC-AUC {bundle['final_metrics']['roc_auc']}"
    )


if __name__ == "__main__":
    main()
