from __future__ import annotations

import importlib.util
import unittest


HAS_DEPS = all(
    importlib.util.find_spec(module_name)
    for module_name in ["numpy", "pandas", "sklearn", "joblib", "pydantic"]
)


@unittest.skipUnless(HAS_DEPS, "Requires portfolio dependencies from requirements.txt")
class CustomerChurnCopilotTests(unittest.TestCase):
    def test_training_pipeline_generates_metrics(self) -> None:
        from customer_churn_copilot.training import train_and_persist

        bundle = train_and_persist(seed=7, persist=False)
        self.assertIn("final_metrics", bundle)
        self.assertIn("roc_auc", bundle["final_metrics"])
        self.assertTrue(bundle["feature_importance"])

    def test_scoring_returns_actions(self) -> None:
        import pandas as pd

        from customer_churn_copilot.copilot import identify_risk_drivers, retention_actions
        from customer_churn_copilot.data import default_customer_payload
        from customer_churn_copilot.training import train_and_persist

        bundle = train_and_persist(seed=9, persist=False)
        payload = default_customer_payload()
        frame = pd.DataFrame([payload], columns=bundle["feature_names"])
        probability = float(bundle["model"].predict_proba(frame)[0, 1])
        drivers = identify_risk_drivers(payload, bundle["risk_rules"])
        actions = retention_actions(drivers)
        self.assertGreaterEqual(probability, 0.0)
        self.assertLessEqual(probability, 1.0)
        self.assertTrue(actions)


if __name__ == "__main__":
    unittest.main()
