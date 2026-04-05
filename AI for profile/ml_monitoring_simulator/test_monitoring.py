from __future__ import annotations

import importlib.util
import unittest


HAS_DEPS = all(
    importlib.util.find_spec(module_name)
    for module_name in ["numpy", "pandas", "sklearn", "joblib"]
)


@unittest.skipUnless(HAS_DEPS, "Requires portfolio dependencies from requirements.txt")
class MonitoringSimulatorTests(unittest.TestCase):
    def test_population_stability_index_is_non_negative(self) -> None:
        import pandas as pd

        from ml_monitoring_simulator.monitoring import population_stability_index

        expected = pd.Series([1, 2, 3, 4, 5, 6])
        actual = pd.Series([2, 3, 4, 5, 6, 7])
        psi = population_stability_index(expected, actual)
        self.assertGreaterEqual(psi, 0.0)

    def test_simulation_builds_alert_report(self) -> None:
        from ml_monitoring_simulator.simulator import run_simulation

        report = run_simulation(seed=23, persist=False)
        self.assertIn("monthly_rows", report)
        self.assertIn("alerts", report)
        self.assertTrue(report["monthly_rows"])


if __name__ == "__main__":
    unittest.main()
