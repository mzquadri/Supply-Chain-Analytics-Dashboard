import unittest

import numpy as np
import pandas as pd

from src.demand_forecasting import compare_models, compute_metrics, temporal_train_test_split
from src.inventory_optimizer import compute_eoq, compute_safety_stock
from src.supplier_scoring import aggregate_supplier_metrics, compute_supplier_scores


class AnalyticsTests(unittest.TestCase):
    def test_forecast_metrics_and_temporal_split(self):
        frame = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=10), "total_sales": range(10)})
        train, test = temporal_train_test_split(frame, test_size=0.2)
        self.assertEqual(len(train), 8)
        self.assertEqual(len(test), 2)
        self.assertLess(train["date"].max(), test["date"].min())
        self.assertEqual(compute_metrics(np.array([10, 20]), np.array([10, 20]))["RMSE"], 0.0)

    def test_inventory_formulas(self):
        self.assertEqual(compute_eoq(1000, 10, 2), 100.0)
        self.assertGreater(compute_safety_stock(2, 3, 1, 10), 0)

    def test_compare_models_respects_requested_horizon(self):
        frame = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=21),
            "total_sales": np.arange(21, dtype=float),
        })
        comparison = compare_models(frame, horizon=7)
        naive = comparison.loc[comparison["Method"] == "Naive (Last Value)"].iloc[0]
        self.assertEqual(naive["n_samples"], 7)

    def test_supplier_score_uses_late_delivery_proxy(self):
        frame = pd.DataFrame({
            "Department Name": ["A", "A", "B", "B"], "Order Id": [1, 2, 3, 4],
            "Order Item Quantity": [1, 1, 1, 1], "Days for shipping (real)": [1, 3, 2, 2],
            "Days for shipment (scheduled)": [2, 2, 2, 2], "Late_delivery_risk": [0, 1, 0, 0],
            "Order Item Discount Rate": [0.0, 0.1, 0.0, 0.0], "Sales": [10, 10, 20, 20],
            "Order Profit Per Order": [2, 1, 4, 4], "Order Item Profit Ratio": [0.2, 0.1, 0.2, 0.2],
        })
        scored = compute_supplier_scores(aggregate_supplier_metrics(frame))
        self.assertIn("late_delivery_rate", scored.columns)
        self.assertNotIn("defect_rate", scored.columns)


if __name__ == "__main__":
    unittest.main()
