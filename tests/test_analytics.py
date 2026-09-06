"""Tests for the forecast comparison, the ingestion rules and the app itself.

The dashboard test is the one that would have caught the original defect. It
asserts that callbacks exist and that each one returns a figure for a filter
combination, which no amount of looking at the rendered page would have shown:
the charts drew correctly, they just never changed.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.data_ingestion import (
    PERSONAL_COLUMNS,
    clean_data,
    engineer_features,
    validate_schema,
)
from src.demand_forecasting import (
    compare_models,
    compute_metrics,
    naive_forecast,
    seasonal_naive_forecast,
    temporal_train_test_split,
)
from src.sample_data import generate_order_book


class ForecastMetrics(unittest.TestCase):
    def test_a_perfect_forecast_scores_zero_error(self):
        metrics = compute_metrics(np.array([10.0, 20.0]), np.array([10.0, 20.0]))
        self.assertEqual(metrics["RMSE"], 0.0)
        self.assertEqual(metrics["MAE"], 0.0)
        self.assertEqual(metrics["MAPE"], 0.0)

    def test_rmse_is_at_least_mae(self):
        actual = np.array([1.0, 5.0, 9.0, 2.0])
        predicted = np.array([2.0, 3.0, 12.0, 2.0])
        metrics = compute_metrics(actual, predicted)
        self.assertGreaterEqual(metrics["RMSE"], metrics["MAE"])

    def test_mape_skips_zero_actuals_rather_than_dividing_by_them(self):
        metrics = compute_metrics(np.array([0.0, 10.0]), np.array([5.0, 11.0]))
        self.assertFalse(np.isnan(metrics["MAPE"]))
        self.assertAlmostEqual(metrics["MAPE"], 10.0, places=4)

    def test_all_zero_actuals_give_a_missing_mape_not_an_exception(self):
        metrics = compute_metrics(np.zeros(3), np.ones(3))
        self.assertTrue(np.isnan(metrics["MAPE"]))

    def test_the_sample_count_is_reported(self):
        self.assertEqual(compute_metrics(np.ones(7), np.ones(7))["n_samples"], 7)


class TemporalSplit(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=100),
            "total_sales": np.arange(100, dtype=float)})

    def test_the_test_window_is_strictly_after_the_train_window(self):
        train, test = temporal_train_test_split(self.frame, test_size=0.2)
        self.assertLess(train["date"].max(), test["date"].min())

    def test_the_split_sizes_follow_the_requested_share(self):
        train, test = temporal_train_test_split(self.frame, test_size=0.2)
        self.assertEqual(len(train), 80)
        self.assertEqual(len(test), 20)

    def test_no_row_appears_in_both_halves(self):
        train, test = temporal_train_test_split(self.frame, test_size=0.3)
        self.assertEqual(set(train["date"]) & set(test["date"]), set())

    def test_an_explicit_horizon_is_honoured(self):
        comparison = compare_models(self.frame.head(40), horizon=7)
        self.assertTrue((comparison["n_samples"] == 7).all())

    def test_a_horizon_longer_than_the_series_is_rejected(self):
        with self.assertRaises(ValueError):
            compare_models(self.frame.head(10), horizon=20)


class NaiveBaselines(unittest.TestCase):
    def test_the_last_value_baseline_repeats_the_last_observation(self):
        result = naive_forecast(pd.Series([1.0, 2.0, 7.0]), horizon=3)
        self.assertTrue((result.forecast == 7.0).all())

    def test_the_seasonal_baseline_repeats_the_last_cycle(self):
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        result = seasonal_naive_forecast(series, horizon=7, season_length=7)
        self.assertEqual(list(result.forecast), list(series))

    def test_a_naive_baseline_offers_no_interval_rather_than_a_made_up_one(self):
        """It used to return 0.8 and 1.2 times the forecast, plotted as 95 percent."""
        for result in (naive_forecast(pd.Series([1.0, 2.0]), 2),
                       seasonal_naive_forecast(pd.Series(np.arange(14.0)), 7)):
            with self.subTest(method=result.method):
                self.assertIsNone(result.lower_bound)
                self.assertIsNone(result.upper_bound)

    def test_the_comparison_always_includes_both_baselines(self):
        frame = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=60),
                              "total_sales": np.arange(60, dtype=float)})
        methods = set(compare_models(frame, horizon=10)["Method"])
        self.assertTrue(any(m == "Naive (Last Value)" for m in methods))
        self.assertTrue(any(m.startswith("Seasonal Naive") for m in methods))


class Ingestion(unittest.TestCase):
    def setUp(self):
        self.frame = generate_order_book(n_orders=120, seed=11)

    def test_a_binary_flag_is_never_median_filled(self):
        """Filling a 0 or 1 risk flag with its median invents an outcome."""
        frame = self.frame.copy()
        frame.loc[frame.index[:20], "Late_delivery_risk"] = np.nan
        cleaned, record = clean_data(frame)
        self.assertEqual(record["left_missing_by_design"]["Late_delivery_risk"], 20)
        self.assertEqual(int(cleaned["Late_delivery_risk"].isna().sum()), 20)

    def test_an_ordinary_numeric_column_is_filled_and_the_fill_recorded(self):
        frame = self.frame.copy()
        frame.loc[frame.index[:5], "Order Item Discount"] = np.nan
        _, record = clean_data(frame)
        self.assertEqual(record["median_filled"]["Order Item Discount"]["count"], 5)

    def test_duplicate_order_items_are_dropped_once(self):
        doubled = pd.concat([self.frame, self.frame], ignore_index=True)
        cleaned, record = clean_data(doubled)
        self.assertEqual(record["duplicate_order_items_dropped"], len(self.frame))
        self.assertEqual(len(cleaned), len(self.frame))

    def test_rows_without_an_order_date_are_dropped(self):
        frame = self.frame.copy()
        frame.loc[frame.index[:3], "order date (DateOrders)"] = pd.NaT
        cleaned, record = clean_data(frame)
        self.assertEqual(record["rows_without_an_order_date_dropped"], 3)
        self.assertEqual(len(cleaned), len(self.frame) - 3)

    def test_a_book_without_the_personal_columns_still_validates(self):
        report = validate_schema(self.frame)
        self.assertTrue(report["valid"])
        self.assertEqual(report["missing_required"], [])

    def test_a_book_missing_a_required_column_does_not_validate(self):
        report = validate_schema(self.frame.drop(columns=["Sales"]))
        self.assertFalse(report["valid"])
        self.assertIn("Sales", report["missing_required"])

    def test_personal_columns_present_in_the_input_are_reported(self):
        frame = self.frame.copy()
        frame["Customer Fname"] = "x"
        self.assertIn("Customer Fname",
                      validate_schema(frame)["personal_columns_present"])

    def test_the_personal_column_list_covers_the_dataco_identifying_fields(self):
        for column in ("Customer Fname", "Customer Lname", "Customer Zipcode"):
            self.assertIn(column, PERSONAL_COLUMNS)

    def test_no_per_row_margin_is_engineered(self):
        """It divided an order's profit by one of its lines."""
        enriched = engineer_features(clean_data(self.frame)[0])
        self.assertNotIn("profit_margin", enriched.columns)

    def test_the_realised_late_flag_is_derived_from_the_day_columns(self):
        enriched = engineer_features(clean_data(self.frame)[0])
        expected = (enriched["Days for shipping (real)"]
                    > enriched["Days for shipment (scheduled)"]).astype(int)
        self.assertTrue((enriched["delivered_late"] == expected).all())


class DashboardWiring(unittest.TestCase):
    """The test that would have caught the original defect."""

    @classmethod
    def setUpClass(cls):
        try:
            import dash  # noqa: F401
            import dash_bootstrap_components  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("dash is not installed") from None
        import tempfile
        from pathlib import Path
        cls._directory = tempfile.TemporaryDirectory()
        path = Path(cls._directory.name) / "book.csv"
        generate_order_book(n_orders=400, seed=5).to_csv(path, index=False)
        from src.dashboard import create_dash_app
        cls.app = create_dash_app(path)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "_directory"):
            cls._directory.cleanup()

    def test_the_app_registers_callbacks(self):
        """It previously registered none, so every filter was decorative."""
        self.assertGreater(len(self.app.callback_map), 0)

    def test_every_filter_is_an_input_to_at_least_one_callback(self):
        inputs = set()
        for callback in self.app.callback_map.values():
            for item in callback["inputs"]:
                inputs.add(item["id"])
        for control in ("date-range", "market-filter", "shipping-filter"):
            with self.subTest(control=control):
                self.assertIn(control, inputs)

    def test_every_filter_reaches_every_view(self):
        """Each callback must depend on all three controls, not just one."""
        for key, callback in self.app.callback_map.items():
            ids = {item["id"] for item in callback["inputs"]}
            with self.subTest(callback=key):
                self.assertEqual(ids, {"date-range", "market-filter",
                                       "shipping-filter"})

    def test_no_tab_output_is_left_unwired(self):
        wired = set()
        for key in self.app.callback_map:
            # The key encodes the outputs as "..a.prop...b.prop..".
            for item in key.strip(".").split("..."):
                wired.add(item.split(".")[0])
        for target in ("revenue-trend", "ontime-trend", "sourcing-intervals",
                       "inventory-scatter", "grain-panel", "kpi-row"):
            with self.subTest(target=target):
                self.assertIn(target, wired)


class DashboardFigures(unittest.TestCase):
    """Each figure builder must survive a filter selection, including an empty one."""

    @classmethod
    def setUpClass(cls):
        try:
            import plotly  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("plotly is not installed") from None
        cls.frame = generate_order_book(n_orders=400, seed=9)

    def builders(self):
        from src.dashboard import (
            grain_panel,
            inventory_scatter,
            on_time_trend,
            revenue_trend,
            sourcing_intervals,
        )
        return {"revenue_trend": lambda f: revenue_trend(f),
                "on_time_trend": lambda f: on_time_trend(f),
                "sourcing_intervals": lambda f: sourcing_intervals(f),
                "inventory_scatter": lambda f: inventory_scatter(f),
                "grain_panel": lambda f: grain_panel(f)}

    def test_every_figure_builds_on_a_normal_selection(self):
        for name, build in self.builders().items():
            with self.subTest(figure=name):
                self.assertIsNotNone(build(self.frame))

    def test_every_figure_builds_on_an_empty_selection(self):
        empty = self.frame.iloc[0:0]
        for name, build in self.builders().items():
            with self.subTest(figure=name):
                figure = build(empty)
                self.assertIsNotNone(figure)
                self.assertTrue(figure.layout.annotations,
                                "an empty panel must say why it is empty")

    def test_every_figure_builds_on_a_single_order(self):
        one = self.frame[self.frame["Order Id"] == self.frame["Order Id"].iloc[0]]
        for name, build in self.builders().items():
            with self.subTest(figure=name):
                self.assertIsNotNone(build(one))


if __name__ == "__main__":
    unittest.main()
