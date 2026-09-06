"""Tests for filter semantics, the inventory inputs, sourcing and the audit.

The filter tests matter more here than they normally would: the dashboard
shipped with three filters and no callbacks, so nothing downstream of a filter
had ever run. These check the semantics the dashboard now depends on.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.audit import (
    independent_implementation,
    previous_implementation,
    reconcile,
)
from src.inventory_optimizer import (
    Assumptions,
    abc_classification,
    analyze_inventory,
    category_inputs,
    compute_eoq,
    compute_reorder_point,
    compute_safety_stock,
    compute_total_cost,
    daily_demand_by_category,
    previous_inputs,
)
from src.kpi_engine import apply_filters, commercial_kpis, daily_demand
from src.sample_data import generate_order_book
from src.supplier_scoring import (
    duplicate_dimension_check,
    group_performance,
    ranking_is_meaningful,
)

BOOK = generate_order_book(n_orders=900, seed=7)


class Filters(unittest.TestCase):
    def setUp(self):
        self.frame = BOOK

    def test_no_filter_returns_everything(self):
        self.assertEqual(len(apply_filters(self.frame)), len(self.frame))

    def test_all_and_none_both_mean_no_filter(self):
        """A dropdown on its default must behave like one never touched."""
        for value in ("All", None, ""):
            with self.subTest(value=value):
                self.assertEqual(len(apply_filters(self.frame, market=value)),
                                 len(self.frame))

    def test_each_filter_narrows_the_selection(self):
        market = apply_filters(self.frame, market="Europe")
        mode = apply_filters(self.frame, shipping_mode="Same Day")
        self.assertGreater(len(market), 0)
        self.assertLess(len(market), len(self.frame))
        self.assertGreater(len(mode), 0)
        self.assertLess(len(mode), len(self.frame))

    def test_a_filter_selects_only_the_requested_value(self):
        selected = apply_filters(self.frame, market="Europe")
        self.assertEqual(set(selected["Market"]), {"Europe"})

    def test_combined_filters_intersect_rather_than_union(self):
        market = apply_filters(self.frame, market="Europe")
        mode = apply_filters(self.frame, shipping_mode="Same Day")
        both = apply_filters(self.frame, market="Europe", shipping_mode="Same Day")
        self.assertTrue(set(both.index) <= set(market.index))
        self.assertTrue(set(both.index) <= set(mode.index))
        self.assertLessEqual(len(both), min(len(market), len(mode)))

    def test_filters_commute(self):
        first = apply_filters(apply_filters(self.frame, market="Europe"),
                              shipping_mode="Same Day")
        second = apply_filters(apply_filters(self.frame, shipping_mode="Same Day"),
                               market="Europe")
        self.assertEqual(set(first.index), set(second.index))

    def test_a_dimension_split_adds_back_up_to_the_unfiltered_total(self):
        """Each market filtered separately must reconcile to the whole."""
        total = self.frame["Sales"].sum()
        parts = sum(apply_filters(self.frame, market=market)["Sales"].sum()
                    for market in self.frame["Market"].unique())
        self.assertAlmostEqual(parts, total, places=4)

    def test_an_impossible_combination_returns_an_empty_frame_not_an_error(self):
        selected = apply_filters(self.frame, start="2099-01-01", end="2099-12-31")
        self.assertEqual(len(selected), 0)
        commercial_kpis(selected)

    def test_an_unknown_value_selects_nothing_rather_than_everything(self):
        self.assertEqual(len(apply_filters(self.frame, market="Atlantis")), 0)

    def test_the_date_window_is_inclusive_at_both_ends(self):
        days = self.frame["order date (DateOrders)"].dt.normalize()
        first, last = days.min(), days.max()
        selected = apply_filters(self.frame, start=str(first.date()),
                                 end=str(last.date()))
        self.assertEqual(len(selected), len(self.frame))

    def test_a_window_ending_before_it_starts_is_empty(self):
        self.assertEqual(
            len(apply_filters(self.frame, start="2017-01-01", end="2016-01-01")), 0)


class DailyDemand(unittest.TestCase):
    def test_days_with_no_orders_are_present_as_zeros(self):
        demand = daily_demand(BOOK)
        span = (demand["date"].max() - demand["date"].min()).days + 1
        self.assertEqual(len(demand), span)
        self.assertTrue((demand["revenue"] == 0).any())

    def test_the_calendar_has_no_gaps(self):
        demand = daily_demand(BOOK)
        gaps = demand["date"].diff().dt.days.dropna()
        self.assertEqual(set(gaps.unique()), {1})

    def test_the_totals_survive_reindexing(self):
        demand = daily_demand(BOOK)
        self.assertAlmostEqual(demand["revenue"].sum(), BOOK["Sales"].sum(), places=4)


class InventoryFormulas(unittest.TestCase):
    def test_eoq_matches_the_closed_form(self):
        # sqrt(2 * 1000 * 10 / 2) = 100
        self.assertEqual(compute_eoq(1000, 10, 2), 100.0)

    def test_eoq_is_the_quantity_that_minimises_total_cost(self):
        demand, ordering, holding = 4000.0, 25.0, 3.0
        best = compute_eoq(demand, ordering, holding)
        at_best = compute_total_cost(demand, best, ordering, holding)
        for quantity in (best * 0.6, best * 0.8, best * 1.25, best * 1.6):
            with self.subTest(quantity=quantity):
                self.assertGreater(
                    compute_total_cost(demand, quantity, ordering, holding), at_best)

    def test_invalid_inputs_return_zero_rather_than_a_complex_number(self):
        self.assertEqual(compute_eoq(0, 10, 2), 0.0)
        self.assertEqual(compute_eoq(1000, 10, 0), 0.0)
        self.assertEqual(compute_eoq(-5, 10, 2), 0.0)

    def test_safety_stock_rises_with_the_service_level(self):
        args = (2.0, 3.0, 1.0, 10.0)
        self.assertLess(compute_safety_stock(*args, 0.90),
                        compute_safety_stock(*args, 0.99))

    def test_safety_stock_covers_both_sources_of_variability(self):
        """Zeroing either standard deviation must reduce it."""
        full = compute_safety_stock(2.0, 3.0, 1.0, 10.0, 0.95)
        no_demand = compute_safety_stock(0.0, 3.0, 1.0, 10.0, 0.95)
        no_lead = compute_safety_stock(2.0, 3.0, 0.0, 10.0, 0.95)
        self.assertLess(no_demand, full)
        self.assertLess(no_lead, full)

    def test_safety_stock_is_zero_when_nothing_varies(self):
        self.assertEqual(compute_safety_stock(0.0, 3.0, 0.0, 10.0, 0.95), 0.0)

    def test_the_reorder_point_is_demand_over_the_lead_time_plus_the_buffer(self):
        self.assertEqual(compute_reorder_point(10.0, 4.0, 15.0), 55.0)

    def test_total_cost_is_infinite_for_a_zero_order_quantity(self):
        self.assertEqual(compute_total_cost(100, 0, 10, 2), float("inf"))


class AbcClassification(unittest.TestCase):
    def test_the_item_crossing_a_boundary_completes_its_own_class(self):
        """One item at 80 percent of value must be class A, not class B."""
        values = pd.Series([80.0, 15.0, 5.0], index=["a", "b", "c"])
        classes = abc_classification(values)
        self.assertEqual(classes["a"], "A")
        self.assertEqual(classes["b"], "B")
        self.assertEqual(classes["c"], "C")

    def test_classes_are_ordered_by_value(self):
        values = pd.Series(np.linspace(100, 1, 20))
        classes = abc_classification(values)
        ranks = {"A": 0, "B": 1, "C": 2}
        ordered = [ranks[c] for c in classes.reindex(
            values.sort_values(ascending=False).index)]
        self.assertEqual(ordered, sorted(ordered))

    def test_all_zero_values_do_not_divide_by_zero(self):
        classes = abc_classification(pd.Series([0.0, 0.0, 0.0]))
        self.assertEqual(set(classes), {"C"})


class InventoryInputs(unittest.TestCase):
    def test_demand_is_measured_over_the_calendar_not_over_selling_days(self):
        demand = daily_demand_by_category(BOOK)
        span = (BOOK["order date (DateOrders)"].dt.normalize().max()
                - BOOK["order date (DateOrders)"].dt.normalize().min()).days + 1
        per_category = demand.groupby("Category Name").size()
        self.assertEqual(set(per_category), {span})

    def test_the_previous_method_overstated_daily_demand(self):
        current = category_inputs(BOOK).set_index("category")
        previous = previous_inputs(BOOK).set_index("category")
        ratio = (previous["avg_daily_demand"] / current["avg_daily_demand"])
        self.assertGreater(ratio.min(), 1.0)

    def test_lead_time_variability_is_measured_over_orders_not_daily_means(self):
        current = category_inputs(BOOK).set_index("category")
        previous = previous_inputs(BOOK).set_index("category")
        self.assertGreater(current["lead_time_std"].mean(),
                           previous["lead_time_std"].mean())

    def test_the_assumed_cost_is_below_the_selling_price(self):
        assumptions = Assumptions(cost_to_price_ratio=0.6)
        policies = analyze_inventory(BOOK, assumptions)
        self.assertTrue((policies["assumed_unit_cost"]
                         < policies["avg_selling_price"]).all())

    def test_the_assumptions_are_reported_rather_than_buried(self):
        stated = Assumptions().as_dict()
        for key in ("ordering_cost", "holding_cost_rate", "service_level",
                    "cost_to_price_ratio"):
            self.assertIn(key, stated)

    def test_a_cheaper_assumed_cost_raises_the_order_quantity(self):
        """EOQ rises as holding cost falls, which is the formula's direction."""
        expensive = analyze_inventory(BOOK, Assumptions(cost_to_price_ratio=0.9))
        cheap = analyze_inventory(BOOK, Assumptions(cost_to_price_ratio=0.3))
        merged = expensive.set_index("category").join(
            cheap.set_index("category"), rsuffix="_cheap")
        self.assertTrue((merged["eoq_cheap"] > merged["eoq"]).all())


class Sourcing(unittest.TestCase):
    def setUp(self):
        self.performance = group_performance(BOOK)

    def test_delivery_is_counted_once_per_order_per_group(self):
        """Never once per line, or a three-line order votes three times."""
        total = self.performance["shipped_orders"].sum()
        self.assertLessEqual(total, len(BOOK))
        self.assertGreater(total, 0)

    def test_the_interval_brackets_the_rate(self):
        self.assertTrue((self.performance["on_time_low"]
                         <= self.performance["on_time_rate"]).all())
        self.assertTrue((self.performance["on_time_rate"]
                         <= self.performance["on_time_high"]).all())

    def test_a_smaller_group_gets_a_wider_interval(self):
        width = self.performance["on_time_high"] - self.performance["on_time_low"]
        correlation = np.corrcoef(self.performance["shipped_orders"], width)[0, 1]
        self.assertLess(correlation, 0)

    def test_the_retired_quality_dimension_was_the_delivery_dimension(self):
        """The exact defect: two of five criteria were one number."""
        result = duplicate_dimension_check(self.performance)
        self.assertTrue(result["identical"])
        self.assertEqual(result["max_absolute_difference"], 0.0)

    def test_a_ranking_within_the_noise_is_reported_as_such(self):
        verdict = ranking_is_meaningful(self.performance)
        self.assertIn("separated", verdict)
        self.assertIsInstance(verdict["difference_in_standard_errors"], float)

    def test_a_genuine_difference_is_reported_as_separated(self):
        table = self.performance.copy()
        table.loc[table.index[0], "on_time_rate"] = 0.99
        table.loc[table.index[0], "standard_error"] = 0.002
        table.loc[table.index[1:], "on_time_rate"] = 0.40
        table.loc[table.index[1:], "standard_error"] = 0.002
        self.assertTrue(ranking_is_meaningful(table)["separated"])

    def test_revenue_shares_sum_to_one(self):
        self.assertAlmostEqual(self.performance["revenue_share"].sum(), 1.0)


class Reconciliation(unittest.TestCase):
    """The audit is only evidence if it can actually fail."""

    def setUp(self):
        self.result = reconcile(BOOK)

    def test_the_engine_and_the_independent_implementation_agree(self):
        self.assertEqual(self.result["disagreements"], [])

    def test_every_reported_kpi_is_recomputed_independently(self):
        coverage = self.result["coverage"]
        self.assertEqual(coverage["kpis_reported"],
                         coverage["kpis_independently_recomputed"])

    def test_the_previous_implementation_is_reproduced_and_differs(self):
        previous = previous_implementation(BOOK)
        independent = independent_implementation(BOOK)
        self.assertGreater(previous["total_profit"], independent["total_profit"])
        self.assertGreater(previous["cancellation_rate"],
                           independent["cancellation_rate"])

    def test_the_grain_evidence_names_the_inflated_columns(self):
        unsafe = [row["column"] for row in self.result["grain_evidence"]
                  if not row["safe_to_sum_over_rows"]]
        self.assertIn("Order Profit Per Order", unsafe)
        self.assertNotIn("Sales", unsafe)

    def test_a_profit_column_written_per_line_is_summed_over_lines(self):
        """The published DataCo column may behave either way; both are handled."""
        per_line = generate_order_book(n_orders=300, seed=3, profit_grain="item")
        result = reconcile(per_line)
        self.assertEqual(result["disagreements"], [])
        evidence = {row["column"]: row for row in result["grain_evidence"]}
        self.assertTrue(evidence["Order Profit Per Order"]["safe_to_sum_over_rows"])


if __name__ == "__main__":
    unittest.main()
