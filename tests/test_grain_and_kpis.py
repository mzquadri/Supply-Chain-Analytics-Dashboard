"""Tests for column grain and the KPI definitions built on it.

The fixtures here are small enough to work out by hand. Three orders, seven
lines, one cancellation: every expected value below can be checked on paper,
which is the only way to test a KPI without reimplementing it in the test.
"""

from __future__ import annotations

import unittest

import pandas as pd

from src.grain import check, classify, order_totals, to_order_grain
from src.kpi_engine import (
    apply_filters,
    commercial_kpis,
    delivery_outcome,
    fulfilment_kpis,
    monthly_trend,
    revenue_by,
    shipped_mask,
)


def book() -> pd.DataFrame:
    """Three orders, seven lines.

        order 1  3 lines  shipped, 2 days real against 3 scheduled  (early)
        order 2  3 lines  shipped, 5 days real against 3 scheduled  (late)
        order 3  1 line   cancelled

    Order-level profit is 100, 200 and 50, written onto every line of its
    order. Summing that column over the seven rows gives 950; the correct
    total is 350.
    """
    rows = []
    spec = [
        (1, 3, 2, 3, "Complete", 100.0, "Europe", "Standard Class"),
        (2, 3, 5, 3, "Complete", 200.0, "Usca", "Same Day"),
        (3, 1, 4, 3, "Canceled", 50.0, "Europe", "Standard Class"),
    ]
    item = 0
    for order, lines, real, scheduled, status, profit, market, mode in spec:
        for line in range(lines):
            item += 1
            rows.append({
                "Order Id": order,
                "Order Item Id": item,
                "order date (DateOrders)": pd.Timestamp(f"2020-0{order}-15 14:30"),
                "Sales": 100.0 * (line + 1),
                "Order Item Total": 90.0 * (line + 1),
                "Order Item Quantity": line + 1,
                "Order Profit Per Order": profit,
                "Days for shipping (real)": real,
                "Days for shipment (scheduled)": scheduled,
                "Order Status": status,
                "Late_delivery_risk": 1 if real > scheduled else 0,
                "Market": market,
                "Shipping Mode": mode,
                "Order Region": "R1",
                "Category Name": f"Cat{line + 1}",
                "Department Name": "Dept",
                "Customer Id": 900 + order,
                "Product Price": 50.0,
            })
    return pd.DataFrame(rows)


class Grain(unittest.TestCase):
    def setUp(self):
        self.frame = book()

    def test_a_column_constant_inside_every_order_is_order_level(self):
        grain = classify(self.frame)
        for column in ("Days for shipping (real)", "Order Status", "Market",
                       "Order Profit Per Order", "Customer Id"):
            with self.subTest(column=column):
                self.assertIn(column, grain.order_level)

    def test_a_column_that_varies_inside_an_order_is_item_level(self):
        grain = classify(self.frame)
        for column in ("Sales", "Order Item Quantity", "Category Name"):
            with self.subTest(column=column):
                self.assertIn(column, grain.item_level)

    def test_the_counts_are_orders_and_rows_not_both_rows(self):
        grain = classify(self.frame)
        self.assertEqual(grain.orders, 3)
        self.assertEqual(grain.rows, 7)
        self.assertAlmostEqual(grain.lines_per_order, 7 / 3)

    def test_collapsing_to_order_grain_gives_one_row_per_order(self):
        orders = to_order_grain(self.frame)
        self.assertEqual(len(orders), 3)
        self.assertEqual(sorted(orders["Order Id"]), [1, 2, 3])

    def test_item_level_columns_are_dropped_rather_than_silently_reduced(self):
        """Keeping the first line's Sales on an order row invites misreading."""
        orders = to_order_grain(self.frame)
        self.assertNotIn("Sales", orders.columns)
        self.assertNotIn("Category Name", orders.columns)

    def test_summing_an_order_level_column_over_rows_is_reported_as_unsafe(self):
        result = check(self.frame, "Order Profit Per Order")
        self.assertFalse(result["safe_to_sum_over_rows"])
        self.assertEqual(result["sum_over_rows"], 950.0)
        self.assertEqual(result["sum_over_orders"], 350.0)

    def test_summing_an_item_level_column_over_rows_is_reported_as_safe(self):
        self.assertTrue(check(self.frame, "Sales")["safe_to_sum_over_rows"])

    def test_order_totals_adds_item_columns_up_to_the_order(self):
        totals = order_totals(self.frame, ["Sales"]).set_index("Order Id")
        self.assertEqual(totals.loc[1, "Sales"], 600.0)   # 100 + 200 + 300
        self.assertEqual(totals.loc[3, "Sales"], 100.0)

    def test_a_book_of_single_line_orders_classifies_everything_as_order_level(self):
        single = self.frame.drop_duplicates("Order Id")
        grain = classify(single)
        self.assertEqual(grain.lines_per_order, 1.0)
        self.assertIn("Sales", grain.order_level)


class Commercial(unittest.TestCase):
    def setUp(self):
        self.kpis = commercial_kpis(book())

    def test_revenue_sums_the_item_column_over_rows(self):
        # (100+200+300) + (100+200+300) + 100
        self.assertEqual(self.kpis.value("gross_revenue"), 1300.0)

    def test_profit_is_counted_once_per_order_not_once_per_line(self):
        self.assertEqual(self.kpis.value("total_profit"), 350.0)

    def test_the_margin_uses_the_once_per_order_profit(self):
        self.assertAlmostEqual(self.kpis.value("profit_margin"),
                               round(350.0 / 1300.0, 4))

    def test_average_order_value_divides_by_orders_not_by_rows(self):
        self.assertAlmostEqual(self.kpis.value("average_order_value"),
                               round(1300.0 / 3, 2))

    def test_the_discount_rate_is_weighted_by_value(self):
        """Net is 0.9 of gross on every line, so the rate is 0.10 exactly.

        An unweighted mean of per-line rates would also give 0.10 here, so the
        test below builds a case where they differ.
        """
        self.assertAlmostEqual(self.kpis.value("discount_rate"), 0.10, places=4)

    def test_a_large_line_moves_the_discount_rate_more_than_a_small_one(self):
        frame = book()
        # One large line at no discount, one tiny line at 50 percent.
        frame.loc[0, ["Sales", "Order Item Total"]] = [10000.0, 10000.0]
        frame.loc[1, ["Sales", "Order Item Total"]] = [10.0, 5.0]
        weighted = commercial_kpis(frame).value("discount_rate")
        unweighted = float((1 - frame["Order Item Total"] / frame["Sales"]).mean())
        self.assertLess(weighted, unweighted)

    def test_lines_per_order_reports_the_inflation_factor(self):
        self.assertAlmostEqual(self.kpis.value("lines_per_order"),
                               round(7 / 3, 3))

    def test_every_kpi_carries_a_formula(self):
        for kpi in self.kpis.kpis.values():
            with self.subTest(kpi=kpi.name):
                self.assertTrue(kpi.formula)
                self.assertTrue(kpi.unit)


class Fulfilment(unittest.TestCase):
    def setUp(self):
        self.frame = book()
        self.kpis = fulfilment_kpis(self.frame)

    def test_cancellation_counts_orders_on_both_sides_of_the_division(self):
        self.assertAlmostEqual(self.kpis.value("cancellation_rate"),
                               round(1 / 3, 4))
        self.assertAlmostEqual(self.kpis.value("shipped_order_rate"),
                               round(2 / 3, 4))

    def test_the_old_formula_could_exceed_one_and_this_one_cannot(self):
        """The bug that would have printed a negative fill rate.

        Five cancelled item rows against three orders gives 1.67, so one minus
        it is negative. Counting orders on both sides cannot do that.
        """
        frame = book()
        frame["Order Status"] = "Canceled"
        cancelled_rows = frame["Order Status"].str.lower().str.contains("cancel").sum()
        old_rate = cancelled_rows / frame["Order Id"].nunique()
        self.assertGreater(old_rate, 1.0)
        self.assertLess(1 - old_rate, 0.0)

        rate = fulfilment_kpis(frame).value("cancellation_rate")
        self.assertLessEqual(rate, 1.0)
        self.assertGreaterEqual(fulfilment_kpis(frame).value("shipped_order_rate"), 0.0)

    def test_on_time_uses_the_outcome_and_excludes_cancelled_orders(self):
        """Order 1 was early and order 2 late, so one of two shipped is on time."""
        self.assertAlmostEqual(self.kpis.value("on_time_rate"), 0.5)
        self.assertEqual(self.kpis["on_time_rate"].denominator, 2)

    def test_early_is_counted_as_on_time_and_also_reported_separately(self):
        self.assertAlmostEqual(self.kpis.value("early_rate"), 0.5)
        self.assertAlmostEqual(self.kpis.value("late_rate"), 0.5)

    def test_the_risk_flag_is_reported_under_its_own_name(self):
        """It is a prediction, and must never be the on-time rate.

        Here the flag is set on the cancelled order too, so the two differ:
        two of three orders carry the flag, against one of two shipped orders
        being late.
        """
        frame = book()
        frame["Late_delivery_risk"] = 1
        kpis = fulfilment_kpis(frame)
        self.assertEqual(kpis.value("late_risk_flag_rate"), 1.0)
        self.assertAlmostEqual(kpis.value("late_rate"), 0.5)

    def test_lead_time_is_averaged_over_orders_not_over_rows(self):
        """Orders 1 and 2 shipped in 2 and 5 days, so the mean is 3.5.

        Averaged over the six shipped item rows it is also 3.5 here because
        both orders have three lines; the test below breaks the tie.
        """
        self.assertAlmostEqual(self.kpis.value("average_lead_time_days"), 3.5)

    def test_an_order_with_more_lines_does_not_pull_the_lead_time_average(self):
        frame = book()
        extra = frame[frame["Order Id"] == 2].copy()
        extra["Order Item Id"] = extra["Order Item Id"] + 100
        widened = pd.concat([frame, extra], ignore_index=True)

        over_rows = widened[widened["Order Status"] != "Canceled"][
            "Days for shipping (real)"].mean()
        by_order = fulfilment_kpis(widened).value("average_lead_time_days")
        self.assertAlmostEqual(by_order, 3.5)
        self.assertGreater(over_rows, by_order)

    def test_delivery_outcome_names_all_three_cases(self):
        orders = to_order_grain(book())
        outcome = delivery_outcome(orders)
        self.assertEqual(set(outcome), {"early", "late"})
        equal = orders.copy()
        equal["Days for shipping (real)"] = equal["Days for shipment (scheduled)"]
        self.assertEqual(set(delivery_outcome(equal)), {"on time"})

    def test_shipped_mask_treats_suspected_fraud_as_unshipped(self):
        orders = to_order_grain(book())
        orders.loc[0, "Order Status"] = "Suspected_Fraud"
        self.assertEqual(int(shipped_mask(orders).sum()), 1)


class Breakdowns(unittest.TestCase):
    def test_revenue_by_a_dimension_adds_up_to_the_total(self):
        frame = book()
        table = revenue_by(frame, "Category Name")
        self.assertAlmostEqual(table["revenue"].sum(), frame["Sales"].sum())
        self.assertAlmostEqual(table["revenue_share"].sum(), 1.0)

    def test_an_order_spanning_categories_counts_once_in_each(self):
        """So the order column deliberately does not add up to the total."""
        table = revenue_by(book(), "Category Name")
        self.assertGreater(table["orders"].sum(), 3)

    def test_the_monthly_rate_is_rebuilt_not_averaged(self):
        trend = monthly_trend(book())
        overall = trend["on_time_orders"].sum() / trend["shipped_orders"].sum()
        self.assertAlmostEqual(overall, 0.5)

    def test_empty_input_returns_empty_tables_rather_than_raising(self):
        empty = book().iloc[0:0]
        self.assertTrue(revenue_by(empty, "Market").empty)
        self.assertTrue(monthly_trend(empty).empty)
        commercial_kpis(empty)
        fulfilment_kpis(empty)


class DateBoundaries(unittest.TestCase):
    def test_the_end_bound_includes_orders_placed_during_the_final_day(self):
        """Order dates carry a time. `<= Timestamp(day)` means midnight."""
        frame = book()
        last = frame["order date (DateOrders)"].max()
        naive = (frame["order date (DateOrders)"] <= last.normalize()).sum()
        kept = len(apply_filters(frame, end=str(last.date())))
        self.assertLess(naive, kept)
        self.assertEqual(kept, len(frame))

    def test_the_start_bound_includes_the_whole_first_day(self):
        frame = book()
        first = frame["order date (DateOrders)"].min()
        self.assertEqual(len(apply_filters(frame, start=str(first.date()))),
                         len(frame))

    def test_a_single_day_window_selects_that_day(self):
        frame = book()
        day = frame["order date (DateOrders)"].min().date()
        selected = apply_filters(frame, start=str(day), end=str(day))
        self.assertEqual(set(selected["Order Id"]), {1})


if __name__ == "__main__":
    unittest.main()
