"""Group-level delivery and margin performance, with the ranking's limits attached.

    python -m src.supplier_scoring --input data/sample_order_book.csv

There are no suppliers in this schema. The order book records what was sold
and how it shipped, not who supplied it. This module groups by department,
which is a proxy for a sourcing group and nothing more, and the output is
named after what it measures rather than after what a supplier scorecard
would measure.

The previous version produced a weighted five-dimension score. Three things
were wrong with it and all three are demonstrable:

  `quality_score` was `1 - on_time_rate` normalised with the direction
  reversed, which is `on_time_rate` normalised. It was arithmetically
  identical to `delivery_reliability`, to the last decimal place. The
  scorecard had four dimensions, not five, and delivery carried 0.55 of the
  weight rather than the 0.30 the configuration said.

  `flexibility` was the order count, min-max normalised. Its correlation with
  order volume was 1.000000. The largest group scored 100 by being largest.

  Min-max normalisation makes the best group 100 and the worst 0 whatever the
  spread between them. On the fixture the on-time rates ran from 0.560 to
  0.583, a spread of 2.3 points, and the scorecard rendered that as a range
  from Critical to Good.

The composite score is gone rather than reweighted. A composite needs a
defensible exchange rate between a day of lateness and a point of margin, and
this repository has no basis for one. What is here instead is each component
reported on its own scale, with a confidence interval on the delivery rate so
that a group with few orders is not ranked as though its rate were precise,
and an explicit statement of whether the spread between groups is larger than
the noise in it.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .grain import ORDER_KEY, to_order_grain
from .kpi_engine import delivery_outcome, shipped_mask

logger = logging.getLogger(__name__)

#: Groups below this many shipped orders are reported but never ranked: the
#: interval on their delivery rate is too wide for a position to mean anything.
MIN_ORDERS_TO_RANK = 30


def group_performance(frame: pd.DataFrame,
                      group_column: str = "Department Name") -> pd.DataFrame:
    """Delivery and margin performance per group, each at its proper grain.

    Delivery is a fact about an order, so it is counted once per order even
    when the order spans several lines of the group. Revenue is a fact about a
    line and is summed over lines. An order touching two groups counts as one
    order in each, so the order column does not add up to the total; that is
    inherent to splitting an order-level outcome by an item-level dimension
    and is stated in the output rather than hidden.
    """
    if group_column not in frame.columns:
        raise KeyError(f"{group_column!r} is not in the order book")

    orders = to_order_grain(frame)
    shipped_ids = set(orders.loc[shipped_mask(orders), ORDER_KEY])

    # One row per (group, order): the order's delivery outcome, attributed to
    # every group it contains, but counted once per group rather than once
    # per line.
    pairs = (frame[[group_column, ORDER_KEY]].drop_duplicates()
             .merge(orders, on=ORDER_KEY, how="left"))
    pairs = pairs[pairs[ORDER_KEY].isin(shipped_ids)].copy()
    pairs["outcome"] = delivery_outcome(pairs)

    delivery = (pairs.groupby(group_column)
                .agg(shipped_orders=(ORDER_KEY, "nunique"),
                     on_time_orders=("outcome", lambda s: int((s != "late").sum())),
                     average_lead_time=("Days for shipping (real)", "mean"),
                     average_scheduled=("Days for shipment (scheduled)", "mean"))
                .reset_index())
    delivery["on_time_rate"] = (delivery["on_time_orders"]
                                / delivery["shipped_orders"])
    delivery["schedule_variance_days"] = (delivery["average_lead_time"]
                                          - delivery["average_scheduled"])

    # A binomial standard error on the delivery rate. Without it a group with
    # 40 orders and one with 4,000 look equally certain in a ranking.
    delivery["standard_error"] = np.sqrt(
        delivery["on_time_rate"] * (1 - delivery["on_time_rate"])
        / delivery["shipped_orders"])
    delivery["on_time_low"] = (delivery["on_time_rate"]
                               - 1.96 * delivery["standard_error"]).clip(0, 1)
    delivery["on_time_high"] = (delivery["on_time_rate"]
                                + 1.96 * delivery["standard_error"]).clip(0, 1)

    money = (frame.groupby(group_column)
             .agg(revenue=("Sales", "sum"),
                  net_revenue=("Order Item Total", "sum"),
                  units=("Order Item Quantity", "sum"),
                  order_lines=(ORDER_KEY, "size"))
             .reset_index())
    money["discount_rate"] = 1 - money["net_revenue"] / money["revenue"]

    out = delivery.merge(money, on=group_column, how="outer")
    out["revenue_share"] = out["revenue"] / out["revenue"].sum()
    out = out.rename(columns={group_column: "group"})
    return out.sort_values("on_time_rate", ascending=False).reset_index(drop=True)


def ranking_is_meaningful(performance: pd.DataFrame) -> dict:
    """Is the spread between groups larger than the uncertainty within them?

    The question the old scorecard never asked. If the best and second-best
    intervals overlap, the ordering is a draw and reporting a winner turns
    noise into a finding.
    """
    rankable = performance[performance["shipped_orders"] >= MIN_ORDERS_TO_RANK]
    rankable = rankable.sort_values("on_time_rate", ascending=False)
    if len(rankable) < 2:
        return {"rankable_groups": len(rankable), "verdict": "too few groups to rank"}

    best, second = rankable.iloc[0], rankable.iloc[1]
    difference = float(best["on_time_rate"] - second["on_time_rate"])
    combined = float(np.sqrt(best["standard_error"] ** 2
                             + second["standard_error"] ** 2))
    in_errors = difference / combined if combined else 0.0

    spread = float(rankable["on_time_rate"].max() - rankable["on_time_rate"].min())
    return {
        "rankable_groups": len(rankable),
        "excluded_below_min_orders": int(len(performance) - len(rankable)),
        "best": str(best["group"]),
        "second": str(second["group"]),
        "difference": round(difference, 4),
        "difference_in_standard_errors": round(in_errors, 2),
        "full_spread": round(spread, 4),
        "separated": bool(in_errors >= 2.0),
        "verdict": ("the leading group is separated from the next by more than "
                    "two standard errors" if in_errors >= 2.0 else
                    "the leading group is within two standard errors of the "
                    "next, so this ordering is not evidence that it performs "
                    "better"),
    }


def duplicate_dimension_check(performance: pd.DataFrame) -> dict:
    """Show that the retired quality dimension carried no separate information.

    Kept as a live check rather than a claim in the README: it recreates both
    old dimensions from the current data and reports their correlation.
    """
    def min_max(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
        low, high = series.min(), series.max()
        if high == low:
            return pd.Series(50.0, index=series.index)
        scaled = (series - low) / (high - low) * 100
        return scaled if higher_is_better else 100 - scaled

    reliability = min_max(performance["on_time_rate"], True)
    quality = min_max(1 - performance["on_time_rate"], False)
    return {
        "max_absolute_difference": round(float((reliability - quality).abs().max()), 10),
        "identical": bool(np.allclose(reliability, quality)),
        "note": "the retired quality_score was 1 - on_time_rate normalised with "
                "the direction reversed, which is on_time_rate normalised",
    }


def summarise(frame: pd.DataFrame,
              group_column: str = "Department Name") -> dict:
    performance = group_performance(frame, group_column)
    return {
        "grouped_by": group_column,
        "is_a_supplier": False,
        "note": "the schema has no supplier column; department is a sourcing "
                "proxy and this is not a supplier assessment",
        "groups": performance.to_dict("records"),
        "ranking": ranking_is_meaningful(performance),
        "retired_quality_dimension": duplicate_dimension_check(performance),
        "minimum_orders_to_rank": MIN_ORDERS_TO_RANK,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=Path("data/sample_order_book.csv"))
    parser.add_argument("--group-by", type=str, default="Department Name")
    arguments = parser.parse_args()

    from .kpi_engine import load
    frame = load(arguments.input)
    performance = group_performance(frame, arguments.group_by)

    columns = ["group", "shipped_orders", "on_time_rate", "on_time_low",
               "on_time_high", "average_lead_time", "schedule_variance_days",
               "revenue", "discount_rate"]
    print(performance[columns].to_string(
        index=False, float_format=lambda v: f"{v:,.4f}"))

    ranking = ranking_is_meaningful(performance)
    print(f"\n  {ranking['best']} leads {ranking['second']} by "
          f"{ranking['difference']:.4f}, which is "
          f"{ranking['difference_in_standard_errors']} standard errors")
    print(f"  {ranking['verdict']}")

    duplicate = duplicate_dimension_check(performance)
    print(f"\n  retired quality dimension was identical to delivery "
          f"reliability: {duplicate['identical']} "
          f"(max difference {duplicate['max_absolute_difference']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
