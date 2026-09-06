"""EOQ, safety stock and reorder point, with the inputs computed correctly.

    python -m src.inventory_optimizer --input data/sample_order_book.csv

The three formulas were already right. Every input to them was wrong, which
is the harder failure to spot: the arithmetic checks out and the answer is
the wrong size.

  Average daily demand was the mean over days a category actually sold
  something. Days with no order were not in the groupby, so they were not in
  the mean. On the fixture each category sells on about 910 of 1,095 calendar
  days, so demand came out 1.19 times too high, annual demand with it, and
  EOQ by the square root of that.

  Demand standard deviation was computed over the same truncated series, so
  it missed the zero days entirely. Those are the low tail. Dropping them
  understates variability and therefore understates safety stock, in the
  opposite direction to the demand error.

  Lead-time standard deviation was the standard deviation of daily *mean*
  lead times, not of lead times. Averaging inside a day removes most of the
  variation before it is measured: 1.03 against a true 1.33 on the fixture.

  Unit cost was `Product Price`, which is the selling price. Holding cost is
  charged on what the stock is worth to hold, not on what it sells for. There
  is no cost column in this schema, so a cost is not available; the module now
  takes the assumption as an argument and names the output for what it is.

Nothing here is a recommendation. These are the textbook formulas evaluated
on whatever order book is supplied, under assumptions the caller sets, and
every one of those assumptions has to be replaced with the operator's own
figures before the output means anything.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

ORDER_DATE = "order date (DateOrders)"


@dataclass(frozen=True)
class Assumptions:
    """Everything the order book does not contain and the caller must supply.

    These are not measurements. They are stated here, in one place, so that a
    reader can see exactly how much of the output is assumption.
    """

    ordering_cost: float = 50.0
    holding_cost_rate: float = 0.20
    service_level: float = 0.95
    #: Unit cost as a fraction of selling price. The schema has no cost
    #: column. 1.0 means treating price as cost, which is what the previous
    #: version did implicitly.
    cost_to_price_ratio: float = 0.60

    def as_dict(self) -> dict:
        return {"ordering_cost": self.ordering_cost,
                "holding_cost_rate": self.holding_cost_rate,
                "service_level": self.service_level,
                "cost_to_price_ratio": self.cost_to_price_ratio,
                "note": "assumptions, not measurements; the order book "
                        "contains none of these"}


# ---------------------------------------------------------------------------
# Formulas
# ---------------------------------------------------------------------------

def compute_eoq(annual_demand: float, ordering_cost: float,
                holding_cost_per_unit: float) -> float:
    """EOQ = sqrt(2 D S / H)."""
    if annual_demand <= 0 or ordering_cost <= 0 or holding_cost_per_unit <= 0:
        return 0.0
    return round(float(np.sqrt(2 * annual_demand * ordering_cost
                               / holding_cost_per_unit)), 0)


def compute_total_cost(annual_demand: float, order_quantity: float,
                       ordering_cost: float, holding_cost_per_unit: float) -> float:
    """Annual ordering plus holding cost at a given order quantity."""
    if order_quantity <= 0:
        return float("inf")
    ordering = (annual_demand / order_quantity) * ordering_cost
    holding = (order_quantity / 2) * holding_cost_per_unit
    return round(ordering + holding, 2)


def compute_safety_stock(demand_std: float, lead_time_avg: float,
                         lead_time_std: float, avg_daily_demand: float,
                         service_level: float = 0.95) -> float:
    """SS = z sqrt(LT sigma_d^2 + d^2 sigma_LT^2).

    Covers variability in demand and in lead time together. Correct as it
    stood; what changed is that both standard deviations now arrive measured
    at the right grain.
    """
    z = float(stats.norm.ppf(service_level))
    variance = (lead_time_avg * demand_std**2) + (avg_daily_demand**2 * lead_time_std**2)
    return round(z * float(np.sqrt(max(variance, 0.0))), 0)


def compute_reorder_point(avg_daily_demand: float, avg_lead_time: float,
                          safety_stock: float) -> float:
    """ROP = d LT + SS."""
    return round(avg_daily_demand * avg_lead_time + safety_stock, 0)


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def abc_classification(values: pd.Series) -> pd.Series:
    """A is the items making up the first 80 percent of value, B the next 15.

    The item that crosses each boundary belongs to the class it completes, so
    the comparison is on the cumulative share *before* the item rather than
    after it. The previous version excluded every crossing item, which pushed
    boundary items down a class.
    """
    ordered = values.sort_values(ascending=False)
    total = ordered.sum()
    if total <= 0:
        return pd.Series("C", index=values.index)
    before = ordered.cumsum().shift(1, fill_value=0.0) / total

    classes = pd.Series("C", index=ordered.index)
    classes[before < 0.80] = "A"
    classes[(before >= 0.80) & (before < 0.95)] = "B"
    return classes.reindex(values.index)


def xyz_classification(coefficient_of_variation: pd.Series) -> pd.Series:
    """X below 0.5, Y below 1.0, Z at or above it."""
    classes = pd.Series("Z", index=coefficient_of_variation.index)
    classes[coefficient_of_variation < 0.5] = "X"
    classes[(coefficient_of_variation >= 0.5)
            & (coefficient_of_variation < 1.0)] = "Y"
    return classes


# ---------------------------------------------------------------------------
# Demand on a continuous calendar
# ---------------------------------------------------------------------------

def daily_demand_by_category(frame: pd.DataFrame,
                             group_column: str = "Category Name") -> pd.DataFrame:
    """Units per category per calendar day, including days with no orders.

    The whole point of this function. A groupby over dates produces only the
    days that exist in the data; reindexing onto the full calendar puts the
    zeros back, and the zeros are what make the mean a daily rate rather than
    a per-trading-day rate.
    """
    working = frame.copy()
    working["date"] = working[ORDER_DATE].dt.normalize()
    observed = (working.groupby([group_column, "date"])["Order Item Quantity"]
                .sum().rename("units").reset_index())

    calendar = pd.date_range(working["date"].min(), working["date"].max(), freq="D")
    categories = observed[group_column].unique()
    full = pd.MultiIndex.from_product([categories, calendar],
                                      names=[group_column, "date"])
    return (observed.set_index([group_column, "date"])
            .reindex(full, fill_value=0).reset_index())


def category_inputs(frame: pd.DataFrame,
                    group_column: str = "Category Name") -> pd.DataFrame:
    """The measured inputs to the inventory formulas, each at its own grain."""
    demand = daily_demand_by_category(frame, group_column)
    stats_by_category = (demand.groupby(group_column)["units"]
                         .agg(avg_daily_demand="mean", demand_std="std",
                              calendar_days="size",
                              selling_days=lambda s: int((s > 0).sum()),
                              total_units="sum")
                         .reset_index())

    # Lead time varies order by order, so its standard deviation is taken over
    # orders. Averaging within a day first would remove most of the spread.
    per_order = (frame[[group_column, "Order Id", "Days for shipping (real)"]]
                 .drop_duplicates(subset=[group_column, "Order Id"]))
    lead = (per_order.groupby(group_column)["Days for shipping (real)"]
            .agg(avg_lead_time="mean", lead_time_std="std").reset_index())

    money = (frame.groupby(group_column)
             .agg(avg_selling_price=("Product Price", "mean"),
                  revenue=("Sales", "sum")).reset_index())

    out = (stats_by_category.merge(lead, on=group_column)
           .merge(money, on=group_column))
    out["demand_std"] = out["demand_std"].fillna(0.0)
    out["lead_time_std"] = out["lead_time_std"].fillna(0.0)
    out["demand_cv"] = np.where(out["avg_daily_demand"] > 0,
                                out["demand_std"] / out["avg_daily_demand"], 0.0)
    out["selling_day_share"] = out["selling_days"] / out["calendar_days"]
    return out.rename(columns={group_column: "category"})


def analyze_inventory(frame: pd.DataFrame,
                      assumptions: Assumptions | None = None,
                      group_column: str = "Category Name") -> pd.DataFrame:
    """Evaluate the three formulas per category on measured inputs."""
    assumptions = assumptions or Assumptions()
    inputs = category_inputs(frame, group_column)

    inputs["assumed_unit_cost"] = (inputs["avg_selling_price"]
                                   * assumptions.cost_to_price_ratio)
    inputs["annual_demand"] = inputs["avg_daily_demand"] * 365
    holding = assumptions.holding_cost_rate * inputs["assumed_unit_cost"]

    inputs["eoq"] = [compute_eoq(d, assumptions.ordering_cost, h)
                     for d, h in zip(inputs["annual_demand"], holding, strict=True)]
    inputs["safety_stock"] = [
        compute_safety_stock(sd, lt, lts, d, assumptions.service_level)
        for sd, lt, lts, d in zip(inputs["demand_std"], inputs["avg_lead_time"],
                                  inputs["lead_time_std"],
                                  inputs["avg_daily_demand"], strict=True)]
    inputs["reorder_point"] = [
        compute_reorder_point(d, lt, ss)
        for d, lt, ss in zip(inputs["avg_daily_demand"], inputs["avg_lead_time"],
                             inputs["safety_stock"], strict=True)]
    inputs["annual_cost"] = [
        compute_total_cost(d, q, assumptions.ordering_cost, h)
        for d, q, h in zip(inputs["annual_demand"], inputs["eoq"], holding,
                           strict=True)]

    inputs["abc_class"] = abc_classification(inputs["revenue"])
    inputs["xyz_class"] = xyz_classification(inputs["demand_cv"])
    inputs["abc_xyz"] = inputs["abc_class"] + inputs["xyz_class"]
    return inputs.sort_values("revenue", ascending=False).reset_index(drop=True)


def previous_inputs(frame: pd.DataFrame,
                    group_column: str = "Category Name") -> pd.DataFrame:
    """Recompute the inputs the way this module used to, for comparison.

    Kept so the correction can be measured rather than asserted, the same way
    `src.audit` keeps the previous KPI implementation.
    """
    working = frame.copy()
    daily = (working.groupby([group_column,
                              working[ORDER_DATE].dt.date])
             .agg(daily_demand=("Order Item Quantity", "sum"),
                  lead_time=("Days for shipping (real)", "mean"))
             .reset_index())
    return (daily.groupby(group_column)
            .agg(avg_daily_demand=("daily_demand", "mean"),
                 demand_std=("daily_demand", "std"),
                 lead_time_std=("lead_time", "std"))
            .reset_index().rename(columns={group_column: "category"}))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=Path("data/sample_order_book.csv"))
    parser.add_argument("--service-level", type=float, default=0.95)
    parser.add_argument("--ordering-cost", type=float, default=50.0)
    parser.add_argument("--cost-to-price-ratio", type=float, default=0.60)
    arguments = parser.parse_args()

    from .kpi_engine import load
    frame = load(arguments.input)
    assumptions = Assumptions(ordering_cost=arguments.ordering_cost,
                              service_level=arguments.service_level,
                              cost_to_price_ratio=arguments.cost_to_price_ratio)
    policies = analyze_inventory(frame, assumptions)

    print(policies[["category", "avg_daily_demand", "demand_std",
                    "selling_day_share", "avg_lead_time", "lead_time_std",
                    "assumed_unit_cost", "eoq", "safety_stock",
                    "reorder_point", "abc_xyz"]].to_string(
        index=False, float_format=lambda v: f"{v:,.2f}"))

    previous = previous_inputs(frame).set_index("category")
    current = policies.set_index("category")
    print("\n  correction to the measured inputs")
    print(f"    average daily demand   "
          f"{(previous['avg_daily_demand'] / current['avg_daily_demand']).mean():.3f}x "
          f"too high before")
    print(f"    demand variability     "
          f"{(previous['demand_std'] / current['demand_std']).mean():.3f}x "
          f"of the correct value before")
    print(f"    lead time variability  "
          f"{(previous['lead_time_std'] / current['lead_time_std']).mean():.3f}x "
          f"of the correct value before")
    print(f"\n  assumptions: {assumptions.as_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
