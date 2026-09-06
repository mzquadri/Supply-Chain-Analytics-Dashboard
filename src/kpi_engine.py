"""Compute the dashboard KPIs, each with its definition attached.

    python -m src.kpi_engine --input data/sample_order_book.csv

Every KPI here carries the formula that produced it, the grain it was computed
at and the denominator it used, because the previous version of this module
got three of those wrong in ways that were invisible on the dashboard:

  Order-level columns were summed and averaged over item rows, which weights
  each order by the number of lines it happens to have. On the fixture that
  put total profit 2.68 times too high.

  The cancellation rate divided a count of cancelled *item rows* by a count of
  distinct *orders*. Those are different populations. On the fixture it read
  0.111 against a true 0.057, and with large enough baskets it exceeds 1,
  which would have printed a negative fill rate on the front page.

  `Late_delivery_risk` was reported as the on-time delivery rate. It is a risk
  flag, not a record of what happened. The realised outcome is available from
  the two day columns and is what `on_time_rate` now uses; the risk flag is
  still reported, under its own name.

One KPI was removed rather than fixed. Fill rate is the share of demand met
from stock, and answering it needs units ordered against units shipped. The
schema has no units-shipped column, so the number cannot be computed. What
the old code called a fill rate was one minus a cancellation rate, which is a
different question. `shipped_order_rate` now answers that question under a
name that matches it.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .grain import to_order_grain

logger = logging.getLogger(__name__)

ORDER_DATE = "order date (DateOrders)"
ORDER_KEY = "Order Id"

#: Order statuses that mean the order never shipped.
NON_SHIPPING_STATUSES = ("canceled", "cancelled", "suspected_fraud")


@dataclass(frozen=True)
class Kpi:
    """One number, with everything needed to check it."""

    name: str
    value: float
    unit: str
    formula: str
    numerator: float | None = None
    denominator: float | None = None
    grain: str = "order"
    note: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class KpiSet:
    """The KPIs behind one dashboard view."""

    view: str
    kpis: dict[str, Kpi] = field(default_factory=dict)

    def __getitem__(self, name: str) -> Kpi:
        return self.kpis[name]

    def value(self, name: str) -> float:
        return self.kpis[name].value

    def add(self, kpi: Kpi) -> None:
        self.kpis[kpi.name] = kpi

    def as_dict(self) -> dict:
        return {"view": self.view,
                "kpis": {name: kpi.as_dict() for name, kpi in self.kpis.items()}}


# ---------------------------------------------------------------------------
# Realised delivery outcome
# ---------------------------------------------------------------------------

def delivery_outcome(orders: pd.DataFrame) -> pd.Series:
    """Late, on time or early, from the two day columns.

    This is what happened. `Late_delivery_risk` is a flag about what might
    happen and is reported separately. The dashboard previously showed the
    flag under an on-time-delivery label.
    """
    delta = (orders["Days for shipping (real)"]
             - orders["Days for shipment (scheduled)"])
    return pd.Series(
        np.where(delta > 0, "late", np.where(delta < 0, "early", "on time")),
        index=orders.index, name="delivery_outcome")


def shipped_mask(orders: pd.DataFrame) -> pd.Series:
    """Orders that actually shipped, by order status."""
    if "Order Status" not in orders.columns:
        return pd.Series(True, index=orders.index)
    lowered = orders["Order Status"].astype(str).str.lower().str.strip()
    return ~lowered.isin(NON_SHIPPING_STATUSES)


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------

def commercial_kpis(frame: pd.DataFrame) -> KpiSet:
    """Revenue, discount and profit, each summed at the grain it belongs to."""
    out = KpiSet(view="commercial")
    orders = to_order_grain(frame)
    n_orders = len(orders)

    gross = float(frame["Sales"].sum())
    out.add(Kpi("gross_revenue", round(gross, 2), "currency",
                "sum of Sales over item rows", numerator=round(gross, 2),
                grain="item",
                note="list value before discount; Sales varies by line, so "
                     "summing it over rows is correct"))

    if "Order Item Total" in frame.columns:
        net = float(frame["Order Item Total"].sum())
        out.add(Kpi("net_revenue", round(net, 2), "currency",
                    "sum of Order Item Total over item rows",
                    numerator=round(net, 2), grain="item",
                    note="after line discount; this is what was billed"))
        out.add(Kpi("discount_rate", round(1 - net / gross, 4) if gross else 0.0,
                    "share", "1 - net_revenue / gross_revenue",
                    numerator=round(gross - net, 2), denominator=round(gross, 2),
                    grain="item",
                    note="weighted by value; the old code took an unweighted "
                         "mean of the per-line discount rate, which lets a "
                         "small line count as much as a large one"))

    if "Order Profit Per Order" in frame.columns:
        # Summed at whichever grain the column turns out to have. See src.grain.
        order_level = "Order Profit Per Order" in to_order_grain(frame).columns
        source = orders if order_level else frame
        profit = float(source["Order Profit Per Order"].sum())
        out.add(Kpi("total_profit", round(profit, 2), "currency",
                    f"sum of Order Profit Per Order over "
                    f"{'orders' if order_level else 'item rows'}",
                    numerator=round(profit, 2),
                    grain="order" if order_level else "item",
                    note="grain read from the data: the column is constant "
                         "within an order, so it is summed once per order"
                    if order_level else
                    "grain read from the data: the column varies within an "
                    "order, so it is a per-line figure and is summed over rows"))
        out.add(Kpi("profit_margin", round(profit / gross, 4) if gross else 0.0,
                    "share", "total_profit / gross_revenue",
                    numerator=round(profit, 2), denominator=round(gross, 2),
                    grain="mixed"))

    out.add(Kpi("orders", n_orders, "count", "distinct Order Id",
                numerator=n_orders))
    out.add(Kpi("order_lines", len(frame), "count", "rows in the order book",
                numerator=len(frame), grain="item"))
    out.add(Kpi("average_order_value", round(gross / n_orders, 2) if n_orders else 0.0,
                "currency", "gross_revenue / distinct orders",
                numerator=round(gross, 2), denominator=n_orders, grain="mixed",
                note="denominator is orders, not item rows"))
    out.add(Kpi("lines_per_order", round(len(frame) / n_orders, 3) if n_orders else 0.0,
                "ratio", "item rows / distinct orders",
                numerator=len(frame), denominator=n_orders, grain="mixed",
                note="the factor by which an order-level column is inflated "
                     "if it is summed over rows"))

    if "Customer Id" in frame.columns:
        out.add(Kpi("customers", int(frame["Customer Id"].nunique()), "count",
                    "distinct Customer Id", grain="order"))
    return out


def fulfilment_kpis(frame: pd.DataFrame) -> KpiSet:
    """Delivery timing and order completion, both at order grain."""
    out = KpiSet(view="fulfilment")
    orders = to_order_grain(frame)
    n_orders = len(orders)

    shipped = shipped_mask(orders)
    n_shipped = int(shipped.sum())
    out.add(Kpi("shipped_order_rate", round(n_shipped / n_orders, 4) if n_orders else 0.0,
                "share", "orders not cancelled / distinct orders",
                numerator=n_shipped, denominator=n_orders,
                note="both counts are orders. The old code counted cancelled "
                     "item rows against distinct orders and called the result "
                     "a fill rate"))
    out.add(Kpi("cancellation_rate",
                round(1 - n_shipped / n_orders, 4) if n_orders else 0.0,
                "share", "cancelled or suspected-fraud orders / distinct orders",
                numerator=n_orders - n_shipped, denominator=n_orders))

    # Timing is only meaningful for orders that shipped.
    delivered = orders[shipped]
    n_delivered = len(delivered)
    if n_delivered:
        outcome = delivery_outcome(delivered)
        on_time = int((outcome != "late").sum())
        out.add(Kpi("on_time_rate", round(on_time / n_delivered, 4), "share",
                    "shipped orders whose real days did not exceed scheduled "
                    "days / shipped orders",
                    numerator=on_time, denominator=n_delivered,
                    note="realised outcome from the two day columns; early "
                         "counts as on time. Cancelled orders are excluded "
                         "because they have no delivery to judge"))
        out.add(Kpi("late_rate", round(1 - on_time / n_delivered, 4), "share",
                    "1 - on_time_rate", numerator=n_delivered - on_time,
                    denominator=n_delivered))
        out.add(Kpi("early_rate", round(float((outcome == "early").mean()), 4),
                    "share", "early orders / shipped orders",
                    denominator=n_delivered,
                    note="reported separately so that beating the promise is "
                         "not mistaken for meeting it"))
        out.add(Kpi("average_lead_time_days",
                    round(float(delivered["Days for shipping (real)"].mean()), 3),
                    "days", "mean of Days for shipping (real) over shipped orders",
                    denominator=n_delivered,
                    note="averaged over orders, not item rows"))
        out.add(Kpi("average_scheduled_days",
                    round(float(delivered["Days for shipment (scheduled)"].mean()), 3),
                    "days", "mean of Days for shipment (scheduled) over shipped orders",
                    denominator=n_delivered))
        out.add(Kpi("average_delay_days",
                    round(float((delivered["Days for shipping (real)"]
                                 - delivered["Days for shipment (scheduled)"]).mean()), 3),
                    "days", "mean of (real - scheduled) over shipped orders",
                    denominator=n_delivered,
                    note="negative means the promise was beaten on average"))

    if "Late_delivery_risk" in orders.columns:
        flagged = float(orders["Late_delivery_risk"].mean())
        out.add(Kpi("late_risk_flag_rate", round(flagged, 4), "share",
                    "mean of Late_delivery_risk over orders",
                    denominator=n_orders,
                    note="this is the source file's own risk flag, not a "
                         "record of what happened. Reported so the two can be "
                         "compared, never as the on-time rate"))
    return out


def compute_all(frame: pd.DataFrame) -> dict[str, KpiSet]:
    return {"commercial": commercial_kpis(frame),
            "fulfilment": fulfilment_kpis(frame)}


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------

def apply_filters(
    frame: pd.DataFrame,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    market: str | None = None,
    shipping_mode: str | None = None,
    segment: str | None = None,
) -> pd.DataFrame:
    """Filter the order book. Both date bounds are inclusive of the whole day.

    The end bound is the trap. Order dates carry a time, so `<= Timestamp(day)`
    resolves to midnight and silently drops everything ordered during the final
    day. On the fixture that is 22 rows on the last day alone. The bound is
    therefore normalised to the end of the day.

    `None` and the string "All" both mean no filter, so that a dropdown left on
    its default behaves the same as a dropdown that was never touched.
    """
    out = frame
    if ORDER_DATE in out.columns:
        if start is not None:
            out = out[out[ORDER_DATE] >= pd.Timestamp(start).normalize()]
        if end is not None:
            closing = pd.Timestamp(end).normalize() + pd.Timedelta(days=1)
            out = out[out[ORDER_DATE] < closing]

    for column, value in (("Market", market),
                          ("Shipping Mode", shipping_mode),
                          ("Customer Segment", segment)):
        if value in (None, "All", "") or column not in out.columns:
            continue
        out = out[out[column] == value]
    return out


# ---------------------------------------------------------------------------
# Breakdowns
# ---------------------------------------------------------------------------

def revenue_by(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Revenue and order count by a dimension, each at its own grain.

    Revenue sums item rows because Sales is a line figure. Orders count
    distinct ids, so an order spanning two categories is one order in each and
    the column does not add up to the total. That is stated rather than hidden.
    """
    if column not in frame.columns:
        return pd.DataFrame()
    out = (frame.groupby(column)
           .agg(revenue=("Sales", "sum"), orders=(ORDER_KEY, "nunique"),
                lines=(ORDER_KEY, "size"))
           .reset_index()
           .sort_values("revenue", ascending=False))
    out["revenue_share"] = out["revenue"] / out["revenue"].sum()
    return out.reset_index(drop=True)


def fulfilment_by(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """On-time rate and lead time by a dimension, computed at order grain.

    The dimension must be order-level for this to mean anything. Splitting an
    order-level outcome by an item-level column such as category would count
    one late delivery once per line.
    """
    orders = to_order_grain(frame)
    if column not in orders.columns:
        return pd.DataFrame()
    shipped = orders[shipped_mask(orders)].copy()
    if shipped.empty:
        return pd.DataFrame()
    shipped["outcome"] = delivery_outcome(shipped)
    out = (shipped.groupby(column)
           .agg(orders=(ORDER_KEY, "nunique"),
                on_time_rate=("outcome", lambda s: float((s != "late").mean())),
                average_lead_time=("Days for shipping (real)", "mean"),
                average_scheduled=("Days for shipment (scheduled)", "mean"))
           .reset_index())
    out["average_delay"] = out["average_lead_time"] - out["average_scheduled"]
    return out.sort_values("on_time_rate", ascending=False).reset_index(drop=True)


def monthly_trend(frame: pd.DataFrame) -> pd.DataFrame:
    """Revenue and orders by calendar month.

    Revenue is summed. Rates are recomputed from their own numerator and
    denominator inside each month rather than averaged across months, because
    months hold different numbers of orders.
    """
    if ORDER_DATE not in frame.columns:
        return pd.DataFrame()
    working = frame.copy()
    working["month"] = working[ORDER_DATE].dt.to_period("M").dt.to_timestamp()

    revenue = (working.groupby("month")
               .agg(revenue=("Sales", "sum"), orders=(ORDER_KEY, "nunique"))
               .reset_index())

    orders = to_order_grain(working)
    orders["month"] = orders[ORDER_DATE].dt.to_period("M").dt.to_timestamp()
    shipped = orders[shipped_mask(orders)].copy()
    if not shipped.empty:
        shipped["outcome"] = delivery_outcome(shipped)
        timing = (shipped.groupby("month")
                  .agg(on_time_orders=("outcome", lambda s: int((s != "late").sum())),
                       shipped_orders=(ORDER_KEY, "nunique"),
                       average_lead_time=("Days for shipping (real)", "mean"))
                  .reset_index())
        timing["on_time_rate"] = timing["on_time_orders"] / timing["shipped_orders"]
        revenue = revenue.merge(timing, on="month", how="left")
    return revenue.sort_values("month").reset_index(drop=True)


def daily_demand(frame: pd.DataFrame) -> pd.DataFrame:
    """Daily revenue and units, on a continuous calendar.

    Days with no orders are present as zeros. Leaving them out turns the mean
    of the series into a mean over trading days, which is what the inventory
    module used to do and why its demand figures were high.
    """
    if ORDER_DATE not in frame.columns:
        return pd.DataFrame()
    working = frame.copy()
    working["date"] = working[ORDER_DATE].dt.normalize()
    daily = (working.groupby("date")
             .agg(revenue=("Sales", "sum"),
                  units=("Order Item Quantity", "sum"),
                  orders=(ORDER_KEY, "nunique"))
             .reset_index())
    calendar = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
    return (daily.set_index("date").reindex(calendar, fill_value=0)
            .rename_axis("date").reset_index())


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def load(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=[ORDER_DATE], low_memory=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=Path("data/sample_order_book.csv"))
    arguments = parser.parse_args()

    frame = load(arguments.input)
    for name, view in compute_all(frame).items():
        print(f"\n  {name}")
        for kpi in view.kpis.values():
            print(f"    {kpi.name:<24} {kpi.value:>16,.4f}  {kpi.unit}")
            print(f"    {'':<24} {kpi.formula}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
