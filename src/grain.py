"""Decide which columns describe an order and which describe a line of one.

The order book has one row per order item. Half its columns are facts about
the order, copied onto every line: the shipping days, the delivery status, the
order status, the shipping mode, the market, both dates, the customer. The
other half vary line by line: the sales amount, the quantity, the discount,
the product.

Summing or averaging an order-level column over item rows weights every order
by how many lines it happens to contain. A two-line order counts twice, a
five-line order five times. Nothing about the arithmetic complains, and the
answer comes out plausible, which is why this survives review.

The measured cost of it on the fixture in `src.sample_data`:

    total profit          2.68 times too high
    cancellation rate     0.111 against a true 0.057

This module does not carry a hardcoded list of which column is which. The
published DataCo file names one column `Order Profit Per Order` and then
behaves, according to several published analyses, as though the figure were
per line. Rather than guess, `classify` reads the data: a column that never
varies inside an order is an order-level column, and a column that does is
not. That answer is then correct for whichever file was actually loaded.

`to_order_grain` collapses the frame to one row per order so that order-level
measures can be summed and averaged without the weighting.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

ORDER_KEY = "Order Id"

#: Columns that identify a row rather than measure anything. They are reported
#: separately so a caller can see that the classification covered everything.
IDENTIFIERS = {"Order Id", "Order Item Id", "Order Item Cardprod Id"}


@dataclass(frozen=True)
class Grain:
    """The result of reading an order book's column grains."""

    order_level: tuple[str, ...]
    item_level: tuple[str, ...]
    identifiers: tuple[str, ...]
    orders: int
    rows: int

    @property
    def lines_per_order(self) -> float:
        return self.rows / self.orders if self.orders else 0.0

    def is_order_level(self, column: str) -> bool:
        return column in self.order_level

    def describe(self) -> str:
        return (f"{self.rows:,} rows across {self.orders:,} orders "
                f"({self.lines_per_order:.2f} lines per order); "
                f"{len(self.order_level)} order-level and "
                f"{len(self.item_level)} item-level columns")


def classify(frame: pd.DataFrame, key: str = ORDER_KEY) -> Grain:
    """Read the grain of every column from the data rather than a hardcoded list.

    A column is order-level when it takes exactly one distinct value inside
    every order. Single-line orders carry no information here, so the test is
    run only on the orders that actually have more than one line; if the file
    contains no multi-line orders at all, every column is order-level by
    definition and the caller is told so by `lines_per_order` being 1.0.
    """
    if key not in frame.columns:
        raise KeyError(f"cannot determine grain without {key!r}")

    sizes = frame.groupby(key)[key].transform("size")
    multi = frame[sizes > 1]

    order_level, item_level, identifiers = [], [], []
    for column in frame.columns:
        if column in IDENTIFIERS:
            identifiers.append(column)
            continue
        if multi.empty:
            order_level.append(column)
            continue
        # nunique(dropna=False) so that a column which is null on one line of
        # an order and filled on another counts as varying, not as constant.
        varies = multi.groupby(key)[column].nunique(dropna=False).max() > 1
        (item_level if varies else order_level).append(column)

    return Grain(
        order_level=tuple(order_level),
        item_level=tuple(item_level),
        identifiers=tuple(identifiers),
        orders=int(frame[key].nunique()),
        rows=len(frame),
    )


def to_order_grain(frame: pd.DataFrame, key: str = ORDER_KEY) -> pd.DataFrame:
    """One row per order, carrying only the columns that describe the order.

    Item-level columns are dropped rather than silently reduced to their first
    value, so that a caller cannot accidentally read a per-line figure off an
    order-level frame.
    """
    grain = classify(frame, key)
    keep = [key, *grain.order_level]
    return frame[keep].drop_duplicates(subset=[key]).reset_index(drop=True)


def order_totals(frame: pd.DataFrame, columns: list[str],
                 key: str = ORDER_KEY) -> pd.DataFrame:
    """Sum item-level columns up to one row per order.

    The counterpart to `to_order_grain`: use this for money and quantity,
    which belong to the line and must be added up, and that one for status
    and timing, which belong to the order and must not.
    """
    present = [column for column in columns if column in frame.columns]
    return frame.groupby(key)[present].sum().reset_index()


def check(frame: pd.DataFrame, column: str, key: str = ORDER_KEY) -> dict:
    """Report what summing `column` over rows costs against summing over orders.

    Used by the audit and by the dashboard's own reconciliation panel, so the
    size of the weighting error is visible rather than argued about.
    """
    grain = classify(frame, key)
    if not grain.is_order_level(column):
        return {"column": column, "grain": "item", "safe_to_sum_over_rows": True}

    over_rows = float(frame[column].sum())
    over_orders = float(to_order_grain(frame, key)[column].sum())
    return {
        "column": column,
        "grain": "order",
        "safe_to_sum_over_rows": False,
        "sum_over_rows": round(over_rows, 2),
        "sum_over_orders": round(over_orders, 2),
        "inflation": round(over_rows / over_orders, 4) if over_orders else None,
    }
