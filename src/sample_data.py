"""Generate a synthetic order book in the DataCo column layout.

    python -m src.sample_data --orders 12000 --output data

This is a test fixture, not data. It exists so that the KPI layer, the filters
and the dashboard can be exercised and reconciled without the DataCo download,
which needs a Kaggle account and carries customer names and postcodes that do
not belong in a public repository.

Nothing here is evidence about any real supply chain, and no number computed
from it appears in the README as a business finding.

What the fixture does reproduce is the property that the KPI bugs in this
repository turn on: the row grain is the order item, and the columns divide
into two groups.

  Order-level columns are one fact about one order, copied onto every item row
  of that order: the shipping days, the delivery status, the order status, the
  shipping mode, the market, the region, the customer and both dates.

  Item-level columns vary between the lines of a single order: the sales
  amount, the quantity, the discount, the product and its category.

Summing or averaging an order-level column across item rows weights each order
by how many lines it happens to have. The generator therefore draws a genuine
spread of basket sizes, from single-line orders to five-line ones, so that the
weighting error is large enough to measure rather than a rounding difference.

`Order Profit Per Order` is deliberately configurable. In DataCo the name says
order-level but the published field behaves as though it were item-level, and
this repository has no way to check which it is without the file. Rather than
guess, the fixture can produce either, and the KPI layer detects which one it
has been handed. See `src.grain`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

MARKETS = ["Africa", "Europe", "Latam", "Pacific Asia", "Usca"]
REGIONS = {
    "Africa": ["North Africa", "West Africa", "Southern Africa"],
    "Europe": ["Northern Europe", "Western Europe", "Southern Europe"],
    "Latam": ["Central America", "South America", "Caribbean"],
    "Pacific Asia": ["Southeast Asia", "Eastern Asia", "Oceania"],
    "Usca": ["West Of Usa", "East Of Usa", "Canada"],
}
SHIPPING_MODES = ["Standard Class", "Second Class", "First Class", "Same Day"]
#: Scheduled days promised by each mode. Same Day promises the least slack, so
#: it misses its promise most often, which gives the shipping view something
#: real to show.
SCHEDULED_DAYS = {"Standard Class": 4, "Second Class": 2, "First Class": 1,
                  "Same Day": 0}
SEGMENTS = ["Consumer", "Corporate", "Home Office"]

#: Department, category, unit price. Prices are the selling price, which is
#: what DataCo publishes; it is not a unit cost, and the inventory module must
#: not treat it as one.
CATALOGUE = [
    ("Fan Shop", "Cleats", 54.99),
    ("Fan Shop", "Water Sports", 199.99),
    ("Fan Shop", "Indoor/Outdoor Games", 39.99),
    ("Apparel", "Men's Footwear", 89.99),
    ("Apparel", "Women's Apparel", 44.99),
    ("Golf", "Golf Balls", 24.99),
    ("Golf", "Golf Gloves", 19.99),
    ("Technology", "Computers", 1299.99),
    ("Technology", "Cameras", 649.99),
    ("Outdoors", "Camping & Hiking", 129.99),
    ("Outdoors", "Fishing", 74.99),
    ("Book Shop", "Books", 14.99),
]


def generate_order_book(
    n_orders: int = 12000,
    seed: int = 42,
    start: str = "2015-01-01",
    days: int = 1095,
    profit_grain: str = "order",
) -> pd.DataFrame:
    """Build an order book at order-item grain in the DataCo column layout.

    Parameters
    ----------
    n_orders:
        Number of distinct orders. The row count is larger, because most
        orders carry more than one line.
    profit_grain:
        ``"order"`` writes one profit figure per order onto every one of its
        item rows, which is what the column name promises. ``"item"`` writes a
        separate profit per line, which is how the published DataCo column
        behaves. The KPI layer detects which it has rather than assuming.
    """
    if profit_grain not in {"order", "item"}:
        raise ValueError("profit_grain must be 'order' or 'item'")

    rng = np.random.default_rng(seed)
    dates = pd.to_datetime(start) + pd.to_timedelta(
        rng.integers(0, days, n_orders), unit="D")
    # Orders arrive through the working day. The time component is what makes
    # an end-date filter written as `<= Timestamp(day)` silently drop a day.
    dates = dates + pd.to_timedelta(rng.integers(8 * 60, 20 * 60, n_orders), unit="m")

    # Basket size. Roughly half of all orders are single-line, and the tail
    # reaches five, so an order-level column averaged over item rows is
    # noticeably different from the same column averaged over orders.
    basket = rng.choice([1, 2, 3, 4, 5], n_orders, p=[0.46, 0.26, 0.15, 0.08, 0.05])

    markets = rng.choice(MARKETS, n_orders, p=[0.11, 0.28, 0.22, 0.24, 0.15])
    regions = np.array([rng.choice(REGIONS[m]) for m in markets])
    modes = rng.choice(SHIPPING_MODES, n_orders, p=[0.60, 0.20, 0.15, 0.05])
    scheduled = np.array([SCHEDULED_DAYS[m] for m in modes])

    # Realised shipping days. Same Day and First Class overrun their promise
    # far more often than Standard Class, which is the pattern the shipping
    # view exists to surface. A share of orders beats the promise outright,
    # so that early and on-time are distinguishable rather than the same set.
    slack = np.where(np.isin(modes, ["Same Day", "First Class"]), 2.4, 0.6)
    overrun = rng.poisson(slack, n_orders)
    early = rng.random(n_orders) < 0.22
    real = np.where(early,
                    scheduled - rng.integers(1, 3, n_orders),
                    scheduled + overrun)
    real = np.clip(real, 0, 8).astype(int)

    # What actually happened.
    late = (real > scheduled).astype(int)
    status = np.where(real > scheduled, "Late Delivery",
                      np.where(real < scheduled, "Advance Shipping",
                               "Shipping On Time"))

    # Late_delivery_risk is a flag about what might happen, decided before the
    # order shipped. It is a good predictor and not a perfect one, which is
    # the whole reason it must not be reported as the on-time rate: it agrees
    # with the outcome most of the time, so substituting one for the other
    # produces a plausible number that is answering a different question.
    flips = rng.random(n_orders) < 0.12
    risk_flag = np.where(flips, 1 - late, late).astype(int)

    # Order status. Cancelled and suspected-fraud orders never ship, and they
    # are the reason an order-count denominator and an item-count numerator
    # must not be mixed.
    order_status = rng.choice(
        ["Complete", "Pending", "Closed", "Pending Payment", "Processing",
         "Canceled", "Suspected_Fraud", "On_Hold", "Payment_Review"],
        n_orders, p=[0.36, 0.13, 0.14, 0.15, 0.10, 0.055, 0.025, 0.02, 0.02])
    cancelled = np.isin(order_status, ["Canceled", "Suspected_Fraud"])
    status = np.where(cancelled, "Shipping Canceled", status)

    customers = rng.integers(1, 4000, n_orders)
    segments = rng.choice(SEGMENTS, n_orders, p=[0.52, 0.30, 0.18])
    # Payment type belongs to the order, not to a line of it.
    payment = rng.choice(["Debit", "Transfer", "Payment", "Cash"], n_orders,
                         p=[0.38, 0.28, 0.27, 0.07])

    rows = []
    item_id = 0
    for order in range(n_orders):
        lines = int(basket[order])
        picks = rng.choice(len(CATALOGUE), lines, replace=False)
        order_profit_lines = []
        pending = []

        for pick in picks:
            item_id += 1
            department, category, price = CATALOGUE[pick]
            quantity = int(rng.choice([1, 2, 3, 4, 5], p=[0.55, 0.22, 0.13, 0.06, 0.04]))
            discount_rate = float(rng.choice(
                [0.0, 0.04, 0.08, 0.12, 0.18, 0.25],
                p=[0.34, 0.22, 0.18, 0.13, 0.08, 0.05]))
            gross = round(price * quantity, 2)
            discount = round(gross * discount_rate, 2)
            net = round(gross - discount, 2)
            # Margin is a property of the category, so profit correlates with
            # what was bought rather than being noise on top of revenue.
            margin = float(np.clip(rng.normal(
                {"Technology": 0.10, "Book Shop": 0.22}.get(department, 0.15), 0.13),
                -0.6, 0.5))
            profit = round(net * margin, 2)
            order_profit_lines.append(profit)

            pending.append({
                "Type": str(payment[order]),
                "Days for shipping (real)": int(real[order]),
                "Days for shipment (scheduled)": int(scheduled[order]),
                "Benefit per order": profit,
                "Sales per customer": net,
                "Delivery Status": str(status[order]),
                "Late_delivery_risk": int(risk_flag[order]),
                "Category Id": int(pick) + 1,
                "Category Name": category,
                "Customer City": f"City {customers[order] % 220:03d}",
                "Customer Country": "EE. UU." if markets[order] == "Usca" else "Puerto Rico",
                "Customer Id": int(customers[order]),
                "Customer Segment": str(segments[order]),
                "Customer State": f"S{customers[order] % 45:02d}",
                "Customer Zipcode": int(10000 + customers[order] % 80000),
                "Department Id": int(pick) % 7 + 1,
                "Department Name": department,
                "Market": str(markets[order]),
                "Order City": f"City {order % 400:03d}",
                "Order Country": "Estados Unidos",
                "Order Customer Id": int(customers[order]),
                "order date (DateOrders)": dates[order],
                "Order Id": 10000 + order,
                "Order Item Cardprod Id": int(pick) + 1000,
                "Order Item Discount": discount,
                "Order Item Discount Rate": discount_rate,
                "Order Item Id": item_id,
                "Order Item Product Price": price,
                "Order Item Profit Ratio": round(margin, 2),
                "Order Item Quantity": quantity,
                "Sales": gross,
                "Order Item Total": net,
                "Order Region": str(regions[order]),
                "Order State": f"S{order % 60:02d}",
                "Order Status": str(order_status[order]),
                "Product Card Id": int(pick) + 1000,
                "Product Category Id": int(pick) + 1,
                "Product Name": category,
                "Product Price": price,
                "Product Status": 0,
                "shipping date (DateOrders)": dates[order]
                + pd.Timedelta(days=int(real[order])),
                "Shipping Mode": str(modes[order]),
            })

        # The one column whose grain the repository cannot determine from the
        # published file. Written both ways so the detector can be tested.
        if profit_grain == "order":
            order_total = round(float(sum(order_profit_lines)), 2)
            for row in pending:
                row["Order Profit Per Order"] = order_total
        else:
            for row, profit in zip(pending, order_profit_lines, strict=True):
                row["Order Profit Per Order"] = profit
        rows.extend(pending)

    frame = pd.DataFrame(rows)
    return frame.sort_values("Order Item Id").reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profit-grain", choices=["order", "item"], default="order")
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    arguments = parser.parse_args()

    frame = generate_order_book(
        n_orders=arguments.orders, seed=arguments.seed,
        profit_grain=arguments.profit_grain)
    arguments.output.mkdir(parents=True, exist_ok=True)
    target = arguments.output / "sample_order_book.csv"
    frame.to_csv(target, index=False)

    orders = frame["Order Id"].nunique()
    print(f"  {len(frame):,} item rows across {orders:,} orders "
          f"({len(frame) / orders:.2f} lines per order)")
    print(f"  {frame['order date (DateOrders)'].min().date()} to "
          f"{frame['order date (DateOrders)'].max().date()}")
    print(f"  profit written at {arguments.profit_grain} grain")
    print(f"  wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
