"""Reconcile every headline KPI against an independent recomputation.

    python -m src.audit --input data/sample_order_book.csv

Three numbers are produced for each KPI.

  `previous` is what this repository printed before the rewrite, reproduced
  here exactly, including its grain and denominator mistakes.

  `current` comes from `src.kpi_engine`.

  `independent` is computed again from the order book by the plain-pandas
  functions below, which share no code with the KPI engine. Two
  implementations agreeing is weak evidence when one calls the other, so this
  one deliberately does not.

`current` and `independent` must agree to the tolerance in `TOLERANCE` or the
audit exits non-zero. `previous` is reported alongside so that the size of
each correction is on the record rather than asserted.

The audit runs against whatever order book it is given. On the synthetic
fixture the corrections are the ones quoted in the README. On a real DataCo
download the same code runs and the same reconciliation applies, but the
numbers are the operator's and nothing here claims to know them.

Writes results/kpi_audit.json.
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import kpi_engine as engine
from .grain import check, classify

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "kpi_audit.json"

#: Relative tolerance between the KPI engine and the independent recomputation.
#: Both work from the same rows, so the only permitted difference is rounding.
TOLERANCE = 1e-6


# ---------------------------------------------------------------------------
# What the repository used to print
# ---------------------------------------------------------------------------

def previous_implementation(frame: pd.DataFrame) -> dict:
    """Reproduce the KPIs exactly as this repository computed them before.

    Kept so the audit can quantify each correction rather than describe it.
    Every line here is a faithful copy of the old `compute_overview_kpis`.
    """
    total_revenue = frame["Sales"].sum()
    total_orders = frame["Order Id"].nunique()
    total_profit = frame["Order Profit Per Order"].sum()

    # Denominator was item rows, not orders.
    on_time = (frame["Late_delivery_risk"] == 0).sum()
    on_time_rate = on_time / max(len(frame), 1)

    # Numerator counted item rows, denominator counted orders.
    cancelled_rows = (frame["Order Status"].astype(str).str.lower()
                      .str.contains("cancel", na=False).sum())
    cancel_rate = cancelled_rows / max(total_orders, 1)

    return {
        "gross_revenue": round(float(total_revenue), 2),
        "total_profit": round(float(total_profit), 2),
        "profit_margin": round(float(total_profit / max(total_revenue, 1)), 4),
        "average_order_value": round(float(total_revenue / max(total_orders, 1)), 2),
        "on_time_rate": round(float(on_time_rate), 4),
        "average_lead_time_days": round(
            float(frame["Days for shipping (real)"].mean()), 3),
        "shipped_order_rate": round(float(1 - cancel_rate), 4),
        "cancellation_rate": round(float(cancel_rate), 4),
    }


# ---------------------------------------------------------------------------
# An independent second implementation
# ---------------------------------------------------------------------------

def independent_implementation(frame: pd.DataFrame) -> dict:
    """Recompute the same KPIs without touching src.kpi_engine.

    Written deliberately in a different style: explicit per-order tables built
    with pivots and joins rather than the engine's grain helpers, so that a
    bug in the grain module cannot hide behind an agreeing answer.
    """
    date = "order date (DateOrders)"

    # One row per order, built by taking the first row of each order for the
    # order-level columns. This is a different route to the same place.
    ordered = frame.sort_values("Order Item Id")
    per_order = ordered.groupby("Order Id").first()

    n_orders = int(frame["Order Id"].nunique())
    gross = float(frame["Sales"].sum())
    net = float(frame["Order Item Total"].sum())

    # Profit: decide the grain by asking whether the column has more than one
    # value inside any order, rather than by calling the grain module.
    spread = frame.groupby("Order Id")["Order Profit Per Order"].nunique(dropna=False)
    profit_is_per_line = bool((spread > 1).any())
    if profit_is_per_line:
        profit = float(frame["Order Profit Per Order"].sum())
    else:
        profit = float(per_order["Order Profit Per Order"].sum())

    lowered = per_order["Order Status"].astype(str).str.lower().str.strip()
    cancelled = lowered.isin(engine.NON_SHIPPING_STATUSES)
    n_cancelled = int(cancelled.sum())
    delivered = per_order[~cancelled]

    late = (delivered["Days for shipping (real)"]
            > delivered["Days for shipment (scheduled)"])
    early = (delivered["Days for shipping (real)"]
             < delivered["Days for shipment (scheduled)"])

    return {
        "gross_revenue": round(gross, 2),
        "net_revenue": round(net, 2),
        "discount_rate": round(1 - net / gross, 4) if gross else 0.0,
        "total_profit": round(profit, 2),
        "profit_margin": round(profit / gross, 4) if gross else 0.0,
        "orders": n_orders,
        "order_lines": len(frame),
        "average_order_value": round(gross / n_orders, 2) if n_orders else 0.0,
        "lines_per_order": round(len(frame) / n_orders, 3) if n_orders else 0.0,
        "customers": int(frame["Customer Id"].nunique()),
        "shipped_order_rate": round(1 - n_cancelled / n_orders, 4) if n_orders else 0.0,
        "cancellation_rate": round(n_cancelled / n_orders, 4) if n_orders else 0.0,
        "on_time_rate": round(float((~late).mean()), 4) if len(delivered) else 0.0,
        "late_rate": round(float(late.mean()), 4) if len(delivered) else 0.0,
        "early_rate": round(float(early.mean()), 4) if len(delivered) else 0.0,
        "average_lead_time_days": round(
            float(delivered["Days for shipping (real)"].mean()), 3),
        "average_scheduled_days": round(
            float(delivered["Days for shipment (scheduled)"].mean()), 3),
        "average_delay_days": round(
            float((delivered["Days for shipping (real)"]
                   - delivered["Days for shipment (scheduled)"]).mean()), 3),
        "late_risk_flag_rate": round(
            float(per_order["Late_delivery_risk"].mean()), 4),
        "first_order": str(frame[date].min().date()),
        "last_order": str(frame[date].max().date()),
    }


# ---------------------------------------------------------------------------
# Reconciliation
# ---------------------------------------------------------------------------

def reconcile(frame: pd.DataFrame) -> dict:
    """Build the reconciliation table and the supporting grain evidence."""
    previous = previous_implementation(frame)
    independent = independent_implementation(frame)

    current = {}
    for view in engine.compute_all(frame).values():
        for kpi in view.kpis.values():
            current[kpi.name] = kpi.value

    rows, disagreements = [], []
    for name in sorted(set(current) | set(independent)):
        engine_value = current.get(name)
        second_value = independent.get(name)
        agrees = None
        if engine_value is not None and isinstance(second_value, int | float):
            scale = max(abs(engine_value), abs(second_value), 1.0)
            agrees = abs(engine_value - second_value) / scale <= TOLERANCE
            if not agrees:
                disagreements.append(name)
        rows.append({
            "kpi": name,
            "previous": previous.get(name),
            "current": engine_value,
            "independent": second_value,
            "agrees": agrees,
            "correction": None if previous.get(name) is None or engine_value is None
            else round(engine_value - previous[name], 4),
        })

    grain = classify(frame)
    return {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        # What produced these numbers. requirements.txt declares floors rather than
        # exact pins, so a clone a year from now resolves different versions; when the
        # recorded audit stops reproducing, this says what changed underneath it. It is
        # deliberately outside the set of keys the drift check compares, because the
        # interpreter version is not a property of the result.
        "environment": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "source_rows": len(frame),
        "source_orders": grain.orders,
        "lines_per_order": round(grain.lines_per_order, 4),
        "order_level_columns": list(grain.order_level),
        "item_level_columns": list(grain.item_level),
        "grain_evidence": [check(frame, column) for column in
                           ("Order Profit Per Order", "Sales",
                            "Days for shipping (real)", "Late_delivery_risk")],
        "tolerance": TOLERANCE,
        "reconciliation": rows,
        "disagreements": disagreements,
        "coverage": {
            "kpis_reported": len(current),
            "kpis_independently_recomputed": sum(
                1 for row in rows if row["agrees"] is not None),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=Path("data/sample_order_book.csv"))
    parser.add_argument("--out", type=Path, default=OUT)
    arguments = parser.parse_args()

    frame = engine.load(arguments.input)
    result = reconcile(frame)

    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(result, indent=2) + "\n",
                             encoding="utf-8", newline="\n")

    print(f"  {result['source_rows']:,} rows across {result['source_orders']:,} "
          f"orders ({result['lines_per_order']:.2f} lines per order)\n")
    header = f"  {'KPI':<26}{'previous':>16}{'current':>16}{'independent':>16}  ok"
    print(header)
    print(f"  {'-' * (len(header) - 2)}")
    for row in result["reconciliation"]:
        def show(value):
            if value is None:
                return "-"
            if isinstance(value, float):
                return f"{value:,.4f}"
            if isinstance(value, int):
                return f"{value:,}"
            return str(value)
        mark = "" if row["agrees"] is None else ("yes" if row["agrees"] else "NO")
        print(f"  {row['kpi']:<26}{show(row['previous']):>16}"
              f"{show(row['current']):>16}{show(row['independent']):>16}  {mark}")

    covered = result["coverage"]
    print(f"\n  {covered['kpis_independently_recomputed']} of "
          f"{covered['kpis_reported']} KPIs recomputed independently")

    if result["disagreements"]:
        raise SystemExit("\n  reconciliation failed for: "
                         + ", ".join(result["disagreements"]))
    print("  the KPI engine and the independent recomputation agree")
    print(f"\n  wrote {arguments.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
