"""
KPI Computation Engine for Supply Chain Dashboard.

Centralized module for computing all key performance indicators (KPIs)
used across the dashboard views.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# KPI data classes
# ---------------------------------------------------------------------------


@dataclass
class OverviewKPIs:
    """Top-level dashboard KPIs."""

    total_revenue: float
    total_orders: int
    total_customers: int
    avg_order_value: float
    total_profit: float
    profit_margin: float
    avg_lead_time: float
    on_time_delivery_rate: float
    late_delivery_rate: float
    fill_rate: float
    order_cancellation_rate: float
    unique_products: int
    unique_markets: int


@dataclass
class ShippingKPIs:
    """Shipping performance KPIs."""

    avg_shipping_days: float
    avg_scheduled_days: float
    avg_delay: float
    on_time_pct: float
    late_pct: float
    shipping_mode_breakdown: dict
    region_performance: dict


@dataclass
class FinancialKPIs:
    """Financial performance KPIs."""

    gross_revenue: float
    total_profit: float
    avg_profit_per_order: float
    avg_discount_rate: float
    revenue_by_segment: dict
    revenue_by_market: dict
    profit_trend: pd.DataFrame


# ---------------------------------------------------------------------------
# Overview KPIs
# ---------------------------------------------------------------------------


def compute_overview_kpis(df: pd.DataFrame) -> OverviewKPIs:
    """Compute high-level overview KPIs."""
    total_revenue = df["Sales"].sum()
    total_orders = df["Order Id"].nunique()
    total_customers = df["Customer Id"].nunique() if "Customer Id" in df.columns else 0
    avg_order_value = total_revenue / max(total_orders, 1)

    total_profit = (
        df["Order Profit Per Order"].sum()
        if "Order Profit Per Order" in df.columns
        else 0
    )
    profit_margin = total_profit / max(total_revenue, 1)

    avg_lead_time = df["Days for shipping (real)"].mean()

    on_time = (df["Late_delivery_risk"] == 0).sum()
    total = len(df)
    on_time_rate = on_time / max(total, 1)
    late_rate = 1 - on_time_rate

    # Fill rate approximation: orders that were not cancelled
    if "Order Status" in df.columns:
        cancelled = (
            df["Order Status"].str.lower().str.contains("cancel", na=False).sum()
        )
        cancel_rate = cancelled / max(total_orders, 1)
        fill_rate = 1 - cancel_rate
    else:
        cancel_rate = 0
        fill_rate = 1.0

    unique_products = (
        df["Product Name"].nunique() if "Product Name" in df.columns else 0
    )
    unique_markets = df["Market"].nunique() if "Market" in df.columns else 0

    return OverviewKPIs(
        total_revenue=round(total_revenue, 2),
        total_orders=total_orders,
        total_customers=total_customers,
        avg_order_value=round(avg_order_value, 2),
        total_profit=round(total_profit, 2),
        profit_margin=round(profit_margin, 4),
        avg_lead_time=round(avg_lead_time, 2),
        on_time_delivery_rate=round(on_time_rate, 4),
        late_delivery_rate=round(late_rate, 4),
        fill_rate=round(fill_rate, 4),
        order_cancellation_rate=round(cancel_rate, 4),
        unique_products=unique_products,
        unique_markets=unique_markets,
    )


# ---------------------------------------------------------------------------
# Shipping KPIs
# ---------------------------------------------------------------------------


def compute_shipping_kpis(df: pd.DataFrame) -> ShippingKPIs:
    """Compute shipping and delivery performance KPIs."""
    avg_shipping = df["Days for shipping (real)"].mean()
    avg_scheduled = df["Days for shipment (scheduled)"].mean()
    avg_delay = avg_shipping - avg_scheduled

    on_time = (df["Late_delivery_risk"] == 0).mean()
    late = 1 - on_time

    # Shipping mode breakdown
    mode_breakdown = {}
    if "Shipping Mode" in df.columns:
        mode_counts = (
            df.groupby("Shipping Mode")
            .agg(
                orders=("Order Id", "nunique"),
                avg_days=("Days for shipping (real)", "mean"),
                late_pct=("Late_delivery_risk", "mean"),
            )
            .to_dict("index")
        )
        mode_breakdown = mode_counts

    # Region performance
    region_perf = {}
    if "Order Region" in df.columns:
        region_stats = (
            df.groupby("Order Region")
            .agg(
                orders=("Order Id", "nunique"),
                avg_lead_time=("Days for shipping (real)", "mean"),
                on_time_rate=("Late_delivery_risk", lambda x: (x == 0).mean()),
            )
            .to_dict("index")
        )
        region_perf = region_stats

    return ShippingKPIs(
        avg_shipping_days=round(avg_shipping, 2),
        avg_scheduled_days=round(avg_scheduled, 2),
        avg_delay=round(avg_delay, 2),
        on_time_pct=round(on_time * 100, 1),
        late_pct=round(late * 100, 1),
        shipping_mode_breakdown=mode_breakdown,
        region_performance=region_perf,
    )


# ---------------------------------------------------------------------------
# Financial KPIs
# ---------------------------------------------------------------------------


def compute_financial_kpis(df: pd.DataFrame) -> FinancialKPIs:
    """Compute financial and revenue KPIs."""
    gross_revenue = df["Sales"].sum()
    total_profit = df["Order Profit Per Order"].sum()
    avg_profit = df["Order Profit Per Order"].mean()
    avg_discount = (
        df["Order Item Discount Rate"].mean()
        if "Order Item Discount Rate" in df.columns
        else 0
    )

    # Revenue by segment
    rev_by_segment = {}
    if "Customer Segment" in df.columns:
        rev_by_segment = df.groupby("Customer Segment")["Sales"].sum().to_dict()

    # Revenue by market
    rev_by_market = {}
    if "Market" in df.columns:
        rev_by_market = df.groupby("Market")["Sales"].sum().to_dict()

    # Monthly profit trend
    profit_trend = pd.DataFrame()
    if "order date (DateOrders)" in df.columns:
        profit_trend = (
            df.set_index("order date (DateOrders)")
            .resample("ME")
            .agg(revenue=("Sales", "sum"), profit=("Order Profit Per Order", "sum"))
            .reset_index()
        )

    return FinancialKPIs(
        gross_revenue=round(gross_revenue, 2),
        total_profit=round(total_profit, 2),
        avg_profit_per_order=round(avg_profit, 2),
        avg_discount_rate=round(avg_discount, 4),
        revenue_by_segment=rev_by_segment,
        revenue_by_market=rev_by_market,
        profit_trend=profit_trend,
    )


# ---------------------------------------------------------------------------
# Time-filtered KPIs
# ---------------------------------------------------------------------------


def compute_kpis_for_period(
    df: pd.DataFrame,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> dict:
    """Compute all KPIs filtered by date range."""
    filtered = df.copy()

    if "order date (DateOrders)" in filtered.columns:
        if start_date:
            filtered = filtered[
                filtered["order date (DateOrders)"] >= pd.Timestamp(start_date)
            ]
        if end_date:
            filtered = filtered[
                filtered["order date (DateOrders)"] <= pd.Timestamp(end_date)
            ]

    if len(filtered) == 0:
        logger.warning("No data for period %s to %s", start_date, end_date)
        return {}

    overview = compute_overview_kpis(filtered)
    shipping = compute_shipping_kpis(filtered)
    financial = compute_financial_kpis(filtered)

    return {
        "overview": overview,
        "shipping": shipping,
        "financial": financial,
        "n_records": len(filtered),
        "date_range": {
            "start": str(filtered["order date (DateOrders)"].min())
            if "order date (DateOrders)" in filtered.columns
            else None,
            "end": str(filtered["order date (DateOrders)"].max())
            if "order date (DateOrders)" in filtered.columns
            else None,
        },
    }


# ---------------------------------------------------------------------------
# Period-over-period comparison
# ---------------------------------------------------------------------------


def compare_periods(
    df: pd.DataFrame,
    period1: tuple,
    period2: tuple,
) -> pd.DataFrame:
    """
    Compare KPIs between two time periods.

    Parameters
    ----------
    period1 : tuple
        (start_date, end_date) for baseline period.
    period2 : tuple
        (start_date, end_date) for comparison period.

    Returns
    -------
    pd.DataFrame
        Side-by-side KPI comparison with deltas.
    """
    kpis1 = compute_kpis_for_period(df, *period1)
    kpis2 = compute_kpis_for_period(df, *period2)

    if not kpis1 or not kpis2:
        return pd.DataFrame()

    ov1 = kpis1["overview"]
    ov2 = kpis2["overview"]

    metrics = [
        "total_revenue",
        "total_orders",
        "avg_order_value",
        "profit_margin",
        "on_time_delivery_rate",
        "avg_lead_time",
    ]

    rows = []
    for m in metrics:
        v1 = getattr(ov1, m)
        v2 = getattr(ov2, m)
        delta = v2 - v1
        pct_change = (delta / v1 * 100) if v1 != 0 else 0
        rows.append(
            {
                "metric": m,
                "period_1": v1,
                "period_2": v2,
                "delta": round(delta, 4),
                "pct_change": round(pct_change, 2),
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="KPI Engine")
    parser.add_argument("--input", type=str, default="data/processed_supply_chain.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.input, parse_dates=["order date (DateOrders)"])

    overview = compute_overview_kpis(df)
    shipping = compute_shipping_kpis(df)
    financial = compute_financial_kpis(df)

    print("\n=== Overview KPIs ===")
    for field_name in overview.__dataclass_fields__:
        print(f"  {field_name}: {getattr(overview, field_name)}")

    print("\n=== Shipping KPIs ===")
    print(f"  Avg shipping days: {shipping.avg_shipping_days}")
    print(f"  On-time: {shipping.on_time_pct}%")
    print(f"  Late:    {shipping.late_pct}%")

    print("\n=== Financial KPIs ===")
    print(f"  Gross revenue: ${financial.gross_revenue:,.2f}")
    print(f"  Total profit:  ${financial.total_profit:,.2f}")
    print(f"  Revenue by segment: {financial.revenue_by_segment}")
