"""
Inventory Optimization Module.

Implements classical inventory management models:
- Economic Order Quantity (EOQ)
- Reorder Point (ROP)
- Safety Stock calculation
- ABC/XYZ inventory classification
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class InventoryPolicy:
    """Recommended inventory policy for a product/category."""

    item_id: str
    item_name: str
    avg_daily_demand: float
    demand_std: float
    avg_lead_time: float
    lead_time_std: float
    unit_cost: float
    ordering_cost: float
    holding_cost_rate: float
    eoq: float
    reorder_point: float
    safety_stock: float
    total_annual_cost: float
    abc_class: str
    xyz_class: str


# ---------------------------------------------------------------------------
# Economic Order Quantity (EOQ)
# ---------------------------------------------------------------------------


def compute_eoq(
    annual_demand: float,
    ordering_cost: float,
    holding_cost_per_unit: float,
) -> float:
    """
    Classic EOQ formula:
        EOQ = sqrt(2 * D * S / H)

    Parameters
    ----------
    annual_demand : float
        Total annual demand in units (D).
    ordering_cost : float
        Fixed cost per order placement (S).
    holding_cost_per_unit : float
        Annual holding cost per unit (H).

    Returns
    -------
    float
        Optimal order quantity.
    """
    if annual_demand <= 0 or ordering_cost <= 0 or holding_cost_per_unit <= 0:
        logger.warning(
            "Invalid EOQ inputs: D=%.2f, S=%.2f, H=%.2f",
            annual_demand,
            ordering_cost,
            holding_cost_per_unit,
        )
        return 0.0

    eoq = np.sqrt(2 * annual_demand * ordering_cost / holding_cost_per_unit)
    return round(eoq, 0)


def compute_total_cost(
    annual_demand: float,
    order_quantity: float,
    ordering_cost: float,
    holding_cost_per_unit: float,
) -> float:
    """Compute total annual inventory cost (ordering + holding)."""
    if order_quantity <= 0:
        return float("inf")

    ordering_total = (annual_demand / order_quantity) * ordering_cost
    holding_total = (order_quantity / 2) * holding_cost_per_unit
    return round(ordering_total + holding_total, 2)


# ---------------------------------------------------------------------------
# Safety Stock
# ---------------------------------------------------------------------------


def compute_safety_stock(
    demand_std: float,
    lead_time_avg: float,
    lead_time_std: float,
    avg_daily_demand: float,
    service_level: float = 0.95,
) -> float:
    """
    Safety stock accounting for both demand and lead time variability:

        SS = z * sqrt(LT * sigma_d^2 + d^2 * sigma_LT^2)

    Parameters
    ----------
    demand_std : float
        Standard deviation of daily demand.
    lead_time_avg : float
        Average lead time in days.
    lead_time_std : float
        Standard deviation of lead time in days.
    avg_daily_demand : float
        Average daily demand.
    service_level : float
        Desired service level (e.g. 0.95 for 95%).

    Returns
    -------
    float
        Safety stock quantity.
    """
    z = stats.norm.ppf(service_level)
    variance = (lead_time_avg * demand_std**2) + (
        avg_daily_demand**2 * lead_time_std**2
    )
    safety_stock = z * np.sqrt(max(variance, 0))
    return round(safety_stock, 0)


# ---------------------------------------------------------------------------
# Reorder Point (ROP)
# ---------------------------------------------------------------------------


def compute_reorder_point(
    avg_daily_demand: float,
    avg_lead_time: float,
    safety_stock: float,
) -> float:
    """
    ROP = d * LT + SS

    When inventory drops to this level, place a new order.
    """
    rop = avg_daily_demand * avg_lead_time + safety_stock
    return round(rop, 0)


# ---------------------------------------------------------------------------
# ABC Classification
# ---------------------------------------------------------------------------


def abc_classification(df: pd.DataFrame, value_col: str = "total_revenue") -> pd.Series:
    """
    Classify items by cumulative revenue contribution:
        A: top 80% of revenue
        B: next 15%
        C: remaining 5%
    """
    sorted_df = df.sort_values(value_col, ascending=False)
    cumulative_pct = sorted_df[value_col].cumsum() / sorted_df[value_col].sum()

    classes = pd.Series("C", index=sorted_df.index)
    classes[cumulative_pct <= 0.80] = "A"
    classes[(cumulative_pct > 0.80) & (cumulative_pct <= 0.95)] = "B"

    return classes


# ---------------------------------------------------------------------------
# XYZ Classification (demand variability)
# ---------------------------------------------------------------------------


def xyz_classification(df: pd.DataFrame, cv_col: str = "demand_cv") -> pd.Series:
    """
    Classify items by demand variability (coefficient of variation):
        X: CV < 0.5 (stable demand)
        Y: 0.5 <= CV < 1.0 (moderate variability)
        Z: CV >= 1.0 (highly variable)
    """
    classes = pd.Series("Z", index=df.index)
    classes[df[cv_col] < 0.5] = "X"
    classes[(df[cv_col] >= 0.5) & (df[cv_col] < 1.0)] = "Y"
    return classes


# ---------------------------------------------------------------------------
# Full inventory analysis
# ---------------------------------------------------------------------------


def analyze_inventory(
    df: pd.DataFrame,
    ordering_cost: float = 50.0,
    holding_cost_rate: float = 0.20,
    service_level: float = 0.95,
) -> pd.DataFrame:
    """
    Perform full inventory analysis per product category.

    Parameters
    ----------
    df : pd.DataFrame
        Processed supply chain data with engineered features.
    ordering_cost : float
        Fixed cost per order ($).
    holding_cost_rate : float
        Annual holding cost as fraction of unit cost.
    service_level : float
        Target service level for safety stock.

    Returns
    -------
    pd.DataFrame
        Inventory policy recommendations per category.
    """
    group_col = "Category Name" if "Category Name" in df.columns else "Product Name"

    # Aggregate per category per day
    daily = (
        df.groupby([group_col, df["order date (DateOrders)"].dt.date])
        .agg(
            daily_demand=("Order Item Quantity", "sum"),
            daily_revenue=("Sales", "sum"),
            lead_time=("Days for shipping (real)", "mean"),
            unit_price=("Product Price", "mean"),
        )
        .reset_index()
    )

    # Category-level stats
    cat_stats = (
        daily.groupby(group_col)
        .agg(
            avg_daily_demand=("daily_demand", "mean"),
            demand_std=("daily_demand", "std"),
            avg_lead_time=("lead_time", "mean"),
            lead_time_std=("lead_time", "std"),
            avg_unit_cost=("unit_price", "mean"),
            total_revenue=("daily_revenue", "sum"),
            n_days=("daily_demand", "count"),
        )
        .reset_index()
    )
    cat_stats["demand_cv"] = cat_stats["demand_std"] / cat_stats["avg_daily_demand"]
    cat_stats["demand_cv"] = cat_stats["demand_cv"].fillna(0)

    # Fill NaN std with 0
    cat_stats["demand_std"] = cat_stats["demand_std"].fillna(0)
    cat_stats["lead_time_std"] = cat_stats["lead_time_std"].fillna(0)

    # ABC & XYZ classification
    cat_stats["abc_class"] = abc_classification(cat_stats)
    cat_stats["xyz_class"] = xyz_classification(cat_stats)

    # Compute inventory policies
    policies = []
    for _, row in cat_stats.iterrows():
        annual_demand = row["avg_daily_demand"] * 365
        unit_cost = row["avg_unit_cost"]
        holding_cost = holding_cost_rate * unit_cost

        eoq = compute_eoq(annual_demand, ordering_cost, holding_cost)
        ss = compute_safety_stock(
            row["demand_std"],
            row["avg_lead_time"],
            row["lead_time_std"],
            row["avg_daily_demand"],
            service_level,
        )
        rop = compute_reorder_point(row["avg_daily_demand"], row["avg_lead_time"], ss)
        total_cost = compute_total_cost(annual_demand, eoq, ordering_cost, holding_cost)

        policies.append(
            {
                "category": row[group_col],
                "avg_daily_demand": round(row["avg_daily_demand"], 1),
                "demand_std": round(row["demand_std"], 1),
                "avg_lead_time": round(row["avg_lead_time"], 1),
                "unit_cost": round(unit_cost, 2),
                "eoq": eoq,
                "safety_stock": ss,
                "reorder_point": rop,
                "annual_cost": total_cost,
                "abc_class": row["abc_class"],
                "xyz_class": row["xyz_class"],
                "abc_xyz": f"{row['abc_class']}{row['xyz_class']}",
            }
        )

    result = pd.DataFrame(policies)
    logger.info("Computed inventory policies for %d categories", len(result))
    return result.sort_values("annual_cost", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inventory Optimization")
    parser.add_argument("--input", type=str, default="data/processed_supply_chain.csv")
    parser.add_argument("--service-level", type=float, default=0.95)
    parser.add_argument("--ordering-cost", type=float, default=50.0)
    parser.add_argument("--output", type=str, default="results")
    args = parser.parse_args()

    df = pd.read_csv(args.input, parse_dates=["order date (DateOrders)"])

    policies = analyze_inventory(
        df,
        ordering_cost=args.ordering_cost,
        service_level=args.service_level,
    )

    print("\n=== Inventory Policy Recommendations ===")
    print(policies.to_string(index=False))

    from pathlib import Path

    Path(args.output).mkdir(parents=True, exist_ok=True)
    policies.to_csv(f"{args.output}/inventory_policies.csv", index=False)
