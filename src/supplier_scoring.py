"""
Supplier Scoring & Evaluation Module.

Multi-criteria scoring framework for evaluating supplier performance
based on delivery reliability, quality, cost, and lead time metrics.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_WEIGHTS = {
    "delivery_reliability": 0.30,
    "quality_score": 0.25,
    "cost_efficiency": 0.20,
    "lead_time_score": 0.15,
    "flexibility": 0.10,
}


@dataclass
class SupplierScorecard:
    """Scorecard for a single supplier."""

    supplier_id: str
    supplier_name: str
    total_orders: int
    on_time_rate: float
    defect_rate: float
    avg_lead_time: float
    avg_discount: float
    cost_variance: float
    delivery_reliability: float = 0.0
    quality_score: float = 0.0
    cost_efficiency: float = 0.0
    lead_time_score: float = 0.0
    flexibility: float = 0.0
    overall_score: float = 0.0
    tier: str = ""
    risk_flags: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Supplier aggregation (from order data)
# ---------------------------------------------------------------------------


def aggregate_supplier_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate order-level data into supplier-level performance metrics.

    Since the DataCo dataset doesn't have an explicit 'Supplier' column,
    we proxy suppliers using 'Department Name' (or 'Category Name' as
    alternative grouping).  In a real-world scenario this would be
    replaced with actual supplier IDs.
    """
    group_col = "Department Name"
    if group_col not in df.columns:
        group_col = "Category Name"

    agg = (
        df.groupby(group_col)
        .agg(
            total_orders=("Order Id", "nunique"),
            total_items=("Order Item Quantity", "sum"),
            avg_lead_time=("Days for shipping (real)", "mean"),
            scheduled_lead_time=("Days for shipment (scheduled)", "mean"),
            on_time_count=("Late_delivery_risk", lambda x: (x == 0).sum()),
            late_count=("Late_delivery_risk", lambda x: (x == 1).sum()),
            avg_discount=("Order Item Discount Rate", "mean"),
            total_sales=("Sales", "sum"),
            total_profit=("Order Profit Per Order", "sum"),
            avg_profit_ratio=("Order Item Profit Ratio", "mean"),
        )
        .reset_index()
    )

    agg.rename(columns={group_col: "supplier_name"}, inplace=True)

    # Derived metrics
    agg["on_time_rate"] = agg["on_time_count"] / (
        agg["on_time_count"] + agg["late_count"]
    )
    # The source data has no supplier-quality or defect field. Keep this
    # operational proxy separate from quality terminology to avoid treating
    # delayed deliveries as product defects.
    agg["late_delivery_rate"] = 1 - agg["on_time_rate"]
    agg["cost_variance"] = (agg["avg_lead_time"] - agg["scheduled_lead_time"]) / agg[
        "scheduled_lead_time"
    ]
    agg["profit_margin"] = np.where(
        agg["total_sales"] > 0,
        agg["total_profit"] / agg["total_sales"],
        0,
    )

    return agg


# ---------------------------------------------------------------------------
# Scoring functions (min-max normalized to 0-100)
# ---------------------------------------------------------------------------


def _normalize(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """Min-max normalize to 0-100 scale."""
    min_val = series.min()
    max_val = series.max()
    if max_val == min_val:
        return pd.Series([50.0] * len(series), index=series.index)

    normalized = (series - min_val) / (max_val - min_val) * 100
    if not higher_is_better:
        normalized = 100 - normalized
    return normalized.round(2)


def score_delivery_reliability(metrics_df: pd.DataFrame) -> pd.Series:
    """Score based on on-time delivery rate."""
    return _normalize(metrics_df["on_time_rate"], higher_is_better=True)


def score_quality(metrics_df: pd.DataFrame) -> pd.Series:
    """Score the late-delivery proxy; this is not a product-quality measure."""
    return _normalize(metrics_df["late_delivery_rate"], higher_is_better=False)


def score_cost_efficiency(metrics_df: pd.DataFrame) -> pd.Series:
    """Score based on profit margin and discount levels."""
    # Combine profit margin (positive) with discount (negative impact if too high)
    composite = metrics_df["profit_margin"] - 0.3 * metrics_df["avg_discount"]
    return _normalize(composite, higher_is_better=True)


def score_lead_time(metrics_df: pd.DataFrame) -> pd.Series:
    """Score based on average lead time (lower is better)."""
    return _normalize(metrics_df["avg_lead_time"], higher_is_better=False)


def score_flexibility(metrics_df: pd.DataFrame) -> pd.Series:
    """Score based on order volume handling capacity (proxy for flexibility)."""
    return _normalize(metrics_df["total_orders"], higher_is_better=True)


# ---------------------------------------------------------------------------
# Overall scoring
# ---------------------------------------------------------------------------


def compute_supplier_scores(
    metrics_df: pd.DataFrame,
    weights: Optional[dict] = None,
) -> pd.DataFrame:
    """Compute weighted overall supplier scores."""
    weights = weights or DEFAULT_WEIGHTS

    scored = metrics_df.copy()
    scored["delivery_reliability"] = score_delivery_reliability(metrics_df)
    scored["quality_score"] = score_quality(metrics_df)
    scored["cost_efficiency"] = score_cost_efficiency(metrics_df)
    scored["lead_time_score"] = score_lead_time(metrics_df)
    scored["flexibility"] = score_flexibility(metrics_df)

    # Weighted overall score
    scored["overall_score"] = (
        weights["delivery_reliability"] * scored["delivery_reliability"]
        + weights["quality_score"] * scored["quality_score"]
        + weights["cost_efficiency"] * scored["cost_efficiency"]
        + weights["lead_time_score"] * scored["lead_time_score"]
        + weights["flexibility"] * scored["flexibility"]
    ).round(2)

    # Tier assignment
    scored["tier"] = pd.cut(
        scored["overall_score"],
        bins=[0, 40, 60, 80, 100],
        labels=["Critical", "Needs Improvement", "Good", "Excellent"],
    )

    # Risk flags
    scored["risk_flags"] = scored.apply(_flag_risks, axis=1)

    return scored.sort_values("overall_score", ascending=False).reset_index(drop=True)


def _flag_risks(row: pd.Series) -> list:
    """Identify risk flags for a supplier."""
    flags = []
    if row.get("on_time_rate", 1) < 0.5:
        flags.append("CRITICAL: On-time rate < 50%")
    elif row.get("on_time_rate", 1) < 0.7:
        flags.append("WARNING: On-time rate < 70%")

    if row.get("late_delivery_rate", 0) > 0.3:
        flags.append("HIGH late-delivery rate")

    if row.get("cost_variance", 0) > 0.5:
        flags.append("Cost variance > 50%")

    if row.get("avg_lead_time", 0) > 5:
        flags.append("Lead time > 5 days")

    return flags


# ---------------------------------------------------------------------------
# Radar chart data preparation
# ---------------------------------------------------------------------------


def prepare_radar_data(scored_df: pd.DataFrame) -> dict:
    """
    Prepare data for radar chart visualization.

    Returns dict mapping supplier_name -> {dimension: score}.
    """
    dimensions = [
        "delivery_reliability",
        "quality_score",
        "cost_efficiency",
        "lead_time_score",
        "flexibility",
    ]
    radar = {}
    for _, row in scored_df.iterrows():
        radar[row["supplier_name"]] = {dim: row[dim] for dim in dimensions}
    return radar


# ---------------------------------------------------------------------------
# Risk heatmap data
# ---------------------------------------------------------------------------


def prepare_risk_heatmap(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Create a supplier × dimension matrix for heatmap visualization."""
    dimensions = [
        "delivery_reliability",
        "quality_score",
        "cost_efficiency",
        "lead_time_score",
        "flexibility",
    ]
    heatmap = scored_df.set_index("supplier_name")[dimensions]
    return heatmap


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Supplier Scoring")
    parser.add_argument("--input", type=str, default="data/processed_supply_chain.csv")
    parser.add_argument("--output", type=str, default="results")
    args = parser.parse_args()

    df = pd.read_csv(args.input)

    # Aggregate and score
    metrics = aggregate_supplier_metrics(df)
    scored = compute_supplier_scores(metrics)

    print("\n=== Supplier Scorecards ===")
    display_cols = [
        "supplier_name",
        "total_orders",
        "on_time_rate",
        "overall_score",
        "tier",
        "risk_flags",
    ]
    print(scored[display_cols].to_string(index=False))

    # Save
    from pathlib import Path

    Path(args.output).mkdir(parents=True, exist_ok=True)
    scored.to_csv(f"{args.output}/supplier_scores.csv", index=False)
    logger.info("Saved supplier scores to %s/supplier_scores.csv", args.output)
