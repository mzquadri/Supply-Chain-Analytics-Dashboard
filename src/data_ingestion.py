"""
Data Ingestion & ETL Pipeline for Supply Chain Analytics.

Handles loading, cleaning, validation, and feature engineering for the
DataCo Smart Supply Chain dataset.
"""

import argparse
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schema & validation constants
# ---------------------------------------------------------------------------

EXPECTED_COLUMNS = [
    "Type",
    "Days for shipping (real)",
    "Days for shipment (scheduled)",
    "Benefit per order",
    "Sales per customer",
    "Delivery Status",
    "Late_delivery_risk",
    "Category Id",
    "Category Name",
    "Customer City",
    "Customer Country",
    "Customer Id",
    "Customer Fname",
    "Customer Lname",
    "Customer Segment",
    "Customer State",
    "Customer Zipcode",
    "Department Id",
    "Department Name",
    "Market",
    "Order City",
    "Order Country",
    "Order Customer Id",
    "order date (DateOrders)",
    "Order Id",
    "Order Item Cardprod Id",
    "Order Item Discount",
    "Order Item Discount Rate",
    "Order Item Id",
    "Order Item Product Price",
    "Order Item Profit Ratio",
    "Order Item Quantity",
    "Sales",
    "Order Item Total",
    "Order Profit Per Order",
    "Order Region",
    "Order State",
    "Order Status",
    "Product Card Id",
    "Product Category Id",
    "Product Description",
    "Product Image",
    "Product Name",
    "Product Price",
    "Product Status",
    "shipping date (DateOrders)",
    "Shipping Mode",
]

NUMERIC_COLUMNS = [
    "Days for shipping (real)",
    "Days for shipment (scheduled)",
    "Benefit per order",
    "Sales per customer",
    "Order Item Discount",
    "Order Item Discount Rate",
    "Order Item Product Price",
    "Order Item Profit Ratio",
    "Order Item Quantity",
    "Sales",
    "Order Item Total",
    "Order Profit Per Order",
    "Product Price",
    "Late_delivery_risk",
]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_raw_data(filepath: str | Path) -> pd.DataFrame:
    """Load the raw CSV dataset with encoding handling."""
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset not found at {filepath}")

    logger.info("Loading dataset from %s", filepath)
    # DataCo dataset uses latin-1 encoding
    df = pd.read_csv(filepath, encoding="latin-1", low_memory=False)
    logger.info("Loaded %d rows, %d columns", *df.shape)
    return df


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_schema(df: pd.DataFrame) -> dict:
    """Validate dataframe columns against expected schema."""
    actual = set(df.columns)
    expected = set(EXPECTED_COLUMNS)

    missing = expected - actual
    extra = actual - expected

    report = {
        "total_columns": len(df.columns),
        "expected_columns": len(EXPECTED_COLUMNS),
        "missing_columns": list(missing),
        "extra_columns": list(extra),
        "schema_valid": len(missing) == 0,
    }

    if missing:
        logger.warning("Missing columns: %s", missing)
    if extra:
        logger.info("Extra columns found: %s", extra)

    return report


def data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Generate a data-quality summary for every column."""
    report = pd.DataFrame(
        {
            "dtype": df.dtypes,
            "non_null": df.count(),
            "null_count": df.isnull().sum(),
            "null_pct": (df.isnull().sum() / len(df) * 100).round(2),
            "n_unique": df.nunique(),
            "sample_value": df.iloc[0] if len(df) > 0 else None,
        }
    )
    return report.sort_values("null_pct", ascending=False)


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw supply chain data."""
    df = df.copy()
    n_before = len(df)

    # 1. Parse dates ---------------------------------------------------------
    for col in ["order date (DateOrders)", "shipping date (DateOrders)"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", dayfirst=False)

    # 2. Drop duplicate order-item rows -------------------------------------
    df = df.drop_duplicates(subset=["Order Id", "Order Item Id"], keep="first")
    logger.info("Dropped %d duplicate rows", n_before - len(df))

    # 3. Standardise category strings ----------------------------------------
    str_cols = [
        "Category Name",
        "Department Name",
        "Customer Segment",
        "Customer City",
        "Customer Country",
        "Shipping Mode",
        "Market",
        "Order Region",
        "Order Status",
        "Delivery Status",
    ]
    for col in str_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.title()

    # 4. Numeric coercion ----------------------------------------------------
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 5. Fill minor numeric nulls with median --------------------------------
    for col in NUMERIC_COLUMNS:
        if col in df.columns and df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            logger.info("Filled %s nulls with median %.2f", col, median_val)

    # 6. Drop rows with null dates -------------------------------------------
    date_cols = ["order date (DateOrders)", "shipping date (DateOrders)"]
    for col in date_cols:
        if col in df.columns:
            null_dates = df[col].isnull().sum()
            if null_dates > 0:
                df = df.dropna(subset=[col])
                logger.info("Dropped %d rows with null %s", null_dates, col)

    logger.info("Cleaned dataset: %d rows, %d columns", *df.shape)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features for analytics and modelling."""
    df = df.copy()

    # Temporal features from order date
    if "order date (DateOrders)" in df.columns:
        order_dt = df["order date (DateOrders)"]
        df["order_year"] = order_dt.dt.year
        df["order_month"] = order_dt.dt.month
        df["order_dayofweek"] = order_dt.dt.dayofweek
        df["order_quarter"] = order_dt.dt.quarter
        df["order_weekofyear"] = order_dt.dt.isocalendar().week.astype(int)
        df["is_weekend"] = (order_dt.dt.dayofweek >= 5).astype(int)

    # Shipping delay (positive = late)
    if all(
        c in df.columns
        for c in ["Days for shipping (real)", "Days for shipment (scheduled)"]
    ):
        df["shipping_delay"] = (
            df["Days for shipping (real)"] - df["Days for shipment (scheduled)"]
        )
        df["is_late"] = (df["shipping_delay"] > 0).astype(int)

    # Profit margin per item
    if all(c in df.columns for c in ["Order Profit Per Order", "Sales"]):
        df["profit_margin"] = np.where(
            df["Sales"] != 0,
            df["Order Profit Per Order"] / df["Sales"],
            0,
        )

    # Discount bucket
    if "Order Item Discount Rate" in df.columns:
        df["discount_bucket"] = pd.cut(
            df["Order Item Discount Rate"],
            bins=[-0.01, 0, 0.05, 0.15, 0.25, 1.0],
            labels=["No Discount", "Low", "Medium", "High", "Very High"],
        )

    # Revenue per unit
    if all(c in df.columns for c in ["Sales", "Order Item Quantity"]):
        df["revenue_per_unit"] = np.where(
            df["Order Item Quantity"] > 0,
            df["Sales"] / df["Order Item Quantity"],
            0,
        )

    logger.info(
        "Engineered %d new features",
        sum(
            1
            for c in df.columns
            if c
            in [
                "order_year",
                "order_month",
                "order_dayofweek",
                "order_quarter",
                "order_weekofyear",
                "is_weekend",
                "shipping_delay",
                "is_late",
                "profit_margin",
                "discount_bucket",
                "revenue_per_unit",
            ]
        ),
    )
    return df


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------


def aggregate_daily_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate order-level data into daily sales time series."""
    if "order date (DateOrders)" not in df.columns:
        raise ValueError("Missing 'order date (DateOrders)' column")

    daily = (
        df.groupby(df["order date (DateOrders)"].dt.date)
        .agg(
            total_sales=("Sales", "sum"),
            total_orders=("Order Id", "nunique"),
            avg_profit=("Order Profit Per Order", "mean"),
            total_quantity=("Order Item Quantity", "sum"),
            late_pct=("Late_delivery_risk", "mean"),
        )
        .reset_index()
    )
    daily.columns = [
        "date",
        "total_sales",
        "total_orders",
        "avg_profit",
        "total_quantity",
        "late_delivery_pct",
    ]
    daily["date"] = pd.to_datetime(daily["date"])
    return daily.sort_values("date").reset_index(drop=True)


def aggregate_by_category(df: pd.DataFrame) -> pd.DataFrame:
    """Category-level aggregation for dashboard."""
    cat = (
        df.groupby("Category Name")
        .agg(
            total_sales=("Sales", "sum"),
            total_orders=("Order Id", "nunique"),
            avg_profit_margin=("profit_margin", "mean")
            if "profit_margin" in df.columns
            else ("Order Profit Per Order", "mean"),
            avg_discount=("Order Item Discount Rate", "mean"),
        )
        .reset_index()
        .sort_values("total_sales", ascending=False)
    )
    return cat


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------


def run_pipeline(
    input_path: str | Path,
    output_dir: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Run the full ETL pipeline."""
    df = load_raw_data(input_path)

    # Validate
    schema_report = validate_schema(df)
    logger.info(
        "Schema validation: %s", "PASS" if schema_report["schema_valid"] else "FAIL"
    )

    # Clean
    df = clean_data(df)

    # Engineer features
    df = engineer_features(df)

    # Save processed data
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / "processed_supply_chain.csv"
        df.to_csv(out_path, index=False)
        logger.info("Saved processed data to %s", out_path)

        # Also save daily aggregation
        try:
            daily = aggregate_daily_sales(df)
            daily.to_csv(output_dir / "daily_sales.csv", index=False)
            logger.info("Saved daily sales aggregation")
        except Exception as e:
            logger.warning("Could not aggregate daily sales: %s", e)

    return df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Supply Chain ETL Pipeline")
    parser.add_argument(
        "--input",
        type=str,
        default="data/DataCoSupplyChainDataset.csv",
        help="Path to raw CSV dataset",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data",
        help="Output directory for processed files",
    )
    parser.add_argument(
        "--download", action="store_true", help="Print download instructions"
    )
    args = parser.parse_args()

    if args.download:
        print("Download the DataCo Supply Chain Dataset from:")
        print(
            "https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis"
        )
        print(f"Place the CSV file at: {args.input}")
    else:
        run_pipeline(args.input, args.output)
