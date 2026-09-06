"""Load, check and clean an order book.

    python -m src.data_ingestion --input data/sample_order_book.csv --output data

The DataCo file carries customer forenames, surnames and postcodes. Those
columns are dropped on load and are never written to the processed output, so
a processed file cannot become the route by which personal data ends up in a
repository. Set `--keep-personal-columns` to override that, deliberately, for
a local analysis that needs them.

Three things this module used to do that it no longer does:

  It filled missing numeric values with the column median, including
  `Late_delivery_risk`, which is a 0 or 1 flag. The median of a binary column
  is 0 or 1, so every missing risk flag was silently assigned an outcome.
  Missing flags are now left missing and counted in the report.

  It computed `profit_margin` per row as `Order Profit Per Order / Sales`.
  When the profit column is order-level and Sales is a line, that divides an
  order's profit by one of its lines. The column is gone; margin is computed
  in `src.kpi_engine` at a grain it checks first.

  It required all 46 published columns to report a valid schema, so any file
  without the personal columns failed validation. Required and optional
  columns are now separated.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ORDER_DATE = "order date (DateOrders)"
SHIP_DATE = "shipping date (DateOrders)"

#: Without these nothing downstream can be computed.
REQUIRED_COLUMNS = (
    "Order Id", "Order Item Id", ORDER_DATE, "Sales", "Order Item Quantity",
    "Days for shipping (real)", "Days for shipment (scheduled)", "Order Status",
)

#: Used when present, tolerated when absent.
OPTIONAL_COLUMNS = (
    "Type", "Benefit per order", "Sales per customer", "Delivery Status",
    "Late_delivery_risk", "Category Id", "Category Name", "Customer City",
    "Customer Country", "Customer Id", "Customer Segment", "Customer State",
    "Department Id", "Department Name", "Market", "Order City", "Order Country",
    "Order Customer Id", "Order Item Cardprod Id", "Order Item Discount",
    "Order Item Discount Rate", "Order Item Product Price",
    "Order Item Profit Ratio", "Order Item Total", "Order Profit Per Order",
    "Order Region", "Order State", "Product Card Id", "Product Category Id",
    "Product Name", "Product Price", "Product Status", SHIP_DATE, "Shipping Mode",
)

#: Dropped on load unless explicitly kept. These identify a person.
PERSONAL_COLUMNS = (
    "Customer Fname", "Customer Lname", "Customer Email", "Customer Password",
    "Customer Zipcode", "Customer Street", "Product Description", "Product Image",
)

NUMERIC_COLUMNS = (
    "Days for shipping (real)", "Days for shipment (scheduled)",
    "Benefit per order", "Sales per customer", "Order Item Discount",
    "Order Item Discount Rate", "Order Item Product Price",
    "Order Item Profit Ratio", "Order Item Quantity", "Sales",
    "Order Item Total", "Order Profit Per Order", "Product Price",
    "Late_delivery_risk",
)

#: Flags and codes. Filling these with a median invents an outcome.
NEVER_IMPUTE = ("Late_delivery_risk", "Product Status", "Order Item Profit Ratio")

STRING_COLUMNS = (
    "Category Name", "Department Name", "Customer Segment", "Customer City",
    "Customer Country", "Shipping Mode", "Market", "Order Region",
    "Order Status", "Delivery Status",
)


def load_raw_data(filepath: str | Path,
                  keep_personal_columns: bool = False) -> pd.DataFrame:
    """Read the CSV and drop the personal columns before anything else."""
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"order book not found at {filepath}")

    frame = pd.read_csv(filepath, encoding="latin-1", low_memory=False)
    logger.info("loaded %d rows, %d columns", *frame.shape)

    if not keep_personal_columns:
        present = [c for c in PERSONAL_COLUMNS if c in frame.columns]
        if present:
            frame = frame.drop(columns=present)
            logger.info("dropped %d personal columns: %s",
                        len(present), ", ".join(present))
    return frame


def validate_schema(frame: pd.DataFrame) -> dict:
    """Check the required columns are present and report on the optional ones."""
    columns = set(frame.columns)
    missing_required = sorted(set(REQUIRED_COLUMNS) - columns)
    missing_optional = sorted(set(OPTIONAL_COLUMNS) - columns)
    personal = sorted(set(PERSONAL_COLUMNS) & columns)
    known = set(REQUIRED_COLUMNS) | set(OPTIONAL_COLUMNS) | set(PERSONAL_COLUMNS)

    return {
        "total_columns": len(frame.columns),
        "missing_required": missing_required,
        "missing_optional": missing_optional,
        "unrecognised": sorted(columns - known),
        "personal_columns_present": personal,
        "valid": not missing_required,
    }


def data_quality_report(frame: pd.DataFrame) -> pd.DataFrame:
    """Null counts, cardinality and dtype per column, worst first."""
    report = pd.DataFrame({
        "dtype": frame.dtypes.astype(str),
        "non_null": frame.count(),
        "null_count": frame.isna().sum(),
        "null_share": (frame.isna().sum() / max(len(frame), 1)).round(4),
        "distinct": frame.nunique(),
    })
    return report.sort_values("null_share", ascending=False)


def clean_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Parse dates, coerce numerics and drop unusable rows.

    Returns the frame and a record of everything that was changed, so the
    cleaning is auditable rather than a silent transformation.
    """
    frame = frame.copy()
    record: dict = {"rows_in": len(frame)}

    for column in (ORDER_DATE, SHIP_DATE):
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column], errors="coerce")

    if {"Order Id", "Order Item Id"} <= set(frame.columns):
        before = len(frame)
        frame = frame.drop_duplicates(subset=["Order Id", "Order Item Id"])
        record["duplicate_order_items_dropped"] = before - len(frame)

    for column in STRING_COLUMNS:
        if column in frame.columns:
            frame[column] = frame[column].astype(str).str.strip().str.title()

    for column in NUMERIC_COLUMNS:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    # Flags and codes are left missing rather than imputed. A median-filled
    # risk flag is an invented outcome, not a repaired one.
    record["left_missing_by_design"] = {
        column: int(frame[column].isna().sum())
        for column in NEVER_IMPUTE
        if column in frame.columns and frame[column].isna().any()}

    filled = {}
    for column in NUMERIC_COLUMNS:
        if column in NEVER_IMPUTE or column not in frame.columns:
            continue
        missing = int(frame[column].isna().sum())
        if missing:
            median = float(frame[column].median())
            frame[column] = frame[column].fillna(median)
            filled[column] = {"count": missing, "median": round(median, 4)}
    record["median_filled"] = filled

    if ORDER_DATE in frame.columns:
        before = len(frame)
        frame = frame.dropna(subset=[ORDER_DATE])
        record["rows_without_an_order_date_dropped"] = before - len(frame)

    record["rows_out"] = len(frame)
    return frame.reset_index(drop=True), record


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the derived columns that are safe at row grain.

    Everything here is a property of the row itself. Anything needing a
    denominator over several rows belongs in `src.kpi_engine`, which checks
    the grain first. That is why the old per-row `profit_margin` is not here.
    """
    frame = frame.copy()

    if ORDER_DATE in frame.columns:
        ordered = frame[ORDER_DATE]
        frame["order_year"] = ordered.dt.year
        frame["order_month"] = ordered.dt.month
        frame["order_quarter"] = ordered.dt.quarter
        frame["order_dayofweek"] = ordered.dt.dayofweek
        frame["is_weekend"] = (ordered.dt.dayofweek >= 5).astype(int)

    days = {"Days for shipping (real)", "Days for shipment (scheduled)"}
    if days <= set(frame.columns):
        frame["shipping_delay_days"] = (frame["Days for shipping (real)"]
                                        - frame["Days for shipment (scheduled)"])
        # The realised outcome. Distinct from Late_delivery_risk, which is a
        # prediction; see src.kpi_engine.delivery_outcome.
        frame["delivered_late"] = (frame["shipping_delay_days"] > 0).astype(int)

    if {"Sales", "Order Item Quantity"} <= set(frame.columns):
        frame["revenue_per_unit"] = np.where(
            frame["Order Item Quantity"] > 0,
            frame["Sales"] / frame["Order Item Quantity"], np.nan)

    if {"Sales", "Order Item Total"} <= set(frame.columns):
        frame["line_discount"] = frame["Sales"] - frame["Order Item Total"]

    return frame


def run_pipeline(input_path: str | Path, output_dir: str | Path | None = None,
                 keep_personal_columns: bool = False) -> tuple[pd.DataFrame, dict]:
    """Load, validate, clean and enrich, returning the frame and a report."""
    frame = load_raw_data(input_path, keep_personal_columns)
    schema = validate_schema(frame)
    if not schema["valid"]:
        raise SystemExit("  missing required columns: "
                         + ", ".join(schema["missing_required"]))

    frame, cleaning = clean_data(frame)
    frame = engineer_features(frame)
    report = {"schema": schema, "cleaning": cleaning}

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        target = output_dir / "processed_order_book.csv"
        frame.to_csv(target, index=False)
        logger.info("wrote %s", target)
        report["output"] = str(target)
    return frame, report


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="  %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=Path("data/sample_order_book.csv"))
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--keep-personal-columns", action="store_true",
                        help="keep customer names and postcodes; off by default")
    arguments = parser.parse_args()

    _, report = run_pipeline(arguments.input, arguments.output,
                             arguments.keep_personal_columns)
    cleaning = report["cleaning"]
    print(f"\n  {cleaning['rows_in']:,} rows in, {cleaning['rows_out']:,} out")
    if cleaning.get("left_missing_by_design"):
        print(f"  left missing by design: {cleaning['left_missing_by_design']}")
    if cleaning.get("median_filled"):
        print(f"  median filled: {list(cleaning['median_filled'])}")
    if report["schema"]["missing_optional"]:
        print(f"  optional columns absent: "
              f"{len(report['schema']['missing_optional'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
