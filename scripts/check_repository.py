"""Fail if the README stops agreeing with results/kpi_audit.json.

    python scripts/check_repository.py

Checks that the documented files exist and compile, that the audit still
reconciles, that the structural claims the README makes are still true of the
code, and that every number the README quotes still matches the recorded
artifact.

Each claim is matched with its surrounding words included, so a value that has
drifted into a different sentence does not accidentally satisfy a check.
"""

from __future__ import annotations

import json
import py_compile
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "results" / "kpi_audit.json"
sys.path.insert(0, str(ROOT))

REQUIRED_FILES = (
    "README.md", "LICENSE", "requirements.txt", "pyproject.toml",
    "src/__init__.py", "src/grain.py", "src/kpi_engine.py", "src/audit.py",
    "src/sample_data.py", "src/data_ingestion.py", "src/demand_forecasting.py",
    "src/inventory_optimizer.py", "src/supplier_scoring.py", "src/dashboard.py",
    "scripts/check_repository.py", "scripts/generate_figures.py",
    "scripts/run_notebooks.py",
    "tests/test_grain_and_kpis.py", "tests/test_filters_and_models.py",
    "tests/test_analytics.py",
    "notebooks/01_grain_and_data_quality.ipynb",
    "notebooks/02_forecasting_and_inventory.ipynb",
    "results/kpi_audit.json",
    "docs/diagrams/pipeline.svg",
    "docs/figures/01_kpi_corrections.png",
    "docs/figures/02_sourcing_ranking.png",
    "docs/figures/03_demand_calendar.png",
)


def by_name(audit: dict) -> dict:
    return {row["kpi"]: row for row in audit["reconciliation"]}


def claims(audit: dict) -> list[tuple[str, str]]:
    """Every quoted number, paired with enough context to anchor it."""
    rows = by_name(audit)
    profit = rows["total_profit"]
    margin = rows["profit_margin"]
    cancelled = rows["cancellation_rate"]
    on_time = rows["on_time_rate"]

    out = [
        (f"{audit['source_rows']:,} order lines", "the row count"),
        (f"{audit['source_orders']:,} orders", "the order count"),
        (f"{audit['lines_per_order']:.2f} lines per order", "the lines per order"),
        (f"{len(audit['order_level_columns'])} order-level",
         "the order-level column count"),
        (f"{len(audit['item_level_columns'])} item-level",
         "the item-level column count"),

        (f"total profit | {profit['previous']:,.2f} | {profit['current']:,.2f} |",
         "the profit correction"),
        (f"profit margin | {margin['previous']:.4f} | {margin['current']:.4f} |",
         "the margin correction"),
        (f"cancellation rate | {cancelled['previous']:.4f} | "
         f"{cancelled['current']:.4f} |", "the cancellation correction"),
        (f"on-time rate | {on_time['previous']:.4f} | {on_time['current']:.4f} |",
         "the on-time correction"),

        (f"{profit['previous'] / profit['current']:.2f} times",
         "the profit inflation factor"),
        (f"{audit['coverage']['kpis_independently_recomputed']} of "
         f"{audit['coverage']['kpis_reported']}",
         "the reconciliation coverage"),
    ]
    return out


def structural_checks() -> list[str]:
    """Claims about the code, checked against the code rather than asserted."""
    notes = []

    import tempfile

    from src.dashboard import create_dash_app
    from src.sample_data import generate_order_book
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "book.csv"
        book = generate_order_book(n_orders=300, seed=5)
        book.to_csv(path, index=False)
        app = create_dash_app(path)

    if not app.callback_map:
        raise SystemExit("  the dashboard registers no callbacks, so its "
                         "filters do nothing; the README says they work")
    controls = {"date-range", "market-filter", "shipping-filter"}
    for key, callback in app.callback_map.items():
        ids = {item["id"] for item in callback["inputs"]}
        if ids != controls:
            raise SystemExit(f"  callback {key} does not take every filter: "
                             f"{sorted(ids)}")
    notes.append(f"  {len(app.callback_map)} callbacks, each taking all "
                 f"{len(controls)} filters")

    from src.supplier_scoring import duplicate_dimension_check, group_performance
    performance = group_performance(book)
    duplicate = duplicate_dimension_check(performance)
    if not duplicate["identical"]:
        raise SystemExit("  the retired quality dimension is no longer "
                         "identical to delivery reliability, so the README's "
                         "account of why it was removed no longer holds")
    notes.append("  the retired quality dimension is still exactly the "
                 "delivery dimension")

    from src.grain import classify
    grain = classify(book)
    if grain.lines_per_order <= 1.0:
        raise SystemExit("  the fixture no longer produces multi-line orders, "
                         "so it cannot demonstrate the grain error")
    # Says which fixture. This check builds its own small book, so its ratio is not
    # the documented fixture's 2.01 and a reader comparing the two should not have to
    # wonder whether something drifted.
    notes.append(f"  the 300-order check fixture still produces multi-line orders "
                 f"({grain.lines_per_order:.2f} per order)")

    return notes


def main() -> int:
    missing = [path for path in REQUIRED_FILES if not (ROOT / path).is_file()]
    if missing:
        raise SystemExit(f"  missing required files: {', '.join(missing)}")
    for source in sorted((ROOT / "src").glob("*.py")):
        py_compile.compile(source, doraise=True)
    print(f"  {len(REQUIRED_FILES)} required files present, src/ compiles")

    if not AUDIT.is_file():
        raise SystemExit("  results/kpi_audit.json is missing; run python -m src.audit")
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))

    if audit["disagreements"]:
        raise SystemExit("  the recorded audit does not reconcile: "
                         + ", ".join(audit["disagreements"]))
    coverage = audit["coverage"]
    if coverage["kpis_independently_recomputed"] < coverage["kpis_reported"]:
        raise SystemExit("  not every reported KPI is independently recomputed")
    print(f"  the recorded audit reconciles "
          f"{coverage['kpis_independently_recomputed']} of "
          f"{coverage['kpis_reported']} KPIs")

    for note in structural_checks():
        print(note)

    def flatten(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    flat = flatten((ROOT / "README.md").read_text(encoding="utf-8"))
    checks = claims(audit)
    failures = []
    for expected, description in checks:
        if flatten(expected) not in flat:
            failures.append(f"  README does not state {description}: "
                            f"expected {flatten(expected)!r}")
    print(f"  {len(checks) - len(failures)} of {len(checks)} recorded numbers "
          f"found in the README")

    if failures:
        print()
        for failure in failures:
            print(failure)
        plural = "claim" if len(failures) == 1 else "claims"
        raise SystemExit(f"\n  {len(failures)} {plural} in the README no longer "
                         f"match results/kpi_audit.json")

    print("  README and results/kpi_audit.json agree")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
