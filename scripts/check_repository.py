"""Verify that documented source assets are present and compile."""

from pathlib import Path
import py_compile


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = (
    "README.md", "requirements.txt", "LICENSE", "src/__init__.py",
    "src/data_ingestion.py", "src/demand_forecasting.py",
    "src/inventory_optimizer.py", "src/kpi_engine.py",
    "src/supplier_scoring.py", "src/dashboard.py",
    "notebooks/01_EDA_and_Data_Quality.ipynb",
    "notebooks/02_Forecasting_and_Optimization.ipynb",
)


def main() -> None:
    missing = [path for path in REQUIRED_FILES if not (ROOT / path).is_file()]
    if missing:
        raise SystemExit(f"Missing required files: {', '.join(missing)}")
    for source in (ROOT / "src").glob("*.py"):
        py_compile.compile(source, doraise=True)
    print(f"Repository check passed: {len(REQUIRED_FILES)} required artifacts available.")


if __name__ == "__main__":
    main()
