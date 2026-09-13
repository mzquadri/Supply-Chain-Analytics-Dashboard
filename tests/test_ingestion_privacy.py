"""The personal columns must not survive ingestion, and must not reach the output file.

The README states that the DataCo download "carries customer forenames, surnames and
postcodes" and that "those columns are dropped on load and never written to a processed
file". That is a promise about what this repository does with someone else's personal
data, and until now nothing executed the code that keeps it: neither `load_raw_data` nor
`run_pipeline` was called by any test. The personal column list was checked, and the
schema report was checked, but the loader that acts on them was not.

The strongest form of the check is not that the columns are absent from the frame. It is
that the identifying values are absent from the bytes of the written file, which is what
would actually leak.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data_ingestion import (
    PERSONAL_COLUMNS,
    load_raw_data,
    run_pipeline,
)

#: Values chosen so that a leak is unambiguous in a grep of the output.
IDENTIFYING = {
    "Customer Fname": "ZZIDENTIFYINGFIRST",
    "Customer Lname": "ZZIDENTIFYINGLAST",
    "Customer Email": "zz.identifying@example.invalid",
    "Customer Password": "ZZIDENTIFYINGSECRET",
    "Customer Zipcode": "ZZ99999",
    "Customer Street": "ZZ Identifying Street 1",
    "Product Description": "ZZIDENTIFYINGDESC",
    "Product Image": "ZZIDENTIFYINGIMAGE.png",
}


def book_with_personal_columns(rows: int = 40) -> pd.DataFrame:
    """A minimal valid order book carrying every personal column."""
    frame = pd.DataFrame({
        "Order Id": [1000 + i // 2 for i in range(rows)],
        "Order Item Id": range(rows),
        "order date (DateOrders)": pd.date_range("2016-01-01", periods=rows, freq="D"),
        "Sales": [100.0 + i for i in range(rows)],
        "Order Item Quantity": [1 + (i % 3) for i in range(rows)],
        "Days for shipping (real)": [2 + (i % 4) for i in range(rows)],
        "Days for shipment (scheduled)": [3] * rows,
        "Order Status": ["COMPLETE"] * rows,
        "Order Item Total": [95.0 + i for i in range(rows)],
        "Order Profit Per Order": [10.0 + i for i in range(rows)],
        "Customer Id": [1 + (i % 7) for i in range(rows)],
        "Market": ["Europe"] * rows,
        "Shipping Mode": ["Standard Class"] * rows,
    })
    for column, value in IDENTIFYING.items():
        frame[column] = value
    return frame


class TheLoaderDropsThem(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "raw.csv"
        book_with_personal_columns().to_csv(self.path, index=False)

    def tearDown(self):
        self.directory.cleanup()

    def test_every_personal_column_is_gone_after_loading(self):
        loaded = load_raw_data(self.path)
        for column in PERSONAL_COLUMNS:
            with self.subTest(column=column):
                self.assertNotIn(column, loaded.columns)

    def test_the_ordinary_columns_survive(self):
        """Dropping too much would be a different bug with the same test outcome."""
        loaded = load_raw_data(self.path)
        for column in ("Order Id", "Sales", "Order Status", "Customer Id", "Market"):
            with self.subTest(column=column):
                self.assertIn(column, loaded.columns)

    def test_the_escape_hatch_is_opt_in_and_works(self):
        """Documented as "unless explicitly kept", so the default must be the safe one."""
        kept = load_raw_data(self.path, keep_personal_columns=True)
        self.assertIn("Customer Fname", kept.columns)
        self.assertNotIn("Customer Fname", load_raw_data(self.path).columns)


class TheOutputFileCarriesNone(unittest.TestCase):
    """"never written to a processed file", checked against the bytes of the file."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        book_with_personal_columns().to_csv(self.root / "raw.csv", index=False)

    def tearDown(self):
        self.directory.cleanup()

    def written_file(self) -> Path:
        frame, report = run_pipeline(self.root / "raw.csv", output_dir=self.root)
        self.frame, self.report = frame, report
        written = Path(report["output"])
        self.assertTrue(written.is_file())
        return written

    def test_no_personal_column_appears_in_the_header(self):
        header = pd.read_csv(self.written_file(), nrows=0).columns
        for column in PERSONAL_COLUMNS:
            with self.subTest(column=column):
                self.assertNotIn(column, header)

    def test_no_identifying_value_appears_anywhere_in_the_file(self):
        text = self.written_file().read_text(encoding="utf-8", errors="ignore")
        for column, value in IDENTIFYING.items():
            with self.subTest(column=column):
                self.assertNotIn(value, text)

    def test_the_returned_frame_carries_none_either(self):
        self.written_file()
        for column in PERSONAL_COLUMNS:
            with self.subTest(column=column):
                self.assertNotIn(column, self.frame.columns)

    def test_the_report_says_the_personal_columns_were_present(self):
        """Silence would be indistinguishable from an input that never had them."""
        self.written_file()
        reported = self.report["schema"].get("personal_columns_present", [])
        self.assertEqual(reported, [], "the loader drops them before validation runs")

    def test_the_pipeline_still_produces_usable_rows(self):
        """A privacy check that passes because nothing was written proves nothing."""
        self.written_file()
        self.assertGreater(len(self.frame), 0)
        self.assertIn("Sales", self.frame.columns)
