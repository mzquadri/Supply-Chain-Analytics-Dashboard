"""The KPI card and the chart beside it must be reading the same filtered rows.

The existing dashboard tests prove that callbacks exist, that every control reaches every
callback, and that each figure renders. All of that can be true while a card and the chart
under it show different numbers, which is the failure mode that matters here: two views of
one filter that disagree are worse than a dashboard that plainly does not filter, because
nothing looks wrong.

These invoke the registered callbacks and read the serialised response Dash would send to
the browser, then compare three numbers that are computed by three different routes:

    the KPI card text      rendered by the callback that builds kpi-row
    the revenue chart      a trace inside the figure built by a different callback
    src.kpi_engine         the filtering and summing applied directly

The engine is the third leg on purpose. Comparing the card against the chart alone would
show only that the two callbacks agree with each other, including on a shared mistake.
"""

from __future__ import annotations

import base64
import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.sample_data import generate_order_book

MARKETS = ("All", "Europe", "Latam", "Pacific Asia", "Usca", "Africa")
MODES = ("All", "Standard Class")
START, END = "2015-01-01", "2018-12-31"


def numbers(value):
    """Plotly serialises numeric arrays as base64 in some versions and as lists in others."""
    if isinstance(value, dict) and "bdata" in value:
        return np.frombuffer(base64.b64decode(value["bdata"]), dtype=value.get("dtype", "f8"))
    return np.asarray(value, dtype="f8")


class CardAndChartAgree(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import plotly  # noqa: F401
            from dash import Dash  # noqa: F401
        except ImportError:  # pragma: no cover - environment without the dashboard extras
            raise unittest.SkipTest("dash and plotly are required") from None
        from src.dashboard import create_dash_app

        cls._directory = tempfile.TemporaryDirectory()
        path = Path(cls._directory.name) / "book.csv"
        generate_order_book(n_orders=900, seed=11).to_csv(path, index=False)
        cls.frame = pd.read_csv(path, parse_dates=["order date (DateOrders)"])
        cls.app = create_dash_app(path)
        cls.kpi_key = next(k for k in cls.app.callback_map if "kpi-row" in k)
        cls.revenue_key = next(k for k in cls.app.callback_map if "revenue-trend" in k)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "_directory"):
            cls._directory.cleanup()

    def invoke(self, key, market, mode):
        outputs = [{"id": part.split(".")[0], "property": part.split(".")[1]}
                   for part in key.strip(".").split("...")]
        raw = self.app.callback_map[key]["callback"](
            START, END, market, mode, outputs_list=outputs)
        return json.loads(raw)["response"]

    def card_revenue(self, market, mode):
        rendered = json.dumps(self.invoke(self.kpi_key, market, mode))
        found = re.search(r"\$([0-9][0-9,]*)", rendered)
        self.assertIsNotNone(found, f"no currency figure on the KPI row for {market}/{mode}")
        return float(found.group(1).replace(",", ""))

    def chart_revenue(self, market, mode):
        figure = self.invoke(self.revenue_key, market, mode)["revenue-trend"]["figure"]
        trace = next((t for t in figure["data"] if t.get("name") == "Revenue"), None)
        self.assertIsNotNone(trace, f"no revenue trace for {market}/{mode}")
        return float(numbers(trace["y"]).sum())

    def engine_revenue(self, market, mode):
        from src import kpi_engine as engine

        selected = engine.apply_filters(
            self.frame,
            market=None if market == "All" else market,
            shipping_mode=None if mode == "All" else mode,
        )
        return float(selected["Sales"].sum())

    def test_card_chart_and_engine_agree_for_every_filter(self):
        for market in MARKETS:
            for mode in MODES:
                with self.subTest(market=market, mode=mode):
                    expected = self.engine_revenue(market, mode)
                    self.assertAlmostEqual(self.chart_revenue(market, mode), expected, places=2)
                    self.assertAlmostEqual(self.card_revenue(market, mode), expected, delta=1.0)

    def test_the_market_split_adds_up_to_the_whole(self):
        """Sub-totals that do not sum to the total are the signature of a double count."""
        whole = self.engine_revenue("All", "All")
        parts = sum(self.chart_revenue(m, "All") for m in MARKETS if m != "All")
        self.assertAlmostEqual(parts, whole, places=2)

    def test_a_narrower_filter_never_shows_more_revenue(self):
        whole = self.chart_revenue("All", "All")
        for market in MARKETS:
            if market == "All":
                continue
            with self.subTest(market=market):
                self.assertLess(self.chart_revenue(market, "All"), whole)

    def test_the_last_day_is_inside_the_range(self):
        """The end bound was `<= Timestamp(day)`, which is midnight, so it dropped it."""
        from src import kpi_engine as engine

        last = self.frame["order date (DateOrders)"].max()
        day = last.normalize()
        selected = engine.apply_filters(self.frame, start=day, end=day)
        same_day = int((self.frame["order date (DateOrders)"].dt.normalize() == day).sum())
        self.assertGreater(same_day, 0, "fixture has no orders on its last day")
        self.assertEqual(len(selected), same_day)
