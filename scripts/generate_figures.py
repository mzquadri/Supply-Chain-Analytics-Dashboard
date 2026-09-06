"""Render the README figures from the audit and the analysis modules.

    python scripts/generate_figures.py --input data/sample_order_book.csv

Three figures, each answering one question:

  01  how far off each headline KPI was, and in which direction
  02  whether the sourcing ranking survives its own confidence intervals
  03  what measuring demand over trading days instead of the calendar cost

Every value is read from `results/kpi_audit.json` or recomputed by the same
functions the dashboard calls, so a figure cannot drift away from the numbers
the application shows.

The figures describe the synthetic fixture in `src.sample_data`. They are
evidence that the corrections are real and measurable, not evidence about any
operator's supply chain.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import kpi_engine as engine
from src.inventory_optimizer import (
    category_inputs,
    previous_inputs,
)
from src.supplier_scoring import (
    group_performance,
    ranking_is_meaningful,
)

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"
AUDIT = ROOT / "results" / "kpi_audit.json"

INK = "#1f2933"
MUTED = "#6b7280"
FAINT = "#d7dce2"
BLUE = "#2563eb"
TEAL = "#0d9488"
AMBER = "#d97706"
RED = "#dc2626"

BASE = dict(
    template="plotly_white",
    font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif",
              size=13, color=INK),
    paper_bgcolor="white", plot_bgcolor="white",
    margin=dict(t=104, b=132, l=210, r=48),
)


def _titled(figure: go.Figure, title: str, subtitle: str, footnote: str,
            height: int, legend: bool = False) -> go.Figure:
    figure.update_layout(**BASE, height=height, showlegend=legend)
    # Anchored to the paper edge rather than the plot area, so the title block
    # lines up with the left margin whatever the y labels are doing.
    figure.add_annotation(text=f"<b>{title}</b>", xref="paper", yref="paper",
                          x=-0.19, y=1.0, yshift=74, showarrow=False,
                          xanchor="left", align="left",
                          font=dict(size=17.5, color=INK))
    figure.add_annotation(text=subtitle, xref="paper", yref="paper",
                          x=-0.19, y=1.0, yshift=42, showarrow=False,
                          xanchor="left", align="left",
                          font=dict(size=12.5, color=MUTED))
    figure.add_annotation(text=footnote, xref="paper", yref="paper",
                          x=-0.19, y=0, yshift=-96, showarrow=False,
                          xanchor="left", align="left",
                          font=dict(size=11.5, color=MUTED))
    return figure


def figure_01_corrections(audit: dict) -> go.Figure:
    """How far off was each KPI, and in which direction?"""
    rows = [row for row in audit["reconciliation"]
            if row["previous"] is not None and row["current"]]
    ratios = []
    for row in rows:
        ratio = row["previous"] / row["current"] if row["current"] else 1.0
        ratios.append((row["kpi"], ratio, row["previous"], row["current"]))
    ratios.sort(key=lambda item: item[1])

    labels = [name.replace("_", " ") for name, *_ in ratios]
    values = [ratio for _, ratio, *_ in ratios]
    colours = [FAINT if abs(v - 1) < 0.005 else (RED if v > 1.5 else AMBER)
               for v in values]
    def money_or_rate(value: float) -> str:
        """Thousands separators for currency, four decimals for a rate."""
        return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4f}"

    text = []
    for _, ratio, previous, current in ratios:
        if abs(ratio - 1) < 0.005:
            text.append("  unchanged")
        else:
            text.append(f"  {money_or_rate(previous)} to {money_or_rate(current)}")

    figure = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker_color=colours,
        text=text, textposition="outside", textfont=dict(size=11, color=INK),
        hovertemplate="%{y}: previously %{x:.3f} times the correct value"
                      "<extra></extra>"))
    figure.add_vline(x=1.0, line=dict(color=INK, width=1.4, dash="dot"))
    figure.update_layout(
        xaxis=dict(title="Multiple of the correct value",
                   range=[0, max(values) * 1.55]),
        yaxis=dict(title=""))
    return _titled(
        figure,
        "Two KPIs were nearly three times their correct value",
        "Each headline number as this repository used to report it, divided by "
        "the same number computed at the right grain.<br>Anything at 1.00 was "
        "already correct.",
        "Profit and margin were inflated because an order-level column was "
        "summed once per order line. The cancellation rate divided cancelled "
        "item rows<br>by distinct orders, two different populations. Revenue "
        "and average order value were already right, and are shown to make "
        "clear that not everything moved.",
        height=520)


def figure_02_ranking(frame) -> go.Figure:
    """Does the sourcing ranking survive its own confidence intervals?"""
    table = group_performance(frame).dropna(subset=["on_time_rate"])
    table = table.sort_values("on_time_rate")
    verdict = ranking_is_meaningful(table)

    figure = go.Figure()
    for _, row in table.iterrows():
        figure.add_trace(go.Scatter(
            x=[row["on_time_low"], row["on_time_high"]],
            y=[row["group"], row["group"]], mode="lines",
            line=dict(color=FAINT, width=9), hoverinfo="skip"))
    figure.add_trace(go.Scatter(
        x=table["on_time_rate"], y=table["group"], mode="markers+text",
        marker=dict(color=BLUE, size=13),
        text=[f"  {rate:.1%}" for rate in table["on_time_rate"]],
        textposition="middle right", textfont=dict(size=11, color=INK),
        customdata=table[["shipped_orders"]],
        hovertemplate="%{x:.1%} of %{customdata[0]:,} shipped orders"
                      "<extra></extra>"))

    low = float(table["on_time_low"].min())
    high = float(table["on_time_high"].max())
    pad = (high - low) * 0.35
    figure.update_layout(
        xaxis=dict(title="On-time rate", tickformat=".0%",
                   range=[low - pad, high + pad]),
        yaxis=dict(title=""))
    return _titled(
        figure,
        "The sourcing ranking is within its own margin of error",
        f"On-time rate per department. {verdict['best']} leads "
        f"{verdict['second']} by {verdict['difference']:.4f}, which is "
        f"{verdict['difference_in_standard_errors']} standard errors.",
        "The retired scorecard min-max normalised this spread onto a 0 to 100 "
        "scale and attached tier labels to the result, so a difference of a "
        "few points<br>read as the distance between Critical and Good. Two of "
        "its five dimensions were also the same number: quality_score was "
        "delivery_reliability.",
        height=470)


def figure_03_demand(frame) -> go.Figure:
    """What did measuring demand over trading days instead of the calendar cost?"""
    current = category_inputs(frame).set_index("category")
    previous = previous_inputs(frame).set_index("category")
    joined = current.join(previous, rsuffix="_old").sort_values("avg_daily_demand")

    figure = go.Figure()
    figure.add_trace(go.Bar(
        x=joined["avg_daily_demand_old"], y=joined.index, orientation="h",
        marker_color=AMBER, name="over trading days only", width=0.38,
        offset=-0.40,
        hovertemplate="%{x:.2f} units per trading day<extra></extra>"))
    figure.add_trace(go.Bar(
        x=joined["avg_daily_demand"], y=joined.index, orientation="h",
        marker_color=TEAL, name="over the full calendar", width=0.38,
        offset=0.02,
        customdata=joined[["selling_day_share"]],
        hovertemplate="%{x:.2f} units per calendar day  |  sold on "
                      "%{customdata[0]:.0%} of days<extra></extra>"))

    overstated = float((joined["avg_daily_demand_old"]
                        / joined["avg_daily_demand"]).mean())
    share = float(joined["selling_day_share"].mean())
    figure.update_layout(
        xaxis=dict(title="Average daily demand, units"), yaxis=dict(title=""),
        barmode="overlay")
    titled = _titled(
        figure,
        "Days with no orders were missing from the demand average",
        f"Each category sells on {share:.0%} of calendar days. Averaging only "
        f"over the days it sold put demand {overstated:.2f} times too high, "
        f"and annual demand with it.",
        "A groupby over dates returns only the dates present in the data, so "
        "the zero-demand days were never in the mean. EOQ scales as the square "
        "root of annual<br>demand, so it inherited the square root of this "
        "error. The same truncation removed the low tail from the standard "
        "deviation, pushing safety stock the other way.",
        height=580, legend=True)
    # Applied after _titled: the shared layout would otherwise switch the
    # legend back off, and without it the two colours are unlabelled.
    titled.update_layout(
        margin=dict(t=150, b=132, l=210, r=48),
        legend=dict(orientation="h", y=1.10, x=-0.19, xanchor="left",
                    font=dict(color=MUTED, size=12)))
    return titled


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=ROOT / "data" / "sample_order_book.csv")
    arguments = parser.parse_args()

    if not AUDIT.is_file():
        raise SystemExit("run `python -m src.audit` first")
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    frame = engine.load(arguments.input)

    FIGURES.mkdir(parents=True, exist_ok=True)
    figures = {
        "01_kpi_corrections": figure_01_corrections(audit),
        "02_sourcing_ranking": figure_02_ranking(frame),
        "03_demand_calendar": figure_03_demand(frame),
    }
    for name, figure in figures.items():
        target = FIGURES / f"{name}.png"
        figure.write_image(str(target), width=1180,
                           height=figure.layout.height, scale=2)
        print(f"  wrote {target.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
