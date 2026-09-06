"""The Plotly Dash application.

    python -m src.dashboard --data data/sample_order_book.csv

The previous version registered no callbacks at all. Its three filters were
laid out, given ids and never wired to anything: every figure was built once
from the whole order book at construction time and passed in as a static
`figure=`. Changing the date range, the market or the shipping mode did
nothing, and there was no error to notice, because the charts still rendered.
Two of its four tabs, Supplier Analysis and Inventory, contained an empty div.

What changed:

  Every figure is now produced inside a callback that takes the filter values,
  so all three filters reach all four tabs.

  All four tabs render. Sourcing and Inventory were empty.

  Selecting a combination with no orders shows a stated empty panel rather
  than an axis with nothing on it.

  Each headline number carries the denominator it was computed over, because
  a rate without its denominator is not checkable by the person reading it.

  The reconciliation panel on the Data tab shows the grain of every column and
  what summing an order-level column over item rows would cost. The dashboard
  displays its own audit rather than asking to be trusted.

The palette is deliberately restrained: one blue for the measured series, teal
and green for supporting ones, amber for the item needing attention and a
muted red reserved for a breached threshold. Nothing is coloured to be
noticed unless it means something.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from . import kpi_engine as engine
from .grain import check, classify
from .inventory_optimizer import Assumptions, analyze_inventory
from .supplier_scoring import group_performance, ranking_is_meaningful

logger = logging.getLogger(__name__)

INK = "#1f2933"
MUTED = "#6b7280"
FAINT = "#d7dce2"
GROUND = "#f7f8fa"
BLUE = "#2563eb"
TEAL = "#0d9488"
GREEN = "#059669"
AMBER = "#d97706"
RED = "#dc2626"

LAYOUT = dict(
    template="plotly_white",
    font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif",
              size=13, color=INK),
    title_font=dict(size=15, color=INK),
    paper_bgcolor="white",
    plot_bgcolor="white",
    margin=dict(t=52, b=44, l=64, r=28),
)


def _empty(message: str) -> go.Figure:
    """A panel that says why it is empty instead of drawing empty axes."""
    figure = go.Figure()
    figure.add_annotation(text=message, showarrow=False,
                          font=dict(size=13, color=MUTED),
                          xref="paper", yref="paper", x=0.5, y=0.5)
    figure.update_layout(**LAYOUT, xaxis=dict(visible=False),
                         yaxis=dict(visible=False), height=300)
    return figure


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def revenue_trend(frame: pd.DataFrame) -> go.Figure:
    """Revenue by month, with the order count behind it on a second axis."""
    trend = engine.monthly_trend(frame)
    if trend.empty:
        return _empty("No orders match the current filters")

    figure = go.Figure()
    figure.add_trace(go.Bar(
        x=trend["month"], y=trend["orders"], name="Orders",
        marker_color=FAINT, yaxis="y2", hovertemplate="%{y:,} orders<extra></extra>"))
    figure.add_trace(go.Scatter(
        x=trend["month"], y=trend["revenue"], name="Revenue",
        mode="lines+markers", line=dict(color=BLUE, width=2.4),
        marker=dict(size=6), hovertemplate="%{y:$,.0f}<extra></extra>"))

    figure.update_layout(
        **LAYOUT, height=380,
        title="Revenue by month, with order count behind it",
        yaxis=dict(title="Revenue", tickprefix="$", tickformat=",.0f"),
        yaxis2=dict(title="Orders", overlaying="y", side="right",
                    showgrid=False, tickformat=","),
        hovermode="x unified",
        legend=dict(orientation="h", y=1.10, x=0, font=dict(color=MUTED)))
    return figure


def on_time_trend(frame: pd.DataFrame) -> go.Figure:
    """On-time rate by month, recomputed inside each month.

    Not an average of monthly rates. Months hold different numbers of orders,
    so the rate is rebuilt from its own numerator and denominator each month.
    """
    trend = engine.monthly_trend(frame)
    if trend.empty or "on_time_rate" not in trend.columns:
        return _empty("No shipped orders match the current filters")

    overall = (trend["on_time_orders"].sum() / trend["shipped_orders"].sum()
               if trend["shipped_orders"].sum() else 0)
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=trend["month"], y=trend["on_time_rate"], mode="lines+markers",
        name="On-time rate", line=dict(color=TEAL, width=2.4),
        marker=dict(size=6),
        customdata=trend[["shipped_orders"]],
        hovertemplate="%{y:.1%} of %{customdata[0]:,} shipped orders<extra></extra>"))
    figure.add_hline(y=overall, line=dict(color=MUTED, width=1.2, dash="dot"),
                     annotation_text=f"period rate {overall:.1%}",
                     annotation_position="top left",
                     annotation_font=dict(size=11, color=MUTED))

    figure.update_layout(
        **LAYOUT, height=340,
        title="On-time rate by month, recomputed each month",
        yaxis=dict(title="Share of shipped orders", tickformat=".0%",
                   range=[0, 1]),
        hovermode="x unified", showlegend=False)
    return figure


def revenue_by_dimension(frame: pd.DataFrame, column: str, title: str) -> go.Figure:
    """Revenue split by a dimension, largest first."""
    table = engine.revenue_by(frame, column)
    if table.empty:
        return _empty("No orders match the current filters")
    table = table.head(15).iloc[::-1]

    figure = go.Figure(go.Bar(
        x=table["revenue"], y=table[column], orientation="h",
        marker_color=BLUE, customdata=table[["orders", "revenue_share"]],
        hovertemplate="%{x:$,.0f}  |  %{customdata[0]:,} orders  |  "
                      "%{customdata[1]:.1%} of revenue<extra></extra>"))
    figure.update_layout(
        **LAYOUT, height=max(320, 34 * len(table) + 110), title=title,
        xaxis=dict(title="Revenue", tickprefix="$", tickformat=",.0f"),
        yaxis=dict(title=""), hovermode="closest")
    return figure


def fulfilment_by_dimension(frame: pd.DataFrame, column: str,
                            title: str) -> go.Figure:
    """On-time rate by an order-level dimension, with the order count shown.

    Amber marks any group below the period rate, and the count is on every
    hover so a group of forty orders is not read like a group of four thousand.
    """
    table = engine.fulfilment_by(frame, column)
    if table.empty:
        return _empty("No shipped orders match the current filters")

    period = (table["on_time_rate"] * table["orders"]).sum() / table["orders"].sum()
    colours = [AMBER if rate < period else TEAL for rate in table["on_time_rate"]]
    # Both reversed together so the colour stays with its bar.
    table = table.iloc[::-1]
    colours.reverse()

    figure = go.Figure(go.Bar(
        x=table["on_time_rate"], y=table[column], orientation="h",
        marker_color=colours, customdata=table[["orders", "average_delay"]],
        text=[f"{rate:.1%}" for rate in table["on_time_rate"]],
        textposition="outside", textfont=dict(size=11, color=INK),
        hovertemplate="%{x:.1%} on time  |  %{customdata[0]:,} shipped orders  |  "
                      "%{customdata[1]:+.2f} days against schedule<extra></extra>"))
    figure.add_vline(x=period, line=dict(color=MUTED, width=1.2, dash="dot"))
    figure.update_layout(
        **LAYOUT, height=max(300, 36 * len(table) + 120), title=title,
        xaxis=dict(title="On-time rate", tickformat=".0%", range=[0, 1.12]),
        yaxis=dict(title=""), hovermode="closest")
    return figure


def sourcing_intervals(frame: pd.DataFrame) -> go.Figure:
    """On-time rate per sourcing group with a 95 percent interval.

    The interval is the point. The retired scorecard stretched whatever spread
    existed onto a 0 to 100 scale and attached tier labels to it, so a
    two-point difference read as the distance between Critical and Good.
    """
    try:
        table = group_performance(frame)
    except KeyError:
        return _empty("The order book has no department column to group by")
    table = table.dropna(subset=["on_time_rate"])
    if table.empty:
        return _empty("No shipped orders match the current filters")
    table = table.sort_values("on_time_rate")

    figure = go.Figure()
    for _, row in table.iterrows():
        figure.add_trace(go.Scatter(
            x=[row["on_time_low"], row["on_time_high"]],
            y=[row["group"], row["group"]], mode="lines",
            line=dict(color=FAINT, width=6), showlegend=False,
            hoverinfo="skip"))
    figure.add_trace(go.Scatter(
        x=table["on_time_rate"], y=table["group"], mode="markers",
        marker=dict(color=BLUE, size=11), showlegend=False,
        customdata=table[["shipped_orders", "average_lead_time"]],
        hovertemplate="%{x:.1%} on time  |  %{customdata[0]:,} shipped orders  |  "
                      "%{customdata[1]:.2f} days average<extra></extra>"))

    figure.update_layout(
        **LAYOUT, height=max(300, 42 * len(table) + 120),
        title="On-time rate by sourcing group, with a 95 percent interval",
        xaxis=dict(title="On-time rate", tickformat=".0%"),
        yaxis=dict(title=""), hovermode="closest")
    return figure


def inventory_scatter(frame: pd.DataFrame) -> go.Figure:
    """Reorder point against demand variability, sized by revenue."""
    try:
        policies = analyze_inventory(frame)
    except (KeyError, ValueError):
        return _empty("Not enough data to evaluate the inventory formulas")
    if policies.empty:
        return _empty("No orders match the current filters")

    colours = {"A": BLUE, "B": TEAL, "C": FAINT}
    figure = go.Figure()
    for abc in ["A", "B", "C"]:
        block = policies[policies["abc_class"] == abc]
        if block.empty:
            continue
        figure.add_trace(go.Scatter(
            x=block["demand_cv"], y=block["reorder_point"], mode="markers+text",
            name=f"Class {abc}", text=block["category"], textposition="top center",
            textfont=dict(size=10, color=MUTED),
            marker=dict(color=colours[abc],
                        size=(block["revenue"] / policies["revenue"].max() * 34 + 9),
                        line=dict(color="white", width=1.4)),
            customdata=block[["eoq", "safety_stock", "revenue", "abc_xyz"]],
            hovertemplate="<b>%{text}</b><br>reorder point %{y:.0f} units<br>"
                          "EOQ %{customdata[0]:.0f}  |  safety stock "
                          "%{customdata[1]:.0f}<br>revenue %{customdata[2]:$,.0f}"
                          "  |  %{customdata[3]}<extra></extra>"))

    figure.update_layout(
        **LAYOUT, height=460,
        title="Reorder point against demand variability, sized by revenue",
        xaxis=dict(title="Coefficient of variation of daily demand"),
        yaxis=dict(title="Reorder point, units"), hovermode="closest",
        legend=dict(orientation="h", y=1.10, x=0, font=dict(color=MUTED)))
    return figure


def grain_panel(frame: pd.DataFrame) -> go.Figure:
    """What summing each order-level column over item rows would cost."""
    columns = ["Order Profit Per Order", "Days for shipping (real)",
               "Late_delivery_risk", "Sales", "Order Item Quantity"]
    rows = [check(frame, column) for column in columns
            if column in frame.columns]
    # An inflation factor needs a non-zero denominator, so a selection with no
    # orders has nothing to measure. Filtering on it rather than on the grain
    # alone is what keeps an empty selection from crashing this panel.
    inflated = [row for row in rows
                if not row["safe_to_sum_over_rows"]
                and row.get("inflation") is not None]
    if not inflated:
        return _empty("Nothing to measure: every column in this selection is "
                      "safe to sum over rows, or the selection is empty")

    labels = [row["column"] for row in inflated]
    values = [row["inflation"] for row in inflated]
    figure = go.Figure(go.Bar(
        x=values, y=labels, orientation="h",
        marker_color=[RED if value >= 2 else AMBER for value in values],
        text=[f"{value:.2f}x" for value in values], textposition="outside",
        textfont=dict(size=11, color=INK),
        hovertemplate="summing over rows gives %{x:.3f} times the correct "
                      "total<extra></extra>"))
    figure.add_vline(x=1.0, line=dict(color=MUTED, width=1.2, dash="dot"),
                     annotation_text="correct", annotation_position="top",
                     annotation_font=dict(size=11, color=MUTED))
    figure.update_layout(
        **LAYOUT, height=max(260, 46 * len(labels) + 140),
        title="Order-level columns: the cost of summing them over item rows",
        xaxis=dict(title="Inflation factor", range=[0, max(values) * 1.25]),
        yaxis=dict(title=""), hovermode="closest")
    return figure


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

def create_dash_app(data_path: str | Path = "data/sample_order_book.csv"):
    """Build the Dash app, with every filter wired to every view."""
    import dash
    import dash_bootstrap_components as dbc
    from dash import Input, Output, dcc, html

    frame = engine.load(data_path)
    grain = classify(frame)
    logger.info("loaded %s", grain.describe())

    markets = ["All", *sorted(frame["Market"].dropna().unique())] \
        if "Market" in frame.columns else ["All"]
    modes = ["All", *sorted(frame["Shipping Mode"].dropna().unique())] \
        if "Shipping Mode" in frame.columns else ["All"]
    first = frame[engine.ORDER_DATE].min()
    last = frame[engine.ORDER_DATE].max()

    app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY],
                    title="Supply chain analytics")

    def dropdown(identifier: str, label: str, options: list[str]):
        return dbc.Col([
            html.Label(label, className="small text-muted"),
            dcc.Dropdown(id=identifier,
                         options=[{"label": o, "value": o} for o in options],
                         value="All", clearable=False)], md=3)

    app.layout = dbc.Container([
        dbc.Row(dbc.Col([
            html.H4("Supply chain analytics", className="mt-3 mb-0",
                    style={"color": INK}),
            html.Div(id="subtitle", className="small text-muted mb-3")])),

        dbc.Row([
            dbc.Col([
                html.Label("Order date", className="small text-muted"),
                html.Div(dcc.DatePickerRange(
                    id="date-range", start_date=first.date(), end_date=last.date(),
                    min_date_allowed=first.date(), max_date_allowed=last.date(),
                    display_format="YYYY-MM-DD"))], md=6),
            dropdown("market-filter", "Market", markets),
            dropdown("shipping-filter", "Shipping mode", modes),
        ], className="mb-3 align-items-end"),

        html.Div(id="kpi-row", className="mb-3"),

        dbc.Tabs([
            dbc.Tab(label="Commercial", children=[
                dcc.Graph(id="revenue-trend"),
                dbc.Row([
                    dbc.Col(dcc.Graph(id="revenue-category"), md=6),
                    dbc.Col(dcc.Graph(id="revenue-market"), md=6)])]),
            dbc.Tab(label="Fulfilment", children=[
                dcc.Graph(id="ontime-trend"),
                dbc.Row([
                    dbc.Col(dcc.Graph(id="ontime-mode"), md=6),
                    dbc.Col(dcc.Graph(id="ontime-region"), md=6)])]),
            dbc.Tab(label="Sourcing", children=[
                html.Div(id="sourcing-note", className="small text-muted mt-3"),
                dcc.Graph(id="sourcing-intervals")]),
            dbc.Tab(label="Inventory", children=[
                html.Div(id="inventory-note", className="small text-muted mt-3"),
                dcc.Graph(id="inventory-scatter")]),
            dbc.Tab(label="Data", children=[
                html.Div(id="grain-note", className="small text-muted mt-3"),
                dcc.Graph(id="grain-panel")]),
        ]),
        html.Div(className="text-muted small my-4", children=[
            "Rates are recomputed inside each filter selection rather than "
            "averaged across groups. Delivery timing is counted once per "
            "order; revenue is summed over order lines."]),
    ], fluid=True, style={"backgroundColor": GROUND, "minHeight": "100vh"})

    def card(title: str, value: str, footnote: str, accent: str = INK):
        return dbc.Col(dbc.Card(dbc.CardBody([
            html.Div(title, className="small text-muted"),
            html.Div(value, style={"fontSize": "1.55rem", "fontWeight": 600,
                                   "color": accent}),
            html.Div(footnote, className="small text-muted")]),
            className="shadow-sm border-0"), md=3, className="mb-2")

    FILTERS = [Input("date-range", "start_date"), Input("date-range", "end_date"),
               Input("market-filter", "value"), Input("shipping-filter", "value")]

    def selection(start, end, market, mode) -> pd.DataFrame:
        return engine.apply_filters(frame, start, end, market, mode)

    @app.callback(
        [Output("subtitle", "children"), Output("kpi-row", "children")], FILTERS)
    def _headline(start, end, market, mode):
        selected = selection(start, end, market, mode)
        if selected.empty:
            return ("No orders match the current filters.",
                    dbc.Alert("No orders match the current filters. Widen the "
                              "date range or clear a dropdown.",
                              color="secondary", className="border-0"))
        commercial = engine.commercial_kpis(selected)
        fulfilment = engine.fulfilment_kpis(selected)
        orders = commercial.value("orders")

        subtitle = (f"{orders:,} orders and {commercial.value('order_lines'):,} "
                    f"order lines from {selected[engine.ORDER_DATE].min():%Y-%m-%d} "
                    f"to {selected[engine.ORDER_DATE].max():%Y-%m-%d}")

        on_time = fulfilment.kpis.get("on_time_rate")
        cards = dbc.Row([
            card("Gross revenue", f"${commercial.value('gross_revenue'):,.0f}",
                 f"over {commercial.value('order_lines'):,} order lines"),
            card("Orders", f"{orders:,}",
                 f"{commercial.value('lines_per_order'):.2f} lines per order"),
            card("Profit margin", f"{commercial.value('profit_margin'):.1%}",
                 commercial["total_profit"].formula),
            card("On-time rate",
                 f"{on_time.value:.1%}" if on_time else "no shipped orders",
                 f"of {on_time.denominator:,.0f} shipped orders" if on_time else "",
                 accent=AMBER if on_time and on_time.value < 0.9 else GREEN),
        ])
        return subtitle, cards

    @app.callback(
        [Output("revenue-trend", "figure"), Output("revenue-category", "figure"),
         Output("revenue-market", "figure")], FILTERS)
    def _commercial(start, end, market, mode):
        selected = selection(start, end, market, mode)
        return (revenue_trend(selected),
                revenue_by_dimension(selected, "Category Name",
                                     "Revenue by category"),
                revenue_by_dimension(selected, "Market", "Revenue by market"))

    @app.callback(
        [Output("ontime-trend", "figure"), Output("ontime-mode", "figure"),
         Output("ontime-region", "figure")], FILTERS)
    def _fulfilment(start, end, market, mode):
        selected = selection(start, end, market, mode)
        return (on_time_trend(selected),
                fulfilment_by_dimension(selected, "Shipping Mode",
                                        "On-time rate by shipping mode"),
                fulfilment_by_dimension(selected, "Order Region",
                                        "On-time rate by region"))

    @app.callback(
        [Output("sourcing-intervals", "figure"), Output("sourcing-note", "children")],
        FILTERS)
    def _sourcing(start, end, market, mode):
        selected = selection(start, end, market, mode)
        note = ("The order book has no supplier column. These are departments, "
                "used as a sourcing proxy, and this is not a supplier "
                "assessment. ")
        if not selected.empty:
            try:
                verdict = ranking_is_meaningful(group_performance(selected))
                note += verdict.get("verdict", "")
            except KeyError:
                note += "No department column is present."
        return sourcing_intervals(selected), note

    @app.callback(
        [Output("inventory-scatter", "figure"), Output("inventory-note", "children")],
        FILTERS)
    def _inventory(start, end, market, mode):
        selected = selection(start, end, market, mode)
        assumptions = Assumptions()
        note = ("EOQ, safety stock and reorder point evaluated on demand "
                "measured over the full calendar including days with no "
                f"orders. Ordering cost ${assumptions.ordering_cost:,.0f}, "
                f"holding rate {assumptions.holding_cost_rate:.0%}, service "
                f"level {assumptions.service_level:.0%}, unit cost taken as "
                f"{assumptions.cost_to_price_ratio:.0%} of selling price. "
                "All four are assumptions this data cannot supply.")
        return inventory_scatter(selected), note

    @app.callback(
        [Output("grain-panel", "figure"), Output("grain-note", "children")], FILTERS)
    def _grain(start, end, market, mode):
        selected = selection(start, end, market, mode)
        if selected.empty:
            return _empty("No orders match the current filters"), ""
        current = classify(selected)
        note = (f"{current.describe()}. An order-level column summed over item "
                f"rows is inflated by roughly the lines-per-order figure. This "
                f"panel measures it for the current selection.")
        return grain_panel(selected), note

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=Path("data/sample_order_book.csv"))
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--debug", action="store_true")
    arguments = parser.parse_args()

    app = create_dash_app(arguments.data)
    print(f"  dashboard on http://127.0.0.1:{arguments.port}")
    app.run(debug=arguments.debug, port=arguments.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
