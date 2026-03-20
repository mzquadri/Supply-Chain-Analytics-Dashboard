"""
Interactive Supply Chain Dashboard (Plotly Dash).

Multi-page dashboard with:
- Overview: KPI cards, revenue trends, order volume
- Demand Forecast: Interactive forecast plots
- Supplier Analysis: Scorecards, radar charts
- Inventory: Stock levels, EOQ recommendations
- Shipping: Delivery performance, regional analysis
"""

import argparse
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Plotly figure builders (used by dashboard and notebooks)
# ---------------------------------------------------------------------------


def create_kpi_cards(overview_kpis) -> go.Figure:
    """Create KPI indicator cards."""
    fig = make_subplots(
        rows=2,
        cols=4,
        specs=[[{"type": "indicator"}] * 4, [{"type": "indicator"}] * 4],
        subplot_titles=[
            "Revenue",
            "Orders",
            "Profit Margin",
            "Avg Order Value",
            "On-Time Rate",
            "Avg Lead Time",
            "Fill Rate",
            "Customers",
        ],
    )

    indicators = [
        (1, 1, overview_kpis.total_revenue, "$", "Revenue"),
        (1, 2, overview_kpis.total_orders, "", "Orders"),
        (1, 3, overview_kpis.profit_margin * 100, "%", "Profit Margin"),
        (1, 4, overview_kpis.avg_order_value, "$", "AOV"),
        (2, 1, overview_kpis.on_time_delivery_rate * 100, "%", "On-Time"),
        (2, 2, overview_kpis.avg_lead_time, " days", "Lead Time"),
        (2, 3, overview_kpis.fill_rate * 100, "%", "Fill Rate"),
        (2, 4, overview_kpis.total_customers, "", "Customers"),
    ]

    for row, col, value, suffix, title in indicators:
        fig.add_trace(
            go.Indicator(
                mode="number",
                value=value,
                number={"suffix": suffix, "font": {"size": 28}},
                title={"text": title},
            ),
            row=row,
            col=col,
        )

    fig.update_layout(height=350, margin=dict(t=40, b=20, l=20, r=20))
    return fig


def create_revenue_trend(df: pd.DataFrame) -> go.Figure:
    """Monthly revenue and profit trend line chart."""
    if "order date (DateOrders)" not in df.columns:
        return go.Figure()

    monthly = (
        df.set_index("order date (DateOrders)")
        .resample("ME")
        .agg(Revenue=("Sales", "sum"), Profit=("Order Profit Per Order", "sum"))
        .reset_index()
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=monthly["order date (DateOrders)"],
            y=monthly["Revenue"],
            mode="lines+markers",
            name="Revenue",
            line=dict(color="#2196F3", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=monthly["order date (DateOrders)"],
            y=monthly["Profit"],
            mode="lines+markers",
            name="Profit",
            line=dict(color="#4CAF50", width=2),
        )
    )

    fig.update_layout(
        title="Monthly Revenue & Profit Trend",
        xaxis_title="Month",
        yaxis_title="Amount ($)",
        hovermode="x unified",
        template="plotly_white",
    )
    return fig


def create_category_bar(df: pd.DataFrame) -> go.Figure:
    """Top categories by revenue."""
    cat_rev = (
        df.groupby("Category Name")["Sales"]
        .sum()
        .sort_values(ascending=False)
        .head(15)
        .reset_index()
    )

    fig = px.bar(
        cat_rev,
        x="Sales",
        y="Category Name",
        orientation="h",
        title="Top 15 Categories by Revenue",
        labels={"Sales": "Revenue ($)", "Category Name": ""},
        color="Sales",
        color_continuous_scale="Blues",
    )
    fig.update_layout(template="plotly_white", yaxis=dict(autorange="reversed"))
    return fig


def create_shipping_mode_chart(df: pd.DataFrame) -> go.Figure:
    """Shipping mode distribution and performance."""
    if "Shipping Mode" not in df.columns:
        return go.Figure()

    mode_stats = (
        df.groupby("Shipping Mode")
        .agg(
            orders=("Order Id", "nunique"),
            avg_days=("Days for shipping (real)", "mean"),
            late_pct=("Late_delivery_risk", "mean"),
        )
        .reset_index()
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Orders by Shipping Mode", "Late Delivery Rate"],
        specs=[[{"type": "pie"}, {"type": "bar"}]],
    )

    fig.add_trace(
        go.Pie(
            labels=mode_stats["Shipping Mode"],
            values=mode_stats["orders"],
            textinfo="label+percent",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=mode_stats["Shipping Mode"],
            y=mode_stats["late_pct"] * 100,
            marker_color=[
                "#ef5350" if p > 0.5 else "#66bb6a" for p in mode_stats["late_pct"]
            ],
            text=[f"{p:.1f}%" for p in mode_stats["late_pct"] * 100],
            textposition="outside",
        ),
        row=1,
        col=2,
    )

    fig.update_layout(height=400, template="plotly_white", showlegend=False)
    return fig


def create_region_map(df: pd.DataFrame) -> go.Figure:
    """Orders by region (horizontal bar chart)."""
    if "Order Region" not in df.columns:
        return go.Figure()

    region = (
        df.groupby("Order Region")
        .agg(
            orders=("Order Id", "nunique"),
            revenue=("Sales", "sum"),
            on_time=("Late_delivery_risk", lambda x: (x == 0).mean()),
        )
        .sort_values("revenue", ascending=True)
        .reset_index()
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=region["Order Region"],
            x=region["revenue"],
            orientation="h",
            marker_color="#42A5F5",
            text=[f"${r:,.0f}" for r in region["revenue"]],
            textposition="outside",
        )
    )

    fig.update_layout(
        title="Revenue by Region",
        xaxis_title="Revenue ($)",
        template="plotly_white",
        height=400,
    )
    return fig


def create_delivery_status_sunburst(df: pd.DataFrame) -> go.Figure:
    """Sunburst of delivery status by market and shipping mode."""
    if not all(c in df.columns for c in ["Delivery Status", "Market", "Shipping Mode"]):
        return go.Figure()

    sunburst_df = (
        df.groupby(["Market", "Shipping Mode", "Delivery Status"])
        .size()
        .reset_index(name="count")
    )

    fig = px.sunburst(
        sunburst_df,
        path=["Market", "Shipping Mode", "Delivery Status"],
        values="count",
        title="Delivery Status Breakdown",
        color="count",
        color_continuous_scale="RdYlGn_r",
    )
    fig.update_layout(height=500)
    return fig


def create_supplier_radar(radar_data: dict, top_n: int = 5) -> go.Figure:
    """Radar chart comparing top suppliers."""
    if not radar_data:
        return go.Figure()

    categories = list(next(iter(radar_data.values())).keys())
    categories_display = [c.replace("_", " ").title() for c in categories]

    fig = go.Figure()
    for i, (name, scores) in enumerate(list(radar_data.items())[:top_n]):
        values = list(scores.values())
        values.append(values[0])  # Close the polygon

        fig.add_trace(
            go.Scatterpolar(
                r=values,
                theta=categories_display + [categories_display[0]],
                fill="toself",
                name=name,
                opacity=0.6,
            )
        )

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        title="Supplier Performance Comparison",
        template="plotly_white",
        height=500,
    )
    return fig


def create_forecast_plot(
    actual: pd.DataFrame,
    forecast_result,
    date_col: str = "date",
    value_col: str = "total_sales",
) -> go.Figure:
    """Plot actual vs forecast with confidence interval."""
    fig = go.Figure()

    # Actual data
    fig.add_trace(
        go.Scatter(
            x=actual[date_col],
            y=actual[value_col],
            mode="lines",
            name="Actual",
            line=dict(color="#2196F3", width=2),
        )
    )

    # Forecast
    last_date = actual[date_col].max()
    forecast_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=len(forecast_result.forecast),
        freq="D",
    )

    fig.add_trace(
        go.Scatter(
            x=forecast_dates,
            y=forecast_result.forecast,
            mode="lines",
            name=f"Forecast ({forecast_result.method})",
            line=dict(color="#FF9800", width=2, dash="dash"),
        )
    )

    # Confidence interval
    fig.add_trace(
        go.Scatter(
            x=pd.concat([pd.Series(forecast_dates), pd.Series(forecast_dates[::-1])]),
            y=pd.concat(
                [forecast_result.upper_bound, forecast_result.lower_bound[::-1]]
            ),
            fill="toself",
            fillcolor="rgba(255,152,0,0.1)",
            line=dict(color="rgba(255,152,0,0)"),
            name="95% CI",
        )
    )

    fig.update_layout(
        title=f"Demand Forecast - {forecast_result.method}",
        xaxis_title="Date",
        yaxis_title="Daily Sales ($)",
        template="plotly_white",
        hovermode="x unified",
    )
    return fig


def create_inventory_heatmap(policies_df: pd.DataFrame) -> go.Figure:
    """ABC-XYZ inventory classification heatmap."""
    if policies_df.empty:
        return go.Figure()

    # Count items per ABC-XYZ combination
    matrix = (
        policies_df.groupby(["abc_class", "xyz_class"]).size().unstack(fill_value=0)
    )

    # Ensure all combinations exist
    for abc in ["A", "B", "C"]:
        if abc not in matrix.index:
            matrix.loc[abc] = 0
    for xyz in ["X", "Y", "Z"]:
        if xyz not in matrix.columns:
            matrix[xyz] = 0

    matrix = matrix.loc[["A", "B", "C"], ["X", "Y", "Z"]]

    fig = px.imshow(
        matrix,
        text_auto=True,
        color_continuous_scale="YlOrRd",
        title="ABC-XYZ Inventory Classification",
        labels=dict(
            x="Demand Variability (XYZ)", y="Revenue Contribution (ABC)", color="Count"
        ),
    )
    fig.update_layout(height=400)
    return fig


# ---------------------------------------------------------------------------
# Dash app factory
# ---------------------------------------------------------------------------


def create_dash_app(data_path: str = "data/processed_supply_chain.csv"):
    """Create and configure the Dash application."""
    try:
        import dash
        from dash import dcc, html
        import dash_bootstrap_components as dbc
        from dash.dependencies import Input, Output
    except ImportError:
        logger.error(
            "Dash not installed. Install with: pip install dash dash-bootstrap-components"
        )
        raise

    from .kpi_engine import compute_overview_kpis, compute_shipping_kpis
    from .supplier_scoring import (
        aggregate_supplier_metrics,
        compute_supplier_scores,
        prepare_radar_data,
    )
    from .inventory_optimizer import analyze_inventory

    # Load data
    df = pd.read_csv(data_path, parse_dates=["order date (DateOrders)"])

    # Pre-compute
    overview_kpis = compute_overview_kpis(df)

    app = dash.Dash(
        __name__,
        external_stylesheets=[dbc.themes.FLATLY],
        title="Supply Chain Analytics",
    )

    # ---- Layout ----
    app.layout = dbc.Container(
        [
            dbc.Row(
                [
                    dbc.Col(
                        html.H1(
                            "Supply Chain Analytics Dashboard",
                            className="text-primary text-center my-3",
                        ),
                        width=12,
                    ),
                ]
            ),
            # Date range filter
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Label("Date Range:"),
                            dcc.DatePickerRange(
                                id="date-range",
                                start_date=df["order date (DateOrders)"].min(),
                                end_date=df["order date (DateOrders)"].max(),
                                display_format="YYYY-MM-DD",
                            ),
                        ],
                        width=6,
                    ),
                    dbc.Col(
                        [
                            html.Label("Market:"),
                            dcc.Dropdown(
                                id="market-filter",
                                options=[{"label": "All", "value": "All"}]
                                + [
                                    {"label": m, "value": m}
                                    for m in sorted(df["Market"].unique())
                                ],
                                value="All",
                                clearable=False,
                            ),
                        ],
                        width=3,
                    ),
                    dbc.Col(
                        [
                            html.Label("Shipping Mode:"),
                            dcc.Dropdown(
                                id="shipping-filter",
                                options=[{"label": "All", "value": "All"}]
                                + [
                                    {"label": m, "value": m}
                                    for m in sorted(df["Shipping Mode"].unique())
                                ],
                                value="All",
                                clearable=False,
                            ),
                        ],
                        width=3,
                    ),
                ],
                className="mb-3",
            ),
            # Tabs
            dbc.Tabs(
                [
                    dbc.Tab(
                        label="Overview",
                        children=[
                            dcc.Graph(
                                id="kpi-cards", figure=create_kpi_cards(overview_kpis)
                            ),
                            dbc.Row(
                                [
                                    dbc.Col(
                                        dcc.Graph(
                                            id="revenue-trend",
                                            figure=create_revenue_trend(df),
                                        ),
                                        width=8,
                                    ),
                                    dbc.Col(
                                        dcc.Graph(
                                            id="category-bar",
                                            figure=create_category_bar(df),
                                        ),
                                        width=4,
                                    ),
                                ]
                            ),
                        ],
                    ),
                    dbc.Tab(
                        label="Shipping",
                        children=[
                            dbc.Row(
                                [
                                    dbc.Col(
                                        dcc.Graph(
                                            id="shipping-mode",
                                            figure=create_shipping_mode_chart(df),
                                        ),
                                        width=6,
                                    ),
                                    dbc.Col(
                                        dcc.Graph(
                                            id="region-chart",
                                            figure=create_region_map(df),
                                        ),
                                        width=6,
                                    ),
                                ]
                            ),
                            dcc.Graph(
                                id="delivery-sunburst",
                                figure=create_delivery_status_sunburst(df),
                            ),
                        ],
                    ),
                    dbc.Tab(
                        label="Supplier Analysis",
                        children=[
                            html.Div(id="supplier-content"),
                        ],
                    ),
                    dbc.Tab(
                        label="Inventory",
                        children=[
                            html.Div(id="inventory-content"),
                        ],
                    ),
                ]
            ),
        ],
        fluid=True,
    )

    return app


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Supply Chain Dashboard")
    parser.add_argument(
        "--data",
        type=str,
        default="data/processed_supply_chain.csv",
        help="Path to processed dataset",
    )
    parser.add_argument("--port", type=int, default=8050, help="Dashboard port")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    args = parser.parse_args()

    app = create_dash_app(args.data)
    logger.info("Starting dashboard at http://127.0.0.1:%d", args.port)
    app.run(debug=args.debug, port=args.port)
