"""Compare demand forecasts against naive baselines on a chronological holdout.

    python -m src.demand_forecasting --input data/sample_order_book.csv

SARIMA, Holt-Winters and Prophet, each scored against a last-value and a
seasonal-naive baseline. A method that cannot beat the seasonal naive has not
earned its complexity, so the baselines are always run and always reported.

The split is chronological: the test window is the tail of the series and the
model never sees it. Prophet is optional; if it is not installed the run
records that and continues.

Two corrections:

  The naive baselines returned bounds of 0.8 and 1.2 times the forecast and
  those were plotted as a 95 percent interval. They were neither measured nor
  95 percent. A naive forecast has no interval unless one is derived from its
  residuals, so the field is now None and a caller must handle its absence.

  The series is built by `src.kpi_engine.daily_demand`, which puts days with
  no orders back in as zeros. A gapped daily series makes every model fit a
  calendar that does not exist.
"""

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes for results
# ---------------------------------------------------------------------------


@dataclass
class ForecastResult:
    """Container for forecast outputs."""

    method: str
    forecast: pd.Series
    #: None where the method provides no measured interval. A caller must not
    #: substitute a made-up band for a missing one.
    lower_bound: pd.Series | None
    upper_bound: pd.Series | None
    metrics: dict
    model_params: dict


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """Compute standard forecasting metrics."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    residuals = actual - predicted
    n = len(actual)

    mae = np.mean(np.abs(residuals))
    mse = np.mean(residuals**2)
    rmse = np.sqrt(mse)

    # MAPE (avoid division by zero)
    nonzero_mask = actual != 0
    if nonzero_mask.sum() > 0:
        mape = np.mean(np.abs(residuals[nonzero_mask] / actual[nonzero_mask])) * 100
    else:
        mape = np.nan

    # Symmetric MAPE
    denom = np.abs(actual) + np.abs(predicted)
    nonzero_denom = denom != 0
    if nonzero_denom.sum() > 0:
        smape = (
            np.mean(2 * np.abs(residuals[nonzero_denom]) / denom[nonzero_denom]) * 100
        )
    else:
        smape = np.nan

    return {
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "MAPE": round(mape, 2),
        "sMAPE": round(smape, 2),
        "n_samples": n,
    }


# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------


def temporal_train_test_split(
    df: pd.DataFrame,
    date_col: str = "date",
    value_col: str = "total_sales",
    test_size: float = 0.2,
) -> tuple:
    """Split time series respecting temporal order."""
    df = df.sort_values(date_col).reset_index(drop=True)
    split_idx = int(len(df) * (1 - test_size))
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    logger.info(
        "Train: %d rows (%s to %s)",
        len(train),
        train[date_col].min(),
        train[date_col].max(),
    )
    logger.info(
        "Test:  %d rows (%s to %s)",
        len(test),
        test[date_col].min(),
        test[date_col].max(),
    )
    return train, test


# ---------------------------------------------------------------------------
# Naive baselines
# ---------------------------------------------------------------------------


def naive_forecast(train: pd.Series, horizon: int) -> ForecastResult:
    """Repeat the last observed value."""
    last_val = train.iloc[-1]
    forecast = pd.Series([last_val] * horizon)
    return ForecastResult(
        method="Naive (Last Value)",
        forecast=forecast,
        # No interval. The previous 0.8 and 1.2 multipliers were plotted as a
        # 95 percent band and were neither measured nor 95 percent.
        lower_bound=None,
        upper_bound=None,
        metrics={},
        model_params={"last_value": float(last_val)},
    )


def seasonal_naive_forecast(
    train: pd.Series,
    horizon: int,
    season_length: int = 7,
) -> ForecastResult:
    """Repeat the last seasonal cycle."""
    season = train.iloc[-season_length:].values
    repeats = int(np.ceil(horizon / season_length))
    forecast_values = np.tile(season, repeats)[:horizon]
    forecast = pd.Series(forecast_values)
    return ForecastResult(
        method=f"Seasonal Naive (period={season_length})",
        forecast=forecast,
        lower_bound=None,
        upper_bound=None,
        metrics={},
        model_params={"season_length": season_length},
    )


# ---------------------------------------------------------------------------
# ARIMA / SARIMA
# ---------------------------------------------------------------------------


def arima_forecast(
    train: pd.Series,
    horizon: int,
    order: tuple = (1, 1, 1),
    seasonal_order: tuple | None = None,
) -> ForecastResult:
    """Fit ARIMA or SARIMA and generate forecast."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    logger.info(
        "Fitting ARIMA%s%s", order, f" x {seasonal_order}" if seasonal_order else ""
    )

    model = SARIMAX(
        train,
        order=order,
        seasonal_order=seasonal_order or (0, 0, 0, 0),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False, maxiter=200)

    forecast_obj = fitted.get_forecast(steps=horizon)
    forecast = forecast_obj.predicted_mean
    conf_int = forecast_obj.conf_int(alpha=0.05)

    method_name = "SARIMA" if seasonal_order else "ARIMA"
    return ForecastResult(
        method=f"{method_name}{order}",
        forecast=forecast.reset_index(drop=True),
        lower_bound=conf_int.iloc[:, 0].reset_index(drop=True),
        upper_bound=conf_int.iloc[:, 1].reset_index(drop=True),
        metrics={"AIC": round(fitted.aic, 2), "BIC": round(fitted.bic, 2)},
        model_params={"order": order, "seasonal_order": seasonal_order},
    )


# ---------------------------------------------------------------------------
# Exponential Smoothing (Holt-Winters)
# ---------------------------------------------------------------------------


def ets_forecast(
    train: pd.Series,
    horizon: int,
    seasonal_periods: int = 7,
    trend: str = "add",
    seasonal: str = "add",
) -> ForecastResult:
    """Holt-Winters Exponential Smoothing forecast."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    logger.info(
        "Fitting ETS (trend=%s, seasonal=%s, period=%d)",
        trend,
        seasonal,
        seasonal_periods,
    )

    # Need at least 2 full cycles for seasonal models
    if len(train) < 2 * seasonal_periods:
        logger.warning(
            "Insufficient data for seasonal ETS; falling back to non-seasonal"
        )
        seasonal = None

    model = ExponentialSmoothing(
        train,
        trend=trend,
        seasonal=seasonal,
        seasonal_periods=seasonal_periods if seasonal else None,
    )
    fitted = model.fit(optimized=True)

    forecast = fitted.forecast(horizon)

    # Approximate confidence interval via residual std
    residuals = fitted.resid
    std_resid = residuals.std()
    z = stats.norm.ppf(0.975)

    return ForecastResult(
        method=f"ETS({trend},{seasonal or 'none'},{seasonal_periods})",
        forecast=pd.Series(forecast.values),
        lower_bound=pd.Series(forecast.values - z * std_resid),
        upper_bound=pd.Series(forecast.values + z * std_resid),
        metrics={"AIC": round(fitted.aic, 2), "residual_std": round(std_resid, 4)},
        model_params={
            "trend": trend,
            "seasonal": seasonal,
            "seasonal_periods": seasonal_periods,
            "smoothing_level": round(fitted.params.get("smoothing_level", 0), 4),
        },
    )


# ---------------------------------------------------------------------------
# Prophet
# ---------------------------------------------------------------------------


def prophet_forecast(
    train_df: pd.DataFrame,
    horizon: int,
    date_col: str = "date",
    value_col: str = "total_sales",
    yearly_seasonality: bool = True,
    weekly_seasonality: bool = True,
) -> ForecastResult:
    """Facebook Prophet forecast with confidence intervals."""
    try:
        from prophet import Prophet
    except ImportError:
        logger.error("Prophet not installed. Install with: pip install prophet")
        raise

    logger.info("Fitting Prophet (horizon=%d days)", horizon)

    prophet_df = train_df[[date_col, value_col]].rename(
        columns={date_col: "ds", value_col: "y"}
    )

    model = Prophet(
        yearly_seasonality=yearly_seasonality,
        weekly_seasonality=weekly_seasonality,
        daily_seasonality=False,
        interval_width=0.95,
    )
    model.fit(prophet_df)

    future = model.make_future_dataframe(periods=horizon, freq="D")
    prediction = model.predict(future)

    # Extract only the forecast portion
    forecast_portion = prediction.iloc[-horizon:]

    return ForecastResult(
        method="Prophet",
        forecast=forecast_portion["yhat"].reset_index(drop=True),
        lower_bound=forecast_portion["yhat_lower"].reset_index(drop=True),
        upper_bound=forecast_portion["yhat_upper"].reset_index(drop=True),
        metrics={},
        model_params={
            "yearly_seasonality": yearly_seasonality,
            "weekly_seasonality": weekly_seasonality,
        },
    )


# ---------------------------------------------------------------------------
# Comparison runner
# ---------------------------------------------------------------------------


def compare_models(
    df: pd.DataFrame,
    date_col: str = "date",
    value_col: str = "total_sales",
    test_size: float = 0.2,
    horizon: int | None = None,
) -> pd.DataFrame:
    """Run all models and compare on held-out test set."""
    if horizon is not None:
        if horizon <= 0 or horizon >= len(df):
            raise ValueError("horizon must be positive and smaller than the dataset")
        ordered = df.sort_values(date_col).reset_index(drop=True)
        train_df, test_df = ordered.iloc[:-horizon].copy(), ordered.iloc[-horizon:].copy()
    else:
        train_df, test_df = temporal_train_test_split(df, date_col, value_col, test_size)
        horizon = len(test_df)
    actual = test_df[value_col].values

    results = []

    # 1. Naive
    res_naive = naive_forecast(train_df[value_col], horizon)
    res_naive.metrics = compute_metrics(
        actual, res_naive.forecast.values[: len(actual)]
    )
    results.append(res_naive)

    # 2. Seasonal Naive
    res_snaive = seasonal_naive_forecast(train_df[value_col], horizon, season_length=7)
    res_snaive.metrics = compute_metrics(
        actual, res_snaive.forecast.values[: len(actual)]
    )
    results.append(res_snaive)

    # 3. ARIMA
    try:
        res_arima = arima_forecast(train_df[value_col], horizon, order=(1, 1, 1))
        res_arima.metrics.update(
            compute_metrics(actual, res_arima.forecast.values[: len(actual)])
        )
        results.append(res_arima)
    except Exception as e:
        logger.warning("ARIMA failed: %s", e)

    # 4. ETS
    try:
        res_ets = ets_forecast(train_df[value_col], horizon, seasonal_periods=7)
        res_ets.metrics.update(
            compute_metrics(actual, res_ets.forecast.values[: len(actual)])
        )
        results.append(res_ets)
    except Exception as e:
        logger.warning("ETS failed: %s", e)

    # 5. Prophet
    try:
        res_prophet = prophet_forecast(train_df, horizon, date_col, value_col)
        res_prophet.metrics.update(
            compute_metrics(actual, res_prophet.forecast.values[: len(actual)])
        )
        results.append(res_prophet)
    except Exception as e:
        logger.warning("Prophet failed: %s", e)

    # Build comparison table
    comparison_rows = []
    for r in results:
        row = {"Method": r.method}
        row.update(r.metrics)
        comparison_rows.append(row)

    comparison_df = pd.DataFrame(comparison_rows)
    logger.info("\n%s", comparison_df.to_string(index=False))
    return comparison_df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Supply Chain Demand Forecasting")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/sample_order_book.csv"),
        help="order book, or a daily series with date and total_sales columns",
    )
    parser.add_argument(
        "--horizon", type=int, default=30, help="Forecast horizon in days"
    )
    parser.add_argument(
        "--method",
        type=str,
        default="all",
        choices=["naive", "arima", "ets", "prophet", "all"],
        help="Forecasting method to use",
    )
    parser.add_argument(
        "--output", type=str, default="results", help="Output directory"
    )
    args = parser.parse_args()

    if args.input.suffix == ".csv" and "order" in args.input.name:
        # Build the daily series from the order book so the calendar is
        # continuous. A gapped series makes every model fit dates that do not
        # exist.
        from .kpi_engine import daily_demand, load
        df = daily_demand(load(args.input)).rename(
            columns={"revenue": "total_sales"})
    else:
        df = pd.read_csv(args.input, parse_dates=["date"])

    if args.method == "all":
        results = compare_models(df, horizon=args.horizon)
        Path(args.output).mkdir(parents=True, exist_ok=True)
        results.to_csv(f"{args.output}/forecast_comparison.csv", index=False)
    else:
        train_df, test_df = temporal_train_test_split(df)
        horizon = args.horizon
        value_col = "total_sales"
        train_series = train_df[value_col]

        if args.method == "naive":
            result = naive_forecast(train_series, horizon)
        elif args.method == "arima":
            result = arima_forecast(train_series, horizon)
        elif args.method == "ets":
            result = ets_forecast(train_series, horizon)
        elif args.method == "prophet":
            result = prophet_forecast(train_df, horizon)

        print(f"\n{result.method} Forecast (next {horizon} days):")
        print(result.forecast.describe())
