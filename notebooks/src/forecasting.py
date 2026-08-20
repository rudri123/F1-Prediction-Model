"""
Time series forecasting utilities for predicting driver points using
ARIMA / SARIMA / ARMA models.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error
from pmdarima import auto_arima


def get_driver_yearly_points(results: pd.DataFrame, races: pd.DataFrame, driver_id: int) -> pd.Series:
    """Builds a year-indexed series of total points for a single driver."""
    results_with_year = results.merge(races[["raceId", "year"]], on="raceId", how="left")
    driver_points = results_with_year.groupby(["driverId", "year"])["points"].sum().reset_index()
    driver_data = driver_points[driver_points["driverId"] == driver_id]
    return driver_data.set_index("year")["points"].sort_index()


def adf_test(series: pd.Series, title: str = "") -> None:
    """Runs an Augmented Dickey-Fuller stationarity test and prints the result."""
    print(f"\n=== Augmented Dickey-Fuller Test: {title} ===")
    result = adfuller(series, autolag="AIC")
    print(f"ADF Statistic: {result[0]:.4f}")
    print(f"p-value: {result[1]:.4f}")
    if result[1] <= 0.05:
        print("The series is stationary (reject the null hypothesis).")
    else:
        print("The series is NOT stationary (fail to reject the null hypothesis).")


def forecast_driver_points(driver_data: pd.Series, forecast_years: int = 6) -> pd.DataFrame:
    """
    Fits an auto-tuned ARIMA model to a driver's points history, evaluates it
    on a held-out test split, and forecasts points for future years.
    Plots training data, test data, test forecast, and future forecast.
    """
    auto_model = auto_arima(driver_data, seasonal=False, trace=True, suppress_warnings=True)
    print(f"Best ARIMA Model Order: {auto_model.order}")

    train_size = int(len(driver_data) * 0.7)
    train_data = driver_data.iloc[:train_size]
    test_data = driver_data.iloc[train_size:]

    model = ARIMA(train_data, order=auto_model.order)
    model_fit = model.fit()
    print(model_fit.summary())

    test_forecast = model_fit.forecast(steps=len(test_data))
    rmse = np.sqrt(mean_squared_error(test_data, test_forecast))
    print(f"\nRMSE on Test Data: {rmse:.4f}")

    future_years = list(range(driver_data.index[-1] + 1, driver_data.index[-1] + 1 + forecast_years))
    future_forecast = model_fit.forecast(steps=forecast_years)

    plt.figure(figsize=(12, 6))
    plt.plot(train_data, label="Training Data", color="green", marker="o")
    plt.plot(test_data.index, test_data, label="Test Data", color="orange", marker="o")
    plt.plot(test_data.index, test_forecast, label="Test Forecast", linestyle="--", color="red", marker="x")
    plt.plot(future_years, future_forecast, label="Future Forecast", linestyle="--", color="blue", marker="x")
    plt.title("Driver Points Forecast")
    plt.xlabel("Year")
    plt.ylabel("Points")
    plt.legend()
    plt.grid(True)
    plt.show()

    forecast_df = pd.DataFrame({"Year": future_years, "Forecasted Points": future_forecast})
    print("\nFuture Forecasted Points:")
    print(forecast_df)
    return forecast_df


def evaluate_model(model_name: str, model_cls, train: pd.Series, test: pd.Series, **kwargs) -> float:
    """Fits a given statsmodels forecasting model, plots actual vs forecast, and returns RMSE."""
    print(f"\nTraining {model_name}...")
    if model_name == "SARIMA":
        model_fit = model_cls(train, **kwargs).fit(disp=False)
    else:
        model_fit = model_cls(train, **kwargs).fit()

    forecast = model_fit.forecast(steps=len(test))
    rmse = np.sqrt(mean_squared_error(test, forecast))
    print(f"{model_name} RMSE: {rmse:.4f}")

    plt.plot(train, label="Train Data", color="green")
    plt.plot(test.index, test, label="Test Data", color="orange")
    plt.plot(test.index, forecast, label=f"{model_name} Forecast", linestyle="--", marker="x")
    plt.title(f"{model_name} - Actual vs Forecast")
    plt.xlabel("Year")
    plt.ylabel("Points")
    plt.legend()
    plt.show()

    return rmse


def compare_models(driver_data: pd.Series) -> dict:
    """Compares ARIMA, SARIMA, and ARMA on the same driver points series and reports the best RMSE."""
    train_size = int(len(driver_data) * 0.7)
    train_data = driver_data.iloc[:train_size]
    test_data = driver_data.iloc[train_size:]

    arima_rmse = evaluate_model("ARIMA", ARIMA, train_data, test_data, order=(2, 1, 2))
    sarima_rmse = evaluate_model("SARIMA", SARIMAX, train_data, test_data,
                                  order=(2, 1, 2), seasonal_order=(1, 1, 1, 12))
    arma_rmse = evaluate_model("ARMA", ARIMA, train_data, test_data, order=(2, 0, 2))

    model_rmse = {"ARIMA": arima_rmse, "SARIMA": sarima_rmse, "ARMA": arma_rmse}
    best_model = min(model_rmse, key=model_rmse.get)

    print("\nModel Performance Comparison:")
    for model, rmse in model_rmse.items():
        print(f"{model}: RMSE = {rmse:.4f}")
    print(f"\nBest Performing Model: {best_model} with RMSE = {model_rmse[best_model]:.4f}")

    return model_rmse
