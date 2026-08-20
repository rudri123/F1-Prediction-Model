"""
Entry point for the F1 prediction project.

Run this after placing the Kaggle F1 CSV files in the `data/` folder
(see README.md for setup and download instructions).

    cd src
    python main.py
"""

from data_loader import load_data
from eda import (
    circuit_overview,
    fastest_circuits,
    races_per_year,
    top_drivers_by_wins,
    driver_points_trend,
    top_constructors_by_wins,
    constructor_performance_trends,
    lap_time_distribution,
    altitude_vs_points,
    qualifying_vs_race_position,
    reliability_over_time,
    age_vs_performance,
    nationality_trends,
)
from forecasting import (
    get_driver_yearly_points,
    adf_test,
    forecast_driver_points,
    compare_models,
)


def main():
    # Load all CSVs from the data/ folder (one level up from src/)
    dfs = load_data(data_dir="../data")

    # --- Exploratory analysis ---
    circuit_overview(dfs["circuits"])
    fastest_circuits(dfs["lap_times"], dfs["races"], dfs["circuits"])
    races_per_year(dfs["races"])
    top_drivers_by_wins(dfs["results"], dfs["drivers"])
    driver_points_trend(dfs["results"], dfs["races"], dfs["drivers"], surname="Hamilton")
    top_constructors_by_wins(dfs["results"], dfs["constructors"])
    constructor_performance_trends(dfs["results"], dfs["races"], dfs["constructors"])
    lap_time_distribution(dfs["lap_times"])
    altitude_vs_points(dfs["circuits"], dfs["results"], dfs["races"])
    qualifying_vs_race_position(dfs["results"], dfs["qualifying"])
    reliability_over_time(dfs["results"], dfs["races"])
    age_vs_performance(dfs["drivers"], dfs["results"], dfs["races"])
    nationality_trends(dfs["results"], dfs["drivers"], dfs["races"])

    # --- Forecasting (driver_id=1 by default -- change to any driver you like) ---
    driver_data = get_driver_yearly_points(dfs["results"], dfs["races"], driver_id=1)
    adf_test(driver_data, title="Driver Points")
    forecast_driver_points(driver_data)
    compare_models(driver_data)


if __name__ == "__main__":
    main()
