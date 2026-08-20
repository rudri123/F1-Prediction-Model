"""
Data loading utilities for the F1 prediction project.

Downloads the Formula 1 World Championship dataset (1950-2020) from Kaggle
and loads the individual CSV files into pandas DataFrames.
"""

import os
import pandas as pd

CSV_FILES = [
    "circuits.csv", "constructor_results.csv", "constructor_standings.csv",
    "constructors.csv", "driver_standings.csv", "drivers.csv",
    "lap_times.csv", "pit_stops.csv", "qualifying.csv",
    "races.csv", "results.csv", "seasons.csv",
    "sprint_results.csv", "status.csv",
]


def download_dataset() -> str:
    """
    Downloads the F1 dataset from Kaggle using kagglehub.
    Requires a valid ~/.kaggle/kaggle.json API token to be set up.

    Returns the local path where the dataset files were downloaded.
    """
    import kagglehub
    path = kagglehub.dataset_download(
        "rohanrao/formula-1-world-championship-1950-2020"
    )
    print("Path to dataset files:", path)
    return path


def load_data(data_dir: str = ".") -> dict:
    """
    Loads all F1 CSV files from `data_dir` into a dictionary of DataFrames,
    keyed by file name without the extension (e.g. "results", "races").

    Usage:
        dfs = load_data("../data")
        dfs["results"], dfs["races"], dfs["drivers"], ...
    """
    dataframes = {}
    for file in CSV_FILES:
        name = file.split(".")[0]
        file_path = os.path.join(data_dir, file)
        dataframes[name] = pd.read_csv(file_path)
        print(f"Loaded {file} into dataframe '{name}'")
    return dataframes


if __name__ == "__main__":
    download_dataset()
    load_data()
