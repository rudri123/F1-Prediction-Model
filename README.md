# F1 Race Prediction Model

A predictive analytics project that analyzes historical Formula 1 race data and forecasts future driver performance using time series models (ARIMA, SARIMA, ARMA).

## What This Project Does
- Explores historical F1 data: circuits, drivers, constructors, lap times, altitude effects, driver age, and more
- Forecasts future points for a given driver using auto-tuned ARIMA models
- Compares ARIMA, SARIMA, and ARMA models to find the best performer

## Project Structure
F1-Prediction-Model/
├── data/ # F1 CSV files (from Kaggle, not included in repo)
├── notebooks/ # Original exploratory notebook
│ └── formula1_prediction.ipynb
├── src/ # Cleaned-up, modular code
│ ├── data_loader.py # Downloads/loads the dataset
│ ├── eda.py # Exploratory analysis & plots
│ ├── forecasting.py # ARIMA/SARIMA/ARMA forecasting
│ └── main.py # Runs the full pipeline
├── requirements.txt
└── README.md


## Setup
1. Clone this repo
2. Install dependencies: `pip install -r requirements.txt`
3. Get the dataset from Kaggle: [F1 World Championship 1950-2020](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020)
4. Place the CSV files in the `data/` folder

## How to Run

cd src
python main.py


This runs the full pipeline: loads data, generates exploratory plots, and forecasts driver points.

Alternatively, open `notebooks/formula1_prediction.ipynb` to explore the original step-by-step analysis.

## Data Source
[Formula 1 World Championship (1950–2020) on Kaggle](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020)