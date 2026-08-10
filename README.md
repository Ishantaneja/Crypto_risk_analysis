# Cryptocurrency Risk Prediction & Analytics

## Overview

This project was developed as part of an internship as a **Research Intern**. The objective is to analyze cryptocurrency market data, engineer financial and technical indicators, build a machine learning model for future-return prediction, and evaluate cryptocurrency risk using financial risk metrics.

The project works with historical data for **BTCUSDT, ETHUSDT, SOLUSDT, XRPUSDT, and ADAUSDT** collected through the Binance API.

## Objectives

* Collect and preprocess historical cryptocurrency market data.
* Perform exploratory data analysis (EDA).
* Engineer financial and technical-analysis features.
* Predict next-day cryptocurrency returns using machine learning.
* Evaluate model performance on unseen test data.
* Calculate financial risk measures such as VaR and Expected Shortfall.
* Backtest a simple ML-based trading strategy.
* Develop interactive Power BI dashboards for analysis and reporting.

## Technologies Used

| Category           | Tools                       |
| ------------------ | --------------------------- |
| Programming        | Python                      |
| Data Analysis      | Pandas, NumPy               |
| Machine Learning   | Scikit-learn, Random Forest |
| Technical Analysis | `ta` Library                |
| Data Source        | Binance API                 |
| Visualization      | Matplotlib, Power BI        |
| Development        | Jupyter Notebook            |
| Version Control    | Git, GitHub                 |

## Cryptocurrencies

The project analyzes the following trading pairs:

* BTCUSDT
* ETHUSDT
* SOLUSDT
* XRPUSDT
* ADAUSDT

## Project Workflow

```text
Binance API
     ↓
Data Collection
     ↓
Data Cleaning
     ↓
Exploratory Data Analysis
     ↓
Feature Engineering
     ↓
Target Creation
     ↓
Train / Validation / Test Split
     ↓
Machine Learning Model
     ↓
Model Evaluation
     ↓
Risk Analysis
     ↓
Backtesting
     ↓
Power BI Dashboard
```

## Features

The project generates several types of financial and technical features.

### Return Features

* Daily Return
* Log Return
* Cumulative Return

### Trend Indicators

* SMA 7, 14, 30
* EMA 7, 14, 30

### Momentum Indicators

* Momentum
* ROC
* RSI
* MACD

### Volatility & Price Indicators

* Rolling Volatility
* Bollinger Bands
* ATR
* ADX
* Stochastic Oscillator

### Volume Indicators

* OBV
* MFI
* Volume Change
* Volume Moving Averages

### Additional Features

* Lagged Returns
* Lagged Prices
* Rolling Statistics
* Price Range
* Open-Close Percentage
* High-Low Percentage
* Calendar Features

## Target Variables

The primary machine learning target is:

```text
future_return_1d
```

which represents the next-day return.

Additional risk-related targets include:

* `future_return_7d`
* `future_volatility_7d`
* `future_volatility_30d`
* `tail_risk`
* `direction`
* `extreme_gain`

## Machine Learning

The main modeling task is **regression**, where the model predicts the next-day cryptocurrency return.

The dataset is divided chronologically into:

```text
Training Data → Validation Data → Test Data
```

Chronological splitting is used to reduce **data leakage and look-ahead bias** that can occur when future market information is accidentally used during model training.

### Evaluation Metrics

The regression model is evaluated using:

* MAE — Mean Absolute Error
* RMSE — Root Mean Square Error
* R² — R-squared

## Risk Analytics

The project evaluates cryptocurrency downside risk using:

### Value at Risk (VaR)

VaR estimates the potential loss at a selected confidence level.

The project calculates:

* Historical VaR — 95%
* Historical VaR — 99%
* Parametric VaR

### Expected Shortfall

Expected Shortfall measures the average loss beyond the VaR threshold and provides additional information about extreme downside risk.

### Coverage Rate

Coverage rate measures how frequently actual losses exceed the estimated VaR threshold.

## Backtesting

A simple machine-learning-based strategy is compared with a **buy-and-hold strategy**.

The backtesting analysis includes:

* Strategy Returns
* Cumulative Returns
* Maximum Drawdown
* Sharpe Ratio
* Strategy vs. Buy-and-Hold comparison

## Power BI Dashboard

Four Power BI dashboards were developed:

### 1. Overview Dashboard

Provides a summary of cryptocurrency prices, returns, volume, volatility, and overall market behavior.

### 2. Technical Indicators Dashboard

Visualizes SMA, EMA, RSI, MACD, Bollinger Bands, ATR, ADX, OBV, MFI, and other technical indicators.

### 3. Model Performance Dashboard

Displays MAE, RMSE, R², Actual vs. Predicted Returns, and prediction errors.

### 4. Risk Analytics Dashboard

Displays VaR, Expected Shortfall, coverage rates, volatility, and tail-risk information.

## Project Structure

```text
Crypto_Risk_Prediction/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── split/
│
├── notebooks/
│   ├── data_collection.ipynb
│   ├── data_cleaning.ipynb
│   ├── eda.ipynb
│   ├── feature_engineering.ipynb
│   ├── model_training.ipynb
│   ├── model_evaluation.ipynb
│   ├── risk_metrics.ipynb
│   └── backtesting.ipynb
│
├── models/
│
├── results/
│   ├── predictions.csv
│   ├── evaluation_metrics.csv
│   └── risk_metrics.csv
│
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone <your-repository-url>
cd Crypto_Risk_Prediction
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

The recommended workflow is:

1. Collect the raw cryptocurrency data.
2. Clean and preprocess the datasets.
3. Perform EDA.
4. Generate technical and financial features.
5. Create prediction targets.
6. Split the data chronologically.
7. Train the machine learning model.
8. Evaluate predictions on the test dataset.
9. Calculate risk metrics.
10. Perform backtesting.
11. Import the generated CSV results into Power BI.
12. Analyze the four dashboards.

## Key Learning Outcomes

Through this project, I gained practical experience in:

* Financial time-series analysis
* Cryptocurrency market analysis
* Technical indicator engineering
* Time-series machine learning
* Data leakage prevention
* Regression model evaluation
* Financial risk measurement
* VaR and Expected Shortfall
* Strategy backtesting
* Power BI dashboard development
* Debugging APIs, Python environments, packages, and file paths

## Disclaimer

This project is developed for **educational and research purposes** as part of an internship. The predictions and risk metrics should not be considered financial or investment advice.

## Author

**Ishant Aneja**

Research Intern
MCA — Artificial Intelligence & Machine Learning
