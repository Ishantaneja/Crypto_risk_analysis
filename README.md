# Crypto Risk & Return Prediction Platform

Interactive Streamlit platform for running 1-day future return inference, multi-asset screening, risk analytics (VaR & Expected Shortfall), and strategy backtesting using the trained **XGBoost**, **Linear Regression**, and **Ensemble** models.

## Supported Assets
- `BTCUSDT`
- `ETHUSDT`
- `SOLUSDT`
- `XRPUSDT`
- `ADAUSDT`

## How to Run

### Option 1: PowerShell / Terminal
From the project root directory:
```powershell
.\venv\Scripts\streamlit.exe run app.py
```
Then open **http://localhost:8501** in your browser.

### Option 2: Double-Click Launcher (Windows)
Double-click `run_app.bat` in the project root folder.

## Features
- **Data Sources**: Local datasets (`target`, `test`, `validation`, `train`, `processed`), live daily OHLCV via Binance API, or custom CSV upload.
- **Forecast & Price Action**: Line/Candlestick chart with SMA 30, Bollinger Bands, RSI (14), next-day return prediction, implied close price, and XGBoost feature importances.
- **Multi-Asset Screener**: Scans all 5 crypto pairs and ranks them by predicted 1-day return and risk regime.
- **Backtesting Simulator**: Strategy vs. Buy & Hold cumulative return, drawdown, Sharpe ratio, and win rate with configurable signal threshold and transaction fees.
- **Risk Analytics**: Daily return distribution with 95%/99% Historical VaR, Expected Shortfall, and rolling 7d/14d/30d volatility.
- **Model Evaluation & Export**: Out-of-sample RMSE, MAE, R², Directional Accuracy, Actual vs. Predicted scatter plot, and CSV export.
