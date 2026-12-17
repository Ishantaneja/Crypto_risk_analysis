"""Feature engineering and model inference utilities for Crypto Risk Prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from ta.momentum import ROCIndicator, RSIIndicator, StochasticOscillator
from ta.trend import ADXIndicator, EMAIndicator, MACD, SMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands
from ta.volume import MFIIndicator, OnBalanceVolumeIndicator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT"]

FEATURE_COLUMNS = [
    "Open", "High", "Low", "Close", "Volume", "Quote Asset Volume", "Number of Trades",
    "return", "log_return", "cumulative_return",
    "SMA_7", "SMA_14", "SMA_30", "EMA_7", "EMA_14", "EMA_30",
    "volatility_7", "volatility_14", "volatility_30",
    "momentum_5", "momentum_10", "ROC", "RSI",
    "MACD", "MACD_SIGNAL", "MACD_DIFF",
    "BB_HIGH", "BB_LOW", "BB_WIDTH",
    "ATR", "ADX", "STOCH", "OBV", "MFI",
    "volume_change", "volume_ma_7", "volume_ma_30",
    "daily_range", "high_low_pct", "open_close_pct",
    "lag_return_1", "lag_close_1", "lag_return_2", "lag_close_2",
    "lag_return_3", "lag_close_3", "lag_return_5", "lag_close_5",
    "lag_return_7", "lag_close_7", "lag_return_10", "lag_close_10",
    "rolling_mean_30", "rolling_std_30", "rolling_min_30", "rolling_max_30",
    "day_of_week", "month", "quarter", "year", "week_of_year",
]

TARGET_DROP_COLUMNS = [
    "Date",
    "future_return_1d",
    "future_return_7d",
    "future_volatility_7d",
    "future_volatility_30d",
    "tail_risk",
    "direction",
    "extreme_gain",
]


def engineer_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Compute the 61 technical, lag, rolling, and calendar features from OHLCV data."""
    df = raw_df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").drop_duplicates(subset=["Date"]).reset_index(drop=True)

    # Fill optional Binance columns if a custom CSV only has standard OHLCV
    if "Quote Asset Volume" not in df.columns:
        df["Quote Asset Volume"] = df["Close"] * df["Volume"]
    if "Number of Trades" not in df.columns:
        df["Number of Trades"] = 0

    # Returns
    df["return"] = df["Close"].pct_change()
    df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))
    df["cumulative_return"] = (1 + df["return"]).cumprod()

    # Moving averages
    df["SMA_7"] = SMAIndicator(df["Close"], window=7).sma_indicator()
    df["SMA_14"] = SMAIndicator(df["Close"], window=14).sma_indicator()
    df["SMA_30"] = SMAIndicator(df["Close"], window=30).sma_indicator()
    df["EMA_7"] = EMAIndicator(df["Close"], window=7).ema_indicator()
    df["EMA_14"] = EMAIndicator(df["Close"], window=14).ema_indicator()
    df["EMA_30"] = EMAIndicator(df["Close"], window=30).ema_indicator()

    # Volatility
    df["volatility_7"] = df["return"].rolling(7).std()
    df["volatility_14"] = df["return"].rolling(14).std()
    df["volatility_30"] = df["return"].rolling(30).std()

    # Momentum & RSI
    df["momentum_5"] = df["Close"] - df["Close"].shift(5)
    df["momentum_10"] = df["Close"] - df["Close"].shift(10)
    df["ROC"] = ROCIndicator(df["Close"], window=10).roc()
    df["RSI"] = RSIIndicator(df["Close"]).rsi()

    # MACD
    macd = MACD(df["Close"])
    df["MACD"] = macd.macd()
    df["MACD_SIGNAL"] = macd.macd_signal()
    df["MACD_DIFF"] = macd.macd_diff()

    # Bollinger Bands
    bb = BollingerBands(df["Close"])
    df["BB_HIGH"] = bb.bollinger_hband()
    df["BB_LOW"] = bb.bollinger_lband()
    df["BB_WIDTH"] = bb.bollinger_wband()

    # ATR, ADX, Stochastic, OBV, MFI
    df["ATR"] = AverageTrueRange(df["High"], df["Low"], df["Close"]).average_true_range()
    df["ADX"] = ADXIndicator(df["High"], df["Low"], df["Close"]).adx()
    df["STOCH"] = StochasticOscillator(df["High"], df["Low"], df["Close"]).stoch()
    df["OBV"] = OnBalanceVolumeIndicator(df["Close"], df["Volume"]).on_balance_volume()
    df["MFI"] = MFIIndicator(df["High"], df["Low"], df["Close"], df["Volume"]).money_flow_index()

    # Volume features
    df["volume_change"] = df["Volume"].pct_change()
    df["volume_ma_7"] = df["Volume"].rolling(7).mean()
    df["volume_ma_30"] = df["Volume"].rolling(30).mean()

    # Price features
    df["daily_range"] = df["High"] - df["Low"]
    df["high_low_pct"] = (df["High"] - df["Low"]) / df["Close"]
    df["open_close_pct"] = (df["Close"] - df["Open"]) / df["Open"]

    # Lag features
    for lag in [1, 2, 3, 5, 7, 10]:
        df[f"lag_return_{lag}"] = df["return"].shift(lag)
        df[f"lag_close_{lag}"] = df["Close"].shift(lag)

    # Rolling statistics
    df["rolling_mean_30"] = df["Close"].rolling(30).mean()
    df["rolling_std_30"] = df["Close"].rolling(30).std()
    df["rolling_min_30"] = df["Close"].rolling(30).min()
    df["rolling_max_30"] = df["Close"].rolling(30).max()

    # Calendar features
    df["day_of_week"] = df["Date"].dt.dayofweek
    df["month"] = df["Date"].dt.month
    df["quarter"] = df["Date"].dt.quarter
    df["year"] = df["Date"].dt.year
    df["week_of_year"] = df["Date"].dt.isocalendar().week.astype(int)

    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    return df


def load_models() -> dict:
    """Load saved XGBoost, Linear Regression, and StandardScaler artifacts."""
    return {
        "xgb": joblib.load(MODELS_DIR / "future_return_xgb.pkl"),
        "linear": joblib.load(MODELS_DIR / "linear_regression_future_return.pkl"),
        "scaler": joblib.load(MODELS_DIR / "scaler.pkl"),
    }


def load_local_dataset(
    symbol: str, dataset_type: Literal["target", "test", "train", "validation", "processed"] = "target"
) -> pd.DataFrame:
    """Load one of the pre-computed local datasets for a symbol."""
    if dataset_type == "target":
        path = DATA_DIR / "target" / f"{symbol}_cleaned_features_target.csv"
    elif dataset_type in ("train", "validation", "test"):
        path = DATA_DIR / "split" / f"{symbol}_cleaned_features_{dataset_type}.csv"
    else:
        path = DATA_DIR / "processed" / f"{symbol}_cleaned_features.csv"

    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date").reset_index(drop=True)


def fetch_binance_ohlcv(symbol: str, limit: int = 365) -> pd.DataFrame:
    """Fetch recent daily OHLCV candles from Binance public API."""
    from binance.client import Client

    client = Client()
    klines = client.get_klines(symbol=symbol, interval=Client.KLINE_INTERVAL_1DAY, limit=limit)
    columns = [
        "Open Time", "Open", "High", "Low", "Close", "Volume",
        "Close Time", "Quote Asset Volume", "Number of Trades",
        "Taker Buy Base Volume", "Taker Buy Quote Volume", "Ignore",
    ]
    df = pd.DataFrame(klines, columns=columns)
    df["Date"] = pd.to_datetime(df["Open Time"], unit="ms")
    df = df[["Date", "Open", "High", "Low", "Close", "Volume", "Quote Asset Volume", "Number of Trades"]]
    for col in ["Open", "High", "Low", "Close", "Volume", "Quote Asset Volume"]:
        df[col] = df[col].astype(float)
    df["Number of Trades"] = df["Number of Trades"].astype(int)
    return df


def predict_returns(
    df: pd.DataFrame,
    models: dict,
    model_choice: Literal["XGBoost", "Linear Regression", "Ensemble (Avg)"] = "XGBoost",
) -> np.ndarray:
    """Run inference on a feature dataframe using the selected model."""
    X = df[FEATURE_COLUMNS].copy()
    X = X.ffill().bfill().fillna(0.0)
    if model_choice == "XGBoost":
        return models["xgb"].predict(X)
    X_scaled = pd.DataFrame(models["scaler"].transform(X), columns=FEATURE_COLUMNS, index=X.index)
    lr_pred = models["linear"].predict(X_scaled)
    if model_choice == "Linear Regression":
        return lr_pred
    xgb_pred = models["xgb"].predict(X)
    return 0.5 * (xgb_pred + lr_pred)


def evaluate_predictions(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    """Compute regression and directional accuracy metrics when ground-truth targets exist."""
    mask = ~pd.isna(actual)
    y_true = np.asarray(actual[mask], dtype=float)
    y_pred = np.asarray(predicted[mask], dtype=float)
    if len(y_true) == 0:
        return {}
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    dir_acc = float(np.mean((y_true > 0) == (y_pred > 0)))
    return {
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "Directional Accuracy": dir_acc,
        "Samples": float(len(y_true)),
    }


def compute_risk_metrics(returns: pd.Series) -> dict[str, float]:
    """Compute Historical/Parametric VaR, Expected Shortfall, and Coverage Rates."""
    clean = returns.dropna()
    if len(clean) == 0:
        return {}
    var95 = float(np.percentile(clean, 5))
    var99 = float(np.percentile(clean, 1))
    mean = float(clean.mean())
    std = float(clean.std())
    p_var95 = float(mean + norm.ppf(0.05) * std)
    p_var99 = float(mean + norm.ppf(0.01) * std)
    es95 = float(clean[clean <= var95].mean()) if (clean <= var95).any() else var95
    es99 = float(clean[clean <= var99].mean()) if (clean <= var99).any() else var99
    cov95 = float((clean < var95).mean())
    cov99 = float((clean < var99).mean())
    return {
        "Historical VaR (95%)": var95,
        "Historical VaR (99%)": var99,
        "Parametric VaR (95%)": p_var95,
        "Parametric VaR (99%)": p_var99,
        "Expected Shortfall (95%)": es95,
        "Expected Shortfall (99%)": es99,
        "Coverage Rate (95%)": cov95,
        "Coverage Rate (99%)": cov99,
    }


def run_backtest(
    df: pd.DataFrame,
    predicted_returns: np.ndarray,
    threshold: float = 0.0,
    fee_bps: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Simulate a long/cash strategy from predicted returns and compute performance metrics."""
    bt = df[["Date", "Close"]].copy()
    bt["Predicted_Return"] = predicted_returns
    # Use actual next-day return if available, otherwise compute from Close
    if "future_return_1d" in df.columns:
        bt["Actual_Next_Return"] = df["future_return_1d"]
    else:
        bt["Actual_Next_Return"] = df["Close"].pct_change().shift(-1)

    bt = bt.dropna(subset=["Actual_Next_Return"]).reset_index(drop=True)
    bt["Signal"] = np.where(bt["Predicted_Return"] > threshold, 1, 0)
    trades = bt["Signal"].diff().abs().fillna(bt["Signal"])
    cost = trades * (fee_bps / 10_000.0)

    bt["Strategy_Return"] = bt["Signal"] * bt["Actual_Next_Return"] - cost
    bt["BuyHold_Return"] = bt["Actual_Next_Return"]
    bt["Strategy_Cumulative"] = (1 + bt["Strategy_Return"]).cumprod()
    bt["BuyHold_Cumulative"] = (1 + bt["BuyHold_Return"]).cumprod()

    rolling_max = bt["Strategy_Cumulative"].cummax()
    bt["Drawdown"] = (bt["Strategy_Cumulative"] - rolling_max) / rolling_max

    std = bt["Strategy_Return"].std()
    sharpe = float((bt["Strategy_Return"].mean() / std) * np.sqrt(252)) if std > 0 else 0.0
    active_days = int((bt["Signal"] == 1).sum())
    win_rate = (
        float((bt.loc[bt["Signal"] == 1, "Actual_Next_Return"] > 0).mean())
        if active_days > 0
        else 0.0
    )

    summary = {
        "Strategy Return": float(bt["Strategy_Cumulative"].iloc[-1] - 1) if len(bt) else 0.0,
        "Buy & Hold Return": float(bt["BuyHold_Cumulative"].iloc[-1] - 1) if len(bt) else 0.0,
        "Sharpe Ratio": sharpe,
        "Max Drawdown": float(bt["Drawdown"].min()) if len(bt) else 0.0,
        "Win Rate (Long Days)": win_rate,
        "Active Long Days": active_days,
        "Total Days": len(bt),
    }
    return bt, summary
