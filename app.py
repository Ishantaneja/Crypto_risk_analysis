"""Crypto Risk & Return Prediction Platform (Streamlit)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.features import (
    FEATURE_COLUMNS,
    SYMBOLS,
    compute_risk_metrics,
    engineer_features,
    evaluate_predictions,
    fetch_binance_ohlcv,
    load_local_dataset,
    load_models,
    predict_returns,
    run_backtest,
)

st.set_page_config(
    page_title="Crypto Risk & Return Prediction Platform",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_models() -> dict:
    return load_models()


@st.cache_data(ttl=300)
def get_binance_data(symbol: str, limit: int) -> pd.DataFrame:
    raw = fetch_binance_ohlcv(symbol=symbol, limit=limit)
    return engineer_features(raw)


def classify_risk_regime(vol_30: float, var95: float) -> tuple[str, str]:
    if vol_30 >= 0.04 or abs(var95) >= 0.05:
        return "High Risk", "🔴"
    if vol_30 >= 0.025 or abs(var95) >= 0.03:
        return "Moderate Risk", "🟡"
    return "Low Risk", "🟢"


def build_screener_table(models: dict, threshold: float, use_live: bool = False) -> pd.DataFrame:
    rows = []
    for sym in SYMBOLS:
        try:
            sdf = get_binance_data(sym, 180) if use_live else load_local_dataset(sym, "target")
            if sdf.empty:
                continue
            xgb_p = float(predict_returns(sdf.iloc[[-1]], models, "XGBoost")[0])
            lr_p = float(predict_returns(sdf.iloc[[-1]], models, "Linear Regression")[0])
            ens_p = 0.5 * (xgb_p + lr_p)
            last = sdf.iloc[-1]
            r_stats = compute_risk_metrics(sdf["return"].tail(365))
            vol30 = float(last.get("volatility_30", sdf["return"].std()))
            var95 = r_stats.get("Historical VaR (95%)", -0.03)
            regime_label, regime_icon = classify_risk_regime(vol30, var95)
            rows.append(
                {
                    "Symbol": sym,
                    "Latest Date": last["Date"].strftime("%Y-%m-%d"),
                    "Close ($)": float(last["Close"]),
                    "1d Return (%)": float(last["return"]) * 100,
                    "XGB Pred (%)": xgb_p * 100,
                    "LR Pred (%)": lr_p * 100,
                    "Ensemble Pred (%)": ens_p * 100,
                    "Signal (XGB)": "LONG" if xgb_p > threshold else "CASH",
                    "30d Vol (%)": vol30 * 100,
                    "95% VaR (%)": var95 * 100,
                    "Risk Regime": f"{regime_icon} {regime_label}",
                }
            )
        except Exception:
            continue
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("XGB Pred (%)", ascending=False).reset_index(drop=True)
    return out


def main() -> None:
    st.title("Crypto Risk & Return Prediction Platform")
    st.caption(
        "Run 1-day future return inference, multi-asset screening, risk analytics (VaR & Expected Shortfall), "
        "and strategy backtesting using the trained XGBoost & Linear Regression models."
    )

    models = get_models()

    # ── Sidebar Controls ────────────────────────────────────────────────────────
    st.sidebar.header("Configuration")
    data_source = st.sidebar.radio(
        "Data Source",
        ["Local Dataset", "Live Binance API", "Upload Custom CSV"],
        index=0,
    )

    symbol = st.sidebar.selectbox("Asset", SYMBOLS, index=0)
    model_choice = st.sidebar.selectbox(
        "Primary Model",
        ["XGBoost", "Linear Regression", "Ensemble (Avg)"],
        index=0,
    )

    df: pd.DataFrame | None = None

    if data_source == "Local Dataset":
        split_choice = st.sidebar.selectbox(
            "Dataset Split",
            ["target", "test", "validation", "train", "processed"],
            index=0,
            help="'target' is the full cleaned + engineered dataset with targets; 'test' is the out-of-sample split.",
        )
        try:
            df = load_local_dataset(symbol, split_choice)
        except Exception as exc:
            st.error(f"Could not load local dataset for {symbol} ({split_choice}): {exc}")
            st.stop()

    elif data_source == "Live Binance API":
        lookback = st.sidebar.slider("Binance Lookback (Days)", min_value=90, max_value=1000, value=365, step=30)
        if st.sidebar.button("Refresh Live Data", use_container_width=True):
            get_binance_data.clear()
        try:
            with st.spinner(f"Fetching live {symbol} candles from Binance..."):
                df = get_binance_data(symbol, lookback)
        except Exception as exc:
            st.error(
                f"Failed to fetch live data from Binance ({exc}). "
                "Switch to 'Local Dataset' or 'Upload Custom CSV' if offline."
            )
            st.stop()

    else:
        uploaded = st.sidebar.file_uploader("Upload OHLCV CSV", type=["csv"])
        st.sidebar.caption("Required columns: Date, Open, High, Low, Close, Volume")
        if uploaded is None:
            st.info("Upload a CSV file with Date, Open, High, Low, Close, Volume columns to run the model.")
            st.stop()
        try:
            raw_df = pd.read_csv(uploaded)
            if all(col in raw_df.columns for col in FEATURE_COLUMNS):
                raw_df["Date"] = pd.to_datetime(raw_df["Date"])
                df = raw_df.sort_values("Date").reset_index(drop=True)
            else:
                df = engineer_features(raw_df)
        except Exception as exc:
            st.error(f"Error processing uploaded CSV: {exc}")
            st.stop()

    if df is None or df.empty:
        st.warning("No rows available after feature engineering (at least ~45 days of OHLCV data are needed).")
        st.stop()

    # Date range filter
    min_date = df["Date"].min().date()
    max_date = df["Date"].max().date()
    date_range = st.sidebar.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
        df = df[(df["Date"] >= start_d) & (df["Date"] <= end_d)].reset_index(drop=True)

    if df.empty:
        st.warning("No data in the selected date range.")
        st.stop()

    st.sidebar.divider()
    st.sidebar.subheader("Strategy Parameters")
    signal_threshold_pct = st.sidebar.number_input(
        "Long Signal Threshold (%)",
        min_value=-5.0,
        max_value=5.0,
        value=0.0,
        step=0.05,
        format="%.2f",
    )
    fee_bps = st.sidebar.number_input(
        "Transaction Fee (bps per trade)",
        min_value=0.0,
        max_value=100.0,
        value=0.0,
        step=1.0,
    )

    # ── Run Inference ───────────────────────────────────────────────────────────
    xgb_preds = predict_returns(df, models, "XGBoost")
    lr_preds = predict_returns(df, models, "Linear Regression")
    ens_preds = 0.5 * (xgb_preds + lr_preds)

    if model_choice == "XGBoost":
        primary_preds = xgb_preds
    elif model_choice == "Linear Regression":
        primary_preds = lr_preds
    else:
        primary_preds = ens_preds

    df["Predicted_XGB"] = xgb_preds
    df["Predicted_LR"] = lr_preds
    df["Predicted_Ensemble"] = ens_preds
    df["Predicted_Return"] = primary_preds

    latest = df.iloc[-1]
    latest_pred = float(latest["Predicted_Return"])
    latest_close = float(latest["Close"])
    implied_price = latest_close * (1 + latest_pred)
    threshold = signal_threshold_pct / 100.0
    latest_signal = "LONG" if latest_pred > threshold else "CASH"

    risk_stats = compute_risk_metrics(df["return"])
    vol_30 = float(latest.get("volatility_30", df["return"].std()))
    var95 = risk_stats.get("Historical VaR (95%)", -0.03)
    regime_label, regime_icon = classify_risk_regime(vol_30, var95)

    # ── Top KPI Row ─────────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(f"{symbol} Latest Close", f"${latest_close:,.2f}", f"{latest['return'] * 100:+.2f}% (1d)")
    c2.metric("Predicted Next-Day Return", f"{latest_pred * 100:+.3f}%", f"Model: {model_choice}")
    c3.metric("Implied Next Close", f"${implied_price:,.2f}", f"{(implied_price - latest_close):+,.2f}")
    c4.metric("Trading Signal", latest_signal, f"Threshold > {signal_threshold_pct:.2f}%")
    c5.metric("Risk Regime", f"{regime_icon} {regime_label}", f"30d Vol: {vol_30 * 100:.2f}%")

    # ── Tabs ────────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Forecast & Price Action",
            "Multi-Asset Screener",
            "Backtesting Simulator",
            "Risk Analytics",
            "Model Evaluation & Export",
        ]
    )

    with tab1:
        col_left, col_right = st.columns([2, 1])
        with col_left:
            chart_style = st.radio("Chart Type", ["Line", "Candlestick"], horizontal=True)
            fig_price = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.06,
                row_heights=[0.72, 0.28],
                subplot_titles=(f"{symbol} Price & Technical Envelope ({len(df)} days)", "RSI (14)"),
            )

            if chart_style == "Candlestick":
                fig_price.add_trace(
                    go.Candlestick(
                        x=df["Date"],
                        open=df["Open"],
                        high=df["High"],
                        low=df["Low"],
                        close=df["Close"],
                        name="OHLC",
                    ),
                    row=1,
                    col=1,
                )
            else:
                fig_price.add_trace(
                    go.Scatter(x=df["Date"], y=df["Close"], name="Close", line=dict(color="#1f77b4", width=2)),
                    row=1,
                    col=1,
                )

            fig_price.add_trace(
                go.Scatter(x=df["Date"], y=df["SMA_30"], name="SMA 30", line=dict(color="#ff7f0e", width=1.2)),
                row=1,
                col=1,
            )
            fig_price.add_trace(
                go.Scatter(
                    x=df["Date"],
                    y=df["BB_HIGH"],
                    name="BB High",
                    line=dict(color="rgba(150,150,150,0.45)", dash="dot"),
                ),
                row=1,
                col=1,
            )
            fig_price.add_trace(
                go.Scatter(
                    x=df["Date"],
                    y=df["BB_LOW"],
                    name="BB Low",
                    line=dict(color="rgba(150,150,150,0.45)", dash="dot"),
                    fill="tonexty",
                    fillcolor="rgba(150,150,150,0.08)",
                ),
                row=1,
                col=1,
            )

            fig_price.add_trace(
                go.Scatter(x=df["Date"], y=df["RSI"], name="RSI", line=dict(color="#9467bd", width=1.5)),
                row=2,
                col=1,
            )
            fig_price.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
            fig_price.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)

            fig_price.update_layout(
                xaxis_rangeslider_visible=False,
                height=520,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_price, use_container_width=True)

            fig_pred = go.Figure()
            fig_pred.add_trace(
                go.Bar(
                    x=df["Date"],
                    y=df["Predicted_Return"] * 100,
                    name=f"{model_choice} Predicted Return (%)",
                    marker_color=np.where(df["Predicted_Return"] > threshold, "#2ca02c", "#d62728"),
                )
            )
            fig_pred.update_layout(
                title="Model Predicted 1-Day Future Return (%)",
                xaxis_title="Date",
                yaxis_title="Predicted Return (%)",
                height=260,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_pred, use_container_width=True)

        with col_right:
            st.subheader("Top Feature Importances (XGBoost)")
            xgb_model = models["xgb"]
            imp_df = (
                pd.DataFrame({"Feature": FEATURE_COLUMNS, "Importance": xgb_model.feature_importances_})
                .sort_values("Importance", ascending=False)
                .head(15)
            )
            fig_imp = px.bar(
                imp_df.iloc[::-1],
                x="Importance",
                y="Feature",
                orientation="h",
                height=420,
            )
            fig_imp.update_layout(margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_imp, use_container_width=True)

            st.subheader("Latest Key Indicators")
            ind_table = pd.DataFrame(
                {
                    "Indicator": ["RSI (14)", "MACD Diff", "ADX", "ATR", "30d Volatility", "MFI"],
                    "Value": [
                        f"{latest['RSI']:.2f}",
                        f"{latest['MACD_DIFF']:.4f}",
                        f"{latest['ADX']:.2f}",
                        f"{latest['ATR']:,.2f}",
                        f"{latest['volatility_30'] * 100:.2f}%",
                        f"{latest['MFI']:.2f}",
                    ],
                }
            )
            st.dataframe(ind_table, hide_index=True, use_container_width=True)

    with tab2:
        st.subheader("All Supported Assets — Latest Forecast & Risk Screener")
        screener_live = st.checkbox("Use Live Binance API for Screener", value=False)
        with st.spinner("Scanning all 5 crypto assets..."):
            screener_df = build_screener_table(models, threshold=threshold, use_live=screener_live)
        if screener_df.empty:
            st.warning("Could not load screener data.")
        else:
            st.dataframe(
                screener_df.style.format(
                    {
                        "Close ($)": "{:,.4f}",
                        "1d Return (%)": "{:+.2f}%",
                        "XGB Pred (%)": "{:+.3f}%",
                        "LR Pred (%)": "{:+.3f}%",
                        "Ensemble Pred (%)": "{:+.3f}%",
                        "30d Vol (%)": "{:.2f}%",
                        "95% VaR (%)": "{:.2f}%",
                    }
                ),
                hide_index=True,
                use_container_width=True,
            )

    with tab3:
        bt_df, bt_summary = run_backtest(df, primary_preds, threshold=threshold, fee_bps=fee_bps)
        if bt_df.empty:
            st.info("Need at least 2 days of data to run a backtest.")
        else:
            b1, b2, b3, b4, b5 = st.columns(5)
            b1.metric("Strategy Return", f"{bt_summary['Strategy Return'] * 100:+.2f}%")
            b2.metric("Buy & Hold Return", f"{bt_summary['Buy & Hold Return'] * 100:+.2f}%")
            b3.metric("Annualized Sharpe", f"{bt_summary['Sharpe Ratio']:.2f}")
            b4.metric("Max Drawdown", f"{bt_summary['Max Drawdown'] * 100:.2f}%")
            b5.metric(
                "Win Rate (Long Days)",
                f"{bt_summary['Win Rate (Long Days)'] * 100:.1f}%",
                f"{bt_summary['Active Long Days']}/{bt_summary['Total Days']} days",
            )

            fig_bt = go.Figure()
            fig_bt.add_trace(
                go.Scatter(
                    x=bt_df["Date"],
                    y=bt_df["Strategy_Cumulative"],
                    name=f"{model_choice} Strategy",
                    line=dict(color="#2ca02c", width=2.2),
                )
            )
            fig_bt.add_trace(
                go.Scatter(
                    x=bt_df["Date"],
                    y=bt_df["BuyHold_Cumulative"],
                    name="Buy & Hold",
                    line=dict(color="#1f77b4", width=1.8, dash="dash"),
                )
            )
            fig_bt.update_layout(
                title="Cumulative Growth of $1",
                xaxis_title="Date",
                yaxis_title="Portfolio Value ($)",
                height=380,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_bt, use_container_width=True)

            fig_dd = go.Figure()
            fig_dd.add_trace(
                go.Scatter(
                    x=bt_df["Date"],
                    y=bt_df["Drawdown"] * 100,
                    name="Strategy Drawdown (%)",
                    fill="tozeroy",
                    line=dict(color="#d62728"),
                )
            )
            fig_dd.update_layout(
                title="Strategy Drawdown (%)",
                xaxis_title="Date",
                yaxis_title="Drawdown (%)",
                height=250,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_dd, use_container_width=True)

    with tab4:
        r_col1, r_col2 = st.columns([2, 1])
        with r_col1:
            clean_ret = df["return"].dropna() * 100
            fig_hist = px.histogram(
                clean_ret,
                nbins=60,
                title=f"{symbol} Daily Return Distribution (%)",
                labels={"value": "Daily Return (%)", "count": "Days"},
            )
            if risk_stats:
                fig_hist.add_vline(
                    x=risk_stats["Historical VaR (95%)"] * 100,
                    line_dash="dash",
                    line_color="orange",
                    annotation_text="95% VaR",
                )
                fig_hist.add_vline(
                    x=risk_stats["Historical VaR (99%)"] * 100,
                    line_dash="dash",
                    line_color="red",
                    annotation_text="99% VaR",
                )
            fig_hist.update_layout(showlegend=False, height=360)
            st.plotly_chart(fig_hist, use_container_width=True)

            fig_vol = go.Figure()
            fig_vol.add_trace(go.Scatter(x=df["Date"], y=df["volatility_7"] * 100, name="7d Vol (%)"))
            fig_vol.add_trace(go.Scatter(x=df["Date"], y=df["volatility_14"] * 100, name="14d Vol (%)"))
            fig_vol.add_trace(go.Scatter(x=df["Date"], y=df["volatility_30"] * 100, name="30d Vol (%)"))
            fig_vol.update_layout(
                title="Rolling Daily Return Volatility (%)",
                xaxis_title="Date",
                yaxis_title="Volatility (%)",
                height=300,
            )
            st.plotly_chart(fig_vol, use_container_width=True)

        with r_col2:
            st.subheader("Risk Metrics Summary")
            if risk_stats:
                metrics_df = pd.DataFrame(
                    {
                        "Metric": list(risk_stats.keys()),
                        "Value": [f"{v * 100:.3f}%" for v in risk_stats.values()],
                    }
                )
                st.dataframe(metrics_df, hide_index=True, use_container_width=True)

    with tab5:
        if "future_return_1d" in df.columns:
            st.subheader("Out-of-Sample / Historical Model Evaluation")
            eval_rows = []
            for m_name, preds in [
                ("XGBoost", xgb_preds),
                ("Linear Regression", lr_preds),
                ("Ensemble (Avg)", ens_preds),
            ]:
                ev = evaluate_predictions(df["future_return_1d"], preds)
                if ev:
                    eval_rows.append(
                        {
                            "Model": m_name,
                            "RMSE": f"{ev['RMSE']:.5f}",
                            "MAE": f"{ev['MAE']:.5f}",
                            "R2": f"{ev['R2']:.4f}",
                            "Directional Accuracy": f"{ev['Directional Accuracy'] * 100:.2f}%",
                            "Samples": int(ev["Samples"]),
                        }
                    )
            if eval_rows:
                st.dataframe(pd.DataFrame(eval_rows), hide_index=True, use_container_width=True)

            fig_scatter = px.scatter(
                x=df["future_return_1d"] * 100,
                y=primary_preds * 100,
                labels={"x": "Actual 1d Return (%)", "y": f"{model_choice} Predicted Return (%)"},
                title=f"Actual vs. Predicted 1-Day Return ({model_choice})",
                opacity=0.6,
                height=340,
            )
            fig_scatter.add_hline(y=0, line_dash="dot", line_color="gray")
            fig_scatter.add_vline(x=0, line_dash="dot", line_color="gray")
            st.plotly_chart(fig_scatter, use_container_width=True)

        st.subheader("Batch Predictions Table")
        display_cols = ["Date", "Close", "return", "Predicted_XGB", "Predicted_LR", "Predicted_Ensemble"]
        if "future_return_1d" in df.columns:
            display_cols.append("future_return_1d")
        preview = df[display_cols].tail(200).iloc[::-1]
        st.dataframe(preview, hide_index=True, use_container_width=True)

        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Full Predictions & Features CSV",
            data=csv_bytes,
            file_name=f"{symbol}_predictions.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
