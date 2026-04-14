"""
app.py
======
Streamlit web application for the Algorithmic Trading project.

How to run:
    pip install -r requirements.txt
    streamlit run app.py

The app lets a user:
  1. Enter any stock ticker
  2. Choose a date range and interval
  3. Train all three ML models
  4. View all charts: price, RSI, MACD, predictions, backtesting, time analysis
  5. (Optional) Train an LSTM if TensorFlow is installed
"""

import io
import warnings
import streamlit as st               
warnings.filterwarnings("ignore")

import numpy  as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Our own modules ──────────────────────────────────────────────────────────
from data_collection     import download_stock_data, get_stock_info
from preprocessing       import preprocess
from feature_engineering import build_features, FEATURE_COLS
from models              import (split_data, build_pipelines,
                                 train_and_evaluate,
                                 plot_confusion_matrices,
                                 plot_feature_importance,
                                 plot_model_comparison)
from backtesting         import run_backtest, compute_metrics, print_metrics, plot_backtest
from time_analysis       import time_based_analysis, plot_time_analysis, plot_heatmap
from visualization       import (plot_price_and_mas, plot_rsi,
                                 plot_macd, plot_predictions_vs_actual)

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Algorithmic Trading · Stock Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar — inputs
# ─────────────────────────────────────────────────────────────────────────────

st.sidebar.title("⚙️  Configuration")

ticker = st.sidebar.text_input("Stock Ticker", value="AAPL",
                               help="Examples: AAPL, TSLA, MSFT, INFY.NS, RELIANCE.NS").upper().strip()

period = st.sidebar.selectbox(
    "Data Period",
    options=["6mo", "1y", "2y", "3y", "5y"],
    index=2,
    help="How far back to pull data from Yahoo Finance",
)

interval = st.sidebar.selectbox(
    "Interval",
    options=["1d", "1wk"],
    index=0,
    help="1d = daily bars  |  1wk = weekly bars",
)

test_split = st.sidebar.slider(
    "Test Split %", min_value=10, max_value=40, value=20,
    help="Percentage of data reserved for testing (never seen by the model during training)",
)

run_lstm = st.sidebar.checkbox(
    "🧠  Train LSTM (Deep Learning)",
    value=False,
    help="Requires TensorFlow. Training may take 1–3 minutes.",
)

run_btn = st.sidebar.button("🚀  Run Analysis", use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Project:** Algorithmic Trading using Time-Based Stock Prediction  \n"
    "Built with Python · scikit-learn · yfinance · Streamlit"
)

# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────

st.title("📈 Algorithmic Trading · Stock Price Predictor")
st.markdown(
    "This app predicts whether a stock will go **UP ↑** or **DOWN ↓** using machine learning, "
    "and analyses *when* in time those moves are most likely to happen."
)

if not run_btn:
    st.info("👈  Enter a ticker in the sidebar and click **Run Analysis** to begin.")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# 1. Data Collection
# ─────────────────────────────────────────────────────────────────────────────

with st.spinner(f"Downloading {ticker} data from Yahoo Finance …"):
    try:
        raw  = download_stock_data(ticker, period=period, interval=interval)
        info = get_stock_info(ticker)
    except Exception as e:
        st.error(f"❌  Could not download data for '{ticker}': {e}")
        st.stop()

# Company info banner
col1, col2, col3, col4 = st.columns(4)
col1.metric("Company",    info.get("Name",       ticker))
col2.metric("Sector",     info.get("Sector",     "N/A"))
col3.metric("Market Cap", f'{info.get("Market Cap", "N/A"):,}' if isinstance(info.get("Market Cap"), int) else "N/A")
col4.metric("Currency",   info.get("Currency",   "USD"))

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Preprocessing + Feature Engineering
# ─────────────────────────────────────────────────────────────────────────────

with st.spinner("Preprocessing and building features …"):
    clean = preprocess(raw)
    df    = build_features(clean)

st.success(f"✅  **{len(df):,}** rows of clean data | "
           f"{df.index[0].date()} → {df.index[-1].date()}")

with st.expander("🔍  Preview: Feature-engineered DataFrame (last 10 rows)"):
    st.dataframe(df.tail(10), use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# 3. Charts — Price, RSI, MACD
# ─────────────────────────────────────────────────────────────────────────────

st.subheader("📊 Stock Price & Technical Indicators")

tab_price, tab_rsi, tab_macd = st.tabs(["Price & MAs", "RSI", "MACD"])

with tab_price:
    fig = plot_price_and_mas(df, ticker=ticker)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with tab_rsi:
    fig = plot_rsi(df, ticker=ticker)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with tab_macd:
    fig = plot_macd(df, ticker=ticker)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# ─────────────────────────────────────────────────────────────────────────────
# 4. Model Training
# ─────────────────────────────────────────────────────────────────────────────

st.subheader("🤖 Model Training & Evaluation")

with st.spinner("Splitting data and training models …"):
    X_train, X_test, y_train, y_test = split_data(
        df,
        test_size=test_split / 100,
    )
    pipelines = build_pipelines()
    results   = train_and_evaluate(X_train, X_test, y_train, y_test, pipelines)

# Summary table
summary_rows = []
for name, res in results.items():
    summary_rows.append({
        "Model"    : name,
        "Accuracy" : f"{res['accuracy']:.4f}",
        "CV Mean"  : f"{res['cv_scores'].mean():.4f}",
        "CV Std"   : f"±{res['cv_scores'].std():.4f}",
    })
st.dataframe(pd.DataFrame(summary_rows).set_index("Model"), use_container_width=True)

# Model comparison chart
fig = plot_model_comparison(results)
st.pyplot(fig, use_container_width=True)
plt.close(fig)

# Confusion matrices
st.markdown("#### Confusion Matrices")
fig = plot_confusion_matrices(results, y_test)
st.pyplot(fig, use_container_width=True)
plt.close(fig)

# Classification reports
with st.expander("📋  Detailed Classification Reports"):
    for name, res in results.items():
        st.markdown(f"**{name}**")
        st.code(res["report"])

# Feature importance for the best tree model
best_tree = next(
    (n for n in ["Gradient Boosting", "Random Forest"] if n in results),
    None
)
if best_tree:
    st.markdown(f"#### Feature Importance — {best_tree}")
    available_cols = [c for c in FEATURE_COLS if c in df.columns]
    fig = plot_feature_importance(results[best_tree]["pipeline"],
                                  available_cols, best_tree)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# ─────────────────────────────────────────────────────────────────────────────
# 5. Predictions vs Actual
# ─────────────────────────────────────────────────────────────────────────────

st.subheader("🎯 Predictions vs Actual Prices")

best_name = max(results, key=lambda k: results[k]["accuracy"])
st.markdown(f"Showing results for the best model: **{best_name}** "
            f"(accuracy = {results[best_name]['accuracy']:.4f})")

df_test = df.iloc[-len(y_test):]
fig = plot_predictions_vs_actual(
    df_test, y_test,
    results[best_name]["y_pred"],
    ticker=ticker,
    model_name=best_name,
)
st.pyplot(fig, use_container_width=True)
plt.close(fig)

# ─────────────────────────────────────────────────────────────────────────────
# 6. Backtesting
# ─────────────────────────────────────────────────────────────────────────────

st.subheader("💰 Backtesting Strategy")
st.markdown(
    "**Strategy:** Buy (go long) when the model predicts UP; "
    "sit in cash when it predicts DOWN.  "
    "Compared against a simple **Buy & Hold** benchmark."
)

with st.spinner("Running backtests for all models …"):
    bt_tabs = st.tabs(list(results.keys()))
    for tab, (name, res) in zip(bt_tabs, results.items()):
        with tab:
            bt_result = run_backtest(df_test, res["y_pred"])
            metrics   = compute_metrics(bt_result)

            # KPI row
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Strategy Return",
                      f"{metrics['Strategy Total Return']:.2%}",
                      delta=f"{metrics['Strategy Total Return'] - metrics['Buy-Hold Total Return']:.2%} vs B&H")
            c2.metric("Buy-Hold Return", f"{metrics['Buy-Hold Total Return']:.2%}")
            c3.metric("Strategy Sharpe", f"{metrics['Strategy Sharpe']:.2f}")
            c4.metric("Win Rate",        f"{metrics['Win Rate']:.2%}")

            fig = plot_backtest(bt_result, ticker=ticker, model_name=name)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            with st.expander("Full Metrics"):
                metrics_df = pd.DataFrame(metrics.items(), columns=["Metric", "Value"])
                metrics_df["Value"] = metrics_df.apply(
                    lambda r: f"{r.Value:.2%}" if isinstance(r.Value, float) else r.Value, axis=1
                )
                st.dataframe(metrics_df, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# 7. Time-Based Analysis
# ─────────────────────────────────────────────────────────────────────────────

st.subheader("🕰️  Time-Based Movement Analysis")
st.markdown(
    "We look at the **actual** historical data (not predictions) to find calendar patterns: "
    "which days, months, and quarters have the highest probability of the stock going UP."
)

analysis = time_based_analysis(df)

st.markdown("#### UP Probability by Day / Month / Quarter")
fig = plot_time_analysis(analysis, ticker=ticker)
st.pyplot(fig, use_container_width=True)
plt.close(fig)

st.markdown("#### Heatmap — Day of Week × Month")
fig = plot_heatmap(df, ticker=ticker)
st.pyplot(fig, use_container_width=True)
plt.close(fig)

# Tabular summary
with st.expander("📋  Raw Probability Tables"):
    col_a, col_b, col_c = st.columns(3)
    col_a.markdown("**By Day**")
    col_a.dataframe(analysis["by_day"].style.format({"UP_Prob": "{:.2%}"}),
                    use_container_width=True)
    col_b.markdown("**By Month**")
    col_b.dataframe(analysis["by_month"].style.format({"UP_Prob": "{:.2%}"}),
                    use_container_width=True)
    col_c.markdown("**By Quarter**")
    col_c.dataframe(analysis["by_quarter"].style.format({"UP_Prob": "{:.2%}"}),
                    use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# 8. LSTM (optional)
# ─────────────────────────────────────────────────────────────────────────────

if run_lstm:
    st.subheader("🧠 LSTM Deep Learning Model")
    st.markdown(
        "LSTM (Long Short-Term Memory) is a recurrent neural network that processes "
        "**sequences** of time steps, allowing it to capture temporal dependencies "
        "that traditional ML models miss."
    )
    try:
        from lstm_model import LSTMModel
        with st.spinner("Training LSTM — this may take 1–3 minutes …"):
            lstm = LSTMModel(seq_len=20, epochs=30, batch_size=32)
            lstm.fit(df)

        split_idx = int(len(df) * 0.8)
        df_te     = df.iloc[split_idx:]
        lstm_res  = lstm.evaluate(df_te)

        col1, col2 = st.columns(2)
        col1.metric("LSTM Accuracy",      f"{lstm_res['accuracy']:.4f}")
        col1.metric("Best ML Accuracy",   f"{results[best_name]['accuracy']:.4f}")

        st.markdown("**LSTM Classification Report**")
        st.code(lstm_res["report"])

        fig = lstm.plot_training()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    except ImportError as e:
        st.warning(f"TensorFlow not available: {e}\n\n"
                   "Install it with `pip install tensorflow` and restart the app.")

# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown(
    "⚠️ **Disclaimer:** This app is for educational purposes only. "
    "It does not constitute financial advice. "
    "Past performance is not indicative of future results."
)
