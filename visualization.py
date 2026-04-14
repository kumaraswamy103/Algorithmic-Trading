"""
visualization.py
================
All stock-specific plotting functions (price trends, predictions vs actual).
These are separate from model-evaluation plots (in models.py) and
time-analysis plots (in time_analysis.py).
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# ─────────────────────────────────────────────────────────────────────────────
# 1. Stock price + moving averages
# ─────────────────────────────────────────────────────────────────────────────

def plot_price_and_mas(df: pd.DataFrame, ticker: str = "") -> plt.Figure:
    """
    Candlestick-style close price with MA10 and MA50 overlays,
    plus a volume bar chart in the lower panel.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7),
                                   gridspec_kw={"height_ratios": [3, 1]},
                                   sharex=True)

    ax1.plot(df.index, df["Close"],  color="#1565C0", linewidth=1.2, label="Close")
    if "MA10" in df.columns:
        ax1.plot(df.index, df["MA10"], color="#F57C00", linewidth=1.2,
                 linestyle="--", label="MA10")
    if "MA50" in df.columns:
        ax1.plot(df.index, df["MA50"], color="#388E3C", linewidth=1.5,
                 linestyle="-.",  label="MA50")

    ax1.set_title(f"{ticker} — Price & Moving Averages", fontsize=14, fontweight="bold")
    ax1.set_ylabel("Price", fontsize=11)
    ax1.legend(fontsize=10)
    ax1.grid(alpha=0.3)

    # Volume bars coloured green/red
    colors = ["#4CAF50" if c >= o else "#F44336"
              for c, o in zip(df["Close"], df["Open"])]
    ax2.bar(df.index, df["Volume"], color=colors, width=0.8, alpha=0.7)
    ax2.set_ylabel("Volume", fontsize=10)
    ax2.set_xlabel("Date", fontsize=11)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M"))

    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 2. RSI panel
# ─────────────────────────────────────────────────────────────────────────────

def plot_rsi(df: pd.DataFrame, ticker: str = "") -> plt.Figure:
    """Plot RSI with overbought (70) and oversold (30) bands."""
    if "RSI_14" not in df.columns:
        raise ValueError("RSI_14 column missing — run build_features() first.")

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(df.index, df["RSI_14"], color="#7B1FA2", linewidth=1.2)
    ax.axhline(70, color="#F44336", linestyle="--", linewidth=1, label="Overbought (70)")
    ax.axhline(30, color="#4CAF50", linestyle="--", linewidth=1, label="Oversold (30)")
    ax.axhline(50, color="gray",    linestyle=":",  linewidth=0.8)
    ax.fill_between(df.index, df["RSI_14"], 70,
                    where=df["RSI_14"] >= 70, alpha=0.15, color="#F44336")
    ax.fill_between(df.index, df["RSI_14"], 30,
                    where=df["RSI_14"] <= 30, alpha=0.15, color="#4CAF50")
    ax.set_ylim(0, 100)
    ax.set_ylabel("RSI (14)", fontsize=11)
    ax.set_xlabel("Date",     fontsize=11)
    ax.set_title(f"{ticker} — Relative Strength Index", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 3. MACD panel
# ─────────────────────────────────────────────────────────────────────────────

def plot_macd(df: pd.DataFrame, ticker: str = "") -> plt.Figure:
    """Two-panel: Close price (top) + MACD with histogram (bottom)."""
    if "MACD" not in df.columns:
        raise ValueError("MACD columns missing — run build_features() first.")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})

    ax1.plot(df.index, df["Close"], color="#1565C0", linewidth=1.2)
    ax1.set_ylabel("Price", fontsize=11)
    ax1.set_title(f"{ticker} — Price & MACD", fontsize=13, fontweight="bold")
    ax1.grid(alpha=0.3)

    ax2.plot(df.index, df["MACD"],        color="#1565C0", linewidth=1.2, label="MACD")
    ax2.plot(df.index, df["MACD_Signal"], color="#F57C00", linewidth=1.2, label="Signal")
    hist_colors = ["#4CAF50" if v >= 0 else "#F44336" for v in df["MACD_Hist"]]
    ax2.bar(df.index, df["MACD_Hist"], color=hist_colors, width=0.8, alpha=0.6, label="Histogram")
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_ylabel("MACD", fontsize=11)
    ax2.set_xlabel("Date",  fontsize=11)
    ax2.legend(fontsize=10)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 4. Predictions vs Actual on the test set
# ─────────────────────────────────────────────────────────────────────────────

def plot_predictions_vs_actual(df_test: pd.DataFrame,
                               y_test:  pd.Series,
                               y_pred:  np.ndarray,
                               ticker:  str = "",
                               model_name: str = "") -> plt.Figure:
    """
    Overlay:
      • Actual close price
      • Green dots where model correctly predicted UP
      • Red dots where model correctly predicted DOWN
      • Grey 'X' where model was wrong
    """
    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(df_test.index, df_test["Close"], color="#1565C0",
            linewidth=1.2, label="Close Price", zorder=2)

    correct   = y_test.values == y_pred
    pred_up   = (y_pred == 1) & correct
    pred_down = (y_pred == 0) & correct
    wrong     = ~correct

    idx = df_test.index[:len(y_test)]

    ax.scatter(idx[pred_up],   df_test["Close"].values[:len(y_test)][pred_up],
               color="#4CAF50", s=40, zorder=3, label="Correct UP pred")
    ax.scatter(idx[pred_down], df_test["Close"].values[:len(y_test)][pred_down],
               color="#F44336", s=40, zorder=3, label="Correct DOWN pred")
    ax.scatter(idx[wrong],     df_test["Close"].values[:len(y_test)][wrong],
               color="gray", s=25, marker="x", zorder=3, label="Wrong prediction")

    ax.set_title(f"{ticker} — Predictions vs Actual ({model_name})",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Price", fontsize=11)
    ax.set_xlabel("Date",  fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_collection     import download_stock_data
    from preprocessing       import preprocess
    from feature_engineering import build_features

    df  = build_features(preprocess(download_stock_data("AAPL", period="1y")))
    fig = plot_price_and_mas(df, ticker="AAPL")
    fig.savefig("/tmp/price.png", dpi=100)
    print("[INFO] Price chart saved to /tmp/price.png")
