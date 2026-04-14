"""
time_analysis.py
================
Analyse WHEN a stock is most likely to move UP or DOWN.

We group predictions (or actual labels) by:
  - Day of week  (Monday=0 … Friday=4)
  - Month        (1=Jan … 12=Dec)
  - Quarter      (1 … 4)

Then we visualise the UP probability for each bucket.
This helps traders understand seasonal / calendar patterns.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns


DAY_NAMES   = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]


# ─────────────────────────────────────────────────────────────────────────────
# Core analysis
# ─────────────────────────────────────────────────────────────────────────────

def time_based_analysis(df: pd.DataFrame, target_col: str = "Target") -> dict:
    """
    Compute UP probability grouped by DayOfWeek, Month, and Quarter.

    Parameters:
    -----------
    df         : DataFrame with DatetimeIndex and a binary target column
    target_col : Name of the column with 1=UP, 0=DOWN labels

    Returns:
    --------
    dict with keys: "by_day", "by_month", "by_quarter"
    Each value is a DataFrame with columns: [group_label, UP_prob, count]
    """

    def _group_stats(series_group):
        return pd.DataFrame({
            "UP_Prob": series_group.mean(),
            "Count"  : series_group.count(),
        })

    by_day     = _group_stats(df.groupby(df.index.dayofweek)[target_col])
    by_month   = _group_stats(df.groupby(df.index.month   )[target_col])
    by_quarter = _group_stats(df.groupby(df.index.quarter )[target_col])

    # Rename indices for readability
    by_day.index     = [DAY_NAMES[i]   for i in by_day.index]
    by_month.index   = [MONTH_NAMES[i-1] for i in by_month.index]
    by_quarter.index = [f"Q{i}"        for i in by_quarter.index]

    return {"by_day": by_day, "by_month": by_month, "by_quarter": by_quarter}


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation helpers
# ─────────────────────────────────────────────────────────────────────────────

def _bar_chart(ax, data: pd.Series, title: str, xlabel: str):
    """Draw a colour-coded bar chart on the given axes."""
    colors = ["#4CAF50" if v >= 0.5 else "#F44336" for v in data.values]
    bars = ax.bar(data.index, data.values, color=colors, width=0.6, edgecolor="white")
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1.2, label="50% baseline")
    ax.set_ylim(0, 1)
    ax.set_ylabel("P(UP)", fontsize=11)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)

    for bar, val in zip(bars, data.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01,
                f"{val:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")


def plot_time_analysis(analysis: dict, ticker: str = "") -> plt.Figure:
    """
    Three-panel figure:
      [0] UP probability by day of week
      [1] UP probability by month
      [2] UP probability by quarter
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Time-Based UP Probability {'— ' + ticker if ticker else ''}",
                 fontsize=15, fontweight="bold", y=1.02)

    _bar_chart(axes[0], analysis["by_day"]["UP_Prob"],
               "By Day of Week", "Day")
    _bar_chart(axes[1], analysis["by_month"]["UP_Prob"],
               "By Month", "Month")
    _bar_chart(axes[2], analysis["by_quarter"]["UP_Prob"],
               "By Quarter", "Quarter")

    fig.tight_layout()
    return fig


def plot_heatmap(df: pd.DataFrame, target_col: str = "Target", ticker: str = "") -> plt.Figure:
    """
    Heatmap of UP probability: Day-of-Week (rows) × Month (columns).
    Each cell = fraction of trading days in that (day, month) bucket where price went UP.
    """
    pivot = df.groupby([df.index.dayofweek, df.index.month])[target_col].mean().unstack()

    # Rename axes
    pivot.index   = [DAY_NAMES[i]   for i in pivot.index]
    pivot.columns = [MONTH_NAMES[i-1] for i in pivot.columns]

    fig, ax = plt.subplots(figsize=(14, 5))
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "rg", ["#F44336", "#FFEB3B", "#4CAF50"], N=256
    )
    sns.heatmap(
        pivot, ax=ax, cmap=cmap, annot=True, fmt=".2f",
        linewidths=0.5, linecolor="white",
        vmin=0, vmax=1,
        cbar_kws={"label": "P(UP)", "shrink": 0.8},
    )
    ax.set_title(f"UP Probability Heatmap (Day × Month) {'— ' + ticker if ticker else ''}",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Month", fontsize=11)
    ax.set_ylabel("Day of Week", fontsize=11)
    fig.tight_layout()
    return fig


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_collection     import download_stock_data
    from preprocessing       import preprocess
    from feature_engineering import build_features

    df  = build_features(preprocess(download_stock_data("AAPL", period="5y")))
    ana = time_based_analysis(df)
    print(ana["by_day"])
    print(ana["by_month"])
