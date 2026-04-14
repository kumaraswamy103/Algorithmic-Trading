"""
backtesting.py
==============
Simulate a simple trading strategy driven by model predictions
and compare it against a passive buy-and-hold benchmark.

Strategy logic (long-only):
  • If model predicts UP  (1) → BUY  (hold the stock for one period)
  • If model predicts DOWN (0) → SELL (move to cash; 0% return that period)

We then compute:
  - Cumulative strategy returns
  - Cumulative buy-and-hold returns
  - Key performance metrics: total return, Sharpe ratio, max drawdown
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────────────────────────────────────
# Core backtest
# ─────────────────────────────────────────────────────────────────────────────

def run_backtest(df_test: pd.DataFrame, y_pred: np.ndarray) -> pd.DataFrame:
    """
    Run the trading simulation on the test-set period.

    Parameters:
    -----------
    df_test : Sub-DataFrame corresponding to the test split (must have 'Close').
    y_pred  : Array of model predictions aligned with df_test rows.

    Returns:
    --------
    results_df : DataFrame with columns:
        Close, Daily_Return, Signal, Strategy_Return,
        Cumulative_Strategy, Cumulative_BuyHold
    """
    results = df_test[["Close"]].copy()

    # Actual daily return of the stock
    results["Daily_Return"] = results["Close"].pct_change()

    # Trading signal from model: 1=long, 0=cash
    # We shift predictions by +1 so we trade on the NEXT day's open
    # (avoids look-ahead bias: we get the signal today, act tomorrow)
    results["Signal"] = pd.Series(y_pred, index=results.index).shift(1)

    # Strategy return = signal × actual return
    #   If signal=1 (long) and stock goes up → positive return ✓
    #   If signal=0 (cash)                  → 0 return (sitting out)
    results["Strategy_Return"] = results["Signal"] * results["Daily_Return"]

    # Drop the first NaN row created by pct_change and the shift
    results.dropna(inplace=True)

    # Cumulative returns (start at 1.0 = $1 invested)
    results["Cumulative_Strategy"] = (1 + results["Strategy_Return"]).cumprod()
    results["Cumulative_BuyHold"]  = (1 + results["Daily_Return"]).cumprod()

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Performance metrics
# ─────────────────────────────────────────────────────────────────────────────

def _sharpe(returns: pd.Series, periods_per_year: int = 252) -> float:
    """
    Sharpe Ratio = (annualised mean return) / (annualised volatility).
    A Sharpe > 1 is generally considered good.
    """
    if returns.std() == 0:
        return 0.0
    return (returns.mean() / returns.std()) * np.sqrt(periods_per_year)


def _max_drawdown(cum_returns: pd.Series) -> float:
    """
    Maximum Drawdown = largest peak-to-trough decline.
    Expressed as a negative percentage, e.g. -0.25 means −25%.
    """
    rolling_peak = cum_returns.cummax()
    drawdown     = (cum_returns - rolling_peak) / rolling_peak
    return drawdown.min()


def compute_metrics(results: pd.DataFrame) -> dict:
    """
    Return a dict of key performance indicators for both strategy and buy-and-hold.
    """
    strat_ret = results["Strategy_Return"]
    bh_ret    = results["Daily_Return"]

    metrics = {
        # Total return: how much $1 grew to
        "Strategy Total Return"  : results["Cumulative_Strategy"].iloc[-1] - 1,
        "Buy-Hold Total Return"  : results["Cumulative_BuyHold"].iloc[-1]  - 1,

        # Daily volatility
        "Strategy Volatility"    : strat_ret.std() * np.sqrt(252),
        "Buy-Hold Volatility"    : bh_ret.std()    * np.sqrt(252),

        # Risk-adjusted return
        "Strategy Sharpe"        : _sharpe(strat_ret),
        "Buy-Hold Sharpe"        : _sharpe(bh_ret),

        # Worst drawdown
        "Strategy Max Drawdown"  : _max_drawdown(results["Cumulative_Strategy"]),
        "Buy-Hold Max Drawdown"  : _max_drawdown(results["Cumulative_BuyHold"]),

        # Win rate: % of trades that were profitable
        "Win Rate"               : (results["Strategy_Return"] > 0).mean(),

        # Number of days in the market vs total
        "Days in Market"         : int(results["Signal"].sum()),
        "Total Days"             : len(results),
    }
    return metrics


def print_metrics(metrics: dict):
    """Pretty-print the metrics table."""
    print("\n" + "=" * 50)
    print("  BACKTEST PERFORMANCE SUMMARY")
    print("=" * 50)
    pct_keys = {"Strategy Total Return", "Buy-Hold Total Return",
                "Strategy Volatility", "Buy-Hold Volatility",
                "Strategy Max Drawdown", "Buy-Hold Max Drawdown", "Win Rate"}
    for key, val in metrics.items():
        if key in pct_keys:
            print(f"  {key:<28} {val:>8.2%}")
        elif isinstance(val, float):
            print(f"  {key:<28} {val:>8.4f}")
        else:
            print(f"  {key:<28} {val:>8}")
    print("=" * 50)


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation
# ─────────────────────────────────────────────────────────────────────────────

def plot_backtest(results: pd.DataFrame, ticker: str = "", model_name: str = "") -> plt.Figure:
    """
    Two-panel figure:
      Top   : Cumulative returns — strategy vs buy-and-hold
      Bottom: Daily trading signal (shaded regions = in market)
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8),
                                   gridspec_kw={"height_ratios": [3, 1]},
                                   sharex=True)

    # ── Cumulative return curves ───────────────────────────────────────────────
    ax1.plot(results.index, results["Cumulative_Strategy"],
             color="#2196F3", linewidth=2, label=f"Strategy ({model_name})")
    ax1.plot(results.index, results["Cumulative_BuyHold"],
             color="#FF9800", linewidth=2, linestyle="--", label="Buy & Hold")
    ax1.axhline(1.0, color="gray", linestyle=":", linewidth=1)
    ax1.fill_between(results.index,
                     results["Cumulative_Strategy"],
                     results["Cumulative_BuyHold"],
                     where=results["Cumulative_Strategy"] >= results["Cumulative_BuyHold"],
                     alpha=0.15, color="#4CAF50", label="Strategy outperforms")
    ax1.fill_between(results.index,
                     results["Cumulative_Strategy"],
                     results["Cumulative_BuyHold"],
                     where=results["Cumulative_Strategy"] < results["Cumulative_BuyHold"],
                     alpha=0.15, color="#F44336", label="Strategy underperforms")
    ax1.set_ylabel("Cumulative Return ($1 = starting capital)", fontsize=11)
    ax1.set_title(f"Backtesting: Strategy vs Buy & Hold — {ticker}", fontsize=14, fontweight="bold")
    ax1.legend(fontsize=10)
    ax1.grid(axis="y", alpha=0.4)

    # ── Trading signal ────────────────────────────────────────────────────────
    ax2.fill_between(results.index, results["Signal"].fillna(0),
                     step="mid", alpha=0.6, color="#2196F3")
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["Cash", "Long"])
    ax2.set_ylabel("Position", fontsize=10)
    ax2.set_xlabel("Date", fontsize=11)

    fig.tight_layout()
    return fig


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_collection     import download_stock_data
    from preprocessing       import preprocess
    from feature_engineering import build_features
    from models              import split_data, build_pipelines, train_and_evaluate

    df   = build_features(preprocess(download_stock_data("AAPL", period="2y")))
    X_tr, X_te, y_tr, y_te = split_data(df)

    pipes   = build_pipelines()
    results_m = train_and_evaluate(X_tr, X_te, y_tr, y_te, pipes)

    best_name = max(results_m, key=lambda k: results_m[k]["accuracy"])
    y_pred    = results_m[best_name]["y_pred"]
    df_test   = df.iloc[-len(y_te):]

    bt      = run_backtest(df_test, y_pred)
    metrics = compute_metrics(bt)
    print_metrics(metrics)
