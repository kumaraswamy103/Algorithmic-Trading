"""
feature_engineering.py
=======================
Build all model features from the cleaned OHLCV DataFrame.

Features created:
  Price-based  : Daily_Return, MA10, MA50, Volatility_10
  Momentum     : RSI_14, MACD, MACD_Signal, MACD_Hist
  Time-based   : Hour, DayOfWeek, Month, Quarter
  Target       : Target (1 = next close UP, 0 = DOWN)
"""

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Helper: RSI
# ─────────────────────────────────────────────────────────────────────────────

def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """
    Relative Strength Index (RSI).
    RSI measures how overbought or oversold a stock is on a 0-100 scale.
      > 70  → overbought (price may fall soon)
      < 30  → oversold  (price may rise soon)
    """
    delta = series.diff()                       # daily price change
    gain  = delta.clip(lower=0)                 # keep only positive moves
    loss  = (-delta).clip(lower=0)              # keep only negative moves (as positive numbers)

    # Exponential moving average of gains and losses
    avg_gain = gain.ewm(span=period, adjust=False).mean()
    avg_loss = loss.ewm(span=period, adjust=False).mean()

    rs  = avg_gain / (avg_loss + 1e-10)         # relative strength; tiny epsilon avoids /0
    rsi = 100 - (100 / (1 + rs))
    return rsi


# ─────────────────────────────────────────────────────────────────────────────
# Helper: MACD
# ─────────────────────────────────────────────────────────────────────────────

def _macd(series: pd.Series,
          fast: int = 12,
          slow: int = 26,
          signal: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Moving Average Convergence Divergence (MACD).
    MACD shows the relationship between two exponential moving averages.
      MACD Line   = EMA(12) − EMA(26)
      Signal Line = EMA(9)  of MACD Line
      Histogram   = MACD − Signal  (positive → bullish momentum)
    """
    ema_fast   = series.ewm(span=fast,   adjust=False).mean()
    ema_slow   = series.ewm(span=slow,   adjust=False).mean()
    macd_line  = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram  = macd_line - signal_line
    return macd_line, signal_line, histogram


# ─────────────────────────────────────────────────────────────────────────────
# Main function
# ─────────────────────────────────────────────────────────────────────────────

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add all features and the target column to the cleaned DataFrame.

    Parameters:
    -----------
    df : Output of preprocessing.preprocess() — must have a DatetimeIndex
         and columns: Open, High, Low, Close, Volume

    Returns:
    --------
    DataFrame with original OHLCV + all features + Target.
    Rows with NaN (from rolling windows) are dropped automatically.
    """
    df = df.copy()

    # ── 1. Price-based features ───────────────────────────────────────────────

    # Daily return: how much the stock moved today (in %)
    df["Daily_Return"] = df["Close"].pct_change() * 100

    # Moving averages: smooth out noise and show the trend
    df["MA10"]  = df["Close"].rolling(window=10).mean()   # short-term trend
    df["MA50"]  = df["Close"].rolling(window=50).mean()   # long-term trend

    # Volatility: rolling standard deviation of daily returns over 10 days
    # High volatility → big, unpredictable swings
    df["Volatility_10"] = df["Daily_Return"].rolling(window=10).std()

    # Price relative to its own moving averages (normalised signal)
    df["Price_to_MA10"] = df["Close"] / df["MA10"] - 1
    df["Price_to_MA50"] = df["Close"] / df["MA50"] - 1

    # High-Low spread as % of Close → intraday range indicator
    df["HL_Pct"]  = (df["High"] - df["Low"]) / df["Close"] * 100

    # Volume change vs previous day (surge in volume often precedes moves)
    df["Volume_Change"] = df["Volume"].pct_change() * 100

    # ── 2. Momentum indicators ────────────────────────────────────────────────

    df["RSI_14"] = _rsi(df["Close"], period=14)

    macd, macd_sig, macd_hist = _macd(df["Close"])
    df["MACD"]        = macd
    df["MACD_Signal"] = macd_sig
    df["MACD_Hist"]   = macd_hist

    # ── 3. Time-based features ────────────────────────────────────────────────
    #    These capture calendar seasonality.
    #    For daily data Hour will always be 0; it becomes useful with intraday data.

    df["Hour"]      = df.index.hour
    df["DayOfWeek"] = df.index.dayofweek   # 0=Monday … 4=Friday
    df["Month"]     = df.index.month
    df["Quarter"]   = df.index.quarter

    # ── 4. Target variable ────────────────────────────────────────────────────
    #    We shift Close by -1 to get the NEXT day's closing price.
    #    If next close > today's close → 1 (UP), else → 0 (DOWN)

    df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

    # ── 5. Drop NaN rows created by rolling windows and the last shifted row ──
    df.dropna(inplace=True)

    feature_cols = [c for c in df.columns if c not in ["Open","High","Low","Close","Volume","Target"]]
    print(f"[INFO] Features built: {feature_cols}")
    print(f"[INFO] Dataset shape after feature engineering: {df.shape}")
    print(f"[INFO] Target distribution:\n{df['Target'].value_counts()}")

    return df


# Expose which columns are MODEL FEATURES (used by models.py)
FEATURE_COLS = [
    "Daily_Return", "MA10", "MA50", "Volatility_10",
    "Price_to_MA10", "Price_to_MA50", "HL_Pct", "Volume_Change",
    "RSI_14", "MACD", "MACD_Signal", "MACD_Hist",
    "Hour", "DayOfWeek", "Month", "Quarter",
]


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_collection import download_stock_data
    from preprocessing   import preprocess

    raw   = download_stock_data("AAPL", period="2y")
    clean = preprocess(raw)
    feat  = build_features(clean)
    print(feat[["Close", "RSI_14", "MACD", "Target"]].tail(10))
