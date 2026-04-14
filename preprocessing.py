"""
preprocessing.py
================
Clean and prepare raw stock data for feature engineering.
Steps:
  1. Drop rows with missing values
  2. Ensure the index is a proper DatetimeIndex
  3. Sort data oldest → newest (chronological order)
  4. Keep only the essential OHLCV columns
"""

import pandas as pd


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean raw yfinance DataFrame.

    Parameters:
    -----------
    df : Raw DataFrame returned by data_collection.download_stock_data()

    Returns:
    --------
    Cleaned DataFrame with DatetimeIndex sorted chronologically.
    """

    # ── Step 1: Work on a copy so we never mutate the original ────────────────
    df = df.copy()

    # ── Step 2: Keep only the OHLCV columns we care about ────────────────────
    keep_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[keep_cols]

    # ── Step 3: Convert index to timezone-naive DatetimeIndex ─────────────────
    #    yfinance sometimes returns a tz-aware index; we strip timezone info
    #    so all downstream operations work consistently.
    if hasattr(df.index, "tz") and df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index = pd.to_datetime(df.index)
    df.index.name = "Date"

    # ── Step 4: Sort oldest → newest ──────────────────────────────────────────
    df.sort_index(inplace=True)

    # ── Step 5: Drop rows where ALL OHLCV values are NaN ─────────────────────
    df.dropna(how="all", inplace=True)

    # ── Step 6: Forward-fill small gaps (e.g. a single missing day) ───────────
    #    then drop any remaining NaNs at the start of the series.
    df.ffill(inplace=True)
    df.dropna(inplace=True)

    print(f"[INFO] After preprocessing: {len(df)} rows | "
          f"{df.index[0].date()} → {df.index[-1].date()}")
    return df


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_collection import download_stock_data
    raw = download_stock_data("AAPL", period="1y")
    clean = preprocess(raw)
    print(clean.head())
    print(clean.dtypes)
