"""
data_collection.py
==================
Module for collecting historical stock data using yfinance.
yfinance is a free library that pulls data from Yahoo Finance.
"""

import yfinance as yf
import pandas as pd


def download_stock_data(ticker: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    """
    Download historical stock data from Yahoo Finance.

    Parameters:
    -----------
    ticker   : Stock symbol, e.g. "AAPL", "TSLA", "INFY.NS"
    period   : How far back to go. Options: 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max
    interval : Bar size. Options: 1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo, 3mo
               NOTE: intraday data (< 1d) only available for last 60 days.

    Returns:
    --------
    pd.DataFrame with columns: Open, High, Low, Close, Volume, Dividends, Stock Splits
    """
    print(f"[INFO] Downloading {ticker} data | period={period} | interval={interval}")

    stock = yf.Ticker(ticker)
    df = stock.history(period=period, interval=interval)

    if df.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'. Check the symbol and try again.")

    print(f"[INFO] Downloaded {len(df)} rows from {df.index[0].date()} to {df.index[-1].date()}")
    return df


def get_stock_info(ticker: str) -> dict:
    """
    Fetch basic company info for the given ticker.

    Returns a dict with keys like: longName, sector, industry, marketCap, etc.
    """
    stock = yf.Ticker(ticker)
    info = stock.info
    return {
        "Name"       : info.get("longName", ticker),
        "Sector"     : info.get("sector", "N/A"),
        "Industry"   : info.get("industry", "N/A"),
        "Market Cap" : info.get("marketCap", "N/A"),
        "Currency"   : info.get("currency", "USD"),
    }


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = download_stock_data("AAPL", period="1y", interval="1d")
    print(df.tail())
    print(get_stock_info("AAPL"))
