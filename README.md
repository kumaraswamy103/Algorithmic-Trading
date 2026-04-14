# 📈 Algorithmic Trading using Time-Based Stock Prediction

A complete, beginner-friendly machine learning project that predicts whether a stock price will go **UP** or **DOWN**, and identifies the calendar patterns (day, month, quarter) when moves are most likely to occur.

---

## Project Structure

```
algo_trading/
│
├── app.py                  ← Streamlit web app (main entry point)
├── data_collection.py      ← Download stock data with yfinance
├── preprocessing.py        ← Clean and sort raw data
├── feature_engineering.py  ← Build features: returns, MAs, RSI, MACD, time features
├── models.py               ← Train + evaluate Logistic Regression, Random Forest, GBM
├── backtesting.py          ← Simulate trading strategy, compare vs Buy & Hold
├── time_analysis.py        ← Analyse calendar patterns in stock movement
├── visualization.py        ← Price charts, RSI, MACD, predictions vs actual
├── lstm_model.py           ← (Optional) LSTM deep learning model
└── requirements.txt        ← Python dependencies
```

---

## Quick Start

### 1. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate          # macOS / Linux
venv\Scripts\activate             # Windows
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit app
```bash
streamlit run app.py
```

Open your browser at http://localhost:8501

---

## Features

| Category | Details |
|---|---|
| **Data** | Downloads OHLCV data from Yahoo Finance for any global ticker |
| **Features** | Daily returns, MA10/MA50, Volatility, RSI-14, MACD, time features |
| **Models** | Logistic Regression, Random Forest, Gradient Boosting |
| **Evaluation** | Accuracy, Precision, Recall, F1, Confusion Matrix, Cross-Validation |
| **Backtesting** | Cumulative returns, Sharpe ratio, Max drawdown, Win rate |
| **Time Analysis** | UP probability by day, month, quarter + heatmap |
| **Deep Learning** | LSTM (optional, requires TensorFlow) |
| **Deployment** | Streamlit web app with interactive charts |

---

## Usage Tips

- **Indian stocks:** append `.NS` — e.g. `INFY.NS`, `RELIANCE.NS`, `TCS.NS`
- **US stocks:** just the ticker — e.g. `AAPL`, `TSLA`, `NVDA`
- Use `2y` or `3y` period with `1d` interval for the best model accuracy
- Intraday data (1h, 30m) is only available for the last 60 days

---

## Disclaimer

This project is for **educational purposes only** and does not constitute financial advice.
Never invest money based solely on algorithmic signals.
