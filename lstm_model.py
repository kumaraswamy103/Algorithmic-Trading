"""
lstm_model.py
=============
(Advanced / Optional) LSTM deep learning model for stock prediction.

LSTM = Long Short-Term Memory — a type of Recurrent Neural Network (RNN).
Unlike traditional ML models that treat each row independently,
LSTM processes sequences — it "remembers" patterns across many time steps.

Architecture used here:
  Input → LSTM(64) → Dropout(0.2) → LSTM(32) → Dropout(0.2) → Dense(1, sigmoid)

Requirements:
  pip install tensorflow  (or 'pip install tensorflow-cpu' for CPU-only)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

from feature_engineering import FEATURE_COLS


SEQUENCE_LEN = 20   # Look back 20 time steps to predict the next move


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _check_tensorflow():
    """Raise a helpful error if TensorFlow is not installed."""
    try:
        import tensorflow as tf
        return tf
    except ImportError:
        raise ImportError(
            "TensorFlow is not installed.\n"
            "Install it with:  pip install tensorflow\n"
            "Or CPU-only:      pip install tensorflow-cpu"
        )


def _build_sequences(X: np.ndarray, y: np.ndarray, seq_len: int):
    """
    Convert a 2D feature array into 3D sequences for LSTM.

    Each sample = last `seq_len` rows of features → predict label at position seq_len.

    Shape: (n_samples, seq_len, n_features)
    """
    Xs, ys = [], []
    for i in range(seq_len, len(X)):
        Xs.append(X[i - seq_len: i])   # window of seq_len rows
        ys.append(y[i])                 # label to predict
    return np.array(Xs), np.array(ys)


# ─────────────────────────────────────────────────────────────────────────────
# Main class
# ─────────────────────────────────────────────────────────────────────────────

class LSTMModel:
    """Wrapper around a Keras LSTM model, mirroring the sklearn pipeline API."""

    def __init__(self, seq_len: int = SEQUENCE_LEN, epochs: int = 30, batch_size: int = 32):
        self.seq_len    = seq_len
        self.epochs     = epochs
        self.batch_size = batch_size
        self.scaler     = StandardScaler()
        self.model      = None
        self.history_   = None
        self.feature_cols = None

    # ── Build Keras model ─────────────────────────────────────────────────────
    def _build(self, n_features: int):
        tf = _check_tensorflow()
        from tensorflow.keras.models import Sequential                  # noqa
        from tensorflow.keras.layers import LSTM, Dense, Dropout        # noqa
        from tensorflow.keras.optimizers import Adam                     # noqa

        model = Sequential([
            LSTM(64, input_shape=(self.seq_len, n_features), return_sequences=True),
            Dropout(0.2),
            LSTM(32, return_sequences=False),
            Dropout(0.2),
            Dense(1, activation="sigmoid"),   # output: probability of UP
        ])
        model.compile(optimizer=Adam(learning_rate=1e-3),
                      loss="binary_crossentropy",
                      metrics=["accuracy"])
        model.summary()
        return model

    # ── Fit ───────────────────────────────────────────────────────────────────
    def fit(self, df: pd.DataFrame, feature_cols: list = None):
        """
        Train the LSTM on the given DataFrame.
        Uses the first 80% for training, 20% for validation.
        """
        tf = _check_tensorflow()

        if feature_cols is None:
            feature_cols = [c for c in FEATURE_COLS if c in df.columns]
        self.feature_cols = feature_cols

        # Scale features
        X_raw = df[feature_cols].values
        y_raw = df["Target"].values

        X_scaled = self.scaler.fit_transform(X_raw)

        # Build sequences
        X_seq, y_seq = _build_sequences(X_scaled, y_raw, self.seq_len)

        # Train / validation split (no shuffle — time series!)
        split = int(len(X_seq) * 0.8)
        X_tr, X_val = X_seq[:split], X_seq[split:]
        y_tr, y_val = y_seq[:split], y_seq[split:]

        print(f"[LSTM] Training on {len(X_tr)} sequences, validating on {len(X_val)}")

        self.model = self._build(len(feature_cols))

        # Early stopping to prevent overfitting
        from tensorflow.keras.callbacks import EarlyStopping               # noqa
        es = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

        self.history_ = self.model.fit(
            X_tr, y_tr,
            validation_data=(X_val, y_val),
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=[es],
            verbose=1,
        )
        return self

    # ── Predict ───────────────────────────────────────────────────────────────
    def predict(self, df_test: pd.DataFrame) -> np.ndarray:
        """Return binary predictions (0 or 1) for the test DataFrame."""
        X_raw    = df_test[self.feature_cols].values
        X_scaled = self.scaler.transform(X_raw)
        X_seq, _ = _build_sequences(X_scaled, np.zeros(len(X_raw)), self.seq_len)
        proba    = self.model.predict(X_seq, verbose=0).flatten()
        return (proba >= 0.5).astype(int)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    def evaluate(self, df_test: pd.DataFrame) -> dict:
        """Print and return evaluation metrics on a test DataFrame."""
        y_true = df_test["Target"].values[self.seq_len:]
        y_pred = self.predict(df_test)

        acc    = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, target_names=["DOWN", "UP"])
        print(f"\n[LSTM] Test Accuracy: {acc:.4f}")
        print(report)
        return {"accuracy": acc, "report": report, "y_pred": y_pred, "y_true": y_true}

    # ── Training curve ────────────────────────────────────────────────────────
    def plot_training(self) -> plt.Figure:
        """Plot train vs validation loss and accuracy over epochs."""
        if self.history_ is None:
            raise RuntimeError("Call .fit() before .plot_training()")

        hist = self.history_.history
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))

        ax1.plot(hist["loss"],     label="Train Loss",     color="#1565C0")
        ax1.plot(hist["val_loss"], label="Val Loss",       color="#F57C00", linestyle="--")
        ax1.set_title("Loss", fontweight="bold")
        ax1.set_xlabel("Epoch"); ax1.legend(); ax1.grid(alpha=0.3)

        ax2.plot(hist["accuracy"],     label="Train Acc",  color="#1565C0")
        ax2.plot(hist["val_accuracy"], label="Val Acc",    color="#F57C00", linestyle="--")
        ax2.set_title("Accuracy", fontweight="bold")
        ax2.set_xlabel("Epoch"); ax2.legend(); ax2.grid(alpha=0.3)

        fig.suptitle("LSTM Training History", fontsize=14, fontweight="bold")
        fig.tight_layout()
        return fig


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_collection     import download_stock_data
    from preprocessing       import preprocess
    from feature_engineering import build_features

    df   = build_features(preprocess(download_stock_data("AAPL", period="3y")))
    lstm = LSTMModel(seq_len=20, epochs=20, batch_size=32)
    lstm.fit(df)

    split  = int(len(df) * 0.8)
    df_te  = df.iloc[split:]
    result = lstm.evaluate(df_te)
    print(result["accuracy"])
