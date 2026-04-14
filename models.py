"""
models.py
=========
Train and evaluate multiple classification models.

Models:
  1. Logistic Regression  — simple, interpretable baseline
  2. Random Forest        — ensemble of decision trees; handles non-linearity
  3. Gradient Boosting    — sequential ensemble; often the best performer

Each model is evaluated with:
  - Accuracy
  - Precision, Recall, F1-Score (classification_report)
  - Confusion Matrix
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing   import StandardScaler
from sklearn.metrics         import (accuracy_score, classification_report,
                                     confusion_matrix, ConfusionMatrixDisplay)
from sklearn.pipeline        import Pipeline

from feature_engineering import FEATURE_COLS


# ─────────────────────────────────────────────────────────────────────────────
# Data split
# ─────────────────────────────────────────────────────────────────────────────

def split_data(df: pd.DataFrame,
               feature_cols: list = None,
               test_size: float = 0.2):
    """
    Time-series aware train/test split.
    We do NOT shuffle because future data must never leak into training.

    Returns: X_train, X_test, y_train, y_test
    """
    if feature_cols is None:
        feature_cols = FEATURE_COLS

    # Only use columns that actually exist in df
    available = [c for c in feature_cols if c in df.columns]

    X = df[available]
    y = df["Target"]

    split_idx = int(len(df) * (1 - test_size))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"[INFO] Train: {len(X_train)} rows | Test: {len(X_test)} rows")
    return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────────────────────────────────────
# Model definitions
# ─────────────────────────────────────────────────────────────────────────────

def build_pipelines() -> dict:
    """
    Return a dict of {name: sklearn Pipeline}.
    Each pipeline = StandardScaler + Classifier.
    Scaling is required for Logistic Regression; harmless for tree models.
    """
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1,
            )),
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                random_state=42,
            )),
        ]),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Training & evaluation
# ─────────────────────────────────────────────────────────────────────────────

def train_and_evaluate(X_train, X_test, y_train, y_test, pipelines: dict) -> dict:
    """
    Fit every pipeline, print metrics, return results dict.

    Returns:
    --------
    results : {
        model_name: {
            "pipeline"   : fitted Pipeline,
            "accuracy"   : float,
            "report"     : str  (classification report),
            "cm"         : ndarray (confusion matrix),
            "y_pred"     : ndarray,
            "cv_scores"  : ndarray,
        }
    }
    """
    results = {}

    for name, pipeline in pipelines.items():
        print(f"\n{'='*55}")
        print(f"  Training: {name}")
        print(f"{'='*55}")

        # ── Fit ───────────────────────────────────────────────────────────────
        pipeline.fit(X_train, y_train)

        # ── Predict ───────────────────────────────────────────────────────────
        y_pred = pipeline.predict(X_test)

        # ── Metrics ───────────────────────────────────────────────────────────
        acc    = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, target_names=["DOWN", "UP"])
        cm     = confusion_matrix(y_test, y_pred)

        # 5-fold cross-validation on the training set (stratified to keep class balance)
        cv = StratifiedKFold(n_splits=5, shuffle=False)
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")

        print(f"  Test Accuracy : {acc:.4f}")
        print(f"  CV Accuracy   : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        print(f"\n{report}")

        results[name] = {
            "pipeline" : pipeline,
            "accuracy" : acc,
            "report"   : report,
            "cm"       : cm,
            "y_pred"   : y_pred,
            "cv_scores": cv_scores,
        }

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Feature importance
# ─────────────────────────────────────────────────────────────────────────────

def get_feature_importance(pipeline, feature_cols: list) -> pd.Series:
    """
    Extract feature importances from a fitted tree-based pipeline.
    Returns a sorted Series (highest importance first).
    """
    clf = pipeline.named_steps["clf"]

    if not hasattr(clf, "feature_importances_"):
        # Logistic Regression uses coefficients instead
        coef = np.abs(clf.coef_[0])
        return pd.Series(coef, index=feature_cols).sort_values(ascending=False)

    importances = clf.feature_importances_
    return pd.Series(importances, index=feature_cols).sort_values(ascending=False)


# ─────────────────────────────────────────────────────────────────────────────
# Plot helpers
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrices(results: dict, y_test) -> plt.Figure:
    """Draw side-by-side confusion matrices for all models."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, (name, res) in zip(axes, results.items()):
        disp = ConfusionMatrixDisplay(confusion_matrix=res["cm"],
                                      display_labels=["DOWN", "UP"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"{name}\nAccuracy: {res['accuracy']:.3f}", fontsize=11, fontweight="bold")

    fig.suptitle("Confusion Matrices — Test Set", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig


def plot_feature_importance(pipeline, feature_cols: list, model_name: str) -> plt.Figure:
    """Bar chart of top-15 feature importances."""
    imp = get_feature_importance(pipeline, feature_cols).head(15)

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(imp)))[::-1]
    imp[::-1].plot(kind="barh", ax=ax, color=colors[::-1])

    ax.set_title(f"Feature Importance — {model_name}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance Score")
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    fig.tight_layout()
    return fig


def plot_model_comparison(results: dict) -> plt.Figure:
    """Horizontal bar chart comparing test accuracy across models."""
    names  = list(results.keys())
    scores = [res["accuracy"] for res in results.values()]

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#2196F3", "#4CAF50", "#FF9800"]
    bars = ax.barh(names, scores, color=colors[:len(names)], height=0.45)

    for bar, score in zip(bars, scores):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{score:.4f}", va="center", fontweight="bold")

    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Test Accuracy")
    ax.set_title("Model Comparison — Test Accuracy", fontsize=14, fontweight="bold")
    ax.axvline(0.5, color="red", linestyle="--", linewidth=1, label="Random baseline (0.5)")
    ax.legend()
    fig.tight_layout()
    return fig


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_collection     import download_stock_data
    from preprocessing       import preprocess
    from feature_engineering import build_features

    df   = build_features(preprocess(download_stock_data("AAPL", period="2y")))
    X_train, X_test, y_train, y_test = split_data(df)
    pipes   = build_pipelines()
    results = train_and_evaluate(X_train, X_test, y_train, y_test, pipes)
