"""
model.py
---------
Trains an XGBoost classifier to predict next-day stock price direction using sentiment features + technical price indicators.

Inlcudes:
- Train/test split (time-based, not random - critical for financial data)
- Hyperparameter tuning with cross-validation
- SHAP values for explainability
- Evaluation metrics + visualizations saved to reports/
"""

import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
from xgboost import XGBClassifier
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay, roc_auc_score
)
import shap
from src.features import build_feature_matrix, load_latest_sentiment, load_latest_prices


# ───────────────────────────────────────────────────
#          FEATURE COLUMNS USED FOR TRAINING      
# ───────────────────────────────────────────────────

# These are the columns XGBoost will learn from
# We explicitly list them to avoid accidentally using leaky features
# (e.g. next_day_return would be cheating - that's the feature)
FEATURE_COLS = [
    # Price-based technical features
    "daily_return", "volatility_5d", "rsi",
    "price_vs_ma5", "price_vs_ma20", "volume_ratio"
    # Sentiment features from FinBERT
    "news_avg_sentiment_score", "news_std_sentiment_score",
    "news_avg_confidence", "news_avg_pos_prob", "news_avg_neg_prob",
    "news_pct_positive", "news_pct_negative",
    "news_sentiment_spread", "news_bull_bear_ratio",
    "news_n_high_impact",
]

TARGET_COL = "price_direction"

def prepare_data(features_df: pd.DataFrame):
    """
    Splits the feature matrix into train and test sets.

    IMPORTANT: We use a TIME-BASED split, not random.
    In financial ML, randomly shuffling data causes 'look-ahead bias' - the model would train on future data and appear to predict perfectly. 
    Instead, we train on older data and test on the most recent 30%.
    """
    df = features_df.copy()

    # Keep only rows with all required features
    available_cols = [c for c in FEATURE_COLS if c in df.columns]
    df = df.dropna(subset=available_cols + [TARGET_COL])

    # Sort by date - critical for time-based split
    df = df.sort_values("date")

    X = df[available_cols]
    y = df[TARGET_COL].astype(int)

    # 70% train, 30% test - the most recen data is the test set
    split_idx = int(len(df) * 0.70)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"  Training set: {len(X_train)} rows ({y_train.mean():.1%} up days)")
    print(f"  Test set:     {len(X_test)} rows ({y_test.mean():.1%} up days)")

    return X_train, X_test, y_train, y_test, df.iloc[split_idx:]["date"].values

def train_model(X_train, y_train):
    """
    Trains XGBoost with time-series cross-validation.

    XGBoost works well for tabular financial data because:
    - Handles missing values natively
    - Robust to outliers (common in financial data)
    - Naturally captures non-linear relationships
    - Fast to train and tune
    
    Uses scale_pos_weight to handle class imbalance between train/test periods
    """
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    scale = n_neg / n_pos # Tells XGBoost how much to weight the minority class

    model = XGBClassifier(
        n_estimators=300,       # Number of trees
        max_depth=3,            # Shallow trees = less overfitting
        learning_rate=0.03,     # Small steps = more robuts
        subsample=0.7,          
        colsample_bytree=0.7,   
        min_child_weight=5,
        scale_pos_weight=scale,
        eval_metric="logloss",
        random_state=42,
    )

    # Time-series cross validation: 5 folds, each fold moves forward in time
    # This simulates how the model would perform in real-world deployment
    tscv = TimeSeriesSplit(n_splits=5)
    scores = cross_val_score(model, X_train, y_train, cv=tscv, scoring="accuracy")

    print(f"  CV Accuracy: {scores.mean():.3f} ± {scores.std():.3f}")
    print(f"  Per-fold: {[f'{s:.3f}' for s in scores]}")

    model.fit(X_train, y_train)

    return model

def evaluate_model(model, X_test, y_test, test_dates, features_cols):
    """
    Evaluates the model and generates all visualizations saved to reports/.
    """
    os.makedirs("reports", exist_ok=True)

    y_pred      = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    auc      = roc_auc_score(y_test, y_pred_prob)

    print(f"\n  ── Test Set Results ──────────────────────")
    print(f"  Accuracy: {accuracy:.3f}  ({accuracy:.1%})")
    print(f"  AUC-ROC:  {auc:.3f}")
    print(f"\n Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Down", "Up"]))

    # ── Plot 1: Confusion Matrix ─────────────────────────────────────────────── 
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["Down ↓", "Up ↑"]).plot(ax=ax, cmap="Blues")
    ax.set_title(f"Confusion Matrix (Accuracy: {accuracy:.1%})")
    plt.tight_layout()
    plt.savefig("reports/confusion_matrix.png", dpi=150)
    plt.close()
    print("  📊 Saved: reports/confusion_matrix.png")

    # ── Plot 2: Features Importance ─────────────────────────────────────────────── 
    importance = pd.Series(model.feature_importances_, index=features_cols)
    importance = importance.sort_values(ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(8, 6))
    importance.plot(kind="barh", ax=ax, color="#1f77b4")
    ax.set_title("Top 15 Most Important Features")
    ax.set_xlabel("Feature Importance Score")
    plt.tight_layout()
    plt.savefig("reports/feature_importance.png", dpi=150)
    plt.close()
    print("  📊 Saved: reports/feature_importance.png")

    # ── Plot 3: SHAP Values ─────────────────────────────────────────────── 
    # SHAP explains WHY the model made each prediction
    # This is the most impressive visualization for a portfolio project
    try:
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_test)

        fig, ax = plt.subplots(figsize=(10, 7))
        shap.summary_plot(
            shap_vals, X_test,
            plot_type="bar",
            show=False,
            max_display=12,
        )
        plt.title("SHAP Feature Importance - Impact on Model Output")
        plt.tight_layout()
        plt.savefig("reports/shap_summary.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("  📊 Saved: reports/shap_summary.png")
    except Exception as e:
        print(f"  ⚠️ SHAP plot skipped: {e}")

    # ── Plot 4: Predictions over time ─────────────────────────────────────────────── 
    pred_df = pd.DataFrame({
        "date":       test_dates,
        "actual":     y_test.values,
        "predicted":  y_pred,
        "confidence": y_pred_prob,
    })
    pred_df.to_csv("reports/predictions.csv", index=False)
    print(f"  📊 Saved: reports/predictions.csv")

    return accuracy, auc, pred_df

def run_training():
    """Full training pipeline: load data → build feature → train → evaluate → save."""
    print("\n[FEATURE ENGINEERING]")
    sentiment = load_latest_sentiment()
    prices    = load_latest_prices()
    features  = build_feature_matrix(sentiment, prices)

    print("\n[DATA SPLIT]")
    X_train, X_test, y_train, y_test, test_dates = prepare_data(features)

    available_cols = [c for c in FEATURE_COLS if c in features.columns]

    print("\n[TRAINING XGBoost]")
    model = train_model(X_train[available_cols], y_train)

    print("\n[EVALUATION]")
    accuracy, auc, pred_df = evaluate_model(
        model, X_test[available_cols], y_test, test_dates, available_cols
    )

    print("\n[SAVING MODEL]")
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/xgboost_sentiment.joblib")
    print(f"  💾 Saved: models/xgboost_sentiment.joblib")

    return model, accuracy, auc, pred_df

if __name__ == "__main__":
    model, accuracy, auc, pred_df = run_training()
    print(f"\n✅ Training complete!")
    print(f"  Final accuracy: {accuracy:.1%}")
    print(f"  AUC-ROC:        {auc:.3f}")