"""
features.py
------------
Builds the feature matrix that XGBoost will learn from.

The core idea: can yesterday's news sentiment predict today's price direction?

We join price data with sentiment data by date, then create features that capture different aspects of the sentiment signal.
"""

import pandas as pd
import numpy as np
import glob
import os

def load_latest_sentiment() -> pd.DataFrame:
    """Loads the most recently generated sentiment CSV."""
    files = glob.glob("data/processed/news_with_sentiment_*.csv")
    if not files:
        raise FileNotFoundError("No sentiment data found. Run run_pipeline.py first.")
    return pd.read_csv(max(files))

def load_latest_prices() -> pd.DataFrame:
    """Loads the most recently generated prices CSV."""
    files = glob.glob("data/raw/prices_*.csv")
    if not files:
        raise FileNotFoundError("No price data found. Run run_pipeline.py first.")
    return pd.read_csv(max(files))

def build_daily_sentiment_features(sentiment_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates article-level sentiment into daily summary features.

    Each row: one day's worth of news, summarized into numbers.

    Why aggregate? XGBoost needs one row per day per ticker.
    We have 50 articles per run, so we summarize them into daily statistics.
    """
    df = sentiment_df.copy()

    # Convert sentiment score to numeric (safety measure)
    df["sent_sentiment_score"] = pd.to_numeric(df["sent_sentiment_score"], errors="coerce")
    df["sent_confidence"] = pd.to_numeric(df["sent_confidence"], errors="coerce")
    df["sent_pos_prob"] = pd.to_numeric(df["sent_pos_prob"], errors="coerce")
    df["sent_neg_prob"] = pd.to_numeric(df["sent_neg_prob"], errors="coerce")

    # Parse date - use today since RSS feeds don't always have clean dates
    df["date"] = pd.Timestamp.today().normalize()

    # Aggregate: one row per date with summary statistics
    daily = df.groupby("date").agg(
        n_articles = ("sent_sentiment_score", "count"),
        avg_sentiment_score = ("sent_sentiment_score", "mean"),
        std_sentiment_score = ("sent_sentiment_score", "std"),
        min_sentiment_score = ("sent_sentiment_score", "min"),
        max_sentiment_score = ("sent_sentiment_score", "max"),
        avg_confidence = ("sent_confidence", "mean"),
        avg_pos_prob = ("sent_pos_prob", "mean"),
        avg_neg_prob = ("sent_neg_prob", "mean"),
        pct_positive = ("sent_overall_sentiment", lambda x: (x == "positive").mean()),
        pct_negative = ("sent_overall_sentiment", lambda x: (x == "negative").mean()),
        pct_neutral = ("sent_overall_sentiment", lambda x: (x == "neutral").mean()),
        n_high_impact = ("sent_market_impact", lambda x: (x == "high").sum()),
    ).reset_index()

    # Derived features
    # sentiment_spread: how polarized is the news? Wide spread = uncertainty
    daily["sentiment_spread"] = daily["max_sentiment_score"] - daily["min_sentiment_score"]

    # sentiment_momentum: is sentiment more positive or negative overall?
    daily["bull_bear_ratio"] = (
        daily["pct_positive"] / (daily["pct_negative"] + 1e-6)
    )
    daily["std_sentiment_score"] = daily["std_sentiment_score"].fillna(0)

    return daily

def build_price_features(prices_df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds technical features to the price data.

    These give XGBoost context about recent price behavior, so it's not relying on sentiment alone.
    """
    df = prices_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values(["ticker", "date"])

    result = []
    for ticker, group in df.groupby("ticker"):
        g = group.copy()

        # Rolling averages - is price above or below recent trend?
        g["ma_5"] = g["close"].rolling(5).mean()
        g["ma_10"] = g["close"].rolling(10).mean()
        g["ma_20"] = g["close"].rolling(20).mean()

        # Price relative to moving averages (normalized)
        g["price_vs_ma5"] = g["close"] / g["ma_5"] - 1
        g["price_vs_ma20"] = g["close"] / g["ma_20"] - 1

        # Volatility: how much has price moved in the last 5 days?
        g["volatility_5d"] = g["daily_return"].rolling(5).std()

        # Volume trend: is volume increasing?
        g["volume_ma5"] = g["volume"].rolling(5).mean()
        g["volume_ratio"] = g["volume"] / g["volume_ma5"]

        # RSI (Relative Strength Index) - classic momentum indicator
        # RSI > 70 = overbought, RSI < 30 = oversold
        delta = g["close"].diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / (loss + 1e-6)
        g["rsi"] = 100 - (100 / (1 + rs))

        result.append(g)

    return pd.concat(result, ignore_index=True)

def build_feature_matrix(sentiment_df: pd.DataFrame,
                         prices_df: pd.DataFrame) -> pd.DataFrame:
    """
    Joins sentiment features with price features into the final feature matrix.

    This is what XGBoost will train on.
    Each row = one ticker on one day.
    Target column = price_direction (1=up, 0=down next day)
    """
    sentiment_feature = build_daily_sentiment_features(sentiment_df)
    price_features = build_price_features(prices_df)

    # Since we only have today's sentiment, we merge to the nearest available date
    # In a real production system with daily runs, this would be a clean date join
    price_features["date"] = pd.to_datetime(price_features["date"])
    sentiment_feature["date"] = pd.to_datetime(sentiment_feature["date"])

    # For the portfolio project: add today's sentiment to all price rows
    # This demonstrates the feature engineering approach even with limited history
    for col in sentiment_feature.columns:
        if col != "date":
            price_features[f"news_{col}"] = sentiment_feature[col].iloc[0]

    # Drop rows without a target (last row per ticker - future unknown)
    df = price_features.dropna(subset=["price_direction"])

    print(f"  ✅ Feature matrix: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"  Target balance: {df["price_direction"].mean():.1%} up days")

    return df

if __name__ == "__main__":
    print("Building feature matrix...")
    sentiment = load_latest_sentiment()
    prices = load_latest_prices()
    features = build_feature_matrix(sentiment, prices)
    os.makedirs("data/processed", exist_ok=True)
    features.to_csv("data/processed/features.csv", index=False)
    print(f"  Saved to data/processed/features.csv")