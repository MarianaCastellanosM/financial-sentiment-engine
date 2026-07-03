"""
retrain.py
-----------
Run this weekly to keep the model updated with fresh market data.
Usage: python retrain.py
"""

from datetime import datetime
from src.ingest import fetch_news, fetch_prices, save_data
from src.preprocess import preprocess_news
from src.sentiment import analyze_batch
from src.embeddings import embed_and_store
from src.model import run_training
import os, joblib, json

LOG_PATH = "models/training_log.json"

def load_log():
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH) as f:
            return json.load(f)
    return []

def save_log(log):
    with open(LOG_PATH, "w") as f:
        json.dump(log, f, indent=2)

if __name__ == "__main__":
    print(f"🔄️ Retraining - {datetime.now().strftime("%Y-%m-%d %H:%M")}\n")

    # 1. Fresh data
    news = fetch_news()
    prices = fetch_prices()
    save_data(news, prices)

    # 2. Sentiment
    news_clean = preprocess_news(news)
    news_with_sentiment = analyze_batch(news_clean.head(200))

    import os, pandas as pd
    os.makedirs("data/processed", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    news_with_sentiment.to_csv(f"data/processed/news_with_sentiment_{ts}.csv", index=False)

    # 3. Embeddings
    embed_and_store(news_with_sentiment)

    # 4. Train and get metrics
    model, accuracy, auc, _ = run_training()

    # 5. Log the run - so you can track improvement over time
    log = load_log()
    log.append({
        "date": datetime.now().strftime("%Y-%m-%d"),
        "accuracy": round(accuracy, 4),
        "auc": round(auc, 4),
        "n_articles": len(news_with_sentiment),
    })
    save_log(log)

    print(f"\n✅ Retrain complete - Accuracy: {accuracy:.1%} | AUC: {auc:.3f}")
    print(f"🗒️ Training history saved to {LOG_PATH}")