"""
run_pipeline.py
----------------
Master script that runs the entire pipeline end-to-end.
Run this first before launching the dashboard.

Usage: python run_pipeline.py
"""

import os
import sys
import pandas as pd
from datetime import datetime

print("=" * 60)
print("  FINANCIAL SENTIMENT INTELLIGENCE ENGINE")
print("  Full Pipeline Run")
print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 60)


# ───────────────────────────────────────────────────
#                  STEP 1: INGEST      
# ───────────────────────────────────────────────────

print("\n[1/4] DATA INGESTION")
from src.ingest import fetch_news, fetch_prices, save_data

news = fetch_news()
prices = fetch_prices()
save_data(news, prices)


# ───────────────────────────────────────────────────
#                 SETP 2: PREPROCESS      
# ───────────────────────────────────────────────────

print("\n[2/4] PREPROCESSING")
from src.preprocess import preprocess_news

news_clean = preprocess_news(news)


# ───────────────────────────────────────────────────
#                 SETP 3: SENTIMENT ANALYSIS      
# ───────────────────────────────────────────────────

print("\n[3/4] SENTIMENT ANALYSIS (this takes a few minutes)")
from src.sentiment import analyze_batch

# Analyze first 50 articles to save API credits during development
# Remove the [:50] slice for the full run before publishing
news_with_sentiment = analyze_batch(news_clean.head(200))

os.makedirs("data/processed", exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M")
out_path = f"data/processed/news_with_sentiment_{timestamp}.csv"
news_with_sentiment.to_csv(out_path, index=False)
print(f"  📁 Saved to: {out_path}")


# ───────────────────────────────────────────────────
#           SETP 4: EMBED + STORE IN CHROMADB      
# ───────────────────────────────────────────────────

print("\n[4/4] EMBEDDINGS + VECTOR STORAGE")
from src.embeddings import embed_and_store

collection = embed_and_store(news_with_sentiment)

print("\n" + "=" * 60)
print("  ✅ PIPELINE COMPLETE!")
print("  Launch the dashboard with:")
print("  streamlit run dashboard/streamlit_app.py")
print("=" * 60)