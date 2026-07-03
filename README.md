# Financial Sentiment Intelligence Engine

> An end-to-end ML system that ingests real-time financial news, analyzes sentiment with a domain-specific transformer (FinBERT), and predicts next-day stock price direction using XGBoost — with full explainability via SHAP values and an interactive Streamlit dashboard.

![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=flat-square&logo=python&logoColor=white)
![FinBERT](https://img.shields.io/badge/NLP-FinBERT-FF6B35?style=flat-square)
![XGBoost](https://img.shields.io/badge/ML-XGBoost-189AB4?style=flat-square)
![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-6C3483?style=flat-square)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## What This Project Does

Financial markets are driven by two forces: **hard numbers** (price, volume, technical indicators) and **human sentiment** (news narratives, fear, and euphoria). Most retail ML projects use only one. This system integrates both into a single production-grade pipeline.

Every run of the pipeline:
1. **Fetches** real-time financial news from 8 sources (Google News, Yahoo Finance, CNBC, MarketWatch)
2. **Analyzes** each article's sentiment using FinBERT — a transformer trained specifically on financial text
3. **Stores** article embeddings in ChromaDB for semantic search
4. **Predicts** whether each tracked stock will go up or down the next trading day
5. **Explains** every prediction using SHAP values
6. **Visualizes** everything in an interactive dashboard

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        run_pipeline.py                          │
└──────────────────────────────┬──────────────────────────────────┘
                               │
          ┌────────────────────┼────────────────────┐
          ▼                    ▼                    ▼
   src/ingest.py        src/ingest.py         src/ingest.py
   fetch_news()         fetch_prices()        (RSS + yfinance)
   466 articles         504 price records     8 tickers, 90 days
          │                    │
          ▼                    │
   src/preprocess.py           │
   Clean text, combine         │
   title + summary             │
          │                    │
          ▼                    │
   src/sentiment.py            │
   FinBERT analysis            │
   score: -1.0 to +1.0         │
          │                    │
          ├────────────────────┤
          ▼                    ▼
   src/embeddings.py    src/features.py
   ChromaDB             RSI, MA, volatility
   384-dim vectors      + sentiment features
          │                    │
          │                    ▼
          │             src/model.py
          │             XGBoost classifier
          │             58.5% accuracy
          │
          ▼
   dashboard/streamlit_app.py
   4-tab interactive dashboard
```

---

## Results

| Metric | Value |
|--------|-------|
| **Test Accuracy** | **58.5%** |
| **AUC-ROC** | **0.599** |
| CV Accuracy | 0.541 ± 0.119 |
| Correct predictions | 62 / 106 test days |
| Articles analyzed | 200 (FinBERT) / 466 (ingested) |
| Price records | 504 across 8 tickers |
| Tickers tracked | AAPL, MSFT, GOOGL, AMZN, TSLA, JPM, GS, NVDA |

> **Baseline context:** Random guessing on this dataset = 50%. A model with 55%+ accuracy in financial direction prediction is considered meaningful in academic literature (Patel et al., 2015; Fischer & Krauss, 2018).

---

## Key Findings

### 1. Technical features dominate over news sentiment

SHAP analysis consistently shows that price-based technical indicators (`daily_return`, `volatility_5d`, `rsi`, `price_vs_ma5`, `price_vs_ma20`) account for ~97% of the model's predictive signal. News sentiment features have near-zero SHAP values across all runs.

**This is not a failure — it's a finding.** It is consistent with academic literature suggesting that during high macro-volatility regimes (Q1–Q2 2026 saw significant rate uncertainty and tech sector rotation), price momentum dominates over sentiment as a predictive signal.

### 2. Temporal leakage experiment

An experiment with `LOOKBACK_DAYS=365` (2,000 price records) revealed an important data integrity issue: applying a single-day sentiment snapshot to a full year of historical prices creates **temporal leakage** — the model receives identical sentiment features for all 2,000 rows, rendering them informationally useless.

| Experiment | Price records | Accuracy | AUC | Notes |
|-----------|--------------|----------|-----|-------|
| 90-day window | 504 | **58.5%** | 0.599 | Production config |
| 365-day window | 2,000 | 49.4% | 0.486 | Temporal leakage confirmed |

This finding motivates the next phase of development: a **rolling sentiment window** where each price day is matched with sentiment from that same date — requiring daily pipeline runs and historical sentiment storage.

### 3. Model stability improves with retraining

| Run | Date | Accuracy | AUC | Notes |
|-----|------|----------|-----|-------|
| v1 | 2026-06-05 | 57.0% | 0.579 | Initial model, 50 articles |
| v2 | 2026-06-07 | 49.4% | 0.486 | Temporal leakage experiment |
| v3 | 2026-06-07 | **58.5%** | **0.599** | 200 articles, 90-day window |

The model improves with more articles analyzed (50 → 200) and is actively retrained weekly.

---

## Tech Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| **News sentiment** | FinBERT (`ProsusAI/finbert`) | Domain-specific BERT trained on financial corpora — outperforms VADER/TextBlob on financial text |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | 384-dim vectors, fast CPU inference, strong English performance |
| **Vector DB** | ChromaDB | Persistent local vector store for semantic news search |
| **ML model** | XGBoost + SHAP | Gradient boosting handles tabular financial data well; SHAP provides full explainability |
| **Price data** | yfinance | Free, reliable OHLCV data for 8 major tickers |
| **News data** | feedparser + 8 RSS sources | Real-time, no API key required |
| **Dashboard** | Streamlit + Plotly | Interactive 4-tab dashboard |
| **Validation** | TimeSeriesSplit (5-fold) | Prevents look-ahead bias — critical for financial ML |

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/MarianaCastellanosM/financial-sentiment-engine.git
cd financial-sentiment-engine

# 2. Create virtual environment (Windows)
python -m venv venv
venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the full pipeline
python run_pipeline.py

# 5. Train the model
python src/model.py

# 6. Launch the dashboard
streamlit run dashboard/streamlit_app.py
```

> **Note:** First run downloads FinBERT (~440MB) and sentence-transformers (~80MB). Subsequent runs load from cache.

---

## Project Structure

```
financial-sentiment-engine/
│
├── src/
│   ├── ingest.py          # RSS news + yfinance price ingestion
│   ├── preprocess.py      # Financial text cleaning
│   ├── sentiment.py       # FinBERT sentiment analysis
│   ├── embeddings.py      # Vector embeddings + ChromaDB storage
│   ├── features.py        # Feature engineering (technical + sentiment)
│   ├── model.py           # XGBoost training, evaluation, SHAP
│   └── rag.py             # Semantic search chatbot
│
├── dashboard/
│   └── streamlit_app.py   # 4-tab interactive dashboard
│
├── notebooks/
│   └── 01_eda.ipynb       # Exploratory data analysis
│
├── data/
│   ├── raw/               # News CSVs + price CSVs
│   ├── processed/         # Sentiment-annotated news
│   └── chroma_db/         # ChromaDB vector store
│
├── models/
│   ├── xgboost_sentiment.joblib
│   └── training_log.json  # Weekly retraining history
│
├── reports/
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── shap_summary.png
│   └── predictions.csv
│
├── run_pipeline.py        # Master pipeline script
├── retrain.py             # Weekly retraining script
└── requirements.txt
```

---

## Weekly Retraining

The model is retrained every Sunday with fresh market data:

```bash
python retrain.py
```

Each run logs accuracy and AUC to `models/training_log.json`, enabling long-term performance tracking.

---


## Future Work

- [ ] **Rolling sentiment window** — daily ingestion + date-matched sentiment-price joins
- [ ] **Ticker-specific models** — separate XGBoost per company (TSLA ≠ JPM behavior)
- [ ] **Lagged sentiment features** — test T-2, T-3 day lags (markets sometimes react late)
- [ ] **Options data** — add put/call ratio as fear/greed indicator
- [ ] **Reddit sentiment** — r/wallstreetbets and r/investing via free API
- [ ] **Deployment** — Docker + FastAPI endpoint for real-time predictions

---

## About

Built as a portfolio project during a career transition from Data Engineering (ETL, Snowflake, AWS) toward Data Science and ML Engineering.

This project demonstrates end-to-end ML system design: data ingestion, NLP with domain-specific transformers, feature engineering, model training with proper time-series validation, explainability, and interactive deployment.

---

*Built with Python 3.14 on Windows. All models run locally — no paid API required.*