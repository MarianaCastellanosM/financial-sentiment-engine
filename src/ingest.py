"""
ingest.py
----------
Downloads financial news from RSS feeds and historical stock prices.
This is the entry point of our data pipeline
"""


import feedparser
import yfinance as yf
import pandas as pd
import urllib.request
from datetime import datetime, timedelta
import os


# ───────────────────────────────────────────────────
#                CONFIGURATION      
# ───────────────────────────────────────────────────


# Headers that make feedparser look like a real browser (avoids 403 blocks)
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Wind64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/rss+xml, application/xml, text/xml, */*",
}

# RSS feeds from major financials news sources
RSS_FEEDS = {
    # Google News
    "google_markets":  "https://news.google.com/rss/search?q=stock+market+Wall+Street&hl=en-US&gl=US&ceid=US:en",
    "google_tech":     "https://news.google.com/rss/search?q=NVIDIA+Apple+Microsoft+earnings&hl=en-US&gl=US&ceid=US:en",
    "google_macro":    "https://news.google.com/rss/search?q=Federal+Reserve+inflation+interest+rates&hl=en-US&gl=US&ceid=US:en",
    "google_banking":  "https://news.google.com/rss/search?q=JPMorgan+Goldman+Sachs+banking+finance&hl=en-US&gl=US&ceid=US:en",
    # Yahoo Finance RSS (needs browser headers to not return empty)
    "yahoo_finance":   "https://finance.yahoo.com/news/rssindex",
    # MarketWatch public RSS
    "marketwatch":     "https://feeds.content.dowjones.io/public/rss/mw_topstories",
    # CNBC free RSS
    "cnbc_markets":    "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114",
    "cnbc_tech":       "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=19854910",
}

# Stocks we'll track - mix of sectors
TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "JPM", "GS", "NVDA"]

# Number of days to pull historical prices
LOOKBACK_DAYS = 90 


# ───────────────────────────────────────────────────
#                NEWS INGESTION      
# ───────────────────────────────────────────────────


def fetch_feed_with_headers(url: str) -> list:
    """
    Fetches an RSS feed using browser-like headers.

    feedparser.parse(url) by default sends a Python/feedparser user-agent, which many sites block. This function manually downloads the feed content first, then passes the raw bytes to feedparser for parsing.
    """
    try:
        req = urllib.request.Request(url, headers=BROWSER_HEADERS)
        with urllib.request.urlopen(req, timeout=10) as response:
            raw_bytes = response.read()
        return feedparser.parse(raw_bytes).entries
    except Exception as e:
        print(f"  Could not fetch: {e}")
        return []

def fetch_news(feeds: dict = RSS_FEEDS) -> pd.DataFrame:
    """
    Fetches articles from multiple RSS feeds and returns a clean DataFrame.

    Each row = one article with: title, summary, published data, source, link.
    We deduplicate by title so the same story from multiple feeds isn't counted twice.
    """
    articles = []

    for source_name, feed_url in feeds.items():
        print(f"  Fetching from {source_name}...")
        entries = fetch_feed_with_headers(feed_url)

        for entry in entries:
            articles.append({
                "source": source_name,
                "title": entry.get("title", ""),
                "summary": entry.get("summary", entry.get("description", "")),
                "published": entry.get("published", entry.get("updated", "")),
                "link": entry.get("link", ""),
            })
    
    if not articles:
        print("  ⚠️ No articles fetched from any feed.")
        print("  ℹ️ Check your internet connection and try agaain.")
        return pd.DataFrame(columns=["source", "title", "summary", "published", "link"])

    
    df = pd.DataFrame(articles)
    df = df.drop_duplicates(subset="title") 
    # Keep only rows where BOTH title and summary are non-empty strings
    df = df[df["title"].astype(str).str.strip() != ""]
    df = df[df["summary"].astype(str).str.strip() != ""]
    df = df.reset_index(drop=True)

    print(f"  ✅ {len(df)} unique articles fetched")
    
    return df


# ───────────────────────────────────────────────────
#               STOCK PRICE INGESTION      
# ───────────────────────────────────────────────────


def fetch_prices(tickers: list = TICKERS, lookback_days: int = LOOKBACK_DAYS) -> pd.DataFrame:
    """
    Downloads historical OHLCV data for a list of tickers using yfinance

    Also computes:
    - daily_return: percentage change in closing price day over day
    - next_day_return: the NEXT day's return (this is what we'll try to predict)
    - price_direction: 1 if next day went up, 0 if it went down (classification target)
    """
    end_date = datetime.today()
    start_date = end_date - timedelta(days=lookback_days)
    all_prices = []

    for ticker in tickers:
        print(f"  Downloading {ticker}...")

        try:
            raw = yf.download(ticker, start=start_date, end=end_date, progress=False)

            if raw.empty:
                print(f"  ⚠️  No data for {ticker}, skipping")
                continue

            # yfinance sometimes returns MultiIndex columns - flatten them
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)

            df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
            df.columns = ["open", "high", "low", "close", "volume"]
            df["ticker"] = ticker
            df["date"] = df.index

            # Key financial features
            df["daily_return"]    = df["close"].pct_change()                # Today's % change
            df["next_day_return"] = df["daily_return"].shift(-1)            # Tomorrow's % change
            df["price_direction"] = (df["next_day_return"] > 0).astype(int) # 1=up, 0=down

            all_prices.append(df)
        
        except Exception as e:
            print(f"  ⚠️  Could not download {ticker}: {e}")
    
    if not all_prices:
        raise ValueError("No price data was downloaded. Check your internet connection.")
    
    prices = pd.concat(all_prices, ignore_index=True)
    print(f"  ✅ {len(prices)} price records for {len(tickers)} tickers")

    return prices


# ───────────────────────────────────────────────────
#               SAVE TO DISK     
# ───────────────────────────────────────────────────


def save_data(news: pd.DataFrame, prices: pd.DataFrame):
    """
    Saves raw data to the data/raw folder as CSV files.
    """
    os.makedirs("data/raw", exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")

    news_path = f"data/raw/news_{timestamp}.csv"
    prices_path = f"data/raw/prices_{timestamp}.csv"

    news.to_csv(news_path, index=False)
    prices.to_csv(prices_path, index=False)

    print(f"\n  📁 News saved to:   {news_path}")
    print(f"\n  📁 Prices saved to:   {prices_path}")

    return news_path, prices_path


# ───────────────────────────────────────────────────
#                       MAIN      
# ───────────────────────────────────────────────────


if __name__ == "__main__":
    print("🚀 Starting data ingestion pipeline...\n")

    print("📰 Fetching financial news...")
    news = fetch_news()

    print("\n📈 Fetching stock prices...")
    prices = fetch_prices()

    save_data(news, prices)

    print("\n✅ Ingestion complete!")
    print(f"  News articles: {len(news)}")
    print(f"  Price records: {len(prices)}")