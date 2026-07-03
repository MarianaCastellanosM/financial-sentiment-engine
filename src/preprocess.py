"""
preprocess.py
--------------
Cleans and normalizes raw financial news text before embedding or LLM analysis.
Financial text has specific noise patterns (HTML tags, boilerplate disclaimers, etc.) that need to be removed to improve model quality.
"""


import re
import pandas as pd


def clean_text(text: str) -> str:
    """
    Applies a series of cleaning steps to a single string of financial text.
    Order matters: we remove HTML first, then special chars, then normalize whitespace.
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    
    # 1. Remove HTML tags (RSS summaries often contain <p>, <b>, <a>, etc.)
    text = re.sub(r"<[^>]+>", " ", text)
    
    # 2. Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    
    # 3. Remove special characters but KEEP financial symbols like % $ €
    text = re.sub(r"[^\w\s%$€£.,;:!?()-]", " ", text)
    
    # 4. Normalize multiple withespace/newlines into a single space
    text = re.sub(r"\s+", " ", text)

    return text

def combine_title_summary(row: pd.Series) -> str:
    """
    Combines title and summary into one text field.

    Why? Embeddings capture meaning better when they have more context.
    The title tells WHAT happened, the summary tells HOW/WHY.
    We weight the title more by repeating it.
    """
    title = clean_text(str(row.get("title", " ")))
    summary = clean_text(str(row.get("summary", " ")))

    # Repeat title twice so the embedding "knows" it's more important
    return f"{title}. {title}. {summary}"

def preprocess_news(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies all preprocessing steps to the news DataFrame.
    Returns a new DataFrame with a 'text' column ready for embedding.
    """
    if df.empty:
        print("  ⚠️ Empty DataFrame received - nothing to preprocess")
        return df
    
    df = df.copy()

    df["title"] = df["title"].astype(str)
    df["summary"] = df["summary"].astype(str)
    
    # Create the combined text field
    df["text"] = df.apply(combine_title_summary, axis=1)

    # Remove articles where the resulting text is too short to be meaningful
    df = df[df["text"].str.len() > 50]
    # Parse published date if present
    try:
        df["published_dt"] = pd.to_datetime(df["published"], errors="coerce", utc=True)
    except Exception:
        df["published_dt"] = pd.NaT

    df = df.reset_index(drop=True)
    print(f"  ✅ Preprocessed {len(df)} articles")

    return df