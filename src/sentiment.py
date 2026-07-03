"""
sentiment.py
-------------
Financial sentiment analysis using FinBERT - a BERT model fine-tuned on financial text (Reuters news, Bloomberg, earnings call transcripts).

Why FinBERT over general-purpose models?
- Trained specifically on financial language
- Understands domain terms: "guidance lowered", "beats estimates", "margin compression"
- Runs 100% locally, no API key or cost required
- Outperforms GPT-3.5 on financial sentiment benchmarks (Malo et al., 2014)
"""

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F


# ───────────────────────────────────────────────────
#               MODEL SETUP      
# ───────────────────────────────────────────────────

MODEL_NAME = "ProsusAI/finbert"

# Load once and reuse - loading is slow (~3s), inference is fast
_tokenzier = None
_model = None

def _load_model():
    """Loads FinBERT tokenizer and model (downloads ~440MB on first run)."""
    global _tokenzier, _model
    if _tokenzier is None:
        print(f"  Loading FinBERT model (first run downloads ~440 MB)...")
        _tokenzier = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        _model.eval() # Set to inference mode (disables dropout, faster)
        print(f"  ✅ FinBERT loaded")
    return _tokenzier, _model


# ───────────────────────────────────────────────────
#               SENTIMENT ANALYSIS      
# ───────────────────────────────────────────────────

# FinBERT outputs 3 classes in this order
LABELS = ["positive", "negative", "neutral"]

def analyze_sentiment(text: str) -> dict:
    """
    Analyzes financial sentiment of a text using FinBERT.
    
    Args:
        text: Financial news text (title + summary)
    
    Returns:
        Dict with sentiment label, score (-1 to 1), confidence, and metadata
    """
    tokenzier, model = _load_model()

    # Truncate to 512 tokens (BERT's max input length)
    inputs = tokenzier(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True,
    )

    with torch.no_grad(): # No gradient computation needed for inference
        outputs = model(**inputs)
    
    # Conver raw logits to probabilities with softmax
    probs = F.softmax(outputs.logits, dim=-1).squeeze()

    # probs[0]=positive, probs[1]=negative, probs[2]=neutral
    pos_prob = probs[0].item()
    neg_prob = probs[1].item()
    neut_prob = probs[2].item()

    # The predicted label is whichever probability is highest
    predicted_idx = probs.argmax().item()
    predicted_label = LABELS[predicted_idx]
    confidence = probs[predicted_idx].item()

    # Covnert to a -1 to +1 scale: positive pulls up, negative pulls down
    # This is the key feature we'll feed to XGBoost
    sentiment_score = round(pos_prob - neg_prob, 4)

    # Estimate market impact based on how decisive the prediction is
    # High confidence + extreme score = high impact signal
    if confidence > 0.80 and abs(sentiment_score) > 0.5:
        market_impact = "high"
    elif confidence > 0.60:
        market_impact = "medium"
    else:
        market_impact = "low"
    
    return {
        "overall_sentiment": predicted_label,
        "sentiment_score": sentiment_score,
        "confidence": round(confidence, 4),
        "market_impact": market_impact,
        "pos_prob": round(pos_prob, 4),
        "neg_prob": round(neg_prob, 4),
        "neut_prob": round(neut_prob, 4),
        "affected_sectors": [],
        "key_entities": [],
        "reasoning": f"FinBERT confidence: {confidence:.1%}",
    }

def analyze_batch(df: pd.DataFrame, text_col: str = "text",
                  delay: float = 0.0) -> pd.DataFrame:
    """
    Runs FinBERT sentiment analysis on every row in a DataFrame.

    Processing 50 articles takes ~10 seconds on CPU.
    """
    df = df.copy()
    results = []

    print(f"  Analyzing sentiment for {len(df)} articles with FinBERT...")

    for i, row in df.iterrows():
        if i % 20 == 0:
            print(f"  Progress: {i}/{len(df)}")
        results.append(analyze_sentiment(row[text_col]))
    
    sentiment_df = pd.DataFrame(results)
    sentiment_df.columns = [f"sent_{col}" for col in sentiment_df.columns]

    print(f"  ✅ Sentiment analysis complete")
    
    return pd.concat([df.reset_index(drop=True), sentiment_df], axis=1)