"""
streamlit_app.py
-----------------
Interactive dashboard for the Financial Sentiment Intelligence Engine.
Run with: streamlit run dashboard/streamlit_app.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import glob
import os
import sys

# Add project root to path so we can import from src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.embeddings import get_chroma_collection
from src.rag import ask_financial_assistant


# ───────────────────────────────────────────────────
#               PAGE CONFIG      
# ───────────────────────────────────────────────────

st.set_page_config(
    page_title="Financial Sentiment Intelligence Engine",
    page_icon="📈",
    layout="wide",
)



# ───────────────────────────────────────────────────
#                   LOAD DATA      
# ───────────────────────────────────────────────────

@st.cache_data
def load_latest_news():
    """Loads the most recently generated processed news CSV."""
    files = glob.glob("data/processed/news_with_sentiment_*.csv")
    if not files:
        return None
    latest = max(files) # Most recent by filename timestamp
    return pd.read_csv(latest)

@st.cache_data
def load_latest_prices():
    """Loads the most recently generated prices CSV."""
    files = glob.glob("data/raw/prices_*.csv")
    if not files:
        return None
    latest = max(files)
    return pd.read_csv(latest)


# ───────────────────────────────────────────────────
#                   DASHBOARD      
# ───────────────────────────────────────────────────

st.title("📈 Financial Sentiment Intelligence Engine")
st.caption("Real-time financial news sentiment analysis powered by LLMs + Vector Search")

news_df = load_latest_news()
prices_df = load_latest_prices()


# ───────────────────────────────────────────────────
#                   TAB LAYOUT      
# ───────────────────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs(["📊 Sentiment Overview", "💹 Prices vs Sentiment", "🤖 AI Analyst", "🎯 Model Predictions"])

with tab1:
    st.subheader("Market Sentiment at a Glance")

    if news_df is not None and "sent_overall_sentiment" in news_df.columns:

        # KPI cards
        col1, col2, col3, col4 = st.columns(4)

        sentiment_counts = news_df["sent_overall_sentiment"].value_counts()
        avg_score = pd.to_numeric(news_df["sent_sentiment_score"], errors="coerce").mean()

        col1.metric("📰 Total Articles", len(news_df))
        col2.metric("📈 Positive", sentiment_counts.get("positive", 0))
        col3.metric("📉 Negative", sentiment_counts.get("negative", 0))
        col4.metric("🎯 Avg Score", f"{avg_score:.3f}")

        # Sentiment distribution pie chart
        col_a, col_b = st.columns(2)

        with col_a:
            fig_pie = px.pie(
                values=sentiment_counts.values,
                names=sentiment_counts.index,
                title="Sentiment Distribution",
                color_discrete_map={
                    "positive": "#00C851",
                    "negative": "#ff4444",
                    "neutral":  "#aaaaaa",
                    "mixed":    "#ffbb33",
                },
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_b:
            # Sentiment score histogram
            fig_hist = px.histogram(
                news_df, x="sent_sentiment_score", nbins=30,
                title="Sentiment Score Distribution",
                color_discrete_sequence=["#1f77b4"],
            )
            fig_hist.add_vline(x=0, line_dash="dash", line_color="gray")
            st.plotly_chart(fig_hist, use_container_width=True)

        # Recent articles table
        st.subheader("Most Recent Articles")
        display_cols = ["title", "source", "sent_overall_sentiment",
                        "sent_sentiment_score", "sent_market_impact"]
        available = [c for c in display_cols if c in news_df.columns]
        st.dataframe(news_df[available].head(20), use_container_width=True)

    else:
        st.info("Run the pipeline first: 'python run_pipeline.py'")

with tab2:
    st.subheader("Stock Prices vs News Sentiment")

    if prices_df is not None:
        ticker = st.selectbox("Select Ticker", sorted(prices_df["ticker"].unique()))

        ticker_df = prices_df[prices_df["ticker"] == ticker].copy()
        ticker_df["date"] = pd.to_datetime(ticker_df["date"])
        ticker_df = ticker_df.sort_values("date")

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=ticker_df["date"], y=ticker_df["close"],
            name="Close Price", line=dict(color="#1f77b4", width=2),
        ))

        st.plotly_chart(fig, use_container_width=True)

        # Price metrics
        latest = ticker_df.iloc[-1]
        first = ticker_df.iloc[0]

        c1, c2, c3 = st.columns(3)
        c1.metric("Latest Close", f"${latest['close']:.2f}")
        c2.metric("Period Return", f"{((latest['close']/first['close'])-1)*100:.1f}%")
        c3.metric("Avg Daily Vol", f"{ticker_df['volume'].mean():,.0f}")
    else:
        st.info("Run the pipeline first: 'python run_pipeline.py'")

with tab3:
    st.subheader("🤖 Ask the Financial AI Analyst")
    st.caption("Ask any question about recent market news. Powered by RAG + Claud.")

    question = st.text_input(
        "Your question",
        placeholder="What's happening with tech stocks this week?"
    )

    if st.button("Ask", type="primary") and question:
        with st.spinner("Searching news and generating answer..."):
            try:
                collection = get_chroma_collection()
                result = ask_financial_assistant(question, collection)

                st.markdown("### 💬 Answer")
                st.write(result["answer"])

                st.markdown("### 📰 Sources Used")
                for s in result["sources"]:
                    with st.expander(f"{s['title'][:80]}... (similarity: {s['similarity']})"):
                        st.write(f"**Source:** {s['source']}")
                        st.write(f"**Link:** {s['link']}")
            except Exception as e:
                st.error(f"Error: {e}. Make sure you've run the pipeline first.")

with tab4:
    st.subheader("🎯 XGBoost Model Predictions")
    st.caption("Next-day price direction predictions based on sentiment + technical features.")

    # Load predictions CSV
    pred_path = "reports/predictions.csv"

    if not os.path.exists(pred_path):
        st.info("Train the model first: 'python src/model.py'")
    else:
        pred_df = pd.read_csv(pred_path)
        pred_df["date"] = pd.to_datetime(pred_df["date"])
        pred_df["correct"] = pred_df["actual"] == pred_df["predicted"]

    # KPI row
    accuracy    = pred_df["correct"].mean()
    total       = len(pred_df)
    n_correct   = pred_df["correct"].sum()
    avg_conf    = pred_df["confidence"].mean()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Test Accuracy",   f"{accuracy:.1%}")
    k2.metric("Correct / Total", f"{n_correct} / {total}")
    k3.metric("Avg Confidence",  f"{avg_conf:.1%}")
    k4.metric("AUC-ROC",         "0.579")

    st.divider()

    # Accuracy over time
    st.markdown("### Prediction Accuracy Over Time")
    st.caption("Rolling 10-day window - shows if the model is more reliable in certain periods.")

    # Each row is one ticker-day; group by date and compute daily accuracy
    daily_acc = (
        pred_df.groupby("date")["correct"]
        .mean()
        .reset_index()
        .rename(columns={"correct": "daily_accuracy"})
    )
    daily_acc["rolling_10"] = daily_acc["daily_accuracy"].rolling(10, min_periods=1).mean()

    fig_acc = go.Figure()
    fig_acc.add_trace(go.Bar(
        x=daily_acc["date"], y=daily_acc["daily_accuracy"],
        name="Daily Accuracy", marker_color="lightsteelblue", opacity=0.6,
    ))
    fig_acc.add_trace(go.Scatter(
        x=daily_acc["date"], y=daily_acc["rolling_10"],
        name="10-day Rolling Avg", line=dict(color="#e05c1a", width=2.5),
    ))
    fig_acc.add_hline(
        y=0.5, line_dash="dash", line_color="gray",
        annotation_text="Random baseline (50%)",
    )
    fig_acc.update_layout(
        yaxis_tickformat=".0%",
        yaxis_title="Accuracy",
        legend=dict(orientation="h", y=1.1),
        height=350,
    )
    st.plotly_chart(fig_acc, use_container_width=True)

    st.divider()

    # Confidence distribution
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("#### Confidence vs Correctness")
        st.caption("Are high-confidence predictions more accurate?")

        fig_conf = px.box(
            pred_df, x="correct", y="confidence",
            labels={"correct": "Prediction Correct", "confidence": "Model Confidence"},
            color="correct",
            color_discrete_map={True: "#2ecc71", False: "#e74c3c"},
        )
        fig_conf.update_xaxes(tickvals=[True, False], ticktext=["✅ Correct", "❌ Wrong"])
        fig_conf.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig_conf, use_container_width=True)

    with col_b:
        st.markdown("#### Predictions by Direction")
        st.caption("How often does the model call Up vs Down?")

        direction_counts = pred_df["predicted"].map({1: "Predicted Up ↑", 0: "Predicted Down ↓"}).value_counts()
        fig_dir = px.pie(
            values=direction_counts.values,
            names=direction_counts.index,
            color_discrete_map={
                "Predicted Up ↑":   "#2ecc71",
                "Predicted Down ↓": "#e74c3c",
            },
        )
        fig_dir.update_layout(height=350)
        st.plotly_chart(fig_dir, use_container_width=True)

        st.divider()

        # Raw predictions table
        st.divider()
        left_col, right_col = st.columns([1, 1])

        with left_col:
            st.markdown("#### Prediction Log")
            st.caption("Every test-set prediction. Green = correct, Red = wrong.")

            display = pred_df.copy()
            display["actual"] = display["actual"].map({1: "Up ↑", 0: "Down ↓"})
            display["predicted"] = display["predicted"].map({1: "Up ↑", 0: "Down ↓"})
            display["correct"] = display["correct"].map({True: "✅", False: "❌"})
            display["confidence"] = display["confidence"].apply(lambda x: f"{x:.1%}")
            display["date"] = display["date"].dt.strftime("%Y-%m-%d")
            display = display.rename(columns={
                "date": "Date", "actual": "Actual", "predicted": "Predicted",
                "confidence": "Confidence", "correct": "Result"
            })

            st.dataframe(display[["Date", "Actual", "Predicted", "Confidence", "Result"]],
                     use_container_width=True, height=420)
        
        # SHAP image
        with right_col:
            st.markdown("#### Why Does the Model Predict What It Predicts?")
            st.caption("SHAP values show which features drive each prediction. Longer bar = more influence.")

            if os.path.exists("reports/shap_summary.png"):
                st.image("reports/shap_summary.png", caption="SHAP Feature Importance")
            if os.path.exists("reports/feature_importance.png"):
                st.image("reports/feature_importance.png", caption="XGBoost Feature Importance")