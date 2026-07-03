"""
rag.py
---------
RAG = Retrieval-Augmented Generation

This version uses pure semantic search (no external LLM API required).
It finds the most relevant news articles for a question and returns them as a structured answer - transparent, fast, and free.

For a production system, swap _generate_answer() to use Ollama (local LLaMA) or any OpenAI-compatible endpoint.
"""
import chromadb
from src.embeddings import semantic_search, get_chroma_collection

def ask_financial_assistant(question: str,
                            collection: chromadb.Collection,
                            n_context_articles: int = 5) -> dict:
    """
    Answers a financial question by finding the most relevant news articles.

    Args:
        question: Natural language question from the user
        collection: ChromaDB collection with news embeddings
        n_context_articles: How many articles to retrieve
    
    Returns:
        Dict with 'answer' (summary) and 'sources' (articles used)
    """
    print(f"  🔍 Searching for relevant articles...")
    relevant_articles = semantic_search(question, collection, n_results=n_context_articles)

    if not relevant_articles:
        return {
            "answer": "No relevant articles found. Try running the pipeline first.",
            "sources": []
        }
    
    # Build a readable answer from the top articles
    lines = [f"Here are the {len(relevant_articles)} most relevant recent articles:\n"]
    for i, art in enumerate(relevant_articles, 1):
        title = art["metadata"].get("title", "")[:100]
        source = art["metadata"].get("source", "")
        similarity = art["similarity"]
        lines.append(f"{i}. [{source}] {title}  (relevance: {similarity:.0%})")
    
    answer = "\n".join(lines)

    sources = [
        {
            "title": art["metadata"].get("title", ""),
            "source": art["metadata"].get("source", ""),
            "similarity": round(art["similarity"], 3),
            "link": art["metadata"].get("link", ""),
        }
        for art in relevant_articles
    ]

    return {"answer": answer, "sources": source}