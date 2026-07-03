"""
embeddings.py
--------------
Converts news text into vector embeddings and stores them in ChromaDB.

What is an embedding?
- A list of ~384 numbers that captures the MEANING of a text
- Texts with similar meaning have similar embeddings (close in vector space)
- This lets us find "articles similar to this one" without keyword matching

What is CromaDB?
- A vector database: stores embeddings + metadata + original text
- Lets us query "find the 5 most similar articles to this query"
- This powers our RAG chatbot later
"""


import os
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer


# ───────────────────────────────────────────────────
#               MODEL CONFIGURATION      
# ───────────────────────────────────────────────────

# all-MiniLM-L6-v2 is the sweet spot:
# - Fast (runs on CPU, no GPU needed)
# - Small (80MB download)
# - Very good quality for English financial text
# - 384-dimensional embeddings
EMBEDDING_MODEL_NAME = 'all-MiniLM-L6-v2'

# ChromaDB will persist to disk in this folder
CHROMA_PATH = "data/chroma_db"


# ───────────────────────────────────────────────────
#                         SETUP      
# ───────────────────────────────────────────────────

def get_embedding_model() -> SentenceTransformer:
    """Loads the embedding model (donwloads on first run, ~80MB)."""
    print(f"  Loading embedding model: {EMBEDDING_MODEL_NAME}")
    return SentenceTransformer(EMBEDDING_MODEL_NAME)

def get_chroma_collection(collection_name: str = "financial_news") -> chromadb.Collection:
    """
    Initializes Chroma DB with persistent storage and returns the collection.

    A 'collection' in Chroma DB is like a table in SQL - it holds a group of related embeddings. We use one collection for all financial news.
    """
    os.makedirs(CHROMA_PATH, exist_ok=True)

    # PersistentClient saves to disk automatically after every operation
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

    # get_or_create: cafe to call multiple times - won't overwrite if existing data
    collection = chroma_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"} # Use cosine similarity (best for text)
    )

    return collection


# ───────────────────────────────────────────────────
#               EMBEDDING PIPELINE      
# ───────────────────────────────────────────────────


def embed_and_store(df: pd.DataFrame,
                    text_col: str = "text",
                    collection_name: str = "financial_news") -> chromadb.Collection:
    """
    Generates embeddings for all articles and stores them in ChromaDB.

    Args:
        df: DataFrame containing at minimun a text column and an index
        text_col: column name with the text to embed
        collection_name: ChromaDB collection to store into
    
    Returns:
        The ChromaDB collection (ready for querying)
    """
    model      = get_embedding_model()
    collection = get_chroma_collection(collection_name)

    texts = df[text_col].tolist()

    print(f"  Generating embeddings for {len(texts)} articles...")

    # encode() returns a numpy array of shape (n_articles, 384)
    # batch_size=32 means we process 32 articles at a time (memory efficient)
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=True)

    # Build metadata for each article - stored alongside the embedding in ChromaDB
    # This lets us filter searches later (e.g., "only articles from reuters")
    metadatas = []
    for _, row in df.iterrows():
        metadatas.append({
            "source": str(row.get("source", "")),
            "title": str(row.get("title", ""))[:500],
            "published": str(row.get("published", "")),
            "link": str(row.get("link", ""))[:500],
        })
    
    # IDs must be unique strings - we use the DataFrame index
    ids = [f"article_{i}" for i in range(len(texts))]

    # Add everything to ChromaDB
    # If an ID already exists, upsert will update ir instead of failing
    collection.upsert(
        ids=ids,
        embeddings=embeddings.tolist(), # ChromaDB needs plain Python lists
        documents=texts,
        metadatas=metadatas,
    )

    print(f"  ✅ Stored {collection.count()} articles in ChromaDB")
    
    return collection

def semantic_search(query: str,
                    collection: chromadb.Collection,
                    n_results: int = 5) -> list[dict]:
    """
    Finds the most semantically similar articles to a query.

    Example: query = "Apple earnings miss estimates"
    Returns articles about Apple earnings even if they don't contain those exact words 

    This is the foundation of our RAG chatbot.
    """
    model = get_embedding_model()

    # Embed the query using the SAME model used for the articles
    # (consistency is critical - different models have different vector spaces)
    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    # Format results into a clean list of dicts
    articles = []
    for i in range(len(results["ids"][0])):
        articles.append({
            "id":         results["ids"][0][i],
            "text":       results["documents"][0][i],
            "metadata":   results["metadatas"][0][i],
            "similarity": 1 - results["distances"][0][i], # Convert distance to similarity
        })

    return articles