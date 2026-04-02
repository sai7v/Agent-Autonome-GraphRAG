"""
Vector Store Module
Pure Python vector store using numpy for cosine similarity search.
No external database needed — stores embeddings as JSON files.
"""

import json
import numpy as np
from pathlib import Path
from backend.config import settings
from backend.pdf_processor import TextChunk
from backend.embedding_engine import embed_texts, embed_query


def _store_path(doc_id: str) -> Path:
    """Get the storage path for a document's vector store."""
    return settings.CHROMA_DIR / f"{doc_id}_vectors.json"


def _load_store(doc_id: str) -> dict:
    """Load the vector store for a document."""
    path = _store_path(doc_id)
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"ids": [], "texts": [], "embeddings": [], "metadatas": []}


def _save_store(doc_id: str, store: dict):
    """Save the vector store to disk."""
    path = _store_path(doc_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(store, f, ensure_ascii=False)


def add_chunks(doc_id: str, chunks: list[TextChunk]) -> int:
    """
    Embed and store chunks.
    Returns the number of chunks added.
    """
    if not chunks:
        return 0

    store = _load_store(doc_id)

    # Prepare data
    texts = [chunk.text for chunk in chunks]
    ids = [chunk.id for chunk in chunks]
    metadatas = [chunk.to_dict() for chunk in chunks]

    # Generate embeddings
    embeddings = embed_texts(texts)

    # Add to store
    store["ids"].extend(ids)
    store["texts"].extend(texts)
    store["embeddings"].extend(embeddings)
    store["metadatas"].extend(metadatas)

    _save_store(doc_id, store)
    return len(chunks)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    a = np.array(a)
    b = np.array(b)
    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0:
        return 0.0
    return float(dot / norm)


def search(doc_id: str, query: str, top_k: int = None) -> list[dict]:
    """
    Search for similar chunks using cosine similarity.
    Returns a list of dicts with 'text', 'metadata', 'score'.
    """
    top_k = top_k or settings.TOP_K_BASIC
    store = _load_store(doc_id)

    if not store["embeddings"]:
        return []

    # Generate query embedding
    query_emb = embed_query(query)

    # Compute similarities
    scores = []
    for i, emb in enumerate(store["embeddings"]):
        sim = cosine_similarity(query_emb, emb)
        scores.append((i, sim))

    # Sort by similarity (descending)
    scores.sort(key=lambda x: x[1], reverse=True)

    # Return top_k results
    results = []
    for idx, score in scores[:top_k]:
        results.append({
            "id": store["ids"][idx],
            "text": store["texts"][idx],
            "metadata": store["metadatas"][idx],
            "score": score,
        })

    return results


def delete_collection(doc_id: str):
    """Delete a document's vector store."""
    path = _store_path(doc_id)
    if path.exists():
        path.unlink()


def list_collections() -> list[str]:
    """List all document vector store files."""
    if not settings.CHROMA_DIR.exists():
        return []
    return [f.stem.replace("_vectors", "") for f in settings.CHROMA_DIR.glob("*_vectors.json")]
