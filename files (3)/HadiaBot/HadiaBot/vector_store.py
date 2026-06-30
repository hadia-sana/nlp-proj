"""
vector_store.py
----------------
Stage 2 & 3 of the RAG pipeline: Embedding Generation and Vector
Database. Uses Google's free Gemini embedding model to convert text
chunks into vectors, then stores/searches them with FAISS (a local,
in-memory similarity index that needs no external server).
"""

import os
import json
import pickle
import time
from typing import List, Dict

import numpy as np

from mock_provider import mock_embed_text

# MOCK_MODE lets the entire pipeline run offline with zero API key and zero
# network calls, by faking embeddings/generation. Set MOCK_MODE=false (and
# provide GEMINI_API_KEY) to switch to real Gemini calls -- no other code
# changes needed anywhere else in the project.
MOCK_MODE = os.environ.get("MOCK_MODE", "true").lower() == "true"

if not MOCK_MODE:
    import google.generativeai as genai

# faiss is optional. If it isn't installed (e.g. testing MOCK_MODE without
# running `pip install`), fall back to a tiny pure-numpy index that supports
# the same add()/search() interface we actually use. Real deployments should
# still install faiss-cpu per requirements.txt for speed at scale.
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

    class _NumpyFlatIndex:
        """Minimal drop-in replacement for faiss.IndexFlatIP using plain numpy."""
        def __init__(self, dim):
            self.dim = dim
            self.vectors = np.empty((0, dim), dtype="float32")

        def add(self, vectors):
            self.vectors = np.vstack([self.vectors, vectors]).astype("float32")

        def search(self, query_vectors, top_k):
            # cosine similarity via inner product (vectors are pre-normalized)
            sims = query_vectors @ self.vectors.T
            top_k = min(top_k, self.vectors.shape[0])
            idx = np.argsort(-sims, axis=1)[:, :top_k]
            scores = np.take_along_axis(sims, idx, axis=1)
            return scores, idx

    class faiss:  # shim namespace so the rest of the module is unchanged
        @staticmethod
        def normalize_L2(vectors):
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1e-8
            vectors /= norms

        @staticmethod
        def IndexFlatIP(dim):
            return _NumpyFlatIndex(dim)

        @staticmethod
        def write_index(index, path):
            with open(path, "wb") as f:
                pickle.dump(index.vectors, f)

        @staticmethod
        def read_index(path):
            with open(path, "rb") as f:
                vectors = pickle.load(f)
            idx = _NumpyFlatIndex(vectors.shape[1])
            idx.vectors = vectors
            return idx

    print("[INFO] faiss-cpu not installed -- using pure-numpy fallback index "
          "(fine for testing/small datasets; install faiss-cpu for production).")

EMBEDDING_MODEL = "models/gemini-embedding-001"  # supported Gemini embedding model
EMBEDDING_DIM = 3072


def configure_gemini(api_key: str = None):
    """Configure the Gemini client. Reads from env var if not passed directly.
    Skipped entirely in MOCK_MODE since no real API calls are made."""
    if MOCK_MODE:
        print("[MOCK_MODE] Skipping Gemini configuration -- running fully offline.")
        return

    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise ValueError(
            "GEMINI_API_KEY not found. Set it as an environment variable "
            "or in a .env file. Get a free key at https://aistudio.google.com/apikey"
        )
    genai.configure(api_key=key)


def embed_text(text: str, task_type: str = "retrieval_document") -> List[float]:
    """
    Generate an embedding vector for a single piece of text.
    task_type differs for documents being stored vs queries being searched -
    Gemini's embedding model is tuned to expect this distinction.
    In MOCK_MODE, returns a deterministic fake vector instead (see mock_provider.py).
    """
    if MOCK_MODE:
        return mock_embed_text(text, task_type)

    result = genai.embed_content(
        model=EMBEDDING_MODEL,
        content=text,
        task_type=task_type
    )
    return result["embedding"]


def embed_chunks(chunks: List[Dict], batch_delay: float = 0.1) -> List[Dict]:
    """
    Embed a list of chunk dicts (from document_loader.chunk_text).
    Adds an "embedding" key to each chunk dict.
    Small delay between calls keeps us comfortably inside the free tier's
    rate limits.
    """
    embedded_chunks = []
    for i, chunk in enumerate(chunks):
        try:
            vector = embed_text(chunk["text"], task_type="retrieval_document")
            chunk_with_embedding = {**chunk, "embedding": vector}
            embedded_chunks.append(chunk_with_embedding)
            print(f"Embedded {i + 1}/{len(chunks)}: {chunk['id']}")
            time.sleep(batch_delay)
        except Exception as e:
            print(f"Failed to embed {chunk['id']}: {e}")
    return embedded_chunks


def build_faiss_index(embedded_chunks: List[Dict]):
    """Build a FAISS index (cosine similarity via inner product on normalized vectors)."""
    vectors = np.array([c["embedding"] for c in embedded_chunks]).astype("float32")
    faiss.normalize_L2(vectors)

    index = faiss.IndexFlatIP(vectors.shape[1])  # inner product = cosine sim on normalized vecs
    index.add(vectors)
    return index


def save_vector_store(embedded_chunks: List[Dict], index, out_dir: str = "vectorstore"):
    """Persist the FAISS index and chunk metadata to disk."""
    os.makedirs(out_dir, exist_ok=True)

    faiss.write_index(index, os.path.join(out_dir, "index.faiss"))

    # Store metadata (text + source) separately; embeddings live inside the FAISS index
    metadata = [
        {"id": c["id"], "source": c["source"], "text": c["text"]}
        for c in embedded_chunks
    ]
    with open(os.path.join(out_dir, "metadata.pkl"), "wb") as f:
        pickle.dump(metadata, f)

    print(f"\nVector store saved to {out_dir}/ ({len(metadata)} chunks)")


def load_vector_store(store_dir: str = "vectorstore"):
    """Load a previously saved FAISS index + metadata from disk."""
    index_path = os.path.join(store_dir, "index.faiss")
    meta_path = os.path.join(store_dir, "metadata.pkl")

    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"No vector store found in {store_dir}/. Run build_index.py first."
        )

    index = faiss.read_index(index_path)
    index_dim = getattr(index, "d", None) or getattr(index, "dim", None)
    if index_dim is not None and index_dim != EMBEDDING_DIM:
        raise ValueError(
            f"Loaded FAISS index dimension {index_dim} does not match current "
            f"embedding model dimension {EMBEDDING_DIM}.\n"
            "This usually means you changed the embedding model or its default "
            "dimension after the index was built. Rebuild the vector store by "
            "running `python build_index.py` with MOCK_MODE=false.`"
        )

    with open(meta_path, "rb") as f:
        metadata = pickle.load(f)

    return index, metadata


def search(query: str, index, metadata: List[Dict], top_k: int = 3) -> List[Dict]:
    """
    Stage 4: Retrieval. Embed the query, search FAISS for the top_k
    most similar chunks, and return them with their similarity scores.
    """
    query_vector = np.array([embed_text(query, task_type="retrieval_query")]).astype("float32")
    faiss.normalize_L2(query_vector)

    scores, indices = index.search(query_vector, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        chunk = metadata[idx]
        results.append({
            "source": chunk["source"],
            "text": chunk["text"],
            "score": float(score)
        })
    return results
