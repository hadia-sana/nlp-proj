"""
mock_provider.py
-----------------
A drop-in fake for Gemini's embedding + generation calls, used when
MOCK_MODE=true. Lets you test the full RAG pipeline (chunking, FAISS
indexing, retrieval, prompt assembly, Streamlit UI, chat history)
completely offline, with zero API key and zero network calls.

How the fake embeddings work:
Real embeddings place semantically similar text close together in
vector space. We can't replicate that without a real model, but we
can fake "similar text -> similar vector" well enough for testing by
hashing word overlap: each unique word deterministically maps to a
fixed direction in the vector, and a chunk's vector is the (normalized)
sum of its words' directions. Chunks that share more words end up
closer together, which is exactly the property retrieval depends on.
This is NOT semantically meaningful (it's bag-of-words, not learned
embeddings) but it is enough to prove the plumbing works end-to-end.

How the fake generation works:
Instead of calling an LLM, it builds a readable, clearly-labeled
response directly from the retrieved chunks, so you can see exactly
what context the pipeline would have handed to a real LLM.
"""

import hashlib
import re
import numpy as np

MOCK_EMBEDDING_DIM = 768


def _word_vector(word: str, dim: int = MOCK_EMBEDDING_DIM) -> np.ndarray:
    """Deterministically map a word to a fixed pseudo-random unit vector."""
    seed = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16) % (2**32)
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=dim)
    return vec / (np.linalg.norm(vec) + 1e-8)


def mock_embed_text(text: str, task_type: str = "retrieval_document") -> list:
    """Fake embedding: average of per-word vectors, weighted by frequency."""
    words = re.findall(r"[a-zA-Z]+", text.lower())
    if not words:
        words = ["empty"]

    vectors = np.array([_word_vector(w) for w in words])
    avg_vector = vectors.mean(axis=0)
    avg_vector = avg_vector / (np.linalg.norm(avg_vector) + 1e-8)
    return avg_vector.tolist()


def mock_generate_response(prompt: str, retrieved_chunks: list, bot_name: str) -> str:
    """
    Fake LLM generation. Instead of real reasoning, transparently shows
    what context was retrieved -- useful for confirming retrieval quality
    before spending real API calls.
    """
    if not retrieved_chunks:
        return (
            f"[MOCK MODE - {bot_name}] I couldn't find anything relevant in the "
            f"documents for that question. (No real LLM was called.)"
        )

    lines = [
        f"[MOCK MODE - {bot_name}] Here's what I retrieved for your question "
        f"(no real LLM was called -- this just shows the pipeline works):\n"
    ]
    for i, chunk in enumerate(retrieved_chunks, 1):
        preview = chunk["text"][:200].replace("\n", " ")
        lines.append(f"{i}. From **{chunk['source']}** (similarity: {chunk['score']:.2f}):\n   \"{preview}...\"")

    lines.append(
        "\nIn real mode, Gemini would turn this retrieved context into a natural, "
        "conversational answer instead of this raw listing."
    )
    return "\n".join(lines)
