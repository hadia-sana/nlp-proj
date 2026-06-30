"""
build_index.py
---------------
Run this ONCE (and again whenever you change files in /data) to
process your personal documents into a searchable FAISS vector store.

Set MOCK_MODE=true (default) to test the full pipeline offline with
fake embeddings -- no API key needed. Set MOCK_MODE=false once you
have a real GEMINI_API_KEY to build a real, semantically meaningful
index.

Usage:
    python build_index.py
"""

import os
from dotenv import load_dotenv

# Ensure .env values override any existing environment variables
load_dotenv(override=True)

from document_loader import build_chunks_from_directory
from vector_store import configure_gemini, embed_chunks, build_faiss_index, save_vector_store, MOCK_MODE

DATA_DIR = "data"
VECTORSTORE_DIR = "vectorstore"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def main():
    print("=" * 50)
    print("Building RAG vector store from personal documents")
    if MOCK_MODE:
        print("MODE: MOCK (offline, no API key needed, fake embeddings)")
    else:
        print("MODE: REAL (calling Gemini API)")
    print("=" * 50)

    configure_gemini()

    print("\n[1/3] Loading and chunking documents...")
    chunks = build_chunks_from_directory(DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP)

    print("\n[2/3] Generating embeddings (this may take a minute)...")
    embedded_chunks = embed_chunks(chunks)

    print("\n[3/3] Building and saving FAISS index...")
    index = build_faiss_index(embedded_chunks)
    save_vector_store(embedded_chunks, index, VECTORSTORE_DIR)

    print("\nDone! Run 'streamlit run app.py' to launch the chatbot.")


if __name__ == "__main__":
    main()
