"""
test_pipeline.py
-----------------
Quick self-check that the full RAG pipeline works on your machine,
without needing Streamlit or a real API key. Run this FIRST after
installing requirements, before trying `streamlit run app.py`.

Usage:
    python test_pipeline.py
"""

import os
import shutil

os.environ["MOCK_MODE"] = "true"  # force offline mode for this test

from document_loader import build_chunks_from_directory
from vector_store import configure_gemini, embed_chunks, build_faiss_index, save_vector_store, load_vector_store
from rag_chain import generate_response


def main():
    print("Running offline pipeline self-test (MOCK_MODE)...\n")

    # 1. Load + chunk
    print("[1/5] Loading and chunking documents from data/ ...")
    chunks = build_chunks_from_directory("data")
    assert len(chunks) > 0, "No chunks created -- check data/ folder"
    print(f"   OK -- {len(chunks)} chunk(s) created\n")

    # 2. Embed
    print("[2/5] Generating (fake) embeddings...")
    configure_gemini(None)
    embedded = embed_chunks(chunks)
    assert len(embedded) == len(chunks), "Some chunks failed to embed"
    print(f"   OK -- {len(embedded)} chunk(s) embedded\n")

    # 3. Build + save index
    print("[3/5] Building and saving vector index...")
    test_dir = "_test_vectorstore"
    index = build_faiss_index(embedded)
    save_vector_store(embedded, index, test_dir)
    print("   OK -- index saved\n")

    # 4. Reload index from disk
    print("[4/5] Reloading vector index from disk...")
    index2, metadata2 = load_vector_store(test_dir)
    assert len(metadata2) == len(chunks), "Reloaded metadata count mismatch"
    print("   OK -- index reloaded successfully\n")

    # 5. Run a query through the full RAG chain
    print("[5/5] Running a sample query through retrieval + generation...")
    result = generate_response(
        query="What are my skills?",
        index=index2,
        metadata=metadata2,
        history=[],
        bot_name="TestBot",
        owner_name="Test User",
        top_k=2
    )
    assert result["answer"], "Generation returned empty answer"
    print("   OK -- got a response:")
    print("   " + result["answer"][:150].replace("\n", "\n   ") + "...\n")

    shutil.rmtree(test_dir, ignore_errors=True)

    print("=" * 50)
    print("ALL CHECKS PASSED. The pipeline works end-to-end.")
    print("Next steps:")
    print("  1. Replace data/sample_cv.txt with your real CV/portfolio files")
    print("  2. Get a free Gemini key: https://aistudio.google.com/apikey")
    print("  3. Put it in .env as GEMINI_API_KEY=...")
    print("  4. Set MOCK_MODE=false in .env")
    print("  5. Run: python build_index.py   (real embeddings this time)")
    print("  6. Run: streamlit run app.py")
    print("=" * 50)


if __name__ == "__main__":
    main()
