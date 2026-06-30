"""
document_loader.py
-------------------
Loads personal documents (PDF, DOCX, TXT, MD) from the /data folder,
extracts raw text, and splits it into overlapping chunks ready for
embedding. This is Stage 1 of the RAG pipeline: Document Loading &
Preprocessing.
"""

import os
import re
from pathlib import Path
from typing import List, Dict

from pypdf import PdfReader
from docx import Document as DocxDocument


def load_pdf(file_path: str) -> str:
    """Extract raw text from a PDF file, page by page."""
    reader = PdfReader(file_path)
    pages_text = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages_text.append(text)
    return "\n".join(pages_text)


def load_docx(file_path: str) -> str:
    """Extract raw text from a .docx file, including tables."""
    doc = DocxDocument(file_path)
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells)
            if row_text.strip(" |"):
                parts.append(row_text)
    return "\n".join(parts)


def load_txt(file_path: str) -> str:
    """Extract raw text from a .txt or .md file."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def clean_text(text: str) -> str:
    """Basic preprocessing: normalize whitespace, strip control chars."""
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_all_documents(data_dir: str) -> List[Dict]:
    """
    Walk the data directory and load every supported file.
    Returns a list of {"source": filename, "text": cleaned_text}.
    """
    loaders = {
        ".pdf": load_pdf,
        ".docx": load_docx,
        ".txt": load_txt,
        ".md": load_txt,
    }

    documents = []
    data_path = Path(data_dir)

    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    for file_path in sorted(data_path.iterdir()):
        ext = file_path.suffix.lower()
        if ext in loaders:
            try:
                raw_text = loaders[ext](str(file_path))
                cleaned = clean_text(raw_text)
                if cleaned:
                    documents.append({
                        "source": file_path.name,
                        "text": cleaned
                    })
                    print(f"Loaded: {file_path.name} ({len(cleaned)} chars)")
                else:
                    print(f"Warning: {file_path.name} produced no extractable text")
            except Exception as e:
                print(f"Error loading {file_path.name}: {e}")

    if not documents:
        raise ValueError(
            f"No documents found in {data_dir}. "
            f"Add your CV/portfolio files (.pdf, .docx, .txt, .md) there."
        )

    return documents


def chunk_text(text: str, source: str, chunk_size: int = 500, overlap: int = 100) -> List[Dict]:
    """
    Split text into overlapping word-based chunks.
    Overlap preserves context across chunk boundaries, which matters
    a lot for CV-style documents where a bullet point's meaning depends
    on the heading above it (e.g. "Skills" section, "Experience" section).
    """
    words = text.split()
    chunks = []
    start = 0
    chunk_id = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunk_str = " ".join(chunk_words)

        chunks.append({
            "id": f"{source}_chunk{chunk_id}",
            "source": source,
            "text": chunk_str
        })

        chunk_id += 1
        if end == len(words):
            break
        start += (chunk_size - overlap)

    return chunks


def build_chunks_from_directory(data_dir: str, chunk_size: int = 500, overlap: int = 100) -> List[Dict]:
    """Full preprocessing pipeline: load all docs -> chunk each -> flatten."""
    documents = load_all_documents(data_dir)
    all_chunks = []
    for doc in documents:
        doc_chunks = chunk_text(doc["text"], doc["source"], chunk_size, overlap)
        all_chunks.extend(doc_chunks)
    print(f"\nTotal chunks created: {len(all_chunks)}")
    return all_chunks


if __name__ == "__main__":
    # Quick manual test
    chunks = build_chunks_from_directory("data")
    for c in chunks[:3]:
        print(f"\n--- {c['id']} ---\n{c['text'][:200]}...")
