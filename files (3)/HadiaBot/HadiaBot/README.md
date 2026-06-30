# HadiaBot — Personal RAG Chatbot

## Student Information
- **Student Name:** Hadia [Your Full Name]
- **Student ID:** [Your Student ID]
- **Project Title:** Personal RAG Chatbot (NLP Semester Project, CC438)
- **Chatbot Name:** HadiaBot
- **Course:** Natural Language Processing — Spring 2026, UMT Lahore

## Brief Project Description
HadiaBot is a Retrieval-Augmented Generation (RAG) chatbot built on my own personal
CV, portfolio, and project documents (data folder). It answers questions about my
background, skills, and projects (such as Hunger Eats, LegacySecure Bank, and ProLink)
by retrieving relevant text chunks from a FAISS vector index and generating grounded,
context-aware answers using Google's Gemini LLM.

### Pipeline Overview
1. **Document Loading & Preprocessing** (`document_loader.py`) — loads PDF/DOCX/TXT
   files from `data/`, cleans text, and splits it into overlapping chunks.
2. **Embedding Generation** (`vector_store.py`) — converts each chunk into a vector
   using Gemini's free `text-embedding-004` model.
3. **Vector Database** (`vector_store.py`) — stores embeddings in a local FAISS index
   for fast similarity search.
4. **Retrieval** (`vector_store.search`) — embeds the user's query and retrieves the
   top-k most similar chunks.
5. **Prompt Engineering** (`rag_chain.build_prompt`) — combines retrieved context,
   conversation history, and the question into a structured prompt that grounds the
   LLM's answer and discourages hallucination.
6. **LLM Response Generation** (`rag_chain.generate_response`) — Gemini 1.5 Flash
   generates the final answer in HadiaBot's persona.
7. **History Maintenance** — Streamlit session state stores the conversation so
   follow-up questions ("tell me more about that") work correctly.
8. **Interface** (`app.py`) — a Streamlit chat UI.

## Deployment Link
[ADD YOUR DEPLOYMENT LINK HERE AFTER DEPLOYING — see Deployment section below]

## Quick Start (Test Offline First — Recommended)

Before getting an API key, verify the whole pipeline works on your machine:

```bash
pip install -r requirements.txt
python test_pipeline.py
```

This runs the full pipeline (load → chunk → embed → index → retrieve → generate)
using fake offline embeddings (`MOCK_MODE=true`, the default) — **no API key, no
internet calls beyond pip install needed.** If you see "ALL CHECKS PASSED", every
stage of your RAG architecture is wired correctly. You can even run
`streamlit run app.py` right now in mock mode and chat with it — you'll see a
"MOCK MODE" banner and raw retrieved-chunk listings instead of real AI answers.

Once that passes, follow the steps below to switch on real Gemini responses.

## Setup & Local Run Instructions (Real Mode)

### 1. Clone/extract the project and install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get a free Gemini API key
Visit https://aistudio.google.com/apikey and create a free API key.

### 3. Add your API key
Copy `.env.example` to `.env`, paste your key, and set `MOCK_MODE=false`:
```
GEMINI_API_KEY=your_actual_key_here
MOCK_MODE=false
```

### 4. Add your personal data
Replace `data/sample_cv.txt` with your real CV/portfolio files. Supported formats:
`.pdf`, `.docx`, `.txt`, `.md`. You can add multiple files.

### 5. Build the vector index (run once, and again after changing /data)
```bash
python build_index.py
```
This creates `vectorstore/index.faiss` and `vectorstore/metadata.pkl` using real
Gemini embeddings this time.

### 6. Run the chatbot
```bash
streamlit run app.py
```
Open the local URL Streamlit prints (usually http://localhost:8501).

## Deployment (Streamlit Community Cloud — free)
1. Push this project to a public GitHub repository (include the `vectorstore/`
   folder you generated in step 5, or regenerate it via a build step).
2. Go to https://share.streamlit.io, sign in with GitHub, and click "New app".
3. Select your repo, branch, and set the main file to `app.py`.
4. Under **Advanced settings -> Secrets**, add:
   ```
   GEMINI_API_KEY = "your_actual_key_here"
   ```
5. Click **Deploy**. Copy the live URL into the "Deployment Link" section above
   and into your final ZIP submission.

## Project Structure
```
HadiaBot/
├── app.py                 # Streamlit chat interface
├── build_index.py         # One-time script to build the FAISS index
├── test_pipeline.py       # Offline self-test (run this first!)
├── document_loader.py     # Stage 1: loading + preprocessing
├── vector_store.py        # Stages 2-4: embeddings, FAISS, retrieval
├── rag_chain.py            # Stages 5-6: prompt engineering + generation
├── mock_provider.py        # Offline fake embeddings/generation for testing
├── data/                  # Your personal CV/portfolio documents
├── vectorstore/           # Generated FAISS index + metadata (after build_index.py)
├── requirements.txt
├── .env.example
└── README.md
```

## Notes
- Personalize `BOT_NAME` and `OWNER_NAME` at the top of `app.py` before submission.
- The Gemini free tier is sufficient for this project's scope and rate limits.
- Remove `data/sample_cv.txt` once you've added your real documents.
