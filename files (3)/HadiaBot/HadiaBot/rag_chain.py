"""
rag_chain.py
------------
Stages 5 & 6 of the RAG pipeline: Prompt Engineering and LLM-based
Response Generation. Combines retrieved context chunks with the
conversation history into a single, carefully structured prompt sent
to Gemini, and returns a grounded, context-aware answer.
"""

import os
from vector_store import search, MOCK_MODE
from mock_provider import mock_generate_response

if not MOCK_MODE:
    import google.generativeai as genai

GENERATION_MODEL = "models/gemini-2.5-flash"  # supported Gemini generation model

SYSTEM_INSTRUCTIONS = """You are {bot_name}, a personal AI assistant representing {owner_name}.

Your job is to answer questions about {owner_name} using ONLY the context provided below,
which is retrieved from {owner_name}'s real CV, portfolio, and project documents.

Rules:
1. Base every answer strictly on the provided context. Do not invent facts, dates, or
   skills that are not present in the context.
2. If the answer isn't in the context, say so honestly (e.g. "That isn't in my records
   yet, but I can tell you about...") instead of making something up.
3. Speak in first person as if you ARE {owner_name}'s assistant, in a friendly,
   professional tone suitable for recruiters, collaborators, or visitors.
4. Keep answers concise and well-structured. Use bullet points for lists (skills,
   projects, experience).
5. Use the conversation history to understand follow-up questions (e.g. "tell me more
   about that") but always ground the actual facts in the retrieved context below.
"""


def format_history(history: list, max_turns: int = 5) -> str:
    """Format the last few turns of conversation for inclusion in the prompt."""
    if not history:
        return "No previous conversation."

    recent = history[-max_turns:]
    lines = []
    for turn in recent:
        lines.append(f"User: {turn['user']}")
        lines.append(f"{turn.get('bot_name', 'Assistant')}: {turn['assistant']}")
    return "\n".join(lines)


def build_prompt(query: str, retrieved_chunks: list, history: list, bot_name: str, owner_name: str) -> str:
    """
    Stage 5: Prompt Engineering.
    Assembles system instructions + retrieved context + chat history + the
    new question into one structured prompt for the LLM.
    """
    context_block = "\n\n".join(
        f"[Source: {c['source']} | relevance: {c['score']:.2f}]\n{c['text']}"
        for c in retrieved_chunks
    ) if retrieved_chunks else "No relevant context was found for this query."

    history_block = format_history(history)

    prompt = f"""{SYSTEM_INSTRUCTIONS.format(bot_name=bot_name, owner_name=owner_name)}

--- RETRIEVED CONTEXT ---
{context_block}

--- CONVERSATION HISTORY ---
{history_block}

--- CURRENT QUESTION ---
{query}

Answer as {bot_name}:"""

    return prompt


def generate_response(query: str, index, metadata, history: list,
                       bot_name: str = "MyBot", owner_name: str = "the user",
                       top_k: int = 3) -> dict:
    """
    Full RAG pipeline for a single turn:
      1. Retrieve top_k relevant chunks for the query (Stage 4)
      2. Build a grounded prompt (Stage 5)
      3. Generate a response with Gemini (Stage 6)
    Returns the answer plus the sources used, for transparency.
    """
    retrieved_chunks = search(query, index, metadata, top_k=top_k)

    prompt = build_prompt(query, retrieved_chunks, history, bot_name, owner_name)

    if MOCK_MODE:
        answer = mock_generate_response(prompt, retrieved_chunks, bot_name)
    else:
        model = genai.GenerativeModel(GENERATION_MODEL)
        response = model.generate_content(prompt)
        answer = response.text.strip()

    return {
        "answer": answer,
        "sources": [c["source"] for c in retrieved_chunks],
        "chunks_used": retrieved_chunks
    }
