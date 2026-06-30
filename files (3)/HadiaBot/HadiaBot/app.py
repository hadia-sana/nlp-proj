"""
app.py
------
Streamlit chat interface for the personal RAG chatbot.
Run locally with:  streamlit run app.py
"""

import os
import streamlit as st
from dotenv import load_dotenv

# Ensure .env values override any existing environment variables
load_dotenv(override=True)

from vector_store import configure_gemini, load_vector_store, MOCK_MODE
from rag_chain import generate_response

# ---------- CONFIG: personalize these two lines ----------
BOT_NAME = "HadiaBot"          # <-- change to your chatbot's name
OWNER_NAME = "Hadia"           # <-- change to your name
# -----------------------------------------------------------

st.set_page_config(page_title=BOT_NAME, page_icon="\U0001F4AC", layout="centered")


@st.cache_resource
def init_pipeline():
    """Load API key, configure Gemini, and load the FAISS vector store once.
    In MOCK_MODE, no API key is required at all."""
    if MOCK_MODE:
        configure_gemini(None)
    else:
        # Prefer environment variable (local .env). Only try Streamlit secrets
        # if the env var isn't set. Accessing `st.secrets` may raise if no
        # secrets file exists, so wrap it safely.
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            try:
                api_key = st.secrets.get("GEMINI_API_KEY")
            except Exception:
                api_key = None

        if not api_key:
            st.error(
                "GEMINI_API_KEY is missing. Add it to a .env file locally, "
                "or to Streamlit Secrets when deployed."
            )
            st.stop()

        configure_gemini(api_key)

    index, metadata = load_vector_store("vectorstore")
    return index, metadata


index, metadata = init_pipeline()

if MOCK_MODE:
    st.warning(
        "**MOCK MODE** — running offline with fake embeddings/generation for testing. "
        "Set `MOCK_MODE=false` and add a real `GEMINI_API_KEY` for actual AI responses.",
        icon="\u26A0\uFE0F"
    )

st.title(f"\U0001F4AC {BOT_NAME}")
st.caption(f"Ask me anything about {OWNER_NAME}'s background, skills, and projects.")

if "history" not in st.session_state:
    st.session_state.history = []  # list of {"user":..., "assistant":..., "bot_name":...}

# Render past messages
for turn in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(turn["user"])
    with st.chat_message("assistant"):
        st.markdown(turn["assistant"])

# Chat input
user_query = st.chat_input(f"Ask {BOT_NAME} something...")

if user_query:
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = generate_response(
                query=user_query,
                index=index,
                metadata=metadata,
                history=st.session_state.history,
                bot_name=BOT_NAME,
                owner_name=OWNER_NAME,
                top_k=3
            )
        st.markdown(result["answer"])
        if result["sources"]:
            with st.expander("Sources used"):
                st.write(", ".join(set(result["sources"])))

    st.session_state.history.append({
        "user": user_query,
        "assistant": result["answer"],
        "bot_name": BOT_NAME
    })

# Sidebar
with st.sidebar:
    st.header(f"About {BOT_NAME}")
    st.write(
        f"{BOT_NAME} is a Retrieval-Augmented Generation (RAG) chatbot built on "
        f"{OWNER_NAME}'s personal CV and portfolio documents."
    )
    st.write("**Pipeline:** Document Loading -> Chunking -> Gemini Embeddings -> "
             "FAISS Retrieval -> Prompt Engineering -> Gemini Generation")
    if st.button("Clear conversation"):
        st.session_state.history = []
        st.rerun()
import os
print("Gemini Key:", os.getenv("GEMINI_API_KEY"))
print("Mock Mode:", os.getenv("MOCK_MODE"))
