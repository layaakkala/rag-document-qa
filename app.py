"""Streamlit interface: streamlit run app.py"""
from pathlib import Path

import streamlit as st

from src.rag import build_store, generate_answer

ROOT = Path(__file__).parent

st.title("Document Q&A Assistant (RAG)")
folder = ROOT / "docs"
provider = st.sidebar.selectbox("Answer mode", ["extractive", "openai", "anthropic"])
k = st.sidebar.slider("Passages to retrieve (k)", 1, 6, 3)


@st.cache_resource
def get_store():
    return build_store(folder)


store = get_store()
st.caption(f"{len(store.chunks)} chunks indexed · embeddings: {store.embedder.backend}")
question = st.text_input("Ask a question about the documents")
if question:
    results = store.search(question, k=k)
    st.subheader("Answer")
    st.write(generate_answer(question, results, provider))
    with st.expander("Retrieved passages"):
        for chunk, score in results:
            st.markdown(f"**{chunk.source}** (similarity {score:.2f})")
            st.write(chunk.text)
