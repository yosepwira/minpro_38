import streamlit as st
from rag_agent.agent import Agent
from rag_agent.vectordb import VectorDB
from rag_agent.embeddings import Embeddings
from rag_agent.config import EMBEDDING_MODEL, INDEX_DIR
from rag_agent.ingest import fetch_wikipedia_pages, prepare_documents
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


st.set_page_config(page_title="Agentic RAG Chatbot (ID)", page_icon="🇮🇩")
st.title("🇮🇩 Agentic RAG Chatbot — Sejarah + API")

agent = Agent()

with st.sidebar:
    st.header("Knowledge Base")
    add_title = st.text_input("Tambah halaman Wikipedia (judul ID):", "Proklamasi Kemerdekaan Indonesia")
    if st.button("Ingest"):
        pages = fetch_wikipedia_pages([add_title])
        docs = prepare_documents(pages)
        emb = Embeddings(EMBEDDING_MODEL).embed([d["text"] for d in docs])
        VectorDB(INDEX_DIR).load().add(emb, docs)
        st.success(f"Ditambahkan {len(docs)} chunk dari '{add_title}'")

q = st.text_input("Tanya sesuatu:", "Apa isi pokok Proklamasi 17 Agustus 1945?")
if st.button("Kirim"):
    st.write(agent.ask(q))