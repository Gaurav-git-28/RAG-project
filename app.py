import os
import tempfile

import streamlit as st

import rag

st.set_page_config(page_title="RAG Book Assistant", page_icon="📚", layout="wide")
st.title("📚 Chat with Your PDF Book")

if not rag.has_api_key():
    st.error("GEMINI_API_KEY is not set. Copy .env.example to .env, add your key and restart the app.")
    st.stop()


# Cached so the models don't reload on every click
@st.cache_resource
def get_models():
    return rag.get_embeddings(), rag.get_llm()


embedding_model, llm = get_models()


def index_upload(uploaded_file):
    # PyPDFLoader needs a real file path, so write the upload to disk first
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
    try:
        return rag.load_or_create_index(tmp_file.name, embedding_model, uploaded_file.name)
    finally:
        os.remove(tmp_file.name)


def show_passages(passages):
    with st.expander("View Retrieved Book Passages"):
        for i, (page, text) in enumerate(passages, 1):
            st.markdown(f"**Chunk {i} (Page {page}):**")
            st.text(text)


if "messages" not in st.session_state:
    st.session_state["messages"] = []

with st.sidebar:
    st.header("1. Upload Your Book")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    if uploaded_file is not None and st.button("Process & Index Book", type="primary"):
        try:
            with st.spinner("Reading and indexing book..."):
                st.session_state["vectorstore"] = index_upload(uploaded_file)
            st.session_state["current_book"] = uploaded_file.name
            st.session_state["messages"] = []
        except Exception as e:
            st.error(f"Could not index this PDF: {e}")

    if "current_book" in st.session_state:
        st.success(f"Chatting with **{st.session_state['current_book']}**")

    if st.button("Clear Chat History"):
        st.session_state["messages"] = []
        st.rerun()

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("passages"):
            show_passages(message["passages"])

if query := st.chat_input("Ask a question about your uploaded book..."):
    if "vectorstore" not in st.session_state:
        st.warning("Please upload a PDF book in the sidebar and click **Process & Index Book** first.")
        st.stop()

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching book and generating answer..."):
                text, docs = rag.answer(
                    st.session_state["vectorstore"], llm, query, st.session_state["messages"]
                )
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.stop()

        passages = [(rag.page_number(d), d.page_content) for d in docs]
        st.markdown(text)
        show_passages(passages)

    st.session_state["messages"] += [
        {"role": "user", "content": query},
        {"role": "assistant", "content": text, "passages": passages},
    ]
