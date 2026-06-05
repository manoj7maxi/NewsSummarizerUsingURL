import os
import streamlit as st
from utils.loader import load_articles
from utils.splitter import split_documents
from utils.vector_store import create_vector_store, load_vector_store
from utils.llm_chain import get_qa_chain

st.set_page_config(page_title="AI News Research Assistant")

st.title("📰 AI News Research Assistant")
st.write("Paste news article URLs and ask questions.")

urls_text = st.text_area(
    "Enter up to 3 news URLs (one per line)",
    height=150
)

urls = [u.strip() for u in urls_text.split("\n") if u.strip()][:3]

if st.button("Process URLs"):
    with st.spinner("Processing articles..."):
        docs = load_articles(urls)
        chunks = split_documents(docs)
        vector_db = create_vector_store(chunks)
        st.session_state.vector_db = vector_db
        st.success("Articles processed successfully!")

question = st.text_input("Ask a question about the articles")

if question:
    vector_db = st.session_state.get("vector_db") or load_vector_store()

    if not vector_db:
        st.warning("Please process articles first.")
    else:
        chain = get_qa_chain(vector_db)
        with st.spinner("Generating answer..."):
            result = chain.invoke({"question": question})
            st.subheader("Answer")
            st.write(result["answer"])
            st.subheader("Sources")
            st.write(result["sources"])