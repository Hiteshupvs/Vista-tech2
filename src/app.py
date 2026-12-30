import streamlit as st # type: ignore
from rag_chat import (
    retrieve_documents,
    generate_answer,
    log_low_confidence,
    LOW_RETRIEVAL_THRESHOLD)
from summarizer import load_documents, summarize_document

# 1. PAGE CONFIGURATION
st.set_page_config(
    page_title="AskTheDocs",
    page_icon="📚",
    layout="wide")

# 2. APPLICATION HEADER
st.title("📚 AskTheDocs")
st.caption("Your Kubernetes documentation assistant powered by Retrieval-Augmented Generation.")

# 3. SIDEBAR
with st.sidebar:
    st.header("About AskTheDocs")
    st.write("Kubernetes Documentation Assistant")
    st.markdown("---")
    mode = st.radio("Select Mode", ["Q&A Mode", "Summary Mode"])
    st.markdown("---")
    st.write("**Technology Stack**")
    st.write("- Sentence Transformers")
    st.write("- FAISS Vector Search")
    st.write("- Cross-Encoder Reranking")
    st.write("- Ollama (Llama 3.2)")
    st.write("- Streamlit")
    st.markdown("---")
    st.write(f"**Retrieval threshold:** {LOW_RETRIEVAL_THRESHOLD}")
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# 4. Q&A MODE
if mode == "Q&A Mode":
    st.info("Ask questions about Kubernetes concepts, workloads, networking, storage and more.")
    if "messages" not in st.session_state:
        st.session_state.messages = []
    for message in st.session_state.messages:
        with st.chat_message("user"):
            st.write(message["question"])
        with st.chat_message("assistant"):
            st.markdown(message["answer"])
            if message["documents"]:
                with st.expander("📄 Retrieved Source Documents"):
                    for i, doc in enumerate(message["documents"], start=1):
                        st.markdown(f"**[Source {i}] {doc['title']}**")
                        st.caption(f"FAISS Score: {doc['score']:.4f} | Reranker Score: {doc['rerank_score']:.4f}")
                        st.caption(f"File: {doc['source']}")
                        st.caption(f"Chunk ID: {doc['chunk_id']}")
                        st.write(doc["content"][:2000])
                        st.markdown("---")
            if message["score"] is not None:
                st.caption(f"Maximum FAISS similarity: {message['score']:.4f}")
    question = st.chat_input("Ask a question about Kubernetes...")
    if question:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching Kubernetes documentation..."):
                    documents = retrieve_documents(question)
                if not documents:
                    log_low_confidence(question, 0.0)
                    answer = "I don't know based on the available Kubernetes documentation. No relevant documents were retrieved."
                    max_score = 0.0
                else:
                    max_score = documents[0]["max_faiss_score"]
                    if max_score < LOW_RETRIEVAL_THRESHOLD:
                        log_low_confidence(question, max_score)
                        answer = "I don't know based on the available Kubernetes documentation. The retrieved documents are not sufficiently relevant to answer your question."
                    else:
                        with st.spinner("Generating answer using Ollama..."):
                            answer = generate_answer(question, documents)
                st.markdown(answer)
                if documents:
                    with st.expander("📄 Retrieved Source Documents"):
                        for i, doc in enumerate(documents, start=1):
                            st.markdown(f"**[Source {i}] {doc['title']}**")
                            st.caption(f"FAISS Score: {doc['score']:.4f} | Reranker Score: {doc['rerank_score']:.4f}")
                            st.caption(f"File: {doc['source']}")
                            st.caption(f"Chunk ID: {doc['chunk_id']}")
                            st.write(doc["content"][:2000])
                            st.markdown("---")
                st.caption(f"Maximum FAISS similarity: {max_score:.4f}")
                st.session_state.messages.append({
                    "question": question,
                    "answer": answer,
                    "documents": documents,
                    "score": max_score})
            except Exception as error:
                answer = "An unexpected error occurred. Please check the application and try again."
                st.error(answer)
                st.exception(error)
                st.session_state.messages.append({
                    "question": question,
                    "answer": answer,
                    "documents": [],
                    "score": None})

# 5. SUMMARY MODE
else:
    st.info("Select a Kubernetes documentation page to generate a concise 5-bullet summary.")
    try:
        @st.cache_data
        def get_documents():
            return load_documents()
        documents = get_documents()
        document_titles = sorted([doc["title"] for doc in documents])
        selected_title = st.selectbox("Select Kubernetes Documentation Page", document_titles)
        selected_document = next(doc for doc in documents if doc["title"] == selected_title)
        st.markdown(f"**Selected document:** {selected_document['title']}")
        st.caption(f"Content length: {len(selected_document['content']):,} characters")
        st.caption(f"Source: {selected_document['source']}")
        if st.button("📝 Generate Summary", type="primary"):
            with st.spinner("Reading documentation and generating summary using Ollama..."):
                summary = summarize_document(selected_document["content"])
            st.subheader("📌 Five-Point Summary")
            st.markdown(summary)
            st.caption(f"Source document: {selected_document['title']}")
            st.caption(f"Source file: {selected_document['source']}")
    except Exception as error:
        st.error("Unable to generate the summary. Please check Ollama and the application.")
        st.exception(error)