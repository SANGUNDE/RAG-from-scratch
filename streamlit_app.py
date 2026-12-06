import os
import uuid
import hashlib
import streamlit as st

'''
import functions from src/..
'''

st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📚",
    layout="wide"
)

st.title("📚 PDF RAG Chatbot")
st.caption("Upload a PDF and ask questions about its contents.")


if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag" not in st.session_state:
    st.session_state.rag = None

if "current_pdf_hash" not in st.session_state:
    st.session_state.current_pdf_hash = None

with st.sidebar:

    st.header("⚙️ Settings")

    topk = st.slider(
        "Top K Documents",
        min_value=1,
        max_value=10,
        value=3
    )

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"]
    )

    st.divider()

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()


if uploaded_file:

    os.makedirs("temp", exist_ok=True)

    file_hash = hashlib.md5(
        uploaded_file.getvalue()
    ).hexdigest()

    pdf_path = os.path.join(
        "temp",
        f"{uuid.uuid4().hex}.pdf"
    )

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    if (
        st.session_state.rag is None
        or st.session_state.current_pdf_hash != file_hash
    ):

        with st.spinner("Indexing PDF..."):

            retriever = DenseRetrival(
                documents=pdf_path,
                chunks_size=500,
                chunk_overlap=50
            )

            generator = DenseGenerator()

            st.session_state.rag = RAGPipeline(
                retriever=retriever,
                generator=generator,
                include_scores=True,
                topk=topk
            )

            st.session_state.current_pdf_hash = file_hash

            # Clear old conversation when PDF changes
            st.session_state.messages = []

        st.success("PDF indexed successfully!")

    st.info(
        f"Loaded PDF: {uploaded_file.name}"
    )


for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


query = st.chat_input(
    "Ask a question about the uploaded PDF..."
)


if query:

    if st.session_state.rag is None:

        st.warning(
            "Please upload a PDF first."
        )

    else:

        
        st.session_state.rag.topk = topk

        with st.chat_message("user"):

            st.markdown(query)

        st.session_state.messages.append(
            {
                "role": "user",
                "content": query
            }
        )

        with st.chat_message("assistant"):

            try:

                with st.spinner(
                    "Retrieving documents and generating answer..."
                ):

                    result = st.session_state.rag.answer(
                        query
                    )

                response = result["response"]

                st.markdown(response)

                with st.expander("📖 Sources"):

                    st.subheader("Source Pages")

                    for page in result["sources"]:
                        st.write(
                            f"Page {page}"
                        )

                    if "scores" in result:

                        st.divider()

                        st.subheader(
                            "Similarity Scores"
                        )

                        for idx, score in enumerate(
                            result["scores"],
                            start=1
                        ):
                            st.write(
                                f"Chunk {idx}: {score:.4f}"
                            )

                    st.divider()

                    st.subheader(
                        "Retrieved Chunks"
                    )

                    for idx, doc in enumerate(
                        result["retrieved_documents"],
                        start=1
                    ):

                        st.markdown(
                            f"**Chunk {idx}**"
                        )

                        st.write(doc)

                        st.divider()

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response
                    }
                )

            except Exception as e:

                st.error(
                    f"An error occurred: {str(e)}"
                )
