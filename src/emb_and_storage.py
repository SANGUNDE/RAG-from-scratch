import chromadb

def emb_and_storage(
    chunks: list[dict],
    model: str
):
    """
    Args:
        chunks: chunked documents
        model: embedding model

    Returns:
        Chroma collection
    """

    embedding_model = SentenceTransformer(model)

    texts = [
        chunk["content"]
        for chunk in chunks
    ]

    vectors = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    client = chromadb.PersistentClient(
        path="./chroma_db"
    )

    collection = client.get_or_create_collection(
        name=f"documents_{uuid.uuid4().hex[:8]}"
    )

    collection.add(
        ids=[
            str(i)
            for i in range(len(chunks))
        ],
        documents=texts,
        embeddings=vectors.tolist(),
        metadatas=[
            {
                "page": chunk["page"],
                "chunk_length": len(chunk["content"])
            }
            for chunk in chunks
        ]
    )

    return collection
