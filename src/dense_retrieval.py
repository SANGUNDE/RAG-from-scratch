class DenseRetrival:

    def __init__(
        self,
        documents,
        chunks_size,
        chunk_overlap,
        pages=None,
        embedding_class=SentenceTransformer,
        model="all-MiniLM-L6-v2"
    ):

        self.emb_model = embedding_class(model)

        self.chunks = read_and_chunk(
            documents,
            chunks_size,
            chunk_overlap,
            pages
        )

        self.collection = emb_and_storage(
            self.chunks,
            model
        )

    def retrieve(
        self,
        query: str,
        topk: int = 3
    ):

        emb_query = self.emb_model.encode(query)

        result = self.collection.query(
            query_embeddings=[
                emb_query.tolist()
            ],
            n_results=topk
        )

        if not result["documents"]:
            return [], [], []

        return (
            result["metadatas"][0],
            result["documents"][0],
            result.get("distances", [[]])[0]
        )
