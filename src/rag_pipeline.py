class RAGPipeline:

    def __init__(
        self,
        retriever: DenseRetrival,
        generator: DenseGenerator,
        include_scores: bool = False,
        topk: int = 3
    ):

        self.retriever = retriever
        self.generator = generator
        self.include_scores = include_scores
        self.topk = topk

    def format_prompt(
        self,
        retrieved
    ):

        content = []

        for idx, doc in enumerate(retrieved, start=1):

            content.append(
                f"[Document {idx}]\n{doc}"
            )

        return "\n\n".join(content)

    def prompt(
        self,
        query,
        context
    ):
        """
        Construct prompt
        """

        return f"""
You are a helpful assistant.

Use only the provided context.

If the answer cannot be found in the context,
respond exactly:

"I don't have enough information to answer this question."

Do not use external knowledge.

Context:
{context}

Question:
{query}

Answer:
"""

    def answer(
        self,
        query
    ):

        refs, retrieved_docs, scores = self.retriever.retrieve(
            query=query,
            topk=self.topk
        )

        context = self.format_prompt(
            retrieved_docs
        )

        prompt = self.prompt(
            query,
            context
        )

        response = self.generator.generate(
            prompt,
            max_tokens=200
        )

        result = {
            "query": query,
            "retrieved_documents": retrieved_docs,
            "prompt": prompt,
            "response": response,
            "sources": [
                ref["page"]
                for ref in refs
            ]
        }

        if self.include_scores:
            result["scores"] = scores

        return result
