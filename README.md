# Retrieval-Augmented Generation (RAG) Pipeline from Scratch

A modular Retrieval-Augmented Generation (RAG) pipeline built from scratch in Python using document loading, recursive text splitting, dense embeddings, **ChromaDB** for vector storage and retrieval, and a local or hosted language model for grounded answer generation.

## Overview

Standard Large Language Models (LLMs) rely on parametric memory and can hallucinate or lack domain-specific context. This project implements a complete RAG workflow end to end:

1. **Document Ingestion:** Extracts raw text from source documents (such as PDFs or text files).
2. **Text Chunking:** Splits long documents into overlapping chunks using a recursive text splitter to preserve local context across chunk boundaries.
3. **Embedding & Indexing:** Converts text chunks into dense vector embeddings and stores them persistently in **ChromaDB**.
4. **Semantic Retrieval:** Embeds the user query and retrieves the top-$k$ most relevant chunks from ChromaDB via vector similarity search.
5. **Grounded Generation:** Injects the retrieved context into a structured prompt so the language model answers based on the provided sources.

## Project Structure

```text
rag-from-scratch/
├── data/                  # Source documents (e.g., PDFs, TXT files) | place your documents here 
├── chroma_db/             # Persisted ChromaDB vector store (gitignored)
├── src/
│   ├── read and chunk.py          # Document parsing (text extraction ) and chunking (splitting into smaller pieces )
│   ├── embedding and storage.py       # ChromaDB collection setup, upsert, and query
│   ├── DenseRetrieval.py      # dense retriever setup
│   └── generator.py       # Prompt construction and LLM inference
├── pipeline.py            # End-to-end ingestion and query runner
├── requirements.txt       # Python dependencies
└── README.md
