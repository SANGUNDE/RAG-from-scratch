import uuid
import PyPDF2
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

def read_and_chunk(
    document_path,
    chunk_size,
    chunk_overlap,
    pages=None
):
    """
    Args:
        document_path: Path to PDF file
        chunk_size: Maximum characters per chunk
        chunk_overlap: Overlapping characters
        pages: Number of pages to load (None = all)

    Returns:
        List of chunk dictionaries
    """

    pdf = PyPDF2.PdfReader(document_path)

    selected_pages = (
        pdf.pages
        if pages is None
        else pdf.pages[:pages]
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        is_separator_regex=False
    )

    chunks = []

    for page_num, page in enumerate(selected_pages):

        page_text = page.extract_text() or ""

        page_chunks = splitter.split_text(page_text)

        for chunk in page_chunks:
            chunks.append(
                {
                    "page": page_num + 1,
                    "content": chunk
                }
            )

    return chunks
