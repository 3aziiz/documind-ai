import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def clean_text(text):
    """Nettoie les espaces et retours à la ligne parasites des PDF."""
    text = re.sub(r"(?m)^[ \t]*\d{1,3}[ \t]*$\n?", "", text)  # numéros de diapo isolés
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_documents(documents, chunk_size=800, chunk_overlap=150, min_length=50):
    """Découpe les pages en chunks en conservant les métadonnées (source, page)."""
    cleaned = [
        Document(page_content=clean_text(d.page_content), metadata=dict(d.metadata))
        for d in documents
    ]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(cleaned)

    # On enlève les chunks trop courts (titres seuls, numéros de page...)
    chunks = [c for c in chunks if len(c.page_content) >= min_length]

    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i

    return chunks