from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document


def extract_pdf(file, source_name=None):
    """Lit un PDF et retourne une liste de Document (un par page avec du texte).

    file : chemin du PDF (str ou Path) ou fichier ouvert (utile pour Streamlit plus tard)
    source_name : nom à afficher comme source ; déduit du chemin si absent
    """
    if source_name is None:
        source_name = Path(file).name

    reader = PdfReader(file)
    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:  # page vide ou image scannée : rien à extraire
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={"source": source_name, "page": page_number},
            )
        )

    return documents


def extract_many(pdf_paths):
    """Extrait plusieurs PDF et regroupe toutes les pages dans une seule liste."""
    all_documents = []
    for path in pdf_paths:
        all_documents.extend(extract_pdf(path))
    return all_documents


def find_low_text_pages(file, min_chars=80):
    """Pages dont le texte extrait est quasi vide : probablement du contenu en image."""
    reader = PdfReader(file)
    low = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if len(text) < min_chars:
            low.append(page_number)
    return low