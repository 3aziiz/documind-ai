import sys
sys.stdout.reconfigure(encoding="utf-8")

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from pathlib import Path

from langchain_community.vectorstores import FAISS

from src.chunker import chunk_documents
from src.embeddings import get_embeddings
from src.pdf_loader import extract_many
from src.vectorstore import search

docs = extract_many(sorted(Path("data").glob("*.pdf")))
store = FAISS.from_documents(chunk_documents(docs), get_embeddings())

q = "Pourquoi Amazon loue-t-il ses serveurs inutilisés ?"
for doc, score in search(store, q, k=10):
    m = doc.metadata
    print(f"{score:.3f} | {m['source']} p.{m['page']} | {doc.page_content[:90]!r}")