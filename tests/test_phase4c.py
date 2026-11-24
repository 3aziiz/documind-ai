import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from pathlib import Path

from src.chunker import chunk_documents
from src.pdf_loader import extract_many
from src.vectorstore import build_index, load_index, search

pdfs = list(Path("data").glob("*.pdf"))
chunks = chunk_documents(extract_many(pdfs))
print("Chunks à indexer :", len(chunks))

build_index(chunks)
print("Index sauvegardé dans faiss_index/")

store = load_index()
print("Index rechargé, vecteurs :", store.index.ntotal)

questions = [
    "Quelles sont les caractéristiques du cloud computing ?",
    "Qu'est-ce que le service mesuré ?",
    "Quelle est la recette du gâteau au chocolat ?",
]

for q in questions:
    print("\nQuestion :", q)
    for doc, score in search(store, q, k=3):
        m = doc.metadata
        print(f"  {score:.3f} | {m['source']} p.{m['page']} | {doc.page_content[:70]!r}")