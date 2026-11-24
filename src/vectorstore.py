import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from langchain_community.vectorstores import FAISS

from src.embeddings import get_embeddings

INDEX_DIR = "faiss_index"


def build_index(chunks, embeddings=None, index_dir=INDEX_DIR):
    """Calcule les embeddings des chunks, crée l'index FAISS et le sauvegarde."""
    embeddings = embeddings or get_embeddings()
    store = FAISS.from_documents(chunks, embeddings)
    store.save_local(index_dir)
    return store


def load_index(embeddings=None, index_dir=INDEX_DIR):
    """Recharge un index sauvegardé."""
    embeddings = embeddings or get_embeddings()
    return FAISS.load_local(
        index_dir, embeddings, allow_dangerous_deserialization=True
    )


def search(store, question, k=4):
    """Retourne les k chunks les plus proches, avec un score de similarité cosinus."""
    results = store.similarity_search_with_score(question, k=k)
    return [(doc, 1 - float(dist) / 2) for doc, dist in results]