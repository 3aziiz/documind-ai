import sys
from importlib.metadata import version

print("Python :", sys.version.split()[0])

packages = [
    "langchain",
    "langchain-community",
    "langchain-huggingface",
    "langchain-text-splitters",
    "sentence-transformers",
    "faiss-cpu",
    "pypdf",
    "streamlit",
    "python-dotenv",
]

for p in packages:
    try:
        print(f"OK  {p:28} {version(p)}")
    except Exception:
        print(f"KO  {p}")

import faiss
from sentence_transformers import SentenceTransformer
print("Imports faiss et sentence_transformers : OK")