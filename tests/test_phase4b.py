import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from sentence_transformers import SentenceTransformer

from src.embeddings import MODEL_NAME, get_embeddings

emb = get_embeddings()
raw = SentenceTransformer(MODEL_NAME, device="cpu")

question = "Quelles sont les caractéristiques du cloud ?"

# 1) Les préfixes sont-ils bien appliqués par LangChain ?
q_lc = np.array(emb.embed_query(question))
q_avec = raw.encode("query: " + question, normalize_embeddings=True)
q_sans = raw.encode(question, normalize_embeddings=True)
print("LangChain vs avec préfixe :", round(float(q_lc @ q_avec), 4))
print("LangChain vs sans préfixe :", round(float(q_lc @ q_sans), 4))

# 2) Classement avec des passages plus nets
passages = [
    "Le cloud computing présente cinq caractéristiques essentielles : libre-service à la demande, accès réseau large, mise en commun des ressources, élasticité rapide et service mesuré.",
    "Le cloud computing permet d'utiliser des serveurs distants via Internet.",
    "La recette du gâteau au chocolat nécessite trois oeufs et 200 g de sucre.",
]
p = np.array(emb.embed_documents(passages))
scores = p @ q_lc
print("\nSimilarité avec la question :")
for s, t in zip(scores, passages):
    print(f"{s:.3f}  {t[:80]}")