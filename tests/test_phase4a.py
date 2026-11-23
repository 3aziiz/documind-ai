import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from src.embeddings import get_embeddings

emb = get_embeddings()

vec = emb.embed_query("Qu'est-ce que le cloud computing ?")
print("Dimension du vecteur :", len(vec))
print("Norme du vecteur     :", round(float(np.linalg.norm(vec)), 3))

question = "Quelles sont les caractéristiques du cloud ?"
passages = [
    "Le cloud offre un service mesuré : l'utilisation des ressources est surveillée et rapportée.",
    "La recette du gâteau au chocolat nécessite trois oeufs et 200 g de sucre.",
    "L'élasticité permet d'ajuster rapidement les ressources selon la demande.",
]

q = np.array(emb.embed_query(question))
p = np.array(emb.embed_documents(passages))
scores = p @ q  # produit scalaire = similarité cosinus (vecteurs normalisés)

print("\nSimilarité avec la question :")
for score, text in zip(scores, passages):
    print(f"{score:.3f}  {text}")