import os
import time
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from src.llm import get_llm
from src.rag import answer_question
from src.vectorstore import load_index

store = load_index()
llm = get_llm()

questions = [
    "Quelles sont les caractéristiques essentielles du cloud computing ?",
    "Qu'est-ce que le service mesuré ?",
    "Quelle est la recette du gâteau au chocolat ?",
    "Quel est le prix d'un serveur AWS EC2 par heure ?",
]
for q in questions:
    start = time.time()
    res = answer_question(store, llm, q)
    elapsed = time.time() - start

    print("\n" + "=" * 70)
    print("Question :", q)
    print(f"Refus    : {res['refused']} (raison : {res['reason']}, meilleur score : {res['best_score']})")
    print("Réponse  :", res["answer"])
    for s in res["sources"]:
        print(f"  - {s['source']} p.{s['page']} (score {s['score']})")
    print(f"Temps    : {elapsed:.1f} s")