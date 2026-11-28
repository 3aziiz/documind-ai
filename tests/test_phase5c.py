import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import time

from src.llm import get_llm
from src.rag import answer_question
from src.vectorstore import load_index

store = load_index()
llm = get_llm()

# (question, ce qu'on attend)
tests = [
    ("Quelle est la différence entre un hyperviseur de type 1 et de type 2 ?",
     "chapitre3 p.7"),
    ("Quelles sont les trois générations de techniques de virtualisation ?",
     "chapitre3 p.8"),
    ("Qu'est-ce que le NFV ?",
     "chapitre3 p.15"),
    ("Quels hyperviseurs open source sont cités dans le cours ?",
     "chapitre3 p.9 et p.10 (plusieurs chunks)"),
    ("De quel type est l'hyperviseur KVM ?",
     "chapitre3 p.9 : Type 2 selon le cours"),
    ("Qu'est-ce que le service mesuré ?",
     "cours.pdf p.19 (pas de mélange avec l'autre PDF)"),
    ("Quelles sont les caractéristiques essentielles du cloud computing ?",
     "cours.pdf p.14-15"),
    ("Quel est le prix de VMware ESXi ?",
     "refus (sujet proche, mais info absente)"),
    ("Quelle est la recette du gâteau au chocolat ?",
     "refus (score)"),
]

for q, expected in tests:
    start = time.time()
    res = answer_question(store, llm, q)
    elapsed = time.time() - start

    print("\n" + "=" * 70)
    print("Question :", q)
    print("Attendu  :", expected)
    print(f"Refus    : {res['refused']} (raison : {res['reason']}, meilleur score : {res['best_score']})")
    print("Réponse  :", res["answer"])
    for s in res["sources"]:
        print(f"  - {s['source']} p.{s['page']} (score {s['score']})")
    print(f"Temps    : {elapsed:.1f} s")