import sys
sys.stdout.reconfigure(encoding="utf-8")

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import json
from pathlib import Path

from langchain_community.vectorstores import FAISS

from src.chunker import chunk_documents
from src.embeddings import get_embeddings
from src.pdf_loader import extract_many
from src.vectorstore import search

CONFIGS = [(300, 50), (500, 100), (800, 150), (1200, 200)]
BASE_CONFIG = (800, 150)
KS = [1, 3, 5, 10]
THRESHOLDS = [0.78, 0.80, 0.82, 0.84, 0.86, 0.88, 0.90]
TOP = 10

questions = json.loads(Path("evaluation/questions.json").read_text(encoding="utf-8"))
answerable = [q for q in questions if q["type"] == "answerable"]
image_qs = [q for q in questions if q["type"] == "image"]
unanswerable = [q for q in questions if q["type"] == "unanswerable"]

docs = extract_many(sorted(Path("data").glob("*.pdf")))
emb = get_embeddings()


def is_correct(doc, q):
    return (doc.metadata["source"].lower() == q["source"].lower()
            and doc.metadata["page"] in q["pages"])


def first_correct(results, q):
    """(rang, score) du premier chunk correct, ou (None, None)."""
    for rank, (doc, score) in enumerate(results, start=1):
        if is_correct(doc, q):
            return rank, score
    return None, None


def retrieval_report(qs, results_by_id):
    if not qs:
        return {k: 0.0 for k in KS}, 0.0
    ranks = [first_correct(results_by_id[q["id"]], q)[0] for q in qs]
    hits = {k: sum(r is not None and r <= k for r in ranks) / len(qs) for k in KS}
    mrr = sum(1 / r for r in ranks if r) / len(qs)
    return hits, mrr


print(f"Questions : {len(answerable)} avec réponse, {len(image_qs)} en image, "
      f"{len(unanswerable)} sans réponse")
print("\n=== Retrieval selon la taille des chunks (questions avec réponse) ===")
print(f"{'chunk/overlap':14}{'chunks':>7}   " + "   ".join(f"Hit@{k}" for k in KS) + "    MRR")

base_results = None
for size, overlap in CONFIGS:
    chunks = chunk_documents(docs, chunk_size=size, chunk_overlap=overlap)
    store = FAISS.from_documents(chunks, emb)
    results = {q["id"]: search(store, q["question"], k=TOP) for q in questions}
    hits, mrr = retrieval_report(answerable, results)
    row = "   ".join(f"{hits[k]:.2f} " for k in KS)
    print(f"{size}/{overlap:<10}{len(chunks):>7}   {row}   {mrr:.3f}")
    if (size, overlap) == BASE_CONFIG:
        base_results = results

print(f"\n=== Détail pour la configuration {BASE_CONFIG[0]}/{BASE_CONFIG[1]} ===")

print("\nQuestions avec réponse dont la bonne page n'est pas dans le top 5 :")
missed = 0
for q in answerable:
    rank, _ = first_correct(base_results[q["id"]][:5], q)
    if rank is None:
        missed += 1
        top = base_results[q["id"]][0]
        print(f"- {q['id']} {q['question']}")
        print(f"    attendu : {q['source']} p.{q['pages']}")
        print(f"    obtenu  : {top[0].metadata['source']} p.{top[0].metadata['page']} (score {top[1]:.3f})")
if not missed:
    print("(aucune)")

hits_img, _ = retrieval_report(image_qs, base_results)
print(f"\nQuestions dont la réponse est dans une image : Hit@5 = {hits_img[5]:.2f} "
      "(attendu proche de 0 : le texte n'est pas extrait)")

print("\nCalibration du seuil (niveau 1 du refus) :")
print(f"{'seuil':>6} | {'avec réponse conservées':>24} | {'sans réponse qui passent':>25}")
for t in THRESHOLDS:
    kept = 0
    for q in answerable:
        rank, score = first_correct(base_results[q["id"]][:5], q)
        if rank is not None and score >= t:
            kept += 1
    passed = sum(base_results[q["id"]][0][1] >= t for q in unanswerable)
    print(f"{t:>6.2f} | {kept:>3}/{len(answerable):<3} ({kept / len(answerable):>4.0%})"
          f"{'':>8}| {passed:>3}/{len(unanswerable):<3} ({passed / len(unanswerable):>4.0%})")

print("\nMeilleur score des questions sans réponse :")
for q in unanswerable:
    top = base_results[q["id"]][0]
    print(f"- {q['id']} [{q['kind']}] {top[1]:.3f}  ({top[0].metadata['source']} p.{top[0].metadata['page']})  {q['question']}")