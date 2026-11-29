import sys
sys.stdout.reconfigure(encoding="utf-8")

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import json
import time
from pathlib import Path

from groq import RateLimitError
from langchain_community.vectorstores import FAISS

from src.chunker import chunk_documents
from src.embeddings import get_embeddings
from src.llm import get_llm
from src.pdf_loader import extract_many
from src.rag import answer_question, cited_pages

RUNS = [("v4_secure", 0.80)]
K = 5
PAUSE = 15  # secondes après chaque appel LLM (limite de tokens par minute)
OUT = Path("evaluation/results_gen.jsonl")
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None

questions = json.loads(Path("evaluation/questions.json").read_text(encoding="utf-8"))

done = set()
if OUT.exists():
    for line in OUT.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            done.add((r["id"], r["prompt"], r["min_score"]))

# question par question : un arrêt en cours de route laisse des résultats comparables
todo = [(q, p, t) for q in questions for p, t in RUNS if (q["id"], p, t) not in done]
if LIMIT:
    todo = todo[:LIMIT]
print(f"{len(todo)} entrées à traiter ({len(done)} déjà faites)")

docs = extract_many(sorted(Path("data").glob("*.pdf")))
store = FAISS.from_documents(chunk_documents(docs), get_embeddings())
llm = get_llm()

for i, (q, prompt_name, min_score) in enumerate(todo, start=1):
    try:
        res = answer_question(store, llm, q["question"], k=K,
                              min_score=min_score, prompt_name=prompt_name)
    except RateLimitError as e:
        print("Limite Groq atteinte, arrêt propre. Relance plus tard :", str(e)[:200])
        break

    record = {
        "id": q["id"], "type": q["type"], "kind": q.get("kind"),
        "prompt": prompt_name, "min_score": min_score, "k": K,
        "refused": res["refused"], "reason": res["reason"], "best_score": res["best_score"],
        "answer": res["answer"], "raw_answer": res["raw_answer"],
        "sources": res["sources"],
        "cited": sorted([list(c) for c in cited_pages(res["answer"])]),
    }
    with OUT.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"[{i}/{len(todo)}] {q['id']} {prompt_name} {min_score:.2f} -> "
          f"refus={res['refused']} ({res['reason']})")
    if res["raw_answer"] is not None:
        time.sleep(PAUSE)

print("Terminé.")