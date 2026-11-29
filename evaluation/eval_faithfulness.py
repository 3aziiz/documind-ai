import sys
sys.stdout.reconfigure(encoding="utf-8")

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import json
import re
import time
from pathlib import Path

from groq import RateLimitError
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.chunker import chunk_documents
from src.embeddings import get_embeddings
from src.llm import get_llm
from src.pdf_loader import extract_many
from src.rag import format_context
from src.vectorstore import search

JUDGE_MODEL = "openai/gpt-oss-120b"
RUNS = [("v1_strict", 0.80), ("v2_fewshot", 0.80), ("v3_quotes", 0.80), ("v4_secure", 0.80)]
K = 5
PAUSE = 12
RESULTS = Path("evaluation/results_gen.jsonl")
CACHE = Path("evaluation/faith_cache.jsonl")

questions = {q["id"]: q for q in json.loads(
    Path("evaluation/questions.json").read_text(encoding="utf-8"))}
records = [json.loads(l) for l in RESULTS.read_text(encoding="utf-8").splitlines() if l.strip()]
records = [r for r in records
           if r["type"] == "answerable" and not r["refused"]
           and (r["prompt"], r["min_score"]) in RUNS]


def key(r):
    return f"{r['id']}|{r['prompt']}|{r['min_score']}"


FAITH_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Tu vérifies la fidélité d'une réponse à un CONTEXTE. N'utilise AUCUNE connaissance extérieure : "
     "une affirmation est 'supported' uniquement si le CONTEXTE la dit explicitement ou la rend évidente. "
     "Si le CONTEXTE ne la contient pas, elle est 'unsupported', même si elle est vraie dans le monde réel.\n"
     "1. Découpe la RÉPONSE en affirmations factuelles courtes (ignore les citations de sources entre parenthèses).\n"
     "2. Pour chaque affirmation, indique 'supported' ou 'unsupported'.\n"
     'Réponds uniquement par un JSON : {{"claims": [{{"claim": "...", "verdict": "supported" | "unsupported"}}]}}'),
    ("human", "CONTEXTE :\n{context}\n\nRÉPONSE :\n{answer}"),
])

cache = {}
if CACHE.exists():
    for line in CACHE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            c = json.loads(line)
            cache[c["key"]] = c

todo = [r for r in records if key(r) not in cache]
print(f"{len(todo)} réponses à vérifier ({len(cache)} déjà en cache)")

if todo:
    docs = extract_many(sorted(Path("data").glob("*.pdf")))
    store = FAISS.from_documents(chunk_documents(docs), get_embeddings())
    judge = FAITH_PROMPT | get_llm(model=JUDGE_MODEL) | StrOutputParser()
    contexts = {}

    for i, r in enumerate(todo, start=1):
        ck = (r["id"], r["min_score"])
        if ck not in contexts:
            results = search(store, questions[r["id"]]["question"], k=K)
            relevant = [(d, s) for d, s in results if s >= r["min_score"]]
            contexts[ck] = format_context(relevant)
        try:
            out = judge.invoke({"context": contexts[ck], "answer": r["answer"]})
        except RateLimitError as e:
            print("Limite Groq atteinte, arrêt propre. Relance plus tard :", str(e)[:200])
            break
        m = re.search(r"\{.*\}", out, re.DOTALL)
        try:
            claims = json.loads(m.group(0))["claims"]
            claims = [{"claim": c["claim"], "verdict": str(c["verdict"]).lower().strip()} for c in claims]
        except Exception:
            print(f"  jugement illisible pour {key(r)} : {out[:120]!r}")
            continue
        entry = {"key": key(r), "claims": claims}
        cache[entry["key"]] = entry
        with CACHE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        n_bad = sum(c["verdict"] == "unsupported" for c in claims)
        print(f"  [{i}/{len(todo)}] {key(r)} -> {len(claims)} affirmations, {n_bad} non supportées")
        time.sleep(PAUSE)

# ---------- Résultats ----------
print("\n" + "=" * 72)
print("FIDÉLITÉ (réponses aux questions answerable)")
for prompt, thr in RUNS:
    rs = [r for r in records if (r["prompt"], r["min_score"]) == (prompt, thr) and key(r) in cache]
    if not rs:
        continue
    total = sum(len(cache[key(r)]["claims"]) for r in rs)
    bad = sum(c["verdict"] == "unsupported" for r in rs for c in cache[key(r)]["claims"])
    full = sum(all(c["verdict"] == "supported" for c in cache[key(r)]["claims"]) for r in rs)
    print(f"{prompt:12} {thr:.2f} | réponses entièrement fidèles : {full}/{len(rs)} "
          f"| affirmations non supportées : {bad}/{total}")

print("\n" + "=" * 72)
print("À VÉRIFIER À LA MAIN : affirmations jugées non supportées")
for r in records:
    if key(r) not in cache:
        continue
    bad = [c["claim"] for c in cache[key(r)]["claims"] if c["verdict"] == "unsupported"]
    if bad:
        print(f"\n- {key(r)} : {questions[r['id']]['question']}")
        for b in bad:
            print("   non supporté :", b)