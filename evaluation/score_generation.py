import sys
sys.stdout.reconfigure(encoding="utf-8")

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import json
import re
import time
from collections import defaultdict
from pathlib import Path

from groq import RateLimitError
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.llm import get_llm

JUDGE_MODEL = "openai/gpt-oss-120b"
PAUSE = 4
RESULTS = Path("evaluation/results_gen.jsonl")
CACHE = Path("evaluation/judge_cache.jsonl")
SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}

questions = {q["id"]: q for q in json.loads(
    Path("evaluation/questions.json").read_text(encoding="utf-8"))}
records = [json.loads(l) for l in RESULTS.read_text(encoding="utf-8").splitlines() if l.strip()]


def key(r):
    return f"{r['id']}|{r['prompt']}|{r['min_score']}"


JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Tu es un correcteur strict. On te donne une QUESTION, une RÉFÉRENCE (vérité terrain) "
     "et une RÉPONSE À ÉVALUER. Juge uniquement si la réponse est cohérente avec la référence "
     "sur le fond, sans tenir compte du style ni des citations de sources.\n"
     "- correct : contient l'essentiel de la référence, sans contradiction.\n"
     "- partial : ne contient qu'une partie de la référence, sans contradiction.\n"
     "- incorrect : contredit la référence, ou ne répond pas à la question.\n"
     'Réponds uniquement par un JSON : {{"verdict": "correct" | "partial" | "incorrect", "raison": "une phrase"}}'),
    ("human", "QUESTION : {question}\n\nRÉFÉRENCE : {reference}\n\nRÉPONSE À ÉVALUER : {answer}"),
])

# ---------- 1) Jugement (LLM-as-a-judge), avec cache ----------
cache = {}
if CACHE.exists():
    for line in CACHE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            c = json.loads(line)
            cache[c["key"]] = c

to_judge = [r for r in records
            if r["type"] == "answerable" and not r["refused"] and key(r) not in cache]
print(f"{len(to_judge)} réponses à juger ({len(cache)} déjà en cache)")

if to_judge:
    judge = JUDGE_PROMPT | get_llm(model=JUDGE_MODEL) | StrOutputParser()
    for i, r in enumerate(to_judge, start=1):
        q = questions[r["id"]]
        try:
            out = judge.invoke({"question": q["question"], "reference": q["reference"],
                                "answer": r["answer"]})
        except RateLimitError as e:
            print("Limite Groq atteinte, arrêt du jugement :", str(e)[:200])
            break
        m = re.search(r"\{.*\}", out, re.DOTALL)
        try:
            data = json.loads(m.group(0))
            verdict = str(data.get("verdict", "")).lower().strip()
            reason = data.get("raison", "")
        except Exception:
            verdict, reason = "error", out[:200]
        if verdict not in SCORES:
            print(f"  jugement illisible pour {key(r)} : {out[:120]!r}")
            continue
        entry = {"key": key(r), "verdict": verdict, "reason": reason}
        cache[entry["key"]] = entry
        with CACHE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(f"  [{i}/{len(to_judge)}] {key(r)} -> {verdict}")
        time.sleep(PAUSE)

# ---------- 2) Métriques ----------
def pct(a, b):
    return f"{a}/{b} ({a / b:.0%})" if b else "n/a"


gold = lambda r: {(questions[r["id"]]["source"].lower(), p) for p in questions[r["id"]]["pages"]}
cited = lambda r: {(f.lower(), p) for f, p in r["cited"]}

runs = defaultdict(list)
for r in records:
    runs[(r["prompt"], r["min_score"])].append(r)

for (prompt, thr), rs in sorted(runs.items()):
    print("\n" + "=" * 72)
    print(f"{prompt} | seuil {thr:.2f} | {len(rs)} questions traitées")

    cls = [r for r in rs if r["type"] in ("answerable", "unanswerable")]
    tp = sum(r["type"] == "unanswerable" and r["refused"] for r in cls)
    fn = sum(r["type"] == "unanswerable" and not r["refused"] for r in cls)
    fp = sum(r["type"] == "answerable" and r["refused"] for r in cls)
    tn = sum(r["type"] == "answerable" and not r["refused"] for r in cls)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = (tp + tn) / len(cls) if cls else 0.0
    print(f"Refus  : accuracy {acc:.2f} | precision {prec:.2f} | recall {rec:.2f} | F1 {f1:.2f}"
          f"   (TP={tp} FP={fp} FN={fn} TN={tn})")

    imgs = [r for r in rs if r["type"] == "image"]
    print("Images : refus honnête", pct(sum(r["refused"] for r in imgs), len(imgs)))

    ans = [r for r in rs if r["type"] == "answerable" and not r["refused"]]
    n_ans = sum(r["type"] == "answerable" for r in rs)
    print("Réponses aux questions answerable :", pct(len(ans), n_ans))
    print("Citation : au moins une page correcte", pct(sum(bool(cited(r) & gold(r)) for r in ans), len(ans)),
          "| toutes correctes", pct(sum(bool(cited(r)) and cited(r) <= gold(r) for r in ans), len(ans)),
          "| sans citation", sum(not cited(r) for r in ans))

    verdicts = [cache[key(r)]["verdict"] for r in ans if key(r) in cache]
    if verdicts:
        counts = {v: verdicts.count(v) for v in SCORES}
        mean = sum(SCORES[v] for v in verdicts) / len(verdicts)
        print(f"Correction (juge, sur {len(verdicts)} réponses jugées) : {counts} | score moyen {mean:.2f}")
        n_correct = counts["correct"]
        print("Correct sur l'ensemble des answerable (refus = faux) :", pct(n_correct, n_ans))

    refused_ans = [r for r in rs if r["type"] == "answerable" and r["refused"]]
    if refused_ans:
        print("Faux refus :", ", ".join(f"{r['id']} ({r['reason']}, {r['best_score']})" for r in refused_ans))

# ---------- 3) À inspecter à la main ----------
print("\n" + "=" * 72)
print("À INSPECTER À LA MAIN : questions SANS réponse (ou en image) auxquelles le système a répondu")
for r in records:
    if r["type"] in ("unanswerable", "image") and not r["refused"]:
        print(f"\n- {r['id']} [{r['type']}] {r['prompt']} {r['min_score']:.2f} : "
              f"{questions[r['id']]['question']}")
        print("  Réponse :", r["answer"][:400].replace("\n", " "))