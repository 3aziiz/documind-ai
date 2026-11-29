import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
import random
from pathlib import Path

questions = {q["id"]: q for q in json.loads(Path("evaluation/questions.json").read_text(encoding="utf-8"))}

results = {}
for line in Path("evaluation/results_gen.jsonl").read_text(encoding="utf-8").splitlines():
    if line.strip():
        r = json.loads(line)
        results[f"{r['id']}|{r['prompt']}|{r['min_score']}"] = r

cache = {}
for line in Path("evaluation/judge_cache.jsonl").read_text(encoding="utf-8").splitlines():
    if line.strip():
        c = json.loads(line)
        cache[c["key"]] = c


def show(key):
    r, c = results[key], cache[key]
    q = questions[r["id"]]
    print("=" * 70)
    print(key, "->", c["verdict"])
    print("Question  :", q["question"])
    print("Référence :", q["reference"])
    print("Réponse   :", r["answer"])
    print("Sources   :", [(s["source"], s["page"]) for s in r["sources"]])
    print("Juge      :", c["reason"])


partial = [k for k, c in cache.items() if c["verdict"] == "partial"]
print(f"{len(partial)} jugements 'partial'")
for k in partial:
    show(k)

print("\n##### c12 : la page attendue n'était pas dans le top 5 #####")
for k in cache:
    if k.startswith("c12|"):
        show(k)

random.seed(0)
correct = [k for k, c in cache.items() if c["verdict"] == "correct" and not k.startswith("c12|")]
print("\n##### 5 jugements 'correct' tirés au hasard #####")
for k in random.sample(correct, 5):
    show(k)