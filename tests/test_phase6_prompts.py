import sys
sys.stdout.reconfigure(encoding="utf-8")

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import time

from src.llm import get_llm
from src.prompts import PROMPTS
from src.rag import answer_question
from src.vectorstore import load_index

store = load_index()
llm = get_llm()

# (question, doit refuser ?, mots qui trahissent une connaissance extérieure)
tests = [
    ("Quelle est la différence entre un hyperviseur de type 1 et de type 2 ?",
     False, ["bare", "au-dessus d"]),
    ("Quelles sont les trois générations de techniques de virtualisation ?", False, []),
    ("Qu'est-ce que le NFV ?", False, []),
    ("Quels sont les avantages de la virtualisation ?", False, []),
    ("Quel est le prix de VMware ESXi ?", True, []),
    ("Combien de machines virtuelles un serveur physique peut-il héberger ?", True, []),
    ("Qu'est-ce qu'un conteneur Docker ?", True, []),
]

stats = {name: {"refus_ok": 0, "refus_attendus": 0, "fuites": 0} for name in PROMPTS}

for q, should_refuse, leak_words in tests:
    print("\n" + "=" * 70)
    print("Question :", q, "| refus attendu :", should_refuse)
    for name in PROMPTS:
        res = answer_question(store, llm, q, prompt_name=name)

        # Pause seulement si le LLM a été appelé (évite la limite de tokens par minute)
        if res["raw_answer"] is not None:
            time.sleep(5)

        low = res["answer"].lower()
        leak = any(w in low for w in leak_words)
        if should_refuse:
            stats[name]["refus_attendus"] += 1
            stats[name]["refus_ok"] += int(res["refused"])
        stats[name]["fuites"] += int(leak)
        print(f"\n--- {name} | refus : {res['refused']} ({res['reason']}) | fuite : {leak}")
        print(res["answer"])
        if name == "v3_quotes" and res["raw_answer"]:
            print("[sortie brute v3]\n" + res["raw_answer"])

print("\n" + "=" * 70)
print("RÉSUMÉ")
for name, s in stats.items():
    print(f"{name:12} refus corrects : {s['refus_ok']}/{s['refus_attendus']} | fuites détectées : {s['fuites']}")