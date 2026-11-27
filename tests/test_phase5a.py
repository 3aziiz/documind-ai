import time

from src.llm import get_llm

llm = get_llm()

start = time.time()
answer = llm.invoke("Explique en deux phrases ce qu'est le cloud computing.")

print(answer.content)
print(f"\nTemps de réponse : {time.time() - start:.1f} s")