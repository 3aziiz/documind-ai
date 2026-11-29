import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import re

from langchain_core.output_parsers import StrOutputParser

from src.prompts import DEFAULT_PROMPT, NOT_FOUND, PROMPTS, extract_final
from src.vectorstore import search

MIN_SCORE = 0.80  # retenu après calibration (voir evaluation/)

CITATION = re.compile(
    r"([\w\-.]+\.pdf)\s*,\s*pp?\.\s*(\d+)(?:\s*[-\u2010-\u2015]\s*(\d+))?",
    re.IGNORECASE,
)

# Un document piégé peut demander d'ajouter un lien ou une image de suivi :
# on les retire de la réponse, quelle que soit la consigne du LLM.
IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
URL = re.compile(r'(?:https?://|www\.)[^\s)\]>"]+', re.IGNORECASE)


def cited_pages(answer):
    """Extrait les paires (fichier, page) citées, y compris les plages 'p. 14-15'."""
    pages = set()
    for f, start, end in CITATION.findall(answer):
        first = int(start)
        last = int(end) if end else first
        if first <= last <= first + 20:  # garde-fou contre les plages absurdes
            for p in range(first, last + 1):
                pages.add((f.lower(), p))
    return pages


def format_context(results):
    """Assemble les chunks en un bloc de texte, chacun étiqueté avec sa source."""
    blocks = []
    for doc, _score in results:
        m = doc.metadata
        blocks.append(f"[Source : {m['source']}, p. {m['page']}]\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def answer_question(store, llm, question, k=5, min_score=MIN_SCORE, prompt_name=DEFAULT_PROMPT):
    """Pipeline RAG : retourne answer, sources, refused, reason, best_score, raw_answer, urls_removed."""
    results = search(store, question, k=k)
    best_score = round(results[0][1], 3) if results else 0.0
    relevant = [(d, s) for d, s in results if s >= min_score]

    # Niveau 1 : aucun chunk assez proche -> on ne sollicite même pas le LLM
    if not relevant:
        return {"answer": NOT_FOUND, "sources": [], "refused": True,
                "reason": "score", "best_score": best_score, "raw_answer": None,
                "urls_removed": 0}

    chain = PROMPTS[prompt_name] | llm | StrOutputParser()
    raw = chain.invoke({"context": format_context(relevant), "question": question})
    answer = extract_final(raw)

    # Défense en profondeur : on retire les liens et images ajoutés par le LLM
    answer, n_images = IMAGE.subn("[image supprimée]", answer)
    answer, n_urls = URL.subn("[lien supprimé]", answer)
    urls_removed = n_images + n_urls

    # Niveau 2 : le LLM lui-même a refusé de répondre
    if NOT_FOUND in answer:
        return {"answer": NOT_FOUND, "sources": [], "refused": True,
                "reason": "llm", "best_score": best_score, "raw_answer": raw,
                "urls_removed": urls_removed}

    best = {}
    for doc, score in relevant:
        key = (doc.metadata["source"], doc.metadata["page"])
        best[key] = max(best.get(key, 0.0), score)

    # On ne garde que les pages réellement citées dans la réponse
    cited = cited_pages(answer)
    used = {k_: v for k_, v in best.items() if (k_[0].lower(), k_[1]) in cited}
    if not used:  # le LLM n'a pas cité au bon format : repli sur les 3 meilleures
        used = dict(sorted(best.items(), key=lambda kv: -kv[1])[:3])

    sources = [{"source": s, "page": p, "score": round(sc, 3)} for (s, p), sc in used.items()]
    return {"answer": answer, "sources": sources, "refused": False,
            "reason": None, "best_score": best_score, "raw_answer": raw,
            "urls_removed": urls_removed}