# DocuMind AI

Assistant RAG : pose des questions sur plusieurs PDF et obtiens des réponses
basées uniquement sur les documents, avec le fichier et la page cités.

## Architecture

PDF → PyPDF (texte par page) → chunking (800 caractères, overlap 150)
→ embeddings `intfloat/multilingual-e5-small` → index FAISS
→ top-5 → filtre de similarité (seuil 0.80) → prompt `v4_secure`
→ LLM `openai/gpt-oss-20b` (API Groq) → réponse + sources (fichier, page)

Le refus de répondre se fait à deux niveaux : le score de similarité, puis
le prompt (le LLM doit répondre « Je ne trouve pas cette information... »).

## Installation

    python -m venv venv
    venv\Scripts\Activate.ps1
    pip install -r requirements.txt

Copier `.env.example` en `.env` et y mettre sa clé Groq (`GROQ_API_KEY`).

## Lancer l'application

    streamlit run app.py

## Évaluation (dossier `evaluation/`)

Jeu de 37 questions sur 2 PDF : 24 avec réponse, 4 dont la réponse est dans
une image, 9 sans réponse dans les documents.

- Retrieval : Hit@5 = 0.96 (23/24), Hit@10 = 1.00 (chunks 800/150)
- Refus : F1 = 1.00 sur 33 questions (petit échantillon)
- Correction (LLM-juge, vérifié manuellement) : 22/24
- Fidélité : 20/24 réponses entièrement fidèles
- Sécurité : injections indirectes réussies 1/5 avec `v4_secure`
  contre 4/5 avec `v2_fewshot` (attaques non vues à la conception)

Scripts : `eval_retrieval`, `eval_generation` + `score_generation`,
`eval_faithfulness`, `eval_adversarial`, `eval_security`, `eval_security_holdout`
(`python -m evaluation.<nom>`). Ils appellent l'API Groq (limites de débit
du plan gratuit).

## Limites

- Pas d'OCR : le texte contenu dans des images n'est pas lu (4 questions sur 37).
- Seuil de similarité calibré sur des questions en français.
- Pas de mémoire de conversation.
- Injection de prompt non éliminée (1 attaque sur 5 réussie).
- Jeu de test petit et trop facile (F1 saturé) ; juge LLM de la même famille
  que le générateur.
- Les extraits de documents sont envoyés à l'API Groq.