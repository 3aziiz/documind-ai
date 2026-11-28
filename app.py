import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import streamlit as st
from groq import RateLimitError
from pypdf import PdfReader

from src.chunker import chunk_documents
from src.embeddings import get_embeddings
from src.llm import get_llm
from src.pdf_loader import extract_pdf, find_low_text_pages
from src.prompts import DEFAULT_PROMPT, PROMPTS
from src.rag import MIN_SCORE, answer_question
from src.vectorstore import build_index

st.set_page_config(page_title="DocuMind AI", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Chargement du modèle d'embeddings...")
def load_embeddings():
    return get_embeddings()


@st.cache_resource
def load_llm():
    return get_llm()


if "store" not in st.session_state:
    st.session_state.store = None
    st.session_state.docs_info = []
    st.session_state.n_chunks = 0
    st.session_state.messages = []


def index_documents(files):
    all_docs, info = [], []
    for f in files:
        name = f.name.replace(" ", "_")  # les espaces cassent la détection des citations
        f.seek(0)
        total_pages = len(PdfReader(f).pages)
        f.seek(0)
        docs = extract_pdf(f, source_name=name)
        f.seek(0)
        low_pages = find_low_text_pages(f)
        info.append({"name": name, "total": total_pages,
                     "with_text": len(docs), "low_pages": low_pages})
        all_docs.extend(docs)

    if not all_docs:
        st.sidebar.error("Aucun texte extrait : les PDF sont peut-être scannés (images).")
        return

    chunks = chunk_documents(all_docs)
    with st.spinner("Calcul des embeddings et création de l'index..."):
        st.session_state.store = build_index(
            chunks, load_embeddings(), index_dir="faiss_index_app"
        )
    st.session_state.docs_info = info
    st.session_state.n_chunks = len(chunks)
    st.session_state.messages = []


# ---------------- Barre latérale ----------------
with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader("Importer des PDF", type="pdf", accept_multiple_files=True)
    if st.button("Indexer les documents", type="primary", disabled=not uploaded):
        index_documents(uploaded)

    if st.session_state.store is not None:
        st.success(f"Index prêt : {st.session_state.n_chunks} chunks")
        for d in st.session_state.docs_info:
            st.write(f"**{d['name']}** : {d['with_text']}/{d['total']} pages avec texte")
            if d["low_pages"]:
                st.warning(
                    f"Peu ou pas de texte sur les pages {d['low_pages']} "
                    "(page de titre, ou contenu en image non lisible sans OCR)."
                )

    st.header("Réglages")
    k = st.slider("Chunks récupérés (k)", 1, 10, 5)
    min_score = st.slider("Seuil de similarité", 0.70, 0.95, float(MIN_SCORE), 0.01)
    prompt_name = st.selectbox(
        "Prompt", list(PROMPTS), index=list(PROMPTS).index(DEFAULT_PROMPT)
    )

# ---------------- Zone principale ----------------
st.title("📄 DocuMind AI")
st.caption("Pose des questions sur tes PDF. Les réponses viennent uniquement des documents, avec les pages citées.")

if st.session_state.store is None:
    st.info("Importe un ou plusieurs PDF dans la barre latérale, puis clique sur « Indexer les documents ».")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.write(f"{s['source']} : page {s['page']} (score {s['score']})")

question = st.chat_input(
    "Pose une question sur tes documents",
    disabled=st.session_state.store is None,
)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        sources = []
        try:
            with st.spinner("Recherche et génération..."):
                res = answer_question(
                    st.session_state.store, load_llm(), question,
                    k=k, min_score=min_score, prompt_name=prompt_name,
                )
            content, sources = res["answer"], res["sources"]
            st.markdown(content)
            if sources:
                with st.expander("Sources"):
                    for s in sources:
                        st.write(f"{s['source']} : page {s['page']} (score {s['score']})")
            elif res["refused"]:
                st.caption(f"Refus (raison : {res['reason']}, meilleur score : {res['best_score']})")
        except RateLimitError:
            content = "Limite de requêtes atteinte côté Groq. Réessaie dans une minute."
            st.warning(content)
        except Exception as e:
            content = f"Erreur : {e}"
            st.error(content)

    st.session_state.messages.append(
        {"role": "assistant", "content": content, "sources": sources}
    )