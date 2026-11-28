import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

LLM_MODEL = "openai/gpt-oss-20b"

def get_llm(model=LLM_MODEL, temperature=0.0):
    """Retourne le LLM (servi par l'API Groq)."""
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY introuvable : vérifie ton fichier .env")
    return ChatGroq(model=model, temperature=temperature, max_tokens=2048, max_retries=8)