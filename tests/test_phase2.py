from pathlib import Path

from src.pdf_loader import extract_pdf

pdfs = list(Path("data").glob("*.pdf"))
assert pdfs, "Mets au moins un PDF dans le dossier data/"

for pdf in pdfs:
    docs = extract_pdf(pdf)
    print(f"\n=== {pdf.name} : {len(docs)} pages avec texte ===")
    first = docs[0]
    print("Métadonnées :", first.metadata)
    print("Aperçu      :", first.page_content[:300])