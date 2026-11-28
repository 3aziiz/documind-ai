from pathlib import Path

from src.pdf_loader import extract_pdf, find_low_text_pages

pdf = Path("data/Chapitre3_Virtualisation.pdf")

for d in extract_pdf(pdf):
    if d.metadata["page"] in (9, 10):
        print(d.metadata, len(d.page_content), repr(d.page_content))

print("Pages à faible contenu :", find_low_text_pages(pdf))