from pathlib import Path

from src.chunker import chunk_documents
from src.pdf_loader import extract_many

pdfs = list(Path("data").glob("*.pdf"))
docs = extract_many(pdfs)
chunks = chunk_documents(docs)

lengths = [len(c.page_content) for c in chunks]
print(f"Pages : {len(docs)}  ->  Chunks : {len(chunks)}")
print(f"Longueur min / moyenne / max : {min(lengths)} / {sum(lengths) // len(lengths)} / {max(lengths)}")

middle = chunks[len(chunks) // 2]
print("\nChunk du milieu :", middle.metadata)
print(middle.page_content)