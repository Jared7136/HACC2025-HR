\
import os
import glob
import json
from typing import List, Tuple
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from pdfminer.high_level import extract_text as pdf_extract
from bs4 import BeautifulSoup

DATA_DIR = os.path.join("data", "docs")
INDEX_PATH = os.path.join("data", "index.faiss")
META_PATH = os.path.join("data", "meta.json")

EMBED_MODEL = "all-MiniLM-L6-v2"  # matches .env default
EMBED_DIM = 384  # for all-MiniLM-L6-v2

def read_file(path: str) -> Tuple[str, str]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        text = pdf_extract(path)
    elif ext in (".html", ".htm"):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            soup = BeautifulSoup(f.read(), "html.parser")
            # strip scripts/styles
            for tag in soup(["script", "style", "noscript"]):
                tag.extract()
            text = soup.get_text(separator=" ")
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    # normalize whitespace
    text = " ".join(text.split())
    return os.path.basename(path), text

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i+chunk_size])
        if chunk.strip():
            chunks.append(chunk.strip())
        i += max(1, chunk_size - overlap)
    return chunks

def build():
    files = []
    for ext in ("*.txt", "*.pdf", "*.html", "*.htm"):
        files.extend(glob.glob(os.path.join(DATA_DIR, ext)))

    if not files:
        print("No documents found in data/docs/. Add PDFs, HTML, or TXT files.")
        return

    model = SentenceTransformer(EMBED_MODEL)
    vecs = []
    metas = []

    for path in files:
        fname, text = read_file(path)
        chunks = chunk_text(text, chunk_size=300, overlap=40)
        for i, ch in enumerate(chunks):
            emb = model.encode(ch)
            vecs.append(emb)
            metas.append({"source": fname, "chunk_id": i, "text": ch[:1200]})

    arr = np.vstack(vecs).astype("float32")
    index = faiss.IndexFlatL2(arr.shape[1])
    index.add(arr)
    faiss.write_index(index, INDEX_PATH)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(metas, f, ensure_ascii=False, indent=2)

    print(f"Built index with {len(metas)} chunks.")
    print(f"Wrote {INDEX_PATH} and {META_PATH}.")

if __name__ == "__main__":
    build()
