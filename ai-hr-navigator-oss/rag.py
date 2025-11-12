\
import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import requests

load_dotenv()

EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")
INDEX_PATH = os.path.join("data", "index.faiss")
META_PATH = os.path.join("data", "meta.json")

class RAGEngine:
    def __init__(self):
        self.embed_model = SentenceTransformer(EMBED_MODEL)
        if not (os.path.exists(INDEX_PATH) and os.path.exists(META_PATH)):
            raise RuntimeError("Index or metadata not found. Run `python ingest.py` first.")
        self.index = faiss.read_index(INDEX_PATH)
        with open(META_PATH, "r", encoding="utf-8") as f:
            self.meta = json.load(f)

    def embed(self, text: str) -> np.ndarray:
        v = self.embed_model.encode(text)
        return np.array(v, dtype="float32")

    def retrieve(self, question: str, k: int = 5):
        q = self.embed(question).reshape(1, -1)
        D, I = self.index.search(q, k)
        items = []
        for score, idx in zip(D[0], I[0]):
            m = self.meta[idx]
            items.append({
                "score": float(score),
                "source": m["source"],
                "chunk_id": m["chunk_id"],
                "text": m["text"]
            })
        return items

    def _compose_prompt(self, question: str, contexts):
        context_block = ""
        for i, c in enumerate(contexts, 1):
            context_block += f"Source {i} ({c['source']} chunk {c['chunk_id']}):\n{c['text']}\n\n"
        prompt = f"""
You are an assistant for HR policy Q&A. You must answer ONLY using the provided sources.
If the answer is not clearly in the sources, say "I don't know based on the provided documents."
Then suggest contacting HR.

CONTEXT:
{context_block}

QUESTION: {question}

Answer briefly and include a bullet list of the sources you used at the end.
"""
        return prompt.strip()

    def _call_ollama(self, prompt: str) -> str:
        # Ollama chat API
        url = "http://localhost:11434/api/chat"
        payload = {
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": "You are a careful, citation-focused HR assistant."},
                {"role": "user", "content": prompt}
            ],
            "stream": False
        }
        r = requests.post(url, json=payload, timeout=120)
        r.raise_for_status()
        data = r.json()
        # new schema: data["message"]["content"]
        if "message" in data and "content" in data["message"]:
            return data["message"]["content"]
        # fallback older schema
        if "choices" in data and data["choices"]:
            return data["choices"][0]["message"]["content"]
        return str(data)

    def answer(self, question: str, k: int = 5):
        ctx = self.retrieve(question, k=k)
        prompt = self._compose_prompt(question, ctx)
        text = self._call_ollama(prompt)
        return {"answer": text, "sources": ctx}
