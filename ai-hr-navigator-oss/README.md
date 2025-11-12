# AI HR Navigator — Open Source Starter

A tiny Retrieval‑Augmented Generation (RAG) app that runs **100% on free tools**:

- **Python** + **FastAPI**
- **FAISS** (vector search)
- **sentence-transformers** (free embeddings)
- **Ollama** (runs a local LLM like `mistral`, `llama3.1`, or `qwen2.5`)
- Minimal web UI (HTML/JS)

## 0) What this does

- Ingest PDF/HTML/TXT files from `data/docs/`
- Build a local vector index (FAISS)
- Answer questions **only using your documents**
- Runs the LLM **locally** via Ollama (no paid APIs)

> For demo, one sample doc is included. Replace it with UH HR docs you’re allowed to use.

---

## 1) Install prerequisites

### A) Python environment
- Python 3.10 or newer recommended
- Create a virtual env and install packages

```bash
cd ai-hr-navigator-oss
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### B) Install **Ollama** (runs the AI model locally — free)

- macOS: `brew install ollama`
- Linux: see https://ollama.com/download
- Windows: installer on their site

Start the Ollama server (usually autostarts):
```bash
ollama serve
```

Pull a model (pick one — these are free):
```bash
ollama pull mistral
# or: ollama pull llama3.1
# or: ollama pull qwen2.5:7b
```

> If storage is tight, prefer smaller models like `mistral` or `phi3` variants.

Copy `.env.example` to `.env` and set your model name:
```
EMBED_MODEL=all-MiniLM-L6-v2
OLLAMA_MODEL=mistral
```

---

## 2) Put your documents

Place PDFs / HTML / TXT into `data/docs/`. Example files are included.

- Avoid PII/FERPA data in your prototype.
- Public HR policy pages and PDFs are best for a demo.

---

## 3) Build the index (ingest)

```bash
python ingest.py
```
This will create `data/index.faiss` and `data/meta.json`.

---

## 4) Run the server (chat UI)

```bash
uvicorn server:app --reload --port 8000
```

Open the UI: http://localhost:8000

Type a question. The system will:
- retrieve top document chunks,
- ask the local LLM to answer *only* from those chunks,
- show sources at the bottom.

---

## 5) Common issues

- **Ollama model not found** → Run `ollama pull <model>` and set `OLLAMA_MODEL` in `.env`.
- **Embeddings download blocked** → Ensure internet to download sentence-transformers model the first time.
- **PDF text extraction poor** → Try converting PDFs to text manually or use higher quality sources/HTML.
- **Hallucinations** → The prompt already instructs the model to stick to sources. You can tighten with fewer chunks or more explicit wording in `rag.py`.

---

## 6) What to customize next

- Replace the sample doc with UH HR docs you are allowed to use.
- Add authentication if needed.
- Add a feedback button (“Was this helpful?”) and log it in a simple SQLite DB.
- Add a “Contact HR” button when confidence is low (not implemented here but easy to add).

---

**Good luck at HACC!**
