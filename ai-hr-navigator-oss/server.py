\
import os
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from rag import RAGEngine

app = FastAPI(title="AI HR Navigator (OSS)")

app.mount("/static", StaticFiles(directory="static"), name="static")

class AskBody(BaseModel):
    question: str

@app.get("/", response_class=HTMLResponse)
def home():
    return FileResponse("static/index.html")

@app.post("/ask")
def ask(body: AskBody):
    try:
        engine = RAGEngine()
        result = engine.answer(body.question, k=5)
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
