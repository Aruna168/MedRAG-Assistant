from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .retriever import Retriever, detect_domain
from .generator import Generator
import json
from urllib import request as _urlreq
from urllib.error import URLError


class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 5
    domain: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    contexts: List[str]


app = FastAPI(title="MedRAG Assistant API")

# CORS for local dev and public exposure
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8001",
        "http://127.0.0.1:8001",
        "*",  # Allow all origins for ngrok
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Lazy singletons
_generator: Optional[Generator] = None


def _ollama_generate(prompt: str, model: str = "mistral") -> str:
    """Call local Ollama HTTP API to generate a completion.
    Expects Ollama running: `ollama run mistral`
    """
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = _urlreq.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with _urlreq.urlopen(req, timeout=120) as resp:
            body = resp.read().decode("utf-8")
            obj = json.loads(body)
            return str(obj.get("response", ""))
    except URLError:
        return ""


def get_generator() -> Generator:
    global _generator
    if _generator is None:
        _generator = Generator()
    return _generator


@app.get("/")
def root():
    return {
        "message": "MedRAG Assistant API",
        "docs": "/docs",
        "health": "ok"
    }

@app.post("/query", response_model=QueryResponse)
def query_endpoint(payload: QueryRequest, request: Request) -> QueryResponse:
    q = payload.query.strip()
    if not q:
        return QueryResponse(answer="", sources=[])

    domain = (payload.domain or detect_domain(q)).lower()
    retriever = Retriever(domain)

    top_k = 5 if payload.top_k is None else int(payload.top_k)
    hits = retriever.retrieve(q, top_k=top_k)

    # contexts for the generator
    contexts: List[Dict[str, Any]] = [
        {"text": h.get("text", ""), "source": h.get("source", "")} for h in hits
    ]

    # Build system prompt and full prompt for Ollama
    system_prompt = (
        "You are an AI medical assistant. "
        "Answer concisely and factually based only on the provided context. "
        "Do not hallucinate. "
        "Always include book name and page citation in parentheses after key statements."
    )

    # Combine retrieved context into a single block
    formatted_contexts: List[str] = []
    for h in hits:
        meta = h.get("metadata", {})
        src = str(meta.get("source", h.get("source", "")))
        page = str(meta.get("page", ""))
        text = str(h.get("text", ""))
        if page:
            formatted_contexts.append(f"[{src}, Page {page}] {text}")
        else:
            formatted_contexts.append(f"[{src}] {text}")
    context_block = "\n\n".join(formatted_contexts)

    full_prompt = f"{system_prompt}\n\nContext:\n{context_block}\n\nQuestion: {q}"

    # Send full prompt to Ollama (mistral)
    answer = _ollama_generate(full_prompt, model="mistral")

    # Logging: [timestamp] [domain] [query] → [answer snippet]
    try:
        from datetime import datetime
        log_dir = Path("logs").resolve()
        log_dir.mkdir(parents=True, exist_ok=True)
        snippet = (answer or "").strip().replace("\n", " ")
        if len(snippet) > 200:
            snippet = snippet[:200] + "…"
        line = f"[{datetime.utcnow().isoformat()}] [{domain}] [{q}] → [{snippet}]\n"
        with (log_dir / "queries.log").open("a", encoding="utf-8") as f:
            f.write(line)
    except Exception:
        pass

    sources = [str(h.get("source", "")) for h in hits]
    return QueryResponse(answer=answer, sources=sources, contexts=formatted_contexts)


# For local manual run: uvicorn app.main:app --reload --port 8000

