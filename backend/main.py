"""
ClawdBot + RAG API: chat (proxy to Nano), sessions, RAG, eviction.
Sessions and RAG data stored locally (e.g. on Nano); survives PC shutdown.
"""
import os
import shutil
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import DATA_DIR, CLAWDBOT_GATEWAY_URL
from rag import add_documents, query as rag_query, delete_by_ids
from scoring import get_eviction_candidates, delete_scoring
from sessions import save_session, load_session, list_sessions
from scraper import scrape_correlated_without_duplicates

app = FastAPI(title="ClawdBot RAG + GUI", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Chat ---
class ChatBody(BaseModel):
    message: str
    session_id: Optional[str] = None


@app.post("/api/chat")
async def chat(body: ChatBody):
    """Send message to ClawdBot (Nano gateway if set), save to session."""
    message = (body.message or "").strip()
    if not message:
        raise HTTPException(status_code=400, detail="message required")

    # Load existing messages if session_id given
    messages = []
    if body.session_id:
        sess = load_session(body.session_id)
        if sess:
            messages = list(sess.get("messages") or [])

    # Optional: augment with RAG context (business docs)
    try:
        rag_results = rag_query(message, n_results=3, record_usage=True)
        context = "\n\n".join(
            r.get("document") or "" for r in rag_results if r.get("document")
        )
        if context:
            message_with_context = f"[Relevant context from business RAG:\n{context[:2000]}]\n\nUser: {message}"
        else:
            message_with_context = message
    except Exception:
        message_with_context = message

    # Proxy to ClawdBot on Nano if configured
    response_text = ""
    if CLAWDBOT_GATEWAY_URL:
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                r = await client.post(
                    f"{CLAWDBOT_GATEWAY_URL.rstrip('/')}/api/v1/assistant/chat",
                    json={"message": message_with_context, "stream": False},
                )
                r.raise_for_status()
                data = r.json()
                response_text = (
                    data.get("response", {}).get("text")
                    or data.get("text")
                    or data.get("message")
                    or str(data)
                )
        except Exception as e:
            response_text = f"ClawdBot unavailable: {e}"
    else:
        response_text = "ClawdBot gateway not configured. Set CLAWDBOT_GATEWAY_URL to your Nano endpoint (e.g. http://192.168.1.100:3000). You can still use RAG: add documents via /api/rag/add."

    messages.append({"role": "user", "content": body.message.strip()})
    messages.append({"role": "assistant", "content": response_text})
    session_id = save_session(body.session_id, messages)
    return {"response": response_text, "session_id": session_id}


# --- Sessions ---
@app.get("/api/sessions")
async def sessions_list():
    return list_sessions()


@app.get("/api/sessions/{session_id}")
async def sessions_get(session_id: str):
    sess = load_session(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    return sess


# --- RAG ---
class RAGAddBody(BaseModel):
    texts: list[str]
    source: Optional[str] = "ingest"


@app.post("/api/rag/add")
async def rag_add(body: RAGAddBody):
    if not body.texts:
        raise HTTPException(status_code=400, detail="texts required")
    ids = add_documents(body.texts, source=body.source or "ingest")
    return {"ids": ids, "count": len(ids)}


class RAGQueryBody(BaseModel):
    query: str
    n_results: int = 5


@app.post("/api/rag/query")
async def rag_query_api(body: RAGQueryBody):
    results = rag_query(
        body.query,
        n_results=body.n_results,
        record_usage=True,
    )
    return {"results": results}


# --- Eviction (storage optimization) ---
class EvictBody(BaseModel):
    limit: Optional[int] = 20  # max number of items to evict
    dry_run: Optional[bool] = False


@app.post("/api/evict")
async def evict(body: EvictBody):
    """
    Run storage eviction: score items by ×100 call_ratio, exponent, storage/entropy terms.
    Evict lowest eviction_score to free space. Uses disk usage of DATA_DIR.
    """
    try:
        total, used, free = shutil.disk_usage(DATA_DIR)
    except Exception:
        used, free = 0, 1
    candidates = get_eviction_candidates(
        limit=body.limit or 20,
        used_bytes=used,
        free_bytes=free,
    )
    if body.dry_run:
        return {"dry_run": True, "candidates": candidates, "would_evict": len(candidates)}
    evicted_ids = [c["doc_id"] for c in candidates]
    if evicted_ids:
        delete_by_ids(evicted_ids)
        delete_scoring(evicted_ids)
    return {"evicted": evicted_ids, "count": len(evicted_ids)}


# --- Evict + scrape when storage low (Nano self-tuning) ---
class EvictAndScrapeBody(BaseModel):
    free_threshold_bytes: Optional[int] = 50 * 1024 * 1024  # 50 MB
    evict_limit: Optional[int] = 30
    scrape_max_chunks: Optional[int] = 30
    seed_urls: Optional[list[str]] = None


@app.post("/api/evict-and-scrape")
async def evict_and_scrape(body: EvictAndScrapeBody):
    """
    If free space is below threshold: evict non-optimal data, then scrape for correlated
    information without duplicates. Use when storage is low on Nano.
    """
    try:
        total, used, free = shutil.disk_usage(DATA_DIR)
    except Exception:
        used, free = 0, 1
    threshold = body.free_threshold_bytes or (50 * 1024 * 1024)
    evicted = []
    scrape_result = {"added": 0, "skipped_duplicates": 0, "message": ""}
    if free < threshold:
        candidates = get_eviction_candidates(limit=body.evict_limit or 30, used_bytes=used, free_bytes=free)
        evicted_ids = [c["doc_id"] for c in candidates]
        if evicted_ids:
            delete_by_ids(evicted_ids)
            delete_scoring(evicted_ids)
            evicted = evicted_ids
        scrape_result = scrape_correlated_without_duplicates(
            free_bytes=free,
            used_bytes=used,
            seed_urls=body.seed_urls,
            max_to_add=body.scrape_max_chunks or 30,
        )
    return {"evicted": evicted, "evict_count": len(evicted), "scrape": scrape_result}


@app.get("/api/health")
async def health():
    return {"status": "ok"}


# --- Future: computer portion (workload + scraper) ---
# The "computer portion" (to be built later) will:
# - POST workload to the Nano (what ClawdBot should focus on)
# - Scrape the web and POST to /api/rag/add for strategic info (stored locally on Nano)
class WorkloadBody(BaseModel):
    workload: Optional[str] = None  # description for Nano


@app.post("/api/workload")
async def workload(_body: WorkloadBody):
    """Stub: future computer portion will send workload to Nano. For now we just acknowledge."""
    return {"status": "ack", "message": "Workload endpoint reserved for future computer portion."}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
