"""Business RAG: ChromaDB for vectors, SQLite for scoring metadata. Record calls for eviction."""
import hashlib
import re
import uuid
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from config import CHROMA_COLLECTION, CHROMA_PATH
from scoring import record_call

# Approximate text entropy (bits) from byte size
BITS_PER_BYTE_TEXT = 2.5


def _model():
    if not hasattr(_model, "_m"):
        _model._m = SentenceTransformer("all-MiniLM-L6-v2")
    return _model._m


def _client():
    if not hasattr(_client, "_c"):
        CHROMA_PATH.mkdir(parents=True, exist_ok=True)
        _client._c = chromadb.PersistentClient(path=str(CHROMA_PATH), settings=Settings(anonymized_telemetry=False))
    return _client._c


def get_collection():
    return _client().get_or_create_collection(CHROMA_COLLECTION, metadata={"hnsw:space": "cosine"})


def _text_size_bytes(text: str) -> int:
    return len(text.encode("utf-8"))


def _text_entropy_bits(text: str) -> float:
    """Shannon-style entropy in bits: ~2.5 bits per byte for English text."""
    return _text_size_bytes(text) * BITS_PER_BYTE_TEXT


def add_documents(
    texts: list[str],
    metadatas: Optional[list[dict]] = None,
    source: str = "ingest",
    correlation_success_loss: float = 0.0,
    avg_success_loss_weight: float = 1.0,
) -> list[str]:
    """Add text chunks to ChromaDB and scoring_metadata. Returns doc ids. Stores size_bytes and entropy per piece."""
    coll = get_collection()
    model = _model()
    embeddings = model.encode(texts).tolist()
    ids = [str(uuid.uuid4()) for _ in texts]
    meta = metadatas or [{}] * len(texts)
    if len(meta) != len(texts):
        meta = [{}] * len(texts)
    coll.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=meta)
    for i, doc_id in enumerate(ids):
        t = texts[i] if i < len(texts) else ""
        size_b = _text_size_bytes(t)
        entropy_b = _text_entropy_bits(t)
        record_call(
            doc_id,
            source=source,
            chroma_id=doc_id,
            correlation_success_loss=correlation_success_loss,
            avg_success_loss_weight=avg_success_loss_weight,
            size_bytes=size_b,
            entropy_bits=entropy_b,
        )
    return ids


def _wants_exact_count_or_list(query: str) -> bool:
    """Detect if user wants exact count or exact list (not neural best-path probability)."""
    q = query.lower().strip()
    patterns = [
        r"\bhow\s+many\b",
        r"\bexact(ly)?\s+(amount|number|count|list)\b",
        r"\bexact\s+amount\b",
        r"\bcount\s+of\b",
        r"\bnumber\s+of\b",
        r"\blist\s+(all\s+)?(the\s+)?names\b",
        r"\bnames?\s+in\b",
        r"\ball\s+names\b",
        r"\bevery\s+name\b",
        r"\bwhich\s+names\b",
        r"\bwhat\s+names\b",
        r"\bidentify\s+(all\s+)?(the\s+)?names\b",
    ]
    return any(re.search(p, q) for p in patterns)


def _exact_count_names(text: str) -> int:
    """Count distinct name-like tokens (capitalized words, 2+ chars). Correct math for exact count."""
    words = re.findall(r"\b[A-Z][a-z]+\b", text)
    return len(set(words))


def _exact_list_names(text: str) -> list[str]:
    """Extract distinct name-like tokens. Exact set, not probabilistic."""
    words = re.findall(r"\b[A-Z][a-z]+\b", text)
    return sorted(set(words))


def query(
    query_text: str,
    n_results: int = 5,
    record_usage: bool = True,
    correlation_success_loss: float = 0.0,
    avg_success_loss_weight: float = 1.0,
    use_situation_specific: bool = True,
) -> list[dict]:
    """
    Semantic search. If use_situation_specific and query asks for exact count/list of names,
    also run exact matching (correct math for the situation, not NN <100% path).
    """
    coll = get_collection()
    model = _model()
    emb = model.encode([query_text]).tolist()
    out = coll.query(query_embeddings=emb, n_results=n_results, include=["documents", "metadatas", "distances"])
    results = []
    for i in range(len(out["ids"][0])):
        doc_id = out["ids"][0][i]
        doc_text = out["documents"][0][i] if out["documents"] else ""
        results.append({
            "id": doc_id,
            "document": doc_text,
            "metadata": (out["metadatas"][0][i] or {}) if out["metadatas"] else {},
            "distance": out["distances"][0][i] if out.get("distances") else None,
        })
        if record_usage:
            size_b = _text_size_bytes(doc_text)
            entropy_b = _text_entropy_bits(doc_text)
            record_call(
                doc_id,
                source="rag",
                chroma_id=doc_id,
                correlation_success_loss=correlation_success_loss,
                avg_success_loss_weight=avg_success_loss_weight,
                size_bytes=size_b,
                entropy_bits=entropy_b,
            )

    # Situation-specific: exact count/list when user asks for "how many names", "exact amount", "list names"
    if use_situation_specific and _wants_exact_count_or_list(query_text):
        total_names = 0
        all_names = []
        for r in results:
            doc = r.get("document") or ""
            total_names += _exact_count_names(doc)
            all_names.extend(_exact_list_names(doc))
        exact_count = len(set(all_names))
        exact_list = sorted(set(all_names))
        for r in results:
            r["exact_count_names"] = _exact_count_names(r.get("document") or "")
            r["exact_names_list"] = _exact_list_names(r.get("document") or "")
        if results:
            results[0]["situation_specific"] = {
                "exact_total_unique_names": exact_count,
                "exact_names_list": exact_list,
                "method": "exact_math",
            }

    return results


def delete_by_ids(ids: list[str]) -> None:
    """Remove documents from ChromaDB (e.g. after eviction)."""
    if not ids:
        return
    get_collection().delete(ids=ids)
