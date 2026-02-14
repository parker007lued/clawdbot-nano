"""
Scrape the web for correlated content; add to RAG without duplicates.
When storage is low, evict first then run this to refill with high-value, non-duplicate content.
Duplicate detection: SHA-256 of normalized text; hashes stored in SQLite.
"""
import hashlib
import os
import re
import sqlite3
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin, urlparse

from config import SQLITE_PATH, DATA_DIR

# Optional: requests + beautifulsoup for scraping
try:
    import requests
    from bs4 import BeautifulSoup
    HAS_SCRAPE = True
except ImportError:
    HAS_SCRAPE = False

CHUNK_SIZE = 800
OVERLAP = 100


def _conn():
    SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(str(SQLITE_PATH))


def _init_hashes(cursor: sqlite3.Cursor) -> None:
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS content_hashes (
            content_hash TEXT PRIMARY KEY,
            added_ts REAL NOT NULL
        )
    """)


def content_hash(text: str) -> str:
    """SHA-256 of normalized text for duplicate detection."""
    normalized = re.sub(r"\s+", " ", (text or "").strip().lower())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def is_duplicate(text: str) -> bool:
    """True if this content is already stored (by hash)."""
    h = content_hash(text)
    conn = _conn()
    try:
        cur = conn.cursor()
        _init_hashes(cur)
        cur.execute("SELECT 1 FROM content_hashes WHERE content_hash = ?", (h,))
        return cur.fetchone() is not None
    finally:
        conn.close()


def mark_added(text: str) -> None:
    """Record content hash so we don't add duplicates later."""
    import time
    h = content_hash(text)
    conn = _conn()
    try:
        cur = conn.cursor()
        _init_hashes(cur)
        cur.execute("INSERT OR IGNORE INTO content_hashes (content_hash, added_ts) VALUES (?, ?)", (h, time.time()))
        conn.commit()
    finally:
        conn.close()


def _chunk(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    """Split text into overlapping chunks for RAG."""
    text = (text or "").strip()
    if not text:
        return []
    out = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        out.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap
    return [t for t in out if t]


def fetch_and_extract(url: str) -> Optional[str]:
    """Fetch URL and extract main text (no HTML). Returns None on failure."""
    if not HAS_SCRAPE:
        return None
    try:
        r = requests.get(url, timeout=15, headers={"User-Agent": "ClawdBot-RAG/1.0"})
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in ("script", "style", "nav", "footer", "header"):
            for e in soup.find_all(tag):
                e.decompose()
        body = soup.find("body") or soup
        text = body.get_text(separator=" ", strip=True)
        return re.sub(r"\s+", " ", text).strip() if text else None
    except Exception:
        return None


def scrape_and_add(
    seed_urls: list[str],
    max_chunks: int = 50,
    correlation_keywords: Optional[list[str]] = None,
) -> dict:
    """
    Scrape seed URLs; extract text; skip duplicates by hash; chunk and add to RAG.
    Returns { added: count, skipped_duplicates: count, chunks: list of added chunk texts }.
    """
    from rag import add_documents

    added = 0
    skipped = 0
    chunks_added = []

    for url in seed_urls:
        text = fetch_and_extract(url)
        if not text or len(text) < 50:
            continue
        if is_duplicate(text):
            skipped += 1
            continue
        mark_added(text)
        chunks = _chunk(text)
        for c in chunks[: max_chunks - added]:
            if is_duplicate(c):
                skipped += 1
                continue
            add_documents([c], source="scraper")
            mark_added(c)
            chunks_added.append(c[:200])
            added += 1
            if added >= max_chunks:
                break
        if added >= max_chunks:
            break

    return {"added": added, "skipped_duplicates": skipped, "chunks": chunks_added}


def scrape_correlated_without_duplicates(
    free_bytes: int,
    used_bytes: int,
    seed_urls: Optional[list[str]] = None,
    max_to_add: int = 30,
) -> dict:
    """
    When storage is low, call after eviction: add correlated content without duplicates.
    If seed_urls not provided, uses a small default list (configurable via env).
    """
    default_urls = os.environ.get("CLAWDBOT_SCRAPE_URLS", "").strip().split()
    urls = seed_urls or default_urls
    if not urls:
        return {"added": 0, "skipped_duplicates": 0, "message": "No seed URLs configured (CLAWDBOT_SCRAPE_URLS)"}
    return scrape_and_add(urls, max_chunks=max_to_add)
