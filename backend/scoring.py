"""
Storage eviction scoring. Same time unit (seconds). All scaling ×100 where specified.

Formula:
  call_ratio_100 = (call_count / max(age_seconds, 1)) * 100   # not a decimal
  exponent_100 = (correlation_success_loss / avg_success_loss_weight) * 100   # positive/negative effect on success, not decimal
  retention = (call_ratio_100 + 1e-6) ** (exponent_100 / 100)

  Storage (bytes = single-digit lowest measurement):
  space_ratio = free_bytes / max(size_bytes_this_piece, 1)
  space_term = space_ratio / max(avg_entropy_per_piece, 1e-6) / max(specific_entropy_this_piece, 1e-6)
  space_sig_100 = space_term * 100
  entropy_score_100 = (specific_entropy / max(avg_entropy, 1e-6)) * 100
  combined_storage = (space_sig_100 * entropy_score_100) ** (exponent_100 / 100)   # success score ×100 as exponent (normalized)
  keep_score = retention * combined_storage   # high = keep
  eviction_score = -keep_score   # low = evict first

  Entropy: stored as bits (e.g. size_bytes * 2.5 for text); avg_entropy = mean over all pieces.
"""
import math
import sqlite3
import time
from pathlib import Path
from typing import Optional

from config import SQLITE_PATH

# Text entropy ~2.5 bits per byte (Shannon); used when entropy not stored
BITS_PER_BYTE_TEXT = 2.5


def _conn():
    SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(str(SQLITE_PATH))


def init_schema(cursor: sqlite3.Cursor) -> None:
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scoring_metadata (
            doc_id TEXT PRIMARY KEY,
            chroma_id TEXT,
            call_count INTEGER NOT NULL DEFAULT 0,
            first_seen_ts REAL NOT NULL,
            last_called_ts REAL NOT NULL,
            correlation_success_loss REAL NOT NULL DEFAULT 0,
            avg_success_loss_weight REAL NOT NULL DEFAULT 1,
            source TEXT,
            size_bytes INTEGER NOT NULL DEFAULT 0,
            entropy_bits REAL NOT NULL DEFAULT 0
        )
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_scoring_last_called ON scoring_metadata(last_called_ts)
    """)
    # Backfill: add columns if missing (SQLite doesn't support IF NOT EXISTS for columns)
    for col, typ in [("size_bytes", "INTEGER"), ("entropy_bits", "REAL")]:
        try:
            cursor.execute(f"ALTER TABLE scoring_metadata ADD COLUMN {col} {typ} DEFAULT 0")
        except sqlite3.OperationalError:
            pass


def record_call(
    doc_id: str,
    *,
    source: str = "rag",
    chroma_id: Optional[str] = None,
    correlation_success_loss: float = 0.0,
    avg_success_loss_weight: float = 1.0,
    size_bytes: int = 0,
    entropy_bits: float = 0.0,
) -> None:
    """Record a call (or add) for a document. Updates call_count, last_called_ts. Stores size_bytes and entropy_bits."""
    now = time.time()
    conn = _conn()
    try:
        cur = conn.cursor()
        init_schema(cur)
        cur.execute(
            """
            INSERT INTO scoring_metadata
            (doc_id, chroma_id, call_count, first_seen_ts, last_called_ts, correlation_success_loss, avg_success_loss_weight, source, size_bytes, entropy_bits)
            VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(doc_id) DO UPDATE SET
                call_count = call_count + 1,
                last_called_ts = ?,
                correlation_success_loss = ?,
                avg_success_loss_weight = ?,
                size_bytes = CASE WHEN ? > 0 THEN ? ELSE size_bytes END,
                entropy_bits = CASE WHEN ? > 0 THEN ? ELSE entropy_bits END
            """,
            (
                doc_id,
                chroma_id or doc_id,
                now,
                now,
                correlation_success_loss,
                max(avg_success_loss_weight, 1e-6),
                source,
                max(size_bytes, 0),
                max(entropy_bits, 0.0),
                now,
                correlation_success_loss,
                max(avg_success_loss_weight, 1e-6),
                size_bytes,
                size_bytes,
                entropy_bits,
                entropy_bits,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def get_eviction_candidates(
    limit: int = 50,
    used_bytes: Optional[int] = None,
    free_bytes: Optional[int] = None,
    now_ts: Optional[float] = None,
) -> list[dict]:
    """
    Score each doc with ×100 scaling, storage/entropy terms, success as exponent.
    Returns candidates with lowest eviction_score first (evict these).
    Uses bytes for storage (single-digit lowest measurement).
    """
    now = now_ts or time.time()
    used = used_bytes if used_bytes is not None else 0
    free = max(free_bytes or 1, 1)

    conn = _conn()
    try:
        cur = conn.cursor()
        init_schema(cur)
        cur.execute(
            """
            SELECT doc_id, chroma_id, call_count, first_seen_ts, last_called_ts,
                   correlation_success_loss, avg_success_loss_weight, size_bytes, entropy_bits
            FROM scoring_metadata
            """
        )
        rows = cur.fetchall()
    finally:
        conn.close()

    # Average entropy across all pieces (for division)
    n = len(rows)
    total_entropy = 0.0
    for r in rows:
        _, _, _, _, _, _, _, size_b, entropy_b = r
        e = entropy_b if entropy_b and entropy_b > 0 else max(size_b, 0) * BITS_PER_BYTE_TEXT
        total_entropy += e
    avg_entropy_per_piece = total_entropy / max(n, 1)

    scored = []
    for r in rows:
        doc_id, chroma_id, call_count, first_seen_ts, last_called_ts, corr, avg_w, size_bytes, entropy_bits = r
        age = max(now - first_seen_ts, 1.0)

        # Times called / time on machine × 100 (not a decimal)
        call_ratio_100 = (call_count / age) * 100
        # Exponent: positive/negative effect on success over average × 100 (not a decimal)
        exponent_100 = (corr / max(avg_w, 1e-6)) * 100
        exponent_100 = max(-1000.0, min(1000.0, exponent_100))
        retention = (call_ratio_100 + 1e-6) ** (exponent_100 / 100)

        # Storage: free / size_this_piece (bytes); then / avg_entropy; then / specific_entropy
        size_b = max(size_bytes or 0, 1)
        spec_entropy = entropy_bits if entropy_bits and entropy_bits > 0 else size_b * BITS_PER_BYTE_TEXT
        avg_ent = max(avg_entropy_per_piece, 1e-6)
        space_ratio = free / size_b
        space_term = space_ratio / avg_ent / max(spec_entropy, 1e-6)
        space_sig_100 = space_term * 100
        entropy_score_100 = (spec_entropy / avg_ent) * 100
        # Multiply space significance ×100 and entropy score ×100, then multiply with each other; success score ×100 as exponent (normalized)
        combined_storage = (space_sig_100 * entropy_score_100 + 1e-9) ** (exponent_100 / 100)
        # Self-tuning: recency boost (ARC-style – recent access favors keep)
        recency_boost = 1.0 / (1.0 + (now - last_called_ts) / 3600.0)
        # Frequency aging (TinyLFU-style): favor recent frequency; decay with time
        keep_score = retention * combined_storage * (recency_boost + 0.5)
        eviction_score = -keep_score

        scored.append({
            "doc_id": doc_id,
            "chroma_id": chroma_id or doc_id,
            "call_count": call_count,
            "age_seconds": age,
            "call_ratio_100": call_ratio_100,
            "exponent_100": exponent_100,
            "retention": retention,
            "eviction_score": eviction_score,
            "keep_score": keep_score,
            "size_bytes": size_b,
            "entropy_bits": spec_entropy,
        })

    scored.sort(key=lambda x: x["eviction_score"])
    return scored[:limit]


def delete_scoring(doc_ids: list[str]) -> None:
    """Remove scoring rows after evicting from ChromaDB."""
    if not doc_ids:
        return
    conn = _conn()
    try:
        cur = conn.cursor()
        placeholders = ",".join("?" * len(doc_ids))
        cur.execute(f"DELETE FROM scoring_metadata WHERE doc_id IN ({placeholders})", doc_ids)
        conn.commit()
    finally:
        conn.close()
