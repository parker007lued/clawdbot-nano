"""Session persistence in SQLite so state survives PC shutdown."""
import json
import sqlite3
import uuid
from typing import Any, Optional

from config import SQLITE_PATH


def _conn():
    SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(str(SQLITE_PATH))


def _init_sessions(cursor: sqlite3.Cursor) -> None:
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            messages TEXT NOT NULL
        )
    """)


def save_session(session_id: Optional[str], messages: list[dict]) -> str:
    """Save or update a session. Returns session id."""
    import time
    now = time.time()
    sid = session_id or str(uuid.uuid4())
    payload = json.dumps(messages)
    conn = _conn()
    try:
        cur = conn.cursor()
        _init_sessions(cur)
        cur.execute(
            """
            INSERT INTO sessions (id, created_at, updated_at, messages)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET updated_at = ?, messages = ?
            """,
            (sid, now, now, payload, now, payload),
        )
        conn.commit()
        return sid
    finally:
        conn.close()


def load_session(session_id: str) -> Optional[dict]:
    """Load session by id. Returns { id, created_at, updated_at, messages } or None."""
    conn = _conn()
    try:
        cur = conn.cursor()
        _init_sessions(cur)
        cur.execute(
            "SELECT id, created_at, updated_at, messages FROM sessions WHERE id = ?",
            (session_id,),
        )
        row = cur.fetchone()
        if not row:
            return None
        sid, created_at, updated_at, messages_json = row
        messages = json.loads(messages_json) if messages_json else []
        return {
            "id": sid,
            "created_at": created_at,
            "updated_at": updated_at,
            "messages": messages,
        }
    finally:
        conn.close()


def list_sessions(limit: int = 50) -> list[dict]:
    """List sessions by updated_at desc."""
    conn = _conn()
    try:
        cur = conn.cursor()
        _init_sessions(cur)
        cur.execute(
            "SELECT id, created_at, updated_at FROM sessions ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        )
        return [
            {"id": r[0], "created_at": r[1], "updated_at": r[2]}
            for r in cur.fetchall()
        ]
    finally:
        conn.close()
