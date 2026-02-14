"""Config: paths and env. All time in seconds for scoring."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("CLAWDBOT_DATA_DIR", str(BASE_DIR.parent / "data")))
DATA_DIR.mkdir(parents=True, exist_ok=True)

# ChromaDB (vectors for RAG)
CHROMA_PATH = DATA_DIR / "chroma"
CHROMA_COLLECTION = "business_rag"

# SQLite: sessions + scoring metadata
SQLITE_PATH = DATA_DIR / "clawdbot.sqlite"

# ClawdBot gateway (Nano) – optional; if set, /chat proxies here
CLAWDBOT_GATEWAY_URL = os.environ.get("CLAWDBOT_GATEWAY_URL", "").strip()

# Time unit for scoring (seconds)
TIME_UNIT_SECONDS = 1
