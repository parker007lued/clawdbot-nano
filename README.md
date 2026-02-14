# ClawdBot Nano – Jetson Nano software only

Backend for ClawdBot + Business RAG and storage optimization. Runs on the Jetson Nano; data stored locally.

## Features

- **RAG**: ChromaDB + SQLite (sessions, scoring).
- **Eviction math**: Call ratio x100, exponent x100 (success/avg effect), storage/entropy terms; recency + frequency self-tuning. Low keep-score data is evicted.
- **When storage is low**: Evict non-optimal data, then scrape for correlated content **without duplicates** (content hash in SQLite).
- **Situation-specific retrieval**: Exact count/list when user asks for "how many names", "exact amount", etc.

## Quick start (on Nano)

`ash
cd backend
pip install -r requirements.txt
export CLAWDBOT_DATA_DIR=./data
uvicorn main:app --host 0.0.0.0 --port 8000
`

## Eviction + scrape when storage is low

`ash
curl -X POST http://localhost:8000/api/evict-and-scrape -H "Content-Type: application/json" -d '{"free_threshold_bytes": 52428800, "evict_limit": 30, "scrape_max_chunks": 30}'
`

## License

Use as you like; no warranty.
