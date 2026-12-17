# obsidian-rag-mcp

MCP server for local Obsidian RAG — hybrid search + rerank so agents can retrieve your notes with less token use and better relevance.

Local RAG pipeline for an Obsidian vault: ingest markdown, FAISS vector index, hybrid (BM25 + vector) search, cross-encoder rerank, and MCP tools for Cursor.

## Requirements

- Python 3.11+ (project uses `.venv`)
- [Ollama](https://ollama.com/) with `bge-m3:567m` for embeddings
- NVIDIA GPU optional (rerank uses PyTorch; CPU fallback possible)

## Setup

```powershell
git clone https://github.com/ru9208/obsidian-rag-mcp.git
cd obsidian-rag-mcp
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
# Edit .env: VAULT_PATH, VECTOR_DIR, etc.
# Download rerank model to models/bge-reranker-base (see .env.example RERANK_MODEL)
.venv\Scripts\python.exe ingest\build_index.py
```

## Daily review

One skill a day, at most three stems, capped at 25 minutes. FSRS-5 uses a single parameter list for the whole vault and only chooses which skill is due.

The scanner reads markdown from `--notes-root`, then `NOTES_ROOT`, then `VAULT_PATH`, then `D:\OneDrive\文档\obsidian-O\o`. It does not rewrite notes and it does not call `search_notes`. Queue, grades, and due dates are stored in `data/review/state.json`.

```powershell
python -m review
python -m review --notes-root D:\OneDrive\文档\obsidian-O\o
python -m review grade --rating good
python -m review grade --rating good --stem-id STEM_ID
```

Ratings: `again` could not name the move, `hard` the move was right but a later step failed, `good` finished, `easy` also stated the failure mode before opening the note. A stem gets its own due date only after two stems of that skill are graded `good` or `easy`.

`tests/fixtures/vault` is fixture notes, not the vault. A run on that tree does not write `data/review/state.json` unless `--state` is passed.

```powershell
python -m unittest discover -s tests -v
```

## Search (CLI)

```powershell
.venv\Scripts\python.exe index\search.py "your query"
```

## MCP (Cursor)

See `mcp/cursor-config.example.json`. Start server:

```powershell
.venv\Scripts\python.exe mcp\server.py
```

Tools: `search_notes`, `rebuild_index`.

## Layout

| Path | Role |
|------|------|
| `ingest/` | Load vault, chunk, build index |
| `embed/` | Ollama embeddings |
| `index/` | FAISS store, hybrid search, rerank |
| `mcp/` | MCP server for Cursor |
| `review/` | Vault skill scan and one-skill daily queue |
| `data/vectorstore/` | Local index (not in git) |
| `data/review/state.json` | Queue, grades, and due dates |

## Notes

- Index and model weights are gitignored; rebuild/download after clone.
- Collaboration protocol lives in `d:\CODE\into_md\agent.md` (canonical).
