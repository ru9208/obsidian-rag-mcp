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
| `data/vectorstore/` | Local index (not in git) |

## Notes

- Index and model weights are gitignored; rebuild/download after clone.
- Collaboration protocol lives in `d:\CODE\into_md\agent.md` (canonical).
