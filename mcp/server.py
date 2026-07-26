"""obsidian-rag MCP server (stdio): search_notes + rebuild_index."""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent


def _import_fastmcp():
    """Import PyPI `mcp` SDK; local `mcp/` package shadows it on sys.path."""
    root = _ROOT.resolve()
    removed: list[str] = []
    for entry in list(sys.path):
        try:
            base = Path.cwd() if entry in ("", ".") else Path(entry)
            if base.resolve() == root:
                sys.path.remove(entry)
                removed.append(entry)
        except OSError:
            continue
    try:
        from mcp.server.fastmcp import FastMCP as _FastMCP

        return _FastMCP
    finally:
        for entry in reversed(removed):
            sys.path.insert(0, entry)


FastMCP = _import_fastmcp()

if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv

from index.faiss_store import FAISS_FILENAME, META_FILENAME, SearchHit, _default_vector_dir
from index.search import (
    DEFAULT_FETCH_K,
    DEFAULT_TOP_K,
    _env_int,
    _hybrid_enabled,
    _rerank_enabled,
)

mcp = FastMCP("obsidian-rag")

_PREVIEW_LEN = 200


def _load_project_env() -> None:
    """Load `.env` if present; existing env (from Cursor mcp.json) wins."""
    load_dotenv(_ROOT / ".env", override=False)


def _index_ready() -> bool:
    root = _default_vector_dir()
    return (root / FAISS_FILENAME).is_file() and (root / META_FILENAME).is_file()


def _format_hits(hits: list[SearchHit], *, rerank_skipped: bool) -> str:
    lines: list[str] = []
    for i, hit in enumerate(hits):
        preview = hit.text.replace("\n", " ")[:_PREVIEW_LEN]
        name = Path(hit.source_path).name
        lines.append(f"[{i}] score={hit.score:.4f} source={name} chunk={hit.chunk_index}")
        lines.append(f"    {preview}")

    payload = {
        "rerank_skipped": rerank_skipped,
        "hits": [
            {
                "score": hit.score,
                "source_path": hit.source_path,
                "chunk_index": hit.chunk_index,
                "text": hit.text,
            }
            for hit in hits
        ],
    }
    lines.append("---")
    lines.append(json.dumps(payload, ensure_ascii=False))
    return "\n".join(lines)


def _search_with_rerank_fallback(query: str) -> tuple[list[SearchHit], bool]:
    fetch_k = _env_int("RETRIEVAL_FETCH_K", DEFAULT_FETCH_K)
    final_k = _env_int("RETRIEVAL_TOP_K", DEFAULT_TOP_K)

    if _hybrid_enabled():
        from index.hybrid_search import hybrid_search

        candidates = hybrid_search(query, top_k=fetch_k)
    else:
        from embed.ollama_embed import embed_text
        from index.faiss_store import FaissStore

        store = FaissStore.load(None)
        vector = embed_text(query)
        candidates = store.search(vector, top_k=min(fetch_k, store.size))

    if _rerank_enabled() and candidates:
        try:
            from index.rerank import rerank_hits

            return rerank_hits(query, candidates, top_k=final_k), False
        except Exception:
            return candidates[:final_k], True

    return candidates[:final_k], False


@contextlib.contextmanager
def _logs_to_stderr():
    """build_index 会 print；MCP stdio 不能污染 stdout。"""
    old_stdout = sys.stdout
    sys.stdout = sys.stderr
    try:
        yield
    finally:
        sys.stdout = old_stdout


@mcp.tool()
def search_notes(query: str) -> str:
    """Search Obsidian vault index (hybrid recall + rerank). Returns text previews and trailing JSON."""
    text = (query or "").strip()
    if not text:
        return "错误：query 不能为空。"

    if not _index_ready():
        return "错误：索引不存在，请先调用 rebuild_index 或运行 ingest/build_index.py。"

    try:
        hits, rerank_skipped = _search_with_rerank_fallback(text)
    except FileNotFoundError:
        return "错误：索引不存在，请先调用 rebuild_index。"
    except OSError as exc:
        return f"错误：Ollama 连接失败（请确认 Ollama 已启动）：{exc}"
    except Exception as exc:
        return f"错误：检索失败：{exc}"

    if not hits:
        return _format_hits([], rerank_skipped=rerank_skipped)

    return _format_hits(hits, rerank_skipped=rerank_skipped)


@mcp.tool()
def rebuild_index(file: str | None = None) -> str:
    """Rebuild FAISS index for the full vault, or one file by basename (e.g. foggy village.md)."""
    from ingest.build_index import build_index, resolve_paths_by_filename

    try:
        selected = resolve_paths_by_filename(file) if file else None
    except FileNotFoundError as exc:
        return f"错误：{exc}"

    try:
        with _logs_to_stderr():
            stats = build_index(rebuild=True, source_paths=selected)
    except RuntimeError as exc:
        return f"错误：{exc}"
    except OSError as exc:
        return f"错误：Ollama 连接失败（请确认 Ollama 已启动）：{exc}"
    except Exception as exc:
        return f"错误：建索引失败：{exc}"

    payload = {
        "vector_dir": str(_default_vector_dir().resolve()),
        "scope": file or "full_vault",
        **stats,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def main() -> None:
    _load_project_env()
    mcp.run()


if __name__ == "__main__":
    main()
