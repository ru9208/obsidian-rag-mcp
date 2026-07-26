"""向量检索：加载 FAISS 索引 + Ollama embed query。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from embed.ollama_embed import embed_text
from index.faiss_store import FaissStore, SearchHit, _default_vector_dir

DEFAULT_FETCH_K = 20
DEFAULT_TOP_K = 4


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _hybrid_enabled() -> bool:
    raw = os.environ.get("HYBRID_SEARCH_ENABLED", "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _rerank_enabled() -> bool:
    raw = os.environ.get("RERANK_ENABLED", "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def search_query(
    query: str,
    *,
    top_k: int | None = None,
    vector_dir: Path | None = None,
) -> list[SearchHit]:
    """检索流水线：混合/向量召回 →（可选）Rerank → top_k。"""
    fetch_k = _env_int("RETRIEVAL_FETCH_K", DEFAULT_FETCH_K)
    final_k = top_k if top_k is not None else _env_int("RETRIEVAL_TOP_K", DEFAULT_TOP_K)

    if _hybrid_enabled():
        from index.hybrid_search import hybrid_search

        candidates = hybrid_search(query, top_k=fetch_k, vector_dir=vector_dir)
    else:
        store = FaissStore.load(vector_dir)
        vector = embed_text(query)
        candidates = store.search(vector, top_k=min(fetch_k, store.size))

    if _rerank_enabled() and candidates:
        from index.rerank import rerank_hits

        return rerank_hits(query, candidates, top_k=final_k)

    return candidates[:final_k]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Search obsidian-rag index")
    parser.add_argument("query", help="检索问题")
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()

    hits = search_query(args.query, top_k=args.top_k)
    print(f"vector_dir={_default_vector_dir().resolve()}")
    print(f"hybrid={_hybrid_enabled()} rerank={_rerank_enabled()}")
    print(f"query={args.query!r}")
    print(f"hits={len(hits)}")
    for i, hit in enumerate(hits):
        preview = hit.text.replace("\n", " ")[:120]
        print(f"[{i}] score={hit.score:.4f} source={Path(hit.source_path).name} chunk={hit.chunk_index}")
        print(f"    {preview}")
