"""混合检索：FAISS 向量 + BM25，RRF 融合。"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from rank_bm25 import BM25Okapi

from embed.ollama_embed import embed_text
from index.faiss_store import META_FILENAME, ChunkRecord, FaissStore, SearchHit, _default_vector_dir

DEFAULT_BM25_FETCH_K = 20
DEFAULT_VECTOR_FETCH_K = 20
DEFAULT_TOP_K = 4
RRF_K = 60


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _tokenize(text: str) -> list[str]:
    """中英混合简易分词。"""
    return re.findall(r"[\u4e00-\u9fff]+|[a-zA-Z0-9]+", text.lower())


def _chunk_id(record: ChunkRecord) -> tuple[str, int]:
    return (record.source_path, record.chunk_index)


def load_records(vector_dir: Path | None = None) -> list[ChunkRecord]:
    root = (vector_dir or _default_vector_dir()).resolve()
    meta_path = root / META_FILENAME
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    return [ChunkRecord(**item) for item in data]


def hybrid_search(
    query: str,
    *,
    top_k: int | None = None,
    bm25_fetch_k: int | None = None,
    vector_fetch_k: int | None = None,
    vector_dir: Path | None = None,
) -> list[SearchHit]:
    """BM25 + 向量双路召回，RRF 融合后返回 top_k。"""
    final_k = top_k if top_k is not None else _env_int("RETRIEVAL_TOP_K", DEFAULT_TOP_K)
    bm25_k = bm25_fetch_k if bm25_fetch_k is not None else _env_int("BM25_FETCH_K", DEFAULT_BM25_FETCH_K)
    vector_k = vector_fetch_k if vector_fetch_k is not None else _env_int("RETRIEVAL_FETCH_K", DEFAULT_VECTOR_FETCH_K)

    records = load_records(vector_dir)
    if not records:
        return []

    by_id = {_chunk_id(record): record for record in records}

    store = FaissStore.load(vector_dir)
    query_vector = embed_text(query)
    vector_hits = store.search(query_vector, top_k=min(vector_k, store.size))

    bm25 = BM25Okapi([_tokenize(record.text) for record in records])
    bm25_scores = bm25.get_scores(_tokenize(query))
    bm25_ranked = sorted(
        range(len(records)),
        key=lambda i: bm25_scores[i],
        reverse=True,
    )[: min(bm25_k, len(records))]

    rrf_scores: dict[tuple[str, int], float] = {}

    for rank, hit in enumerate(vector_hits):
        key = (hit.source_path, hit.chunk_index)
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (RRF_K + rank + 1)

    for rank, idx in enumerate(bm25_ranked):
        key = _chunk_id(records[idx])
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (RRF_K + rank + 1)

    merged = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)[:final_k]

    hits: list[SearchHit] = []
    for (source_path, chunk_index), score in merged:
        record = by_id[(source_path, chunk_index)]
        hits.append(
            SearchHit(
                text=record.text,
                source_path=record.source_path,
                chunk_index=record.chunk_index,
                score=float(score),
            )
        )
    return hits


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Hybrid search (FAISS + BM25)")
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()

    results = hybrid_search(args.query, top_k=args.top_k)
    print(f"vector_dir={_default_vector_dir().resolve()}")
    print(f"query={args.query!r}")
    print(f"hits={len(results)}")
    for i, hit in enumerate(results):
        preview = hit.text.replace("\n", " ")[:120]
        print(f"[{i}] rrf={hit.score:.4f} source={Path(hit.source_path).name} chunk={hit.chunk_index}")
        print(f"    {preview}")
