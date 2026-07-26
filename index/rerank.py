"""Rerank：对候选 chunk 用 cross-encoder 精排。"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from index.faiss_store import SearchHit

_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RERANK_MODEL = str(_ROOT / "models" / "bge-reranker-base")


def _rerank_model_name() -> str:
    raw = os.environ.get("RERANK_MODEL", DEFAULT_RERANK_MODEL).strip()
    path = Path(raw)
    if path.exists():
        return str(path.resolve())
    return raw


@lru_cache(maxsize=1)
def _get_cross_encoder():
    """懒加载模型（首次会下载权重）。"""
    hf_endpoint = os.environ.get("HF_ENDPOINT", "").strip()
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint

    from sentence_transformers import CrossEncoder

    return CrossEncoder(_rerank_model_name())


def rerank_hits(
    query: str,
    hits: list[SearchHit],
    *,
    top_k: int = 4,
) -> list[SearchHit]:
    """对 (query, chunk)  pairs 打分，返回 top_k。"""
    if not hits:
        return []
    if len(hits) == 1:
        return hits

    model = _get_cross_encoder()
    pairs = [[query, hit.text] for hit in hits]
    scores = model.predict(pairs)

    ranked = sorted(
        zip(hits, scores, strict=True),
        key=lambda item: float(item[1]),
        reverse=True,
    )[:top_k]

    return [
        SearchHit(
            text=hit.text,
            source_path=hit.source_path,
            chunk_index=hit.chunk_index,
            score=float(score),
        )
        for hit, score in ranked
    ]
