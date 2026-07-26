"""将正文切分为固定长度文本块（不读文件、不建索引）。"""

from __future__ import annotations

import os

# 与 agent.md §3.4 / .env.example 一致
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def chunk_text(
    text: str,
    *,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[str]:
    """按字符长度滑动窗口切分；空文本返回空列表。"""
    size = chunk_size if chunk_size is not None else _env_int("KNOWLEDGE_CHUNK_SIZE", DEFAULT_CHUNK_SIZE)
    ov = overlap if overlap is not None else _env_int("KNOWLEDGE_CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP)

    if size <= 0:
        raise ValueError("chunk_size must be positive")
    if ov < 0 or ov >= size:
        raise ValueError("overlap must be in [0, chunk_size)")

    body = text.strip()
    if not body:
        return []

    chunks: list[str] = []
    start = 0
    length = len(body)

    while start < length:
        end = min(start + size, length)
        piece = body[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break
        start += size - ov

    return chunks


if __name__ == "__main__":
    sample = "ab " * 500  # 1500 chars
    parts = chunk_text(sample)
    print(f"input_len={len(sample.strip())} chunk_size={DEFAULT_CHUNK_SIZE} overlap={DEFAULT_CHUNK_OVERLAP}")
    print(f"chunk_count={len(parts)}")
    for i, part in enumerate(parts):
        print(f"  [{i}] len={len(part)} head={part[:40]!r} ... tail={part[-20:]!r}")
