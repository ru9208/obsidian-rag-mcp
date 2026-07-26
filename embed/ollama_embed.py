"""Ollama Embedding 客户端。"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_EMBEDDING_MODEL = "bge-m3:567m"


def _ollama_base_url() -> str:
    return os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).rstrip("/")


def _embedding_model() -> str:
    return os.environ.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


def embed_text(text: str, *, model: str | None = None, base_url: str | None = None) -> list[float]:
    """调用本机 Ollama 生成单条文本 embedding。"""
    body = json.dumps(
        {
            "model": model or _embedding_model(),
            "input": text,
        }
    ).encode("utf-8")

    url = f"{(base_url or _ollama_base_url())}/api/embed"
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama embed 失败 HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"无法连接 Ollama: {exc.reason}") from exc

    embeddings = payload.get("embeddings")
    if not embeddings or not isinstance(embeddings, list) or not embeddings[0]:
        raise RuntimeError(f"Ollama 响应缺少 embeddings: {payload!r}")

    vector = embeddings[0]
    if not isinstance(vector, list):
        raise RuntimeError(f"embedding 格式异常: {type(vector).__name__}")

    return [float(x) for x in vector]


if __name__ == "__main__":
    sample = "obsidian-rag embed smoke test"
    vector = embed_text(sample)
    print(f"model={_embedding_model()}")
    print(f"base_url={_ollama_base_url()}")
    print(f"text_len={len(sample)}")
    print(f"dim={len(vector)}")
    print(f"head={vector[:5]}")
