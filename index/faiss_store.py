"""FAISS 向量索引读写。"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss
import numpy as np

DEFAULT_VECTOR_DIR = Path(r"D:\CODE\obsidian-rag\data\vectorstore")
DEFAULT_EMBED_DIM = 1024  # bge-m3:567m 试跑 dim
FAISS_FILENAME = "index.faiss"
META_FILENAME = "metadata.json"


def _default_vector_dir() -> Path:
    raw = os.environ.get("VECTOR_DIR")
    return Path(raw) if raw else DEFAULT_VECTOR_DIR


@dataclass
class ChunkRecord:
    """待入库的一条 chunk 元数据。"""

    text: str
    source_path: str
    chunk_index: int


@dataclass
class SearchHit:
    """相似度检索命中结果。"""

    text: str
    source_path: str
    chunk_index: int
    score: float


class FaissStore:
    """本地 FAISS 索引（IndexFlatIP + L2 归一化）+ JSON 元数据 sidecar。"""

    def __init__(self, vector_dir: Path | None = None, *, dim: int = DEFAULT_EMBED_DIM) -> None:
        """创建空索引；`vector_dir` 默认读 env `VECTOR_DIR`。"""
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.vector_dir = (vector_dir or _default_vector_dir()).resolve()
        self.dim = dim
        self._index = faiss.IndexFlatIP(dim)
        self._records: list[ChunkRecord] = []

    @property
    def size(self) -> int:
        return len(self._records)

    def add(self, records: list[ChunkRecord], vectors: list[list[float]]) -> None:
        """追加多条 chunk 及其 embedding；`len(records)` 须等于 `len(vectors)`。"""
        if len(records) != len(vectors):
            raise ValueError("records 与 vectors 数量须一致")
        if not records:
            return

        matrix = np.array(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != self.dim:
            raise ValueError(f"vectors 须为 (n, {self.dim}) 形状")

        faiss.normalize_L2(matrix)
        self._index.add(matrix)
        self._records.extend(records)

    def save(self) -> None:
        """持久化 FAISS 索引与元数据到 `vector_dir`。"""
        self.vector_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self.vector_dir / FAISS_FILENAME))
        meta_path = self.vector_dir / META_FILENAME
        payload = [asdict(record) for record in self._records]
        meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, vector_dir: Path | None = None, *, dim: int = DEFAULT_EMBED_DIM) -> FaissStore:
        """从 `vector_dir` 加载已有索引。"""
        root = (vector_dir or _default_vector_dir()).resolve()
        index_path = root / FAISS_FILENAME
        meta_path = root / META_FILENAME
        if not index_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(f"索引不存在: {root}（缺少 {FAISS_FILENAME} 或 {META_FILENAME}）")

        store = cls(vector_dir=root, dim=dim)
        loaded = faiss.read_index(str(index_path))
        if loaded.d != dim:
            raise ValueError(f"索引维度 {loaded.d} 与期望 dim={dim} 不一致")
        store._index = loaded

        data = json.loads(meta_path.read_text(encoding="utf-8"))
        store._records = [ChunkRecord(**item) for item in data]
        if store._index.ntotal != len(store._records):
            raise ValueError("FAISS 向量数与 metadata 条数不一致")
        return store

    def search(self, query_vector: list[float], top_k: int = 4) -> list[SearchHit]:
        """L2 归一化后 Inner Product 检索（等价余弦相似度）。"""
        if self.size == 0:
            return []
        if len(query_vector) != self.dim:
            raise ValueError(f"query_vector 维度须为 {self.dim}")
        if top_k <= 0:
            return []

        query = np.array([query_vector], dtype=np.float32)
        faiss.normalize_L2(query)
        k = min(top_k, self.size)
        scores, indices = self._index.search(query, k)

        hits: list[SearchHit] = []
        for score, idx in zip(scores[0].tolist(), indices[0].tolist(), strict=True):
            if idx < 0:
                continue
            record = self._records[idx]
            hits.append(
                SearchHit(
                    text=record.text,
                    source_path=record.source_path,
                    chunk_index=record.chunk_index,
                    score=float(score),
                )
            )
        return hits


def sample_live_pipeline(
    *,
    source_filename: str = "The Old Man And The Sea.md",
    vector_subdir: str = "sample_live",
) -> tuple[Path, int, int, float]:
    """1 个真实 chunk：读 md → 切分 → embed → FaissStore 存→载→查。"""
    from embed.ollama_embed import embed_text
    from ingest.chunker import chunk_text
    from ingest.loader import iter_markdown_paths, read_markdown

    paths = iter_markdown_paths()
    chosen = next((p for p in paths if p.name == source_filename), None)
    if chosen is None:
        raise FileNotFoundError(f"vault 中未找到: {source_filename}")

    chunks = chunk_text(read_markdown(chosen))
    if not chunks:
        raise ValueError(f"文件无可用 chunk: {chosen}")

    chunk = chunks[0]
    vector = embed_text(chunk)
    dim = len(vector)
    record = ChunkRecord(text=chunk, source_path=str(chosen.resolve()), chunk_index=0)

    out_dir = _default_vector_dir() / vector_subdir
    store = FaissStore(vector_dir=out_dir, dim=dim)
    store.add([record], [vector])
    store.save()

    loaded = FaissStore.load(out_dir, dim=dim)
    hits = loaded.search(vector, top_k=1)
    if not hits:
        raise RuntimeError("检索未返回结果")
    return chosen, len(chunk), dim, hits[0].score


if __name__ == "__main__":
    import sys

    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    if len(sys.argv) > 1 and sys.argv[1] == "live":
        path, chunk_len, dim, score = sample_live_pipeline()
        print(f"path={path}")
        print(f"chunk_len={chunk_len}")
        print(f"dim={dim}")
        print(f"top1_score={score:.4f}")
    else:
        store = FaissStore()
        records = [
            ChunkRecord(text="obsidian rag test", source_path="demo.md", chunk_index=0),
            ChunkRecord(text="another note", source_path="demo2.md", chunk_index=0),
        ]
        rng = np.random.default_rng(0)
        vectors = [rng.standard_normal(store.dim).tolist() for _ in records]
        store.add(records, vectors)
        store.save()

        loaded = FaissStore.load(store.vector_dir)
        hits = loaded.search(vectors[0], top_k=1)
        print(f"vector_dir={store.vector_dir}")
        print(f"size={loaded.size}")
        print(f"top1={hits[0].source_path} score={hits[0].score:.4f}")
