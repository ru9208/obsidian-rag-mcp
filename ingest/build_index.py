"""全 vault 批量 ingest：读 md → 切分 → embed → 写入 FAISS。"""

from __future__ import annotations

import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from embed.ollama_embed import embed_text
from index.faiss_store import ChunkRecord, FaissStore, _default_vector_dir
from ingest.chunker import chunk_text
from ingest.loader import iter_markdown_paths, read_markdown


def build_index(
    *,
    vector_dir: Path | None = None,
    rebuild: bool = True,
    source_paths: list[Path] | None = None,
) -> dict[str, int]:
    """批量建索引。`source_paths` 为 None 时处理全 vault。"""
    paths = source_paths if source_paths is not None else iter_markdown_paths()
    out_dir = (vector_dir or _default_vector_dir()).resolve()

    records: list[ChunkRecord] = []
    vectors: list[list[float]] = []
    stats = {
        "files_total": len(paths),
        "files_ok": 0,
        "files_skip": 0,
        "chunks_total": 0,
        "chunks_skip": 0,
    }

    t0 = time.perf_counter()
    print(f"vault_files={stats['files_total']}")
    print(f"vector_dir={out_dir}")
    print(f"rebuild={rebuild}")

    for file_idx, path in enumerate(paths, start=1):
        try:
            text = read_markdown(path)
        except OSError as exc:
            stats["files_skip"] += 1
            print(f"[{file_idx}/{stats['files_total']}] SKIP read {path.name}: {exc}")
            continue

        chunks = chunk_text(text)
        if not chunks:
            stats["files_skip"] += 1
            print(f"[{file_idx}/{stats['files_total']}] SKIP empty {path.name}")
            continue

        file_chunks = 0
        for chunk_index, chunk in enumerate(chunks):
            try:
                vector = embed_text(chunk)
            except (OSError, RuntimeError) as exc:
                stats["chunks_skip"] += 1
                print(f"  SKIP embed {path.name}#{chunk_index}: {exc}")
                continue

            records.append(
                ChunkRecord(
                    text=chunk,
                    source_path=str(path.resolve()),
                    chunk_index=chunk_index,
                )
            )
            vectors.append(vector)
            file_chunks += 1
            stats["chunks_total"] += 1

        stats["files_ok"] += 1
        print(f"[{file_idx}/{stats['files_total']}] OK {path.name} chunks={file_chunks}")

    if not records:
        raise RuntimeError("没有成功 ingest 任何 chunk")

    dim = len(vectors[0])
    store = FaissStore(vector_dir=out_dir, dim=dim)
    store.add(records, vectors)
    store.save()

    elapsed = time.perf_counter() - t0
    print("---")
    print(f"saved={out_dir}")
    print(f"index_size={store.size}")
    print(f"files_ok={stats['files_ok']} files_skip={stats['files_skip']}")
    print(f"chunks_total={stats['chunks_total']} chunks_skip={stats['chunks_skip']}")
    print(f"elapsed_sec={elapsed:.1f}")
    return stats


def resolve_paths_by_filename(*names: str) -> list[Path]:
    """按文件名（basename）筛选 vault 内 md。"""
    wanted = set(names)
    paths = [p for p in iter_markdown_paths() if p.name in wanted]
    missing = wanted - {p.name for p in paths}
    if missing:
        raise FileNotFoundError(f"vault 中未找到: {', '.join(sorted(missing))}")
    return paths


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Obsidian vault → FAISS index")
    parser.add_argument(
        "--file",
        action="append",
        metavar="NAME",
        help="只 ingest 指定文件名（可重复），如 --file \"foggy village.md\"",
    )
    args = parser.parse_args()

    selected = resolve_paths_by_filename(*args.file) if args.file else None
    build_index(rebuild=True, source_paths=selected)
