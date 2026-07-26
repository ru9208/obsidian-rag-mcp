"""扫描 Obsidian vault，列出 .md 路径并读取正文（不建索引）。"""

from __future__ import annotations

import os
from pathlib import Path

# 与 agent.md §4.4 / 问 29A 一致
DEFAULT_IGNORE_DIR_NAMES = frozenset({".obsidian", ".trash"})


def _default_vault_path() -> Path:
    raw = os.environ.get("VAULT_PATH", r"D:\OneDrive\文档\obsidian-O\o")
    return Path(raw)


def should_skip(path: Path, ignore_dir_names: frozenset[str] = DEFAULT_IGNORE_DIR_NAMES) -> bool:
    """路径任一段目录名落在排除集合中则跳过。"""
    return any(part in ignore_dir_names for part in path.parts)


def should_skip_file(path: Path) -> bool:
    """跳过 macOS/云同步产生的 ._ 前缀元数据文件（问 32A）。"""
    return path.name.startswith("._")


def iter_markdown_paths(
    vault_path: Path | None = None,
    ignore_dir_names: frozenset[str] = DEFAULT_IGNORE_DIR_NAMES,
) -> list[Path]:
    """返回 vault 下应处理的 .md 绝对路径列表（已排序）。"""
    root = (vault_path or _default_vault_path()).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"vault 目录不存在: {root}")

    results: list[Path] = []

    
    for path in root.rglob("*.md"):
        if not path.is_file():
            continue
        if should_skip(path, ignore_dir_names):
            continue
        if should_skip_file(path):
            continue
        results.append(path.resolve())
    results.sort()
    return results


def read_markdown(path: Path | str) -> str:
    """读取单个 .md 文件正文（UTF-8）。读失败时抛出异常。"""
    file_path = Path(path).resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"文件不存在: {file_path}")
    return file_path.read_text(encoding="utf-8")


def sample_pipeline(vault_path: Path | None = None) -> tuple[Path, int, int]:
    """读 1 个 md → 切分；优先选第一个非空正文。返回 (path, text_len, chunk_count)。"""
    from ingest.chunker import chunk_text

    paths = iter_markdown_paths(vault_path)
    if not paths:
        raise FileNotFoundError("vault 下没有可处理的 .md")

    chosen = paths[0]
    text = read_markdown(chosen)
    for candidate in paths:
        candidate_text = read_markdown(candidate)
        if candidate_text.strip():
            chosen = candidate
            text = candidate_text
            break

    chunks = chunk_text(text)
    return chosen, len(text), len(chunks)


if __name__ == "__main__":
    import sys

    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    if len(sys.argv) > 1 and sys.argv[1] == "sample":
        path, text_len, chunk_count = sample_pipeline()
        print(f"path={path}")
        print(f"text_len={text_len}")
        print(f"chunk_count={chunk_count}")
    else:
        paths = iter_markdown_paths()
        print(f"vault={_default_vault_path().resolve()}")
        print(f"count={len(paths)}")
        for p in paths[:20]:
            print(p)
        if len(paths) > 20:
            print(f"... and {len(paths) - 20} more")
