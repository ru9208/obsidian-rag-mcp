"""Print the skill list and today's one skill.

    python -m review
    python -m review --notes-root PATH
    python -m review grade --rating good
    python -m review grade --rating good --stem-id STEM
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from review.queue import (
    DEFAULT_STATE_PATH,
    grade_skill,
    grade_stem,
    load_state,
    prepare_today,
    save_state,
    weights_of,
)
from review.report import format_report
from review.scan import DEFAULT_VAULT, scan_notes

SHANGHAI = ZoneInfo("Asia/Shanghai")
_REPO = Path(__file__).resolve().parent.parent
_DEFAULT_VECTOR = Path(r"D:\CODE\obsidian-rag\data\vectorstore")


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(_REPO / ".env", override=False)


def resolve_notes_root(flag: str | None) -> tuple[Path, str, str]:
    """Flag, then NOTES_ROOT, then VAULT_PATH, then the Windows vault path."""
    _load_dotenv()
    if flag:
        return Path(flag), flag, "flag"
    notes = os.environ.get("NOTES_ROOT")
    if notes:
        return Path(notes), notes, "env:NOTES_ROOT"
    vault = os.environ.get("VAULT_PATH")
    if vault:
        return Path(vault), vault, "env:VAULT_PATH"
    return Path(DEFAULT_VAULT), DEFAULT_VAULT, "default"


def session_date(override: str | None) -> date:
    if override:
        return date.fromisoformat(override)
    return datetime.now(SHANGHAI).date()


def _index_lines() -> list[str]:
    meta = _REPO / "data" / "vectorstore" / "metadata.json"
    faiss_path = _REPO / "data" / "vectorstore" / "index.faiss"
    lines = [
        f"repo_metadata_json={str(meta.is_file()).lower()}",
        f"repo_index_faiss={str(faiss_path.is_file()).lower()}",
        f"default_vector_dir={_DEFAULT_VECTOR}",
        f"default_vector_dir_exists={str(_DEFAULT_VECTOR.is_dir()).lower()}",
    ]
    raw = os.environ.get("VECTOR_DIR")
    if raw:
        vector = Path(raw)
        lines.append(f"vector_dir={raw}")
        lines.append(f"vector_dir_metadata_json={str((vector / 'metadata.json').is_file()).lower()}")
        lines.append(f"vector_dir_index_faiss={str((vector / 'index.faiss').is_file()).lower()}")
    else:
        lines.append("vector_dir=")
    return lines


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m review",
        description="Scan a vault and print one skill with up to three stems.",
    )
    parser.add_argument("--notes-root", help="Markdown notes root. Overrides NOTES_ROOT and VAULT_PATH.")
    parser.add_argument("--state", help="Queue, grades, and due dates JSON. Defaults to data/review/state.json.")
    parser.add_argument("--date", help="Session date YYYY-MM-DD in Asia/Shanghai.")
    parser.add_argument("command", nargs="?", default="today", choices=["today", "grade"])
    parser.add_argument("--rating", choices=["again", "hard", "good", "easy"])
    parser.add_argument("--skill-id", help="Skill to grade. Defaults to the skill locked for --date.")
    parser.add_argument("--stem-id", help="Grade this stem instead of the skill card.")
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = _parser().parse_args(argv)
    try:
        return _run(args)
    except (ValueError, KeyError) as exc:
        print(f"error={exc}", file=sys.stderr)
        return 1


def _run(args: argparse.Namespace) -> int:
    today = session_date(args.date)
    root, display, source = resolve_notes_root(args.notes_root)
    scan = scan_notes(root, display=display, root_source=source)
    state_path = Path(args.state) if args.state else DEFAULT_STATE_PATH
    state_explicit = args.state is not None

    if not scan.readable:
        text = format_report(
            scan,
            today,
            None,
            state_write="no",
            state_write_reason="notes were not opened",
            parameter_count=_safe_parameter_count(state_path),
            model_scope=_safe_model_scope(state_path),
            extra_lines=_index_lines(),
        )
        sys.stdout.write(text)
        return 2

    state = load_state(state_path)
    if args.command == "grade":
        return _grade(args, scan, state, state_path, state_explicit, today)

    plan = prepare_today(scan.skills, state, today)
    write, reason = _save_decision(scan, state_explicit)
    if write:
        save_state(state_path, state)
    text = format_report(
        scan,
        today,
        plan,
        state_write="yes" if write else "skipped",
        state_write_reason="" if write else reason,
        state_path=str(state_path) if write else "",
        parameter_count=len(weights_of(state)),
        model_scope=state["fsrs"]["model_scope"],
    )
    sys.stdout.write(text)
    return 0


def _grade(args, scan, state, state_path: Path, state_explicit: bool, today: date) -> int:
    if not args.rating:
        print("error=grade requires --rating", file=sys.stderr)
        return 1
    write, reason = _save_decision(scan, state_explicit)
    if not write:
        print(f"error=not saving ({reason})", file=sys.stderr)
        return 1
    prepare_today(scan.skills, state, today)
    if args.stem_id:
        grade_stem(state, scan.skills, args.stem_id, args.rating, today)
        card = state["stem_cards"].get(args.stem_id)
        due = card["due"] if card else ""
        print(f"graded_stem={args.stem_id}")
        print(f"rating={args.rating}")
        print(f"stem_due={due}")
    else:
        skill_id = args.skill_id or (state.get("queue") or {}).get("skill_id")
        if not skill_id:
            print("error=no skill to grade", file=sys.stderr)
            return 1
        card = grade_skill(state, scan.skills, skill_id, args.rating, today)
        print(f"graded_skill={skill_id}")
        print(f"rating={args.rating}")
        print(f"due={card['due']}")
        print(f"scheduled_days={card['scheduled_days']}")
        print(f"stability={card['stability']}")
    save_state(state_path, state)
    return 0


def _save_decision(scan, state_explicit: bool) -> tuple[bool, str]:
    if scan.notes_are_fixtures and not state_explicit:
        return False, "fixture notes; pass --state to store a queue"
    return True, ""


def _safe_parameter_count(path: Path) -> int | None:
    try:
        return len(weights_of(load_state(path)))
    except (OSError, ValueError, KeyError):
        return None


def _safe_model_scope(path: Path) -> str:
    try:
        return str(load_state(path)["fsrs"].get("model_scope") or "")
    except (OSError, ValueError, KeyError, TypeError):
        return ""
