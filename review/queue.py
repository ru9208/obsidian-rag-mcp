"""Queue, grades, and due dates for one vault-wide FSRS model.

FSRS chooses which skill is due. The session stays inside that skill:
at most three stems, and the day is capped at 25 minutes.

A stem does not get its own due date until two stems of that same skill
have been solved without the note (a Good or Easy stem grade). The two
stems that earned the unlock stay on the skill card. Later unsolved stems
become cards under the same 19 parameters, not a second model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from review.fsrs import FSRS5_WEIGHTS, review_card
from review.scan import Skill, Stem, skill_sort_key

SESSION_MINUTES = 25
PROBLEMS_CAP = 3

RATINGS = {"again": 1, "hard": 2, "good": 3, "easy": 4}
RATING_MEANING = {
    "again": "could not name the move",
    "hard": "move right but a later step failed",
    "good": "finished",
    "easy": "finished and stated the failure mode before looking",
}
SOLVED_RATINGS = frozenset({"good", "easy"})

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STATE_PATH = REPO_ROOT / "data" / "review" / "state.json"


def empty_state() -> dict:
    return {
        "schema_version": 1,
        "fsrs": {
            "version": "fsrs-5",
            "parameters": list(FSRS5_WEIGHTS),
            "desired_retention": 0.9,
            "maximum_interval": 36500,
            "model_scope": "whole_vault",
        },
        "cards": {},
        "stem_cards": {},
        "grades": [],
        "progress": {},
        "queue": None,
    }


def weights_of(state: dict) -> list[float]:
    params = state.get("fsrs", {}).get("parameters")
    if not isinstance(params, list) or len(params) != 19 or isinstance(params, str):
        raise ValueError("FSRS parameters must be one 19-length list for the whole vault")
    if state.get("fsrs", {}).get("model_scope") not in (None, "whole_vault"):
        raise ValueError("FSRS model_scope must be whole_vault")
    if state.get("fsrs", {}).get("version") not in (None, "fsrs-5"):
        raise ValueError("only one fsrs-5 model is used for the whole vault")
    return [float(item) for item in params]


def _scheduler(state: dict) -> tuple[list[float], float, int]:
    weights = weights_of(state)
    fsrs = state["fsrs"]
    fsrs["model_scope"] = "whole_vault"
    fsrs["version"] = "fsrs-5"
    return weights, float(fsrs["desired_retention"]), int(fsrs["maximum_interval"])


def load_state(path: Path) -> dict:
    if not path.is_file():
        return empty_state()
    data = json.loads(path.read_text(encoding="utf-8"))
    base = empty_state()
    if not isinstance(data, dict):
        raise ValueError("review state must be a JSON object")
    data.setdefault("schema_version", 1)
    data.setdefault("cards", {})
    data.setdefault("stem_cards", {})
    data.setdefault("grades", [])
    data.setdefault("progress", {})
    data.setdefault("queue", None)
    fsrs = data.setdefault("fsrs", {})
    if not isinstance(fsrs, dict):
        raise ValueError("fsrs must be one object, not a per-subject map")
    for key, value in base["fsrs"].items():
        fsrs.setdefault(key, value)
    weights_of(data)
    return data


def save_state(path: Path, state: dict) -> None:
    weights_of(state)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(state, ensure_ascii=False, indent=2) + "\n"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)


def new_card(owner_id: str, today: date, *, stem_id: str | None = None) -> dict:
    return {
        "skill_id": owner_id,
        "stem_id": stem_id,
        "due": today.isoformat(),
        "stability": None,
        "difficulty": None,
        "state": "new",
        "reps": 0,
        "lapses": 0,
        "last_review": None,
        "scheduled_days": 0,
    }


def _is_due(card: dict, today: date) -> bool:
    if card.get("state") == "new" or card.get("stability") is None:
        return True
    return date.fromisoformat(str(card["due"])) <= today


def _solved_ids(state: dict, skill_id: str) -> list[str]:
    progress = state["progress"].get(skill_id) or {}
    return list(progress.get("solved_stem_ids") or [])


def unlock_stems(skill: Skill, state: dict, today: date) -> None:
    """Give a due date only to stems that are still unsolved after two clean solves."""
    solved = set(_solved_ids(state, skill.id))
    if len(solved) < 2:
        return
    for stem in skill.stems:
        if stem.id in solved or stem.id in state["stem_cards"]:
            continue
        state["stem_cards"][stem.id] = new_card(skill.id, today, stem_id=stem.id)


def sync_cards(skills: list[Skill], state: dict, today: date) -> None:
    for skill in skills:
        if skill.id not in state["cards"]:
            state["cards"][skill.id] = new_card(skill.id, today)
        unlock_stems(skill, state, today)


def pick_skill(skills: list[Skill], state: dict, today: date) -> Skill | None:
    """One skill. A review that is due outranks a new skill. The same day stays locked."""
    by_id = {skill.id: skill for skill in skills}
    queue = state.get("queue") or {}
    if queue.get("date") == today.isoformat() and queue.get("skill_id"):
        locked = by_id.get(queue["skill_id"])
        if locked is not None:
            return locked

    due_reviews: list[Skill] = []
    due_new: list[Skill] = []
    for skill in skills:
        card = state["cards"].get(skill.id)
        if card is None or _is_due(card, today):
            if card is None or card.get("state") == "new" or card.get("stability") is None:
                due_new.append(skill)
            else:
                due_reviews.append(skill)
    if due_reviews:
        due_reviews.sort(
            key=lambda skill: (
                str(state["cards"][skill.id]["due"]),
                float(state["cards"][skill.id]["stability"]),
                skill_sort_key(skill),
            )
        )
        return due_reviews[0]
    if due_new:
        due_new.sort(key=skill_sort_key)
        return due_new[0]
    return None


def choose_stems(skill: Skill, state: dict, today: date) -> list[Stem]:
    queue = state.get("queue") or {}
    if queue.get("date") == today.isoformat() and queue.get("skill_id") == skill.id:
        by_id = {stem.id: stem for stem in skill.stems}
        chosen = [by_id[stem_id] for stem_id in queue.get("stem_ids") or [] if stem_id in by_id]
        if chosen:
            return chosen[:PROBLEMS_CAP]
    return list(skill.stems[:PROBLEMS_CAP])


@dataclass
class Today:
    skill: Skill | None
    stems: list[Stem]
    card: dict | None
    reason: str


def prepare_today(skills: list[Skill], state: dict, today: date) -> Today:
    if not skills:
        state["queue"] = {
            "date": today.isoformat(),
            "skill_id": None,
            "stem_ids": [],
            "minutes_cap": SESSION_MINUTES,
            "problems_cap": PROBLEMS_CAP,
        }
        return Today(
            skill=None,
            stems=[],
            card=None,
            reason="no skills were found in the notes that were opened; today's stems were not printed",
        )
    sync_cards(skills, state, today)
    skill = pick_skill(skills, state, today)
    if skill is None:
        state["queue"] = {
            "date": today.isoformat(),
            "skill_id": None,
            "stem_ids": [],
            "minutes_cap": SESSION_MINUTES,
            "problems_cap": PROBLEMS_CAP,
        }
        return Today(skill=None, stems=[], card=None, reason="no skill is due; today's stems were not printed")
    stems = choose_stems(skill, state, today)
    state["queue"] = {
        "date": today.isoformat(),
        "skill_id": skill.id,
        "stem_ids": [stem.id for stem in stems],
        "minutes_cap": SESSION_MINUTES,
        "problems_cap": PROBLEMS_CAP,
    }
    return Today(skill=skill, stems=stems, card=state["cards"][skill.id], reason="")


def _find_skill(skills: list[Skill], skill_id: str) -> Skill:
    for skill in skills:
        if skill.id == skill_id:
            return skill
    raise KeyError(skill_id)


def _find_stem(skills: list[Skill], stem_id: str) -> tuple[Skill, Stem]:
    for skill in skills:
        for stem in skill.stems:
            if stem.id == stem_id:
                return skill, stem
    raise KeyError(stem_id)


def _append_grade(
    state: dict,
    *,
    today: date,
    skill_id: str,
    stem_id: str | None,
    rating: str,
) -> None:
    state["grades"].append(
        {
            "at": f"{today.isoformat()}T12:00:00+08:00",
            "skill_id": skill_id,
            "stem_id": stem_id,
            "rating": rating,
            "rating_value": RATINGS[rating],
            "meaning": RATING_MEANING[rating],
            "solved_without_note": stem_id is not None and rating in SOLVED_RATINGS,
        }
    )


def grade_skill(state: dict, skills: list[Skill], skill_id: str, rating: str, today: date) -> dict:
    """Grade the move, not the prose. This is the skill's only FSRS update."""
    if rating not in RATINGS:
        raise ValueError(f"unknown rating: {rating}")
    skill = _find_skill(skills, skill_id)
    if skill.id not in state["cards"]:
        state["cards"][skill.id] = new_card(skill.id, today)
    weights, retention, maximum = _scheduler(state)
    state["cards"][skill.id] = review_card(
        state["cards"][skill.id],
        RATINGS[rating],
        today,
        weights,
        desired_retention=retention,
        maximum_interval=maximum,
    )
    _append_grade(state, today=today, skill_id=skill.id, stem_id=None, rating=rating)
    return state["cards"][skill.id]


def grade_stem(state: dict, skills: list[Skill], stem_id: str, rating: str, today: date) -> Stem:
    """Record one stem. Good/Easy counts as solved without opening the note."""
    if rating not in RATINGS:
        raise ValueError(f"unknown rating: {rating}")
    skill, stem = _find_stem(skills, stem_id)
    if rating in SOLVED_RATINGS:
        progress = state["progress"].setdefault(skill.id, {"solved_stem_ids": []})
        solved = progress.setdefault("solved_stem_ids", [])
        if stem.id not in solved:
            solved.append(stem.id)
    if stem.id in state["stem_cards"]:
        weights, retention, maximum = _scheduler(state)
        state["stem_cards"][stem.id] = review_card(
            state["stem_cards"][stem.id],
            RATINGS[rating],
            today,
            weights,
            desired_retention=retention,
            maximum_interval=maximum,
        )
    _append_grade(state, today=today, skill_id=skill.id, stem_id=stem.id, rating=rating)
    unlock_stems(skill, state, today)
    return stem


def shortfall(skill: Skill) -> str:
    if len(skill.stems) < PROBLEMS_CAP:
        return f"note contains {len(skill.stems)} stems; not inventing the rest"
    return ""
