"""One FSRS-5 scheduler for the whole vault.

Formulas and the default 19 weights are the FSRS-5 scheduler described by
fsrs4anki (forgetting curve shared with FSRS-4.5):

https://github.com/open-spaced-repetition/awesome-fsrs/wiki/The-Algorithm

DECAY = -0.5 and FACTOR = 19/81, so the interval at 90% retention equals
stability. Difficulty mean-reverts toward the initial difficulty of Easy.
A review on the same calendar day updates stability with w[17] and w[18].

There is one weight list. Nothing in this module takes a subject, folder,
or note. Interval fuzz is omitted so a stored due date is a pure function
of the grade. Intra-day learning steps are omitted: FSRS picks the skill,
and the session stays on that one skill.
"""

from __future__ import annotations

import math
from datetime import date, timedelta

# Default FSRS-5 parameters (w0..w18).
FSRS5_WEIGHTS: list[float] = [
    0.40255,
    1.18385,
    3.173,
    15.69105,
    7.1949,
    0.5345,
    1.4604,
    0.0046,
    1.54575,
    0.1192,
    1.01925,
    1.9395,
    0.11,
    0.29605,
    2.2698,
    0.2315,
    2.9898,
    0.51655,
    0.6621,
]

DECAY = -0.5
FACTOR = 19 / 81
STABILITY_MIN = 0.01


def _require_weights(weights: list[float]) -> list[float]:
    if len(weights) != 19:
        raise ValueError("FSRS-5 uses one list of 19 parameters for the whole vault")
    return weights


def clamp_difficulty(value: float) -> float:
    return min(10.0, max(1.0, value))


def initial_stability(weights: list[float], rating: int) -> float:
    _require_weights(weights)
    return max(STABILITY_MIN, float(weights[rating - 1]))


def initial_difficulty(weights: list[float], rating: int, *, clamp: bool = True) -> float:
    _require_weights(weights)
    difficulty = weights[4] - math.exp(weights[5] * (rating - 1)) + 1.0
    return clamp_difficulty(difficulty) if clamp else difficulty


def retrievability(elapsed_days: float, stability: float) -> float:
    if elapsed_days <= 0 or stability <= 0:
        return 1.0
    return (1.0 + FACTOR * elapsed_days / stability) ** DECAY


def next_interval_days(
    stability: float,
    desired_retention: float = 0.9,
    maximum_interval: int = 36500,
) -> int:
    """Days until retrievability falls to ``desired_retention``. At 0.9 this is S."""
    interval = (stability / FACTOR) * (desired_retention ** (1.0 / DECAY) - 1.0)
    days = int(round(interval))
    if days < 1:
        days = 1
    if days > maximum_interval:
        days = maximum_interval
    return days


def next_difficulty(weights: list[float], difficulty: float, rating: int) -> float:
    """Linear damping, then mean reversion toward D0(Easy)."""
    _require_weights(weights)
    target = initial_difficulty(weights, 4, clamp=False)
    delta = -weights[6] * (rating - 3)
    updated = difficulty + delta * (10.0 - difficulty) / 9.0
    mixed = weights[7] * target + (1.0 - weights[7]) * updated
    return clamp_difficulty(mixed)


def short_term_stability(weights: list[float], stability: float, rating: int) -> float:
    """Same-calendar-day stability: S * exp(w17 * (G - 3 + w18))."""
    _require_weights(weights)
    grown = stability * math.exp(weights[17] * (rating - 3 + weights[18]))
    return max(STABILITY_MIN, grown)


def recall_stability(
    weights: list[float],
    difficulty: float,
    stability: float,
    retrievability_now: float,
    rating: int,
) -> float:
    _require_weights(weights)
    hard_penalty = weights[15] if rating == 2 else 1.0
    easy_bonus = weights[16] if rating == 4 else 1.0
    return stability * (
        1.0
        + math.exp(weights[8])
        * (11.0 - difficulty)
        * (stability ** (-weights[9]))
        * (math.exp((1.0 - retrievability_now) * weights[10]) - 1.0)
        * hard_penalty
        * easy_bonus
    )


def forget_stability(
    weights: list[float],
    difficulty: float,
    stability: float,
    retrievability_now: float,
) -> float:
    _require_weights(weights)
    return (
        weights[11]
        * (difficulty ** (-weights[12]))
        * (((stability + 1.0) ** weights[13]) - 1.0)
        * math.exp(weights[14] * (1.0 - retrievability_now))
    )


def review_card(
    card: dict,
    rating: int,
    today: date,
    weights: list[float],
    *,
    desired_retention: float = 0.9,
    maximum_interval: int = 36500,
) -> dict:
    """Return a new card dict. ``rating`` is 1 Again, 2 Hard, 3 Good, 4 Easy."""
    _require_weights(weights)
    if rating not in (1, 2, 3, 4):
        raise ValueError(f"rating must be 1..4, got {rating}")

    updated = dict(card)
    if card.get("state") == "new" or card.get("stability") is None:
        stability = initial_stability(weights, rating)
        difficulty = initial_difficulty(weights, rating)
    else:
        last = date.fromisoformat(str(card["last_review"]))
        elapsed = (today - last).days
        old_s = float(card["stability"])
        old_d = float(card["difficulty"])
        if elapsed < 1:
            stability = short_term_stability(weights, old_s, rating)
        elif rating == 1:
            recalled = retrievability(elapsed, old_s)
            stability = max(STABILITY_MIN, forget_stability(weights, old_d, old_s, recalled))
        else:
            recalled = retrievability(elapsed, old_s)
            stability = max(
                STABILITY_MIN,
                recall_stability(weights, old_d, old_s, recalled, rating),
            )
        difficulty = next_difficulty(weights, old_d, rating)

    days = next_interval_days(stability, desired_retention, maximum_interval)
    updated.update(
        {
            "stability": stability,
            "difficulty": difficulty,
            "state": "review",
            "reps": int(card.get("reps") or 0) + 1,
            "lapses": int(card.get("lapses") or 0) + (1 if rating == 1 else 0),
            "last_review": today.isoformat(),
            "scheduled_days": days,
            "due": (today + timedelta(days=days)).isoformat(),
        }
    )
    return updated
