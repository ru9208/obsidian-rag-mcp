"""Text report: skills grouped by folder, then today's one skill and its stems."""

from __future__ import annotations

from datetime import date

from review.queue import PROBLEMS_CAP, SESSION_MINUTES, Today, shortfall
from review.scan import ScanResult

_LESSON = "适用条件 | 方法步骤 | 原定义 | 个人理解 | 类比"


def _one_line(text: str, limit: int = 500) -> tuple[str, bool]:
    flat = " / ".join(part.strip() for part in text.splitlines() if part.strip())
    if len(flat) <= limit:
        return flat, False
    return flat[:limit] + "…", True


def format_report(
    scan: ScanResult,
    today: date,
    plan: Today | None,
    *,
    state_write: str,
    state_write_reason: str = "",
    state_path: str = "",
    parameter_count: int | None = None,
    model_scope: str = "",
    extra_lines: list[str] | None = None,
) -> str:
    lines = [
        f"vault_readable={str(scan.readable).lower()}",
        f"notes_root={scan.display_root}",
        f"notes_root_source={scan.root_source}",
        f"notes_root_exists={str(scan.root_exists).lower()}",
        f"notes_are_fixtures={str(scan.notes_are_fixtures).lower()}",
        f"files_opened={len(scan.files_opened)}",
        f"files_skipped={len(scan.files_skipped)}",
        f"files_out_of_scope={scan.files_out_of_scope}",
        f"files_hidden_skipped={scan.files_hidden_skipped}",
        f"files_unreadable={len(scan.files_unreadable)}",
        f"skills={len(scan.skills)}",
        f"unclassified_questions={scan.unclassified_questions}",
        f"session_cap_minutes={SESSION_MINUTES}",
        f"problems_cap={PROBLEMS_CAP}",
        f"fsrs_version=fsrs-5",
        f"fsrs_model_scope={model_scope}",
        f"fsrs_parameter_count={parameter_count if parameter_count is not None else ''}",
        f"date={today.isoformat()}",
        "timezone=Asia/Shanghai",
        f"state_write={state_write}",
    ]
    if state_write_reason:
        lines.append(f"state_write_reason={state_write_reason}")
    if state_path:
        lines.append(f"state_path={state_path}")
    if scan.reason:
        lines.append(f"reason={scan.reason}")
    for extra in extra_lines or []:
        lines.append(extra)
    for path in scan.files_opened:
        lines.append(f"opened {path}")
    for path in scan.files_skipped:
        lines.append(f"skipped {path}")
    for item in scan.files_unreadable:
        lines.append(f"unreadable {item}")

    lines.append("# skills")
    if not scan.skills:
        lines.append("(none)")
    else:
        current = None
        for skill in scan.skills:
            if skill.folder != current:
                current = skill.folder
                lines.append(f"[folder] {skill.folder}")
            stem_names = " | ".join(stem.name for stem in skill.stems)
            lines.append(
                f"- name={skill.name} id={skill.id} kind={skill.kind} "
                f"source={skill.path}:{skill.line} stems={len(skill.stems)} "
                f"stem_names={stem_names}"
            )

    lines.append("# today")
    if plan is None or plan.skill is None:
        lines.append("today_skill=")
        reason = plan.reason if plan is not None else scan.reason
        lines.append(f"today_reason={reason}")
        return "\n".join(lines) + "\n"

    skill = plan.skill
    card = plan.card or {}
    lines.append(f"today_skill={skill.name}")
    lines.append(f"today_skill_id={skill.id}")
    lines.append(f"today_folder={skill.folder}")
    lines.append(f"today_source={skill.path}:{skill.line}")
    lines.append(f"today_kind={skill.kind}")
    lines.append(f"today_card_state={card.get('state', '')}")
    lines.append(f"today_due={card.get('due', '')}")
    lines.append(f"today_write_before_opening={_LESSON}")
    lines.append(f"today_stem_total={len(skill.stems)}")
    lines.append(f"today_stems_printed={len(plan.stems)}")
    lines.append(f"today_shortfall={shortfall(skill)}")
    lines.append(f"today_cap_minutes={SESSION_MINUTES}")
    lines.append(f"today_cap_problems={PROBLEMS_CAP}")
    for index, stem in enumerate(plan.stems, start=1):
        text, truncated = _one_line(stem.text)
        lines.append(f"today_stem_{index}_name={stem.name}")
        lines.append(f"today_stem_{index}_kind={stem.kind}")
        lines.append(f"today_stem_{index}_source={stem.path}:{stem.line}")
        lines.append(f"today_stem_{index}_text={text}")
        lines.append(f"today_stem_{index}_truncated={str(truncated).lower()}")
    return "\n".join(lines) + "\n"
