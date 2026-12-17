"""从笔记标题抽出可复习的技能。只读 markdown，不改笔记，不编题干。

技能是一个写出了可重复招式的标题。下面五行是答卷，不是技能，也不是题干：
适用条件、方法步骤、原定义、个人理解、类比。

题干只认显式标记（题 / 例 / 练习 / 习题 / 编号行，以及 Question / Problem / Exercise）。
这些行如果写在上面五行里面，就当成步骤，不入队。没有标记的段落不会被编成题干。

父标题下面如果还有招式标题，父标题只是目录，不入队。
错题集只按笔记里已经写明的「类」归组；没有「类」的题不入队。
Words/root.md 的每个词根、易/ 里作为标题或列表项出现的每个天干和卦，各是一条记忆技能。
卦名表只用来识别笔记里已经出现的字，不会把没写进笔记的卦加进清单。

不入队的路径名：个人简历、days、foggy village、The Old Man And The Sea、
Ideas、Wishlist、Minecrafte mod scripts、路径中含 intangible_peak、欢迎。
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from ingest.loader import should_skip, should_skip_file

DEFAULT_VAULT = r"D:\OneDrive\文档\obsidian-O\o"

SCOPE_DIRS = frozenset(
    {
        "calculus",
        "probability & statistics",
        "probability and statistics",
        "linear algebra",
        "concepts",
        "practice-methods",
        "signals and systems",
        "digital circuit",
        "fpga",
        "verilog",
        "deep learning",
        "易",
    }
)

EXCLUDED_NAMES = frozenset(
    {
        "个人简历",
        "days",
        "foggy village",
        "the old man and the sea",
        "ideas",
        "wishlist",
        "minecrafte mod scripts",
        "欢迎",
    }
)

LESSON_FIELDS = frozenset({"适用条件", "方法步骤", "原定义", "个人理解", "类比"})
ANSWER_LABELS = frozenset({"解", "解答", "答案", "解析", "题解", "solution", "answer"})
SKIP_LABELS = frozenset({"目录", "介绍", "概述", "overview", "index", "toc", "欢迎", "个人简历"})
ROOT_TITLES = frozenset({"root", "roots", "词根", "词根表", "word roots", "含义", "meaning"})

FOLDER_LABELS = (
    "calculus",
    "probability & statistics",
    "probability and statistics",
    "linear algebra",
    "concepts",
    "practice-methods",
    "signals and systems",
    "digital circuit",
    "fpga",
    "verilog",
    "deep learning",
    "words",
    "易",
    "错题集",
)

# Recognizers only. A name is emitted only when a heading or list item in 易/ matches it.
_TRIGRAMS = ("乾", "坤", "震", "巽", "坎", "离", "艮", "兑")
_HEX_LONG = (
    "乾为天",
    "坤为地",
    "水雷屯",
    "山水蒙",
    "水天需",
    "天水讼",
    "地水师",
    "水地比",
    "风天小畜",
    "天泽履",
    "地天泰",
    "天地否",
    "天火同人",
    "火天大有",
    "地山谦",
    "雷地豫",
    "泽雷随",
    "山风蛊",
    "地泽临",
    "风地观",
    "火雷噬嗑",
    "山火贲",
    "山地剥",
    "地雷复",
    "天雷无妄",
    "山天大畜",
    "山雷颐",
    "泽风大过",
    "坎为水",
    "离为火",
    "泽山咸",
    "雷风恒",
    "天山遁",
    "雷天大壮",
    "火地晋",
    "地火明夷",
    "风火家人",
    "火泽睽",
    "水山蹇",
    "雷水解",
    "山泽损",
    "风雷益",
    "泽天夬",
    "天风姤",
    "泽地萃",
    "地风升",
    "泽水困",
    "水风井",
    "泽火革",
    "火风鼎",
    "震为雷",
    "艮为山",
    "风山渐",
    "雷泽归妹",
    "雷火丰",
    "火山旅",
    "巽为风",
    "兑为泽",
    "风水涣",
    "水泽节",
    "风泽中孚",
    "雷山小过",
    "水火既济",
    "火水未济",
)
_HEX_SHORT = (
    "屯",
    "蒙",
    "需",
    "讼",
    "师",
    "比",
    "小畜",
    "履",
    "泰",
    "否",
    "同人",
    "大有",
    "谦",
    "豫",
    "随",
    "蛊",
    "临",
    "观",
    "噬嗑",
    "贲",
    "剥",
    "复",
    "无妄",
    "大畜",
    "颐",
    "大过",
    "咸",
    "恒",
    "遁",
    "大壮",
    "晋",
    "明夷",
    "家人",
    "睽",
    "蹇",
    "解",
    "损",
    "益",
    "夬",
    "姤",
    "萃",
    "升",
    "困",
    "井",
    "革",
    "鼎",
    "渐",
    "归妹",
    "丰",
    "旅",
    "涣",
    "节",
    "中孚",
    "小过",
    "既济",
    "未济",
)
TIAN_GAN = ("甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬", "癸")
GUA_NAMES = tuple(sorted(set(_TRIGRAMS + _HEX_LONG + _HEX_SHORT), key=len, reverse=True))

HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)\s*$")
ENUM_RE = re.compile(r"^(?:\d+|[一二三四五六七八九十]+)[\.、\)]\s*")
NUMBERED_RE = re.compile(r"^\s*(\d+)\s*[\.、\)]\s+(\S.*?)\s*$")
LIST_RE = re.compile(r"^\s*[-*+]\s+(.+?)\s*$")
CLASS_RE = re.compile(
    r"^(?:#{1,6}[ \t]+)?(?:【\s*)?类(?:别|型)?(?:\s*】)?\s*[:：]\s*(.+?)\s*$"
)
TABLE_RULE_RE = re.compile(r"^:?-{2,}:?$")


@dataclass
class Stem:
    id: str
    name: str
    text: str
    path: str
    line: int
    kind: str  # problem | recall


@dataclass
class Skill:
    id: str
    name: str
    folder: str
    path: str
    line: int
    kind: str  # method | memory | cuoti
    stems: list[Stem] = field(default_factory=list)


@dataclass
class Heading:
    level: int
    plain: str
    line: int
    role: str


@dataclass
class ScanResult:
    display_root: str
    root_source: str
    root_exists: bool
    readable: bool
    reason: str
    notes_are_fixtures: bool
    files_opened: list[str]
    files_skipped: list[str]
    files_unreadable: list[str]
    files_out_of_scope: int
    files_hidden_skipped: int
    skills: list[Skill]
    unclassified_questions: int


def stable_id(*parts: str) -> str:
    raw = "\n".join(unicodedata.normalize("NFC", part) for part in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class _Ids:
    def __init__(self) -> None:
        self._skill: dict[tuple[str, str], int] = {}
        self._stem: dict[tuple[str, str], int] = {}

    def skill(self, path: str, name: str) -> str:
        key = (path, name)
        n = self._skill.get(key, 0)
        self._skill[key] = n + 1
        return stable_id("skill", path, name, str(n))

    def stem(self, skill_id: str, name: str) -> str:
        key = (skill_id, name)
        n = self._stem.get(key, 0)
        self._stem[key] = n + 1
        return stable_id("stem", skill_id, name, str(n))


def plain_heading(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"\s+#+\s*$", "", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", cleaned)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "").replace("*", "")
    return cleaned.strip()


def prompt_before_gloss(text: str) -> str:
    """Keep the prompt. Drop a gloss after a colon or a spaced dash."""
    head = plain_heading(text)
    head = re.split(r"[:：]", head, maxsplit=1)[0]
    head = re.split(r"\s+[—–]\s+", head, maxsplit=1)[0]
    return head.strip()


def core_label(plain: str) -> str:
    label = ENUM_RE.sub("", plain).strip()
    return label.strip("：:").strip()


def is_stem_heading(plain: str) -> bool:
    text = plain.strip()
    if re.match(r"^\d+\s*[\.、\)]\s*\S", text):
        return True
    if re.match(r"^【\s*(?:题|例|练习)", text):
        return True
    if re.match(r"^(?:Question|Problem|Exercise)\b", text, re.IGNORECASE):
        return True
    if re.match(r"^Q\d+\b", text, re.IGNORECASE):
        return True
    if re.match(
        r"^(?:练习题|练习|例题|例|习题|题目|问题|错题|题)\s*[:：.\-、]?\s*\d*\s*$",
        text,
    ):
        return True
    if re.match(
        r"^(?:练习题|练习|例题|例|习题|题目|问题|错题|题)\s*\d*\s+\S",
        text,
    ):
        return True
    return False


def classify(plain: str) -> str:
    label = core_label(plain)
    lowered = label.lower()
    if label in LESSON_FIELDS:
        return "lesson"
    if label in ANSWER_LABELS or lowered in ANSWER_LABELS:
        return "answer"
    if label in SKIP_LABELS or lowered in SKIP_LABELS or "个人简历" in label:
        return "skip"
    if is_stem_heading(plain):
        return "stem"
    if not label:
        return "skip"
    return "skill"


def parse_headings(text: str) -> tuple[list[str], list[Heading]]:
    lines = text.lstrip("\ufeff").splitlines()
    in_front = bool(lines) and lines[0].strip() == "---"
    in_fence = False
    headings: list[Heading] = []
    for index, line in enumerate(lines):
        stripped = line.strip()
        if in_front:
            if index > 0 and stripped == "---":
                in_front = False
            continue
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = HEADING_RE.match(line)
        if not match:
            continue
        plain = plain_heading(match.group(2))
        headings.append(
            Heading(
                level=len(match.group(1)),
                plain=plain,
                line=index + 1,
                role=classify(plain),
            )
        )
    return lines, headings


def _section_end(headings: list[Heading], index: int, last_line: int) -> int:
    level = headings[index].level
    for nxt in headings[index + 1 :]:
        if nxt.level <= level:
            return nxt.line - 1
    return last_line


def _clean_body(raw_lines: list[str]) -> str:
    kept: list[str] = []
    in_fence = False
    for line in raw_lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not stripped or stripped.startswith("<!--"):
            continue
        if re.fullmatch(r"-{3,}", stripped):
            continue
        kept.append(stripped)
    return "\n".join(kept)


def _body_lines(
    lines: list[str],
    headings: list[Heading],
    index: int,
    limit_end: int,
) -> list[str]:
    heading = headings[index]
    end = min(_section_end(headings, index, len(lines)), limit_end)
    blocked: list[tuple[int, int]] = []
    for child_index in range(index + 1, len(headings)):
        child = headings[child_index]
        if child.line > end or child.level <= heading.level:
            break
        if child.role == "answer":
            child_end = min(_section_end(headings, child_index, len(lines)), end)
            blocked.append((child.line, child_end))
    body: list[str] = []
    for line_no in range(heading.line + 1, end + 1):
        if any(start <= line_no <= stop for start, stop in blocked):
            continue
        body.append(lines[line_no - 1])
    return body


def _has_skill_child(headings: list[Heading], index: int) -> bool:
    level = headings[index].level
    for child in headings[index + 1 :]:
        if child.level <= level:
            return False
        if child.role == "skill":
            return True
    return False


def _make_stem(
    ids: _Ids,
    skill_id: str,
    name: str,
    text: str,
    path: str,
    line: int,
    kind: str,
) -> Stem:
    shown = text.strip() or name
    return Stem(
        id=ids.stem(skill_id, name),
        name=name,
        text=shown,
        path=path,
        line=line,
        kind=kind,
    )


def _problem_stems(
    lines: list[str],
    headings: list[Heading],
    skill_index: int,
    ids: _Ids,
    skill_id: str,
    path: str,
) -> list[Stem]:
    skill_heading = headings[skill_index]
    end = _section_end(headings, skill_index, len(lines))
    index_by_line = {heading.line: position for position, heading in enumerate(headings)}
    children = [h for h in headings[skill_index + 1 :] if h.line <= end]
    skip: list[tuple[int, int]] = []
    found: list[tuple[int, Stem]] = []
    for child in children:
        child_end = min(_section_end(headings, index_by_line[child.line], len(lines)), end)
        if child.role in {"lesson", "answer", "skip"}:
            skip.append((child.line, child_end))
            continue
        if child.role != "stem":
            continue
        body = _clean_body(_body_lines(lines, headings, index_by_line[child.line], end))
        found.append(
            (
                child.line,
                _make_stem(ids, skill_id, child.plain, body or child.plain, path, child.line, "problem"),
            )
        )
        skip.append((child.line, child_end))

    for line_no in range(skill_heading.line + 1, end + 1):
        if any(start <= line_no <= stop for start, stop in skip):
            continue
        match = NUMBERED_RE.match(lines[line_no - 1])
        if not match:
            continue
        text = match.group(2).strip()
        name = lines[line_no - 1].strip()
        found.append(
            (line_no, _make_stem(ids, skill_id, name, text, path, line_no, "problem"))
        )
    found.sort(key=lambda item: item[0])
    return [stem for _, stem in found]


def _skill(
    *,
    ids: _Ids,
    name: str,
    path: str,
    line: int,
    kind: str,
    stems: list[Stem],
) -> Skill:
    folder = _folder(path, kind)
    return Skill(
        id=ids.skill(path, name),
        name=name,
        folder=folder,
        path=path,
        line=line if line > 0 else 1,
        kind=kind,
        stems=stems,
    )


def _folder(path: str, kind: str) -> str:
    file_path = Path(path)
    if kind == "cuoti" or file_path.name.startswith("错题集"):
        return file_path.name
    parent = file_path.parent.as_posix()
    return parent if parent != "." else file_path.name


def folder_rank(folder: str, path: str) -> int:
    parts = re.split(r"[\\/]", f"{folder}/{path}")
    best = len(FOLDER_LABELS)
    for part in parts:
        lowered = part.lower()
        stem = Path(part).stem.lower()
        for index, label in enumerate(FOLDER_LABELS):
            if lowered == label or stem == label or label in lowered:
                best = min(best, index)
                break
    return best


def skill_sort_key(skill: Skill) -> tuple:
    return (folder_rank(skill.folder, skill.path), skill.folder, skill.path, skill.line, skill.name)


def _extract_generic(path: str, lines: list[str], headings: list[Heading], ids: _Ids) -> list[Skill]:
    leaves = [
        index
        for index, heading in enumerate(headings)
        if heading.role == "skill" and not _has_skill_child(headings, index)
    ]
    if not leaves:
        if not any(line.strip() for line in lines):
            return []
        name = Path(path).stem
        synthetic = Heading(level=0, plain=name, line=0, role="skill")
        combined = [synthetic, *headings]
        skill_id = ids.skill(path, name)
        stems = _problem_stems(lines, combined, 0, ids, skill_id, path)
        # _problem_stems calls ids.stem, but skill() would mint another id.
        # Build the skill with the id already minted.
        return [
            Skill(
                id=skill_id,
                name=name,
                folder=_folder(path, "method"),
                path=path,
                line=1,
                kind="method",
                stems=stems,
            )
        ]

    skills: list[Skill] = []
    for index in leaves:
        heading = headings[index]
        skill_id = ids.skill(path, heading.plain)
        stems = _problem_stems(lines, headings, index, ids, skill_id, path)
        skills.append(
            Skill(
                id=skill_id,
                name=heading.plain,
                folder=_folder(path, "method"),
                path=path,
                line=heading.line,
                kind="method",
                stems=stems,
            )
        )
    return skills


def _recall(ids: _Ids, skill_id: str, name: str, path: str, line: int) -> Stem:
    return _make_stem(ids, skill_id, name, name, path, line, "recall")


def _list_prompts(lines: list[str], start: int, stop: int) -> list[tuple[int, str]]:
    prompts: list[tuple[int, str]] = []
    for line_no in range(start, stop):
        match = LIST_RE.match(lines[line_no - 1])
        if not match:
            continue
        prompt = prompt_before_gloss(match.group(1))
        if prompt:
            prompts.append((line_no, prompt))
    return prompts


def _extract_roots(path: str, lines: list[str], headings: list[Heading], ids: _Ids) -> list[Skill]:
    skills: list[Skill] = []
    for index, heading in enumerate(headings):
        if heading.plain.lower() in ROOT_TITLES or heading.role in {"skip", "lesson", "answer", "stem"}:
            continue
        next_line = headings[index + 1].line if index + 1 < len(headings) else len(lines) + 1
        skill_id = ids.skill(path, heading.plain)
        stems: list[Stem] = []
        for line_no, prompt in _list_prompts(lines, heading.line + 1, next_line):
            stems.append(_make_stem(ids, skill_id, prompt, prompt, path, line_no, "problem"))
        if not stems:
            stems.append(_recall(ids, skill_id, heading.plain, path, heading.line))
        skills.append(
            Skill(
                id=skill_id,
                name=heading.plain,
                folder=_folder(path, "memory"),
                path=path,
                line=heading.line,
                kind="memory",
                stems=stems,
            )
        )

    known = {skill.name for skill in skills}
    for line_no, line in enumerate(lines, start=1):
        cells = _table_cells(line)
        if not cells:
            continue
        name = plain_heading(cells[0])
        if not name or name.lower() in ROOT_TITLES or TABLE_RULE_RE.fullmatch(name):
            continue
        if name in known:
            continue
        known.add(name)
        skill_id = ids.skill(path, name)
        skills.append(
            Skill(
                id=skill_id,
                name=name,
                folder=_folder(path, "memory"),
                path=path,
                line=line_no,
                kind="memory",
                stems=[_recall(ids, skill_id, name, path, line_no)],
            )
        )

    if skills:
        return skills

    for line_no, prompt in _list_prompts(lines, 1, len(lines) + 1):
        if prompt.lower() in ROOT_TITLES:
            continue
        skill_id = ids.skill(path, prompt)
        skills.append(
            Skill(
                id=skill_id,
                name=prompt,
                folder=_folder(path, "memory"),
                path=path,
                line=line_no,
                kind="memory",
                stems=[_recall(ids, skill_id, prompt, path, line_no)],
            )
        )
    return skills


def _table_cells(line: str) -> list[str] | None:
    stripped = line.strip()
    if not stripped.startswith("|"):
        return None
    return [cell.strip() for cell in stripped.strip("|").split("|")]


def match_tian_gan_or_gua(text: str) -> str | None:
    plain = prompt_before_gloss(text)
    if plain in TIAN_GAN:
        return plain
    if len(plain) >= 2 and plain[0] in TIAN_GAN and plain[1] in " （(":
        return plain[0]
    for name in GUA_NAMES:
        if plain == name or plain == f"{name}卦":
            return name
        if plain.startswith(name) and len(plain) > len(name) and plain[len(name)] in " （(:：":
            return name
    return None


def _extract_yi(path: str, lines: list[str], headings: list[Heading], ids: _Ids) -> list[Skill]:
    skills: list[Skill] = []
    for index, heading in enumerate(headings):
        token = match_tian_gan_or_gua(heading.plain)
        if not token:
            continue
        next_line = headings[index + 1].line if index + 1 < len(headings) else len(lines) + 1
        skill_id = ids.skill(path, token)
        stems: list[Stem] = []
        for line_no, prompt in _list_prompts(lines, heading.line + 1, next_line):
            if match_tian_gan_or_gua(prompt):
                continue
            stems.append(_make_stem(ids, skill_id, prompt, prompt, path, line_no, "problem"))
        if not stems:
            stems.append(_recall(ids, skill_id, token, path, heading.line))
        skills.append(
            Skill(
                id=skill_id,
                name=token,
                folder=_folder(path, "memory"),
                path=path,
                line=heading.line,
                kind="memory",
                stems=stems,
            )
        )

    known = {skill.name for skill in skills}
    for line_no, prompt in _list_prompts(lines, 1, len(lines) + 1):
        token = match_tian_gan_or_gua(prompt)
        if not token or token in known:
            continue
        known.add(token)
        skill_id = ids.skill(path, token)
        skills.append(
            Skill(
                id=skill_id,
                name=token,
                folder=_folder(path, "memory"),
                path=path,
                line=line_no,
                kind="memory",
                stems=[_recall(ids, skill_id, token, path, line_no)],
            )
        )
    return skills


@dataclass
class _Question:
    name: str
    text_lines: list[str]
    line: int
    klass: str | None


def _class_name(line: str) -> str | None:
    match = CLASS_RE.match(line.strip())
    if not match:
        return None
    name = plain_heading(match.group(1))
    return name or None


def _extract_cuoti(
    path: str,
    lines: list[str],
    headings: list[Heading],
    ids: _Ids,
) -> tuple[list[Skill], int]:
    by_line = {heading.line: heading for heading in headings}
    pending: str | None = None
    current: _Question | None = None
    questions: list[_Question] = []

    def flush() -> None:
        nonlocal current
        if current is None:
            return
        if current.name or current.text_lines:
            questions.append(current)
        current = None

    for line_no, line in enumerate(lines, start=1):
        heading = by_line.get(line_no)
        klass = _class_name(line)
        if klass and heading is not None:
            flush()
            pending = klass
            current = None
            continue
        if heading is not None and heading.role == "stem":
            flush()
            current = _Question(name=heading.plain, text_lines=[], line=line_no, klass=pending)
            continue
        if heading is not None:
            flush()
            continue
        if klass:
            if current is not None and current.klass is None:
                current.klass = klass
                continue
            if current is not None and not current.text_lines:
                current.klass = klass
                continue
            if current is not None and current.text_lines:
                flush()
            current = _Question(name="", text_lines=[], line=line_no, klass=klass)
            continue
        if current is None:
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith("<!--"):
            continue
        current.text_lines.append(stripped)
    flush()

    grouped: dict[str, list[_Question]] = {}
    order: list[str] = []
    unclassified = 0
    for question in questions:
        if not question.klass:
            unclassified += 1
            continue
        if question.klass not in grouped:
            grouped[question.klass] = []
            order.append(question.klass)
        grouped[question.klass].append(question)

    skills: list[Skill] = []
    for klass in order:
        skill_id = ids.skill(path, klass)
        stems: list[Stem] = []
        for question in grouped[klass]:
            text = "\n".join(question.text_lines).strip()
            name = question.name.strip() or (question.text_lines[0].strip() if question.text_lines else klass)
            stems.append(_make_stem(ids, skill_id, name, text or name, path, question.line, "problem"))
        skills.append(
            Skill(
                id=skill_id,
                name=klass,
                folder=_folder(path, "cuoti"),
                path=path,
                line=grouped[klass][0].line,
                kind="cuoti",
                stems=stems,
            )
        )
    return skills, unclassified


def _dispatch(path: str, text: str) -> tuple[list[Skill], int]:
    lines, headings = parse_headings(text)
    ids = _Ids()
    file_path = Path(path)
    dirs = [part.lower() for part in file_path.parts[:-1]]
    if file_path.name.startswith("错题集"):
        return _extract_cuoti(path, lines, headings, ids)
    if file_path.name.lower() == "root.md" and "words" in dirs:
        return _extract_roots(path, lines, headings, ids), 0
    if "易" in file_path.parts[:-1]:
        return _extract_yi(path, lines, headings, ids), 0
    return _extract_generic(path, lines, headings, ids), 0


def _in_scope(rel: Path) -> bool:
    dirs = [part.lower() for part in rel.parts[:-1]]
    if rel.name.startswith("错题集"):
        return True
    if rel.name.lower() == "root.md" and "words" in dirs:
        return True
    return any(part in SCOPE_DIRS for part in dirs)


def _named_exclusion(rel: Path) -> bool:
    for part in rel.parts:
        lowered = part.lower()
        stem = Path(part).stem.lower()
        if "intangible_peak" in lowered or "个人简历" in part:
            return True
        if lowered in EXCLUDED_NAMES or stem in EXCLUDED_NAMES:
            return True
    return False


def _empty_result(
    *,
    display: str,
    root_source: str,
    root_exists: bool,
    reason: str,
) -> ScanResult:
    return ScanResult(
        display_root=display,
        root_source=root_source,
        root_exists=root_exists,
        readable=False,
        reason=reason,
        notes_are_fixtures=False,
        files_opened=[],
        files_skipped=[],
        files_unreadable=[],
        files_out_of_scope=0,
        files_hidden_skipped=0,
        skills=[],
        unclassified_questions=0,
    )


def scan_notes(root: Path, *, display: str | None = None, root_source: str = "path") -> ScanResult:
    """Read ``root`` when it is a directory. Never invents a note body."""
    shown = display if display is not None else str(root)
    if not root.exists():
        return _empty_result(
            display=shown,
            root_source=root_source,
            root_exists=False,
            reason=(
                f"notes root does not exist: {shown}; no note was opened; "
                "today's stems were not printed"
            ),
        )
    if not root.is_dir():
        return _empty_result(
            display=shown,
            root_source=root_source,
            root_exists=True,
            reason=(
                f"notes root is not a directory: {shown}; no note was opened; "
                "today's stems were not printed"
            ),
        )

    notes_are_fixtures = (root / "FIXTURE.md").is_file()
    opened: list[str] = []
    skipped: list[str] = []
    unreadable: list[str] = []
    out_of_scope = 0
    hidden = 0
    skills: list[Skill] = []
    unclassified = 0

    paths = sorted(root.rglob("*.md"), key=lambda item: item.relative_to(root).as_posix())
    for path in paths:
        if not path.is_file():
            continue
        rel = Path(unicodedata.normalize("NFC", path.relative_to(root).as_posix()))
        if should_skip(path) or should_skip_file(path):
            hidden += 1
            continue
        if _named_exclusion(rel):
            skipped.append(rel.as_posix())
            continue
        if not _in_scope(rel):
            out_of_scope += 1
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            unreadable.append(f"{rel.as_posix()} {type(exc).__name__}")
            continue
        if text.lstrip("\ufeff").lstrip().startswith("<!-- FIXTURE:"):
            notes_are_fixtures = True
        opened.append(rel.as_posix())
        file_skills, file_unclassified = _dispatch(rel.as_posix(), text)
        skills.extend(file_skills)
        unclassified += file_unclassified

    skills.sort(key=skill_sort_key)
    opened.sort()
    skipped.sort()
    return ScanResult(
        display_root=shown,
        root_source=root_source,
        root_exists=True,
        readable=True,
        reason="",
        notes_are_fixtures=notes_are_fixtures,
        files_opened=opened,
        files_skipped=skipped,
        files_unreadable=unreadable,
        files_out_of_scope=out_of_scope,
        files_hidden_skipped=hidden,
        skills=skills,
        unclassified_questions=unclassified,
    )
