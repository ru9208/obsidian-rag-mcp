"""Fixture notes only. Nothing here is the user's vault."""

from __future__ import annotations

import io
import json
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from review.cli import main, resolve_notes_root  # noqa: E402
from review.fsrs import (  # noqa: E402
    DECAY,
    FACTOR,
    FSRS5_WEIGHTS,
    initial_stability,
    next_difficulty,
    next_interval_days,
    review_card,
    short_term_stability,
)
from review.queue import (  # noqa: E402
    DEFAULT_STATE_PATH,
    empty_state,
    grade_skill,
    grade_stem,
    load_state,
    prepare_today,
    save_state,
)
from review.scan import DEFAULT_VAULT, scan_notes  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "vault"
DAY = date(2026, 12, 17)

FORBIDDEN_IN_STEMS = (
    "写出定义",
    "化简极限",
    "令 t = tan(theta)",
    "先看相似",
    "上下叠",
    "元亨利贞",
    "厚德载物",
    "阳木",
    "取消",
    "携带",
    "光明",
    "扔",
    "简历里的假技能",
    "不应入队",
    "not a skill",
    "这道没有类，不要入队。",
)


class ScanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scan = scan_notes(FIXTURE, display=str(FIXTURE), root_source="test")

    def test_fixture_marker_and_opened_files(self) -> None:
        scan = self.scan
        self.assertTrue(scan.readable)
        self.assertTrue(scan.notes_are_fixtures)
        self.assertTrue(scan.files_opened)
        opened = "\n".join(scan.files_opened)
        self.assertIn("Calculus/methods.md", opened)
        self.assertIn("Words/root.md", opened)
        self.assertIn("易/介绍.md", opened)
        self.assertIn("错题集-应急杯.md", opened)
        self.assertNotIn("个人简历", opened)
        self.assertNotIn("欢迎", opened)
        self.assertNotIn("foggy village", opened)
        self.assertNotIn("Words/other.md", opened)
        self.assertNotIn("FIXTURE.md", opened)
        skipped = "\n".join(scan.files_skipped)
        for name in (
            "个人简历",
            "欢迎",
            "foggy village",
            "days/",
            "Ideas/",
            "Wishlist/",
            "Minecrafte mod scripts/",
            "intangible_peak/",
            "The Old Man And The Sea.md",
        ):
            self.assertIn(name, skipped)

    def test_every_folder_and_named_moves(self) -> None:
        names = [skill.name for skill in self.scan.skills]
        folders = {skill.folder for skill in self.scan.skills}
        for folder in (
            "Calculus",
            "Probability & Statistics",
            "linear Algebra",
            "linear Algebra/concepts",
            "linear Algebra/practice-methods",
            "Signals And Systems",
            "Digital Circuit",
            "FPGA/Verilog",
            "Deep learning",
            "Words",
            "易",
            "错题集-应急杯.md",
        ):
            self.assertIn(folder, folders)
        for name in (
            "methods of derivative",
            "methods of Limit",
            "methods of Integrals",
            "Critical Point",
            "Taylor",
            "Differential Equation",
            "三角换元去根号",
            "雅克比替换",
            "四等分",
            "奇偶性",
            "条件概率等价",
            "最值等价",
            "带入等价事件",
            "全概率等价",
            "切比雪夫",
            "二项",
            "二维正态",
            "方差独立化",
            "平方和",
            "置信区间",
            "最大似然",
            "正态分布",
            "泊松分布",
            "相似～特征～迹",
            "秩",
            "核",
            "求两齐次组的公共解",
            "Linearity",
            "Time Shifting",
            "Frequency Shifting",
            "系统稳定极点判断法",
            "频域分析",
            "离散分析",
            "RS",
            "D",
            "JK",
            "T",
            "卡诺图封闭性",
            "卡诺图对称性",
            "同步",
            "异步",
            "Assign",
            "Vectors",
            "Modules",
            "simple logic gate",
            "softmax",
            "lost function gradient",
            "un-",
            "re-",
            "ject",
            "port",
            "甲",
            "乙",
            "乾为天",
            "坤为地",
            "离为火",
            "条件概率",
            "全概率",
        ):
            self.assertIn(name, names)
        self.assertEqual(names.count("softmax"), 1)
        self.assertEqual(names.count("Bayes"), 2)

    def test_containers_lesson_lines_and_exclusions_are_not_skills(self) -> None:
        names = {skill.name for skill in self.scan.skills}
        for name in (
            "practice of integral",
            "Practice of probability",
            "Practice of sampling properties",
            "distributions",
            "适用条件",
            "方法步骤",
            "原定义",
            "个人理解",
            "类比",
            "介绍",
            "天干",
            "词根",
            "丙",
            "震为雷",
            "错题集-应急杯",
            "简历里的假技能",
            "不应入队的词",
        ):
            self.assertNotIn(name, names)
        blob = "\n".join(stem.text for skill in self.scan.skills for stem in skill.stems)
        raw = (FIXTURE / "Calculus" / "methods.md").read_text(encoding="utf-8")
        self.assertIn("写出定义", raw)
        for phrase in FORBIDDEN_IN_STEMS:
            self.assertNotIn(phrase, blob)

    def test_stem_shapes(self) -> None:
        by_name = {}
        for skill in self.scan.skills:
            by_name.setdefault(skill.name, []).append(skill)

        derivative = by_name["methods of derivative"][0]
        self.assertEqual(
            [stem.text for stem in derivative.stems],
            ["求 x^2 的导数", "求 sin x 的导数", "求 e^x 的导数", "求 ln x 的导数"],
        )
        trig = by_name["三角换元去根号"][0]
        self.assertEqual(
            [stem.text for stem in trig.stems],
            ["求 1/sqrt(x^2+1)", "求 1/sqrt(1-x^2)", "求 sqrt(a^2-x^2)"],
        )
        concept = by_name["核"][0]
        self.assertEqual(concept.path, "linear Algebra/concepts/核.md")
        self.assertEqual([stem.text for stem in concept.stems], ["求零空间的基"])
        shared = by_name["求两齐次组的公共解"][0]
        self.assertEqual(len(shared.stems), 3)
        self.assertNotIn("上下叠", "\n".join(stem.text for stem in shared.stems))

        root = by_name["un-"][0]
        self.assertEqual([stem.text for stem in root.stems], ["undo", "unfair", "unknown"])
        self.assertEqual(by_name["ject"][0].stems[0].text, "ject")
        self.assertEqual(by_name["ject"][0].stems[0].kind, "recall")
        self.assertEqual(by_name["port"][0].stems[0].text, "port")
        self.assertEqual([stem.text for stem in by_name["乾为天"][0].stems], ["潜龙", "见龙", "飞龙"])
        self.assertEqual(by_name["坤为地"][0].stems[0].text, "坤为地")
        self.assertEqual(by_name["离为火"][0].stems[0].text, "离为火")
        self.assertEqual(by_name["甲"][0].stems[0].text, "甲")

        cuoti = next(skill for skill in by_name["条件概率"] if skill.kind == "cuoti")
        self.assertEqual([stem.text for stem in cuoti.stems], ["甲袋和乙袋写反了。", "漏了交集。"])
        self.assertEqual(
            [stem.text for stem in by_name["全概率"][0].stems],
            ["分母没有按划分相加。"],
        )
        bayes = next(skill for skill in by_name["Bayes"] if skill.kind == "cuoti")
        self.assertEqual([stem.text for stem in bayes.stems], ["先验和后验写反了。"])
        self.assertEqual(self.scan.unclassified_questions, 1)

    def test_ids_are_stable(self) -> None:
        again = scan_notes(FIXTURE)
        self.assertEqual(
            [skill.id for skill in self.scan.skills],
            [skill.id for skill in again.skills],
        )

    def test_missing_vault_opens_nothing(self) -> None:
        scan = scan_notes(
            Path(DEFAULT_VAULT),
            display=DEFAULT_VAULT,
            root_source="default",
        )
        self.assertFalse(scan.readable)
        self.assertEqual(scan.skills, [])
        self.assertEqual(scan.files_opened, [])
        self.assertIn("no note was opened", scan.reason)
        self.assertIn("today's stems were not printed", scan.reason)

    def test_class_heading_groups_questions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "错题集-应急杯.md"
            path.write_text(
                "\n".join(
                    [
                        "## 类：积分换元",
                        "",
                        "### 题 1",
                        "",
                        "漏了 dx",
                        "",
                        "### 题 2",
                        "",
                        "界写反了",
                        "",
                        "## 类：分部积分",
                        "",
                        "### 题 1",
                        "",
                        "u 选错了",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            scan = scan_notes(Path(tmp))
        by_name = {skill.name: skill for skill in scan.skills}
        self.assertEqual([stem.text for stem in by_name["积分换元"].stems], ["漏了 dx", "界写反了"])
        self.assertEqual([stem.text for stem in by_name["分部积分"].stems], ["u 选错了"])

    def test_front_matter_and_list_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calc = root / "Calculus"
            calc.mkdir()
            (calc / "front.md").write_text(
                "---\ntitle: Front Matter Move\n---\n\n# Front Matter Move\n\n## 题 1\n\n只剩这一题\n",
                encoding="utf-8",
            )
            words = root / "Words"
            words.mkdir()
            (words / "root.md").write_text("- un-：否定\n- re-：再次\n", encoding="utf-8")
            scan = scan_notes(root)
        names = {skill.name: skill for skill in scan.skills}
        self.assertIn("Front Matter Move", names)
        self.assertNotIn("front", names)
        self.assertEqual(names["un-"].stems[0].text, "un-")
        self.assertNotIn("否定", names["un-"].stems[0].text)
        self.assertEqual(names["re-"].stems[0].text, "re-")


class ScheduleTests(unittest.TestCase):
    def test_interval_at_ninety_percent_is_stability(self) -> None:
        stability = 3.173
        interval = (stability / FACTOR) * (0.9 ** (1.0 / DECAY) - 1.0)
        self.assertAlmostEqual(interval, stability)
        self.assertEqual(len(FSRS5_WEIGHTS), 19)
        self.assertEqual(initial_stability(FSRS5_WEIGHTS, 3), FSRS5_WEIGHTS[2])
        self.assertEqual(next_interval_days(FSRS5_WEIGHTS[2]), 3)
        self.assertEqual(next_interval_days(FSRS5_WEIGHTS[0]), 1)

    def test_same_day_uses_short_term_formula(self) -> None:
        weights = FSRS5_WEIGHTS
        first = review_card({"state": "new", "reps": 0, "lapses": 0}, 3, DAY, weights)
        self.assertEqual(first["scheduled_days"], 3)
        self.assertEqual(first["due"], (DAY + timedelta(days=3)).isoformat())
        same_day = review_card(first, 3, DAY, weights)
        expected = short_term_stability(weights, first["stability"], 3)
        self.assertAlmostEqual(same_day["stability"], expected)
        next_day = review_card(first, 3, DAY + timedelta(days=3), weights)
        self.assertNotAlmostEqual(same_day["stability"], next_day["stability"])
        hand = weights[7] * (weights[4] - math.exp(weights[5] * 3) + 1.0) + (1 - weights[7]) * (
            first["difficulty"] + (-weights[6] * (3 - 3)) * (10 - first["difficulty"]) / 9
        )
        self.assertAlmostEqual(next_difficulty(weights, first["difficulty"], 3), min(10.0, max(1.0, hand)))

    def test_one_skill_per_day_and_stem_lock(self) -> None:
        scan = scan_notes(FIXTURE)
        state = empty_state()
        self.assertEqual(state["fsrs"]["model_scope"], "whole_vault")
        self.assertEqual(len(state["fsrs"]["parameters"]), 19)
        plan = prepare_today(scan.skills, state, DAY)
        self.assertIsNotNone(plan.skill)
        assert plan.skill is not None
        self.assertEqual(plan.skill.name, "methods of derivative")
        self.assertEqual([stem.text for stem in plan.stems], ["求 x^2 的导数", "求 sin x 的导数", "求 e^x 的导数"])
        self.assertNotIn("求 ln x 的导数", [stem.text for stem in plan.stems])
        self.assertEqual(state["stem_cards"], {})

        again = prepare_today(scan.skills, state, DAY)
        self.assertEqual(again.skill.id, plan.skill.id)

        grade_skill(state, scan.skills, plan.skill.id, "good", DAY)
        locked = prepare_today(scan.skills, state, DAY)
        self.assertEqual(locked.skill.id, plan.skill.id)
        nxt = prepare_today(scan.skills, state, DAY + timedelta(days=1))
        self.assertEqual(nxt.skill.name, "methods of Limit")
        self.assertEqual(state["fsrs"]["parameters"], list(FSRS5_WEIGHTS))
        self.assertNotIn("models", state)

        fresh = empty_state()
        prepare_today(scan.skills, fresh, DAY)
        grade_skill(fresh, scan.skills, plan.skill.id, "again", DAY)
        repeat = prepare_today(scan.skills, fresh, DAY + timedelta(days=1))
        self.assertEqual(repeat.skill.name, "methods of derivative")

    def test_stem_due_dates_wait_for_two_clean_solves(self) -> None:
        scan = scan_notes(FIXTURE)
        state = empty_state()
        skill = next(item for item in scan.skills if item.name == "methods of derivative")
        stems = skill.stems
        grade_stem(state, scan.skills, stems[0].id, "good", DAY)
        grade_stem(state, scan.skills, stems[0].id, "good", DAY)
        self.assertEqual(state["stem_cards"], {})
        self.assertEqual(state["progress"][skill.id]["solved_stem_ids"], [stems[0].id])
        grade_stem(state, scan.skills, stems[1].id, "hard", DAY)
        self.assertEqual(state["stem_cards"], {})
        grade_stem(state, scan.skills, stems[1].id, "easy", DAY)
        self.assertNotIn(stems[0].id, state["stem_cards"])
        self.assertNotIn(stems[1].id, state["stem_cards"])
        self.assertIn(stems[2].id, state["stem_cards"])
        self.assertIn(stems[3].id, state["stem_cards"])
        self.assertEqual(state["stem_cards"][stems[2].id]["due"], DAY.isoformat())
        self.assertEqual(state["stem_cards"][stems[2].id]["state"], "new")
        self.assertEqual(state["fsrs"]["parameters"], list(FSRS5_WEIGHTS))
        self.assertTrue(state["grades"][-1]["solved_without_note"])
        self.assertEqual(state["grades"][-1]["meaning"], "finished and stated the failure mode before looking")

    def test_subject_map_is_rejected(self) -> None:
        state = empty_state()
        state["fsrs"]["parameters"] = {"Calculus": list(FSRS5_WEIGHTS)}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            path.write_text(json.dumps(state), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_state(path)


class CliTests(unittest.TestCase):
    def test_fixture_report_and_explicit_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            buf = io.StringIO()
            rc = _run(
                [
                    "--notes-root",
                    str(FIXTURE),
                    "--state",
                    str(state_path),
                    "--date",
                    "2026-12-17",
                ],
                buf,
            )
            self.assertEqual(rc, 0)
            report = buf.getvalue()
            self.assertIn("vault_readable=true", report)
            self.assertIn("notes_are_fixtures=true", report)
            self.assertIn("[folder] Calculus", report)
            self.assertIn("[folder] 错题集-应急杯.md", report)
            listing, _, rest = report.partition("# today")
            self.assertIn("name=methods of derivative", listing)
            self.assertIn("stems=4 stem_names=题 1 | 题 2 | 题 3 | 题 4", listing)
            self.assertNotIn("求 ln x 的导数", report)
            self.assertIn("today_skill=methods of derivative", rest)
            self.assertIn("today_stem_total=4", rest)
            self.assertIn("today_stems_printed=3", rest)
            self.assertIn("today_stem_1_text=求 x^2 的导数", rest)
            self.assertIn("today_stem_3_text=求 e^x 的导数", rest)
            self.assertNotIn("today_stem_4_", rest)
            self.assertIn("today_write_before_opening=适用条件 | 方法步骤 | 原定义 | 个人理解 | 类比", rest)
            self.assertIn("today_cap_minutes=25", rest)
            self.assertIn("today_cap_problems=3", rest)
            self.assertIn("fsrs_model_scope=whole_vault", report)
            self.assertIn("fsrs_parameter_count=19", report)
            self.assertNotIn("写出定义", report)
            saved = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["fsrs"]["parameters"], list(FSRS5_WEIGHTS))
            self.assertEqual(saved["fsrs"]["model_scope"], "whole_vault")
            self.assertTrue(saved["cards"])
            self.assertEqual(saved["stem_cards"], {})
            self.assertEqual(saved["queue"]["date"], "2026-12-17")

    def test_fixture_cli_does_not_write_repo_state(self) -> None:
        before = DEFAULT_STATE_PATH.read_text(encoding="utf-8")
        buf = io.StringIO()
        rc = _run(["--notes-root", str(FIXTURE), "--date", "2026-12-17"], buf)
        after = DEFAULT_STATE_PATH.read_text(encoding="utf-8")
        self.assertEqual(rc, 0)
        self.assertEqual(before, after)
        self.assertIn("state_write=skipped", buf.getvalue())
        self.assertIn("fixture notes", buf.getvalue())

    def test_missing_root_prints_no_stems(self) -> None:
        missing = ROOT / "tests" / "fixtures" / "no-such-vault"
        buf = io.StringIO()
        rc = _run(["--notes-root", str(missing), "--date", "2026-12-17"], buf)
        report = buf.getvalue()
        self.assertEqual(rc, 2)
        self.assertIn("vault_readable=false", report)
        self.assertIn("no note was opened", report)
        self.assertIn("today_skill=", report)
        self.assertNotIn("today_stem_1_", report)
        self.assertIn("repo_metadata_json=", report)
        self.assertIn("repo_index_faiss=", report)
        self.assertEqual(DEFAULT_STATE_PATH.read_text(encoding="utf-8"), _STATE_BEFORE)

    def test_resolve_order(self) -> None:
        env = {"NOTES_ROOT": str(FIXTURE), "VAULT_PATH": r"D:\missing-vault"}
        with patch.dict(os.environ, env, clear=False):
            _root, display, source = resolve_notes_root(None)
        self.assertEqual(source, "env:NOTES_ROOT")
        self.assertEqual(display, str(FIXTURE))
        with patch.dict(os.environ, env, clear=False):
            _root, display, source = resolve_notes_root(str(FIXTURE / "Calculus"))
        self.assertEqual(source, "flag")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NOTES_ROOT", None)
            os.environ.pop("VAULT_PATH", None)
            _root, display, source = resolve_notes_root(None)
        self.assertEqual(display, DEFAULT_VAULT)
        self.assertEqual(source, "default")


_STATE_BEFORE = ""


def _run(argv: list[str], buf: io.StringIO) -> int:
    with redirect_stdout(buf), redirect_stderr(io.StringIO()):
        return main(argv)


def setUpModule() -> None:
    global _STATE_BEFORE
    _STATE_BEFORE = DEFAULT_STATE_PATH.read_text(encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
