"""Verify 100% field-by-field parity between src/judge8r.py and vendor/8r/judge.cjs."""

from __future__ import annotations

import json
import random
import subprocess
import unittest
from pathlib import Path

from src.judge8r import D_CHARS, E_CHARS, PUNCT_CHARS, judge, load_golden_cases

ROOT = Path(__file__).resolve().parents[1]
JUDGE_JS = ROOT / "vendor" / "8r" / "judge.cjs"


def run_node_judge(texts: list[str]) -> list[dict]:
    script = (
        "const fs = require('fs');"
        f"const {{ judge }} = require({json.dumps(str(JUDGE_JS))});"
        "const inputs = JSON.parse(fs.readFileSync(0, 'utf8'));"
        "process.stdout.write(JSON.stringify(inputs.map(s => judge(s))));"
    )
    proc = subprocess.run(
        ["node", "-e", script],
        input=json.dumps(texts, ensure_ascii=False).encode("utf-8"),
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout.decode("utf-8"))


class TestJudgeParity(unittest.TestCase):
    def test_golden_and_random_parity(self) -> None:
        golden = load_golden_cases()
        self.assertEqual(len(golden), 86)

        cases = [c["text"] for c in golden]
        # Edge strings
        cases.extend(
            [
                "",
                "   ",
                "，。！？~()[]\"'\t\n",
                "曼巴",
                "曼把",
                "几把",
                "几巴",
                "曼巴巴",
                "几把把",
                "爸爸几把",
                "爸爸曼巴",
                "早八r曼巴爹",
                "Python早八",
                "早八🙂",
                "123456790",
                "2",
                "8",
                "r",
                "R",
            ]
        )
        # All single D and E chars
        d_sorted = sorted(D_CHARS)
        e_sorted = sorted(E_CHARS)
        p_sorted = sorted(PUNCT_CHARS)
        cases.extend(d_sorted)
        cases.extend(e_sorted)

        # 500 random adversarial strings
        rng = random.Random(12345)
        pool = (
            d_sorted[:20]
            + e_sorted
            + ["曼巴", "几把", "几巴", "曼把", "早", "天", "猫", "尾", "Python", "x", "🙂", "@"]
            + p_sorted[:15]
        )
        for _ in range(500):
            n = rng.randint(1, 14)
            cases.append("".join(rng.choice(pool) for _ in range(n)))

        js_results = run_node_judge(cases)
        py_results = [judge(s) for s in cases]

        self.assertEqual(len(js_results), len(py_results))
        for text, js_r, py_r in zip(cases, js_results, py_results):
            self.assertEqual(py_r, js_r, f"Mismatch on {text!r}: py={py_r} js={js_r}")

        # Verify golden expectations match both judges
        for item in golden:
            self.assertEqual(judge(item["text"])["should_e"], item["expected"], item["text"])

    def test_type_error(self) -> None:
        with self.assertRaises(TypeError):
            judge(123)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
