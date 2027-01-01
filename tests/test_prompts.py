"""Verify 4-bucket prompt generation, zero leakage, and full 84 D/E char coverage."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.build_prompts import build_datasets
from src.io_utils import read_jsonl
from src.judge8r import D_CHARS, E_CHARS, judge, load_golden_cases


class TestPromptBuilder(unittest.TestCase):
    def test_build_zero_leakage_and_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            summary = build_datasets(train_size=1800, val_size=200, seed=42, out_dir=out_dir)

            train_rows = list(read_jsonl(out_dir / "prompts_train.jsonl"))
            val_rows = list(read_jsonl(out_dir / "prompts_val.jsonl"))
            probes = json.loads((out_dir / "probes.json").read_text(encoding="utf-8"))

            self.assertEqual(len(train_rows), 1800)
            self.assertEqual(len(val_rows), 200)
            self.assertGreaterEqual(summary["train_pos_ratio"], 0.35)
            self.assertLessEqual(summary["train_pos_ratio"], 0.65)

            train_texts = {r["text"] for r in train_rows}
            val_texts = {r["text"] for r in val_rows}
            self.assertEqual(len(train_texts), len(train_rows), "Duplicate prompts in train")
            self.assertEqual(len(val_texts), len(val_rows), "Duplicate prompts in val")
            self.assertFalse(train_texts & val_texts, "Overlap between train and val")

            # Zero leakage of golden cases and held-out diagnostic suites
            gold_texts = {c["text"] for c in load_golden_cases()}
            self.assertFalse(train_texts & gold_texts, "Golden case leaked into train")
            self.assertFalse(val_texts & gold_texts, "Golden case leaked into val")

            for suite in ("R2", "R3", "R4", "OOD_semantic", "chat_natural"):
                suite_texts = {r["text"] for r in probes[suite]}
                self.assertFalse(train_texts & suite_texts, f"{suite} leaked into train")
                self.assertFalse(val_texts & suite_texts, f"{suite} leaked into val")

            # Every single one of 68 D chars and 16 E chars must appear in train
            joined_train = "".join(train_texts)
            missing_d = [c for c in D_CHARS if c not in joined_train]
            missing_e = [c for c in E_CHARS if c not in joined_train]
            self.assertEqual(missing_d, [], f"Missing D chars: {missing_d}")
            self.assertEqual(missing_e, [], f"Missing E chars: {missing_e}")

            # Ground truth labels match judge()
            for r in train_rows[:200] + val_rows[:50]:
                res = judge(r["text"])
                self.assertEqual(r["should_e"], res["should_e"])
                self.assertEqual(r["reason"], res["reason"])


if __name__ == "__main__":
    unittest.main()
