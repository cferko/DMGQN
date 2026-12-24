"""Regression tests for the paper summaries. No numerical packages required."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmark"))

from records import check_cases, load_study, read_rows
from summarize_seedavg import capped_mean, timed


class PaperResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = load_study()

    def test_table_family_means(self):
        # Rounded Table 1 cells, in manuscript order.
        self.assertEqual(
            [[round(value, 1) for value in row] for _, row in self.study.family_means()],
            [
                [10.0, 9.0, 4.0, 10.0],
                [4.7, 3.3, 4.0, 10.0],
                [9.7, 9.3, 8.3, 10.0],
                [10.0, 9.0, 1.7, 10.0],
                [10.0, 9.0, 4.0, 10.0],
                [8.3, 8.3, 5.7, 8.0],
                [10.0, 10.0, 6.7, 10.0],
                [9.0, 3.7, 3.3, 0.0],
                [5.0, 5.0, 2.7, 5.0],
                [10.0, 2.3, 0.0, 0.0],
                [10.0, 3.7, 1.0, 7.0],
            ],
        )

    def test_replacements_and_timing(self):
        # High-memory retries changed applicability even when no code was found.
        for arm in ("Circuit", "Stiefel"):
            for run in self.study.runs[arm]:
                for key in ("slate:A20", "slate:A22"):
                    self.assertIn(key, timed(run))
        for arm, (size, seconds) in {
            "DMGQN": (110, 46.3), "Stiefel": (106, 115.5),
            "Circuit": (106, 219.6), "SAT": (94, 67.2),
        }.items():
            runs = self.study.runs[arm]
            self.assertEqual([len(timed(run)) for run in runs], [size] * 3)
            avg = sum(capped_mean(run, timed(run)) for run in runs) / 3
            self.assertEqual(round(avg, 1), seconds)

    def test_invalid_records_are_rejected(self):
        record = next(row for row in self.study.reference.values() if row["success"])
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "records.jsonl"
            for change, message in (
                ({"elapsed_seconds": 301}, "elapsed time"),
                ({"kl_max": 2e-8}, "kl_max"),
                ({"isometry": 1e-7}, "isometry"),
                ({"success": False}, "status"),
            ):
                with self.subTest(field=message):
                    file.write_text(json.dumps(record | change), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        read_rows(file, "ours", 1)
            file.write_text((json.dumps(record) + "\n") * 2, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_rows(file, "ours", 2)
            with self.assertRaisesRegex(ValueError, "IDs differ"):
                check_cases({}, self.study.reference, 0, "missing")
            with self.assertRaisesRegex(ValueError, "wrong seed"):
                check_cases(self.study.reference, self.study.reference, 1, "offset")


if __name__ == "__main__":
    unittest.main()
