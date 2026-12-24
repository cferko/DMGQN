"""Check archived records and compare derived totals against the paper.

This check needs only the standard library. It validates the stored diagnostics
and problem metadata. Independent verification of an encoder happens during
the timed search, since the JSONL summary files do not contain encoders.
"""

import json
import sys
from pathlib import Path

from records import check_cases, counts, load_study, require, solved

# Expected counts per seed for the full set and jointly applicable subset.
EXPECTED = {
    "DMGQN": ([96, 97, 97], [79, 80, 80]),
    "Stiefel": ([71, 76, 71], [69, 73, 69]),
    "Circuit": ([39, 42, 43], [39, 42, 43]),
    "SAT": ([80, 80, 80], [79, 79, 79]),
}


def check_archive():
    study = load_study()
    problems = Path(__file__).with_name("problems.json")
    definitions = json.loads(problems.read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in definitions}
    require(len(by_id) == len(definitions) == 110, "expected 110 distinct problem definitions")
    check_cases(study.reference, by_id, 0, problems.name)

    common = study.common_cases()
    require(len(common) == 92, f"expected 92 jointly applicable problems, got {len(common)}")
    for name, (full, shared) in EXPECTED.items():
        seeds = study.runs[name]
        require(counts(seeds) == full, f"{name} totals differ from {full}")
        require(counts(seeds, common) == shared, f"{name} shared totals differ from {shared}")
    for seed in study.runs["SAT"]:
        unsat = {i for i, row in seed.items() if row["status"] == "proved_unsat"}
        require(unsat == {"slate:F01RP3", "slate:F06HU3"}, "unexpected SAT proofs")

    require(len(solved(study.ablation)) == 96, "unexpected Method 1 ablation total")
    for name, expected in {"DMGQN": [99, 96, 95], "Stiefel": [78, 71, 70], "Circuit": [46, 39, 36]}.items():
        totals = [len(solved(study.sweep[e][name])) for e in (6, 8, 10)]
        require(totals == expected, f"{name} tolerance sweep differs from {expected}")

    rows = sum(len(run) for seeds in study.runs.values() for run in seeds)
    print(f"Verified {len(by_id)} problem definitions and {rows:,} Table 1 records.")
    print(f"Jointly applicable cases: {len(common)}. Ablation and tolerance checks passed.")


if __name__ == "__main__":
    try:
        check_archive()
    except (OSError, KeyError, TypeError, ValueError) as exc:
        sys.exit(f"Record check failed: {exc}")
