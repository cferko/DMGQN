"""Read the archived runs for Adapting Quantum Codes to New Errors.

The main comparison has three seeds per method. The two higher-memory
reruns replace only A20 and A22 in the numqi searches. The ablation and
tolerance runs are separate experiments with seed zero.
"""

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parent / "results"
CAP = 300
FAMILIES = (
    "Hook errors",
    "ZZ crosstalk",
    "Correlated two-qubit faults",
    "Coherent two-qubit gate errors",
    "Amplitude damping",
    "Pauli-combination errors",
    "Device noise models",
    "Global dephasing",
    "Random Pauli and Haar errors",
    "Dephasing on groups of levels",
    "Large Clifford codes",
)
# Display name, harness arm and file stem of the initial 100 cases.
METHODS = {
    "DMGQN": ("ours", "v3_ours"),
    "Stiefel": ("unitary_warm", "v3_unitary_warm_merged"),
    "Circuit": ("varqec", "v3_varqec_sparse_merged"),
    "SAT": ("sat_cold", "v3_sat_cold_merged"),
}
LARGE_CASES = {"slate:A20", "slate:A22"}
STATES = {
    "ours": {"success", "unresolved_budget"},
    "ours_nom1": {"success", "unresolved_budget"},
    "unitary_warm": {"success", "no_verified_code", "killed", "not_applicable"},
    "varqec": {"success", "no_verified_code", "killed", "not_applicable"},
    "sat_cold": {"success", "no_verified_code", "proved_unsat", "not_applicable"},
}

# One mapping from problem ID to record per method and seed.
Run = dict[str, dict]


@dataclass
class Study:
    runs: dict[str, list[Run]]
    ablation: Run
    sweep: dict[int, dict[str, Run]]

    @property
    def reference(self):
        return self.runs["DMGQN"][0]

    def common_cases(self):
        """Joint applicability includes the two SAT unsatisfiability results."""
        return set.intersection(*(applicable(seeds[0]) for seeds in self.runs.values()))

    def family_means(self):
        for family in FAMILIES:
            subset = {i for i, row in self.reference.items() if row["category"] == family}
            yield family, [mean(counts(seeds, subset)) for seeds in self.runs.values()]


def applicable(run):
    return {key for key, row in run.items() if row["status"] != "not_applicable"}


def solved(run):
    return {key for key, row in run.items() if row["success"]}


def counts(seeds, subset=None):
    if subset is None:
        subset = seeds[0].keys()
    return [len(solved(run) & subset) for run in seeds]


def require(condition, message):
    # Keep validation active even when Python runs with optimization enabled.
    if not condition:
        raise ValueError(message)


def bounded(value, upper):
    return type(value) in (float, int) and math.isfinite(value) and 0 <= value <= upper


def read_rows(path, arm, size, tol=1e-8):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            where = f"{path.name}:{number}"
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{where} invalid JSON: {exc}") from exc
            require(isinstance(row, dict), f"{where} expected an object")
            key = row.get("id")
            require(isinstance(key, str) and key.startswith("slate:"), f"{where} invalid ID")
            where += " " + key
            require(key not in rows, f"{where} duplicate record")
            require(row.get("arm") == arm, f"{where} incorrect method")
            require(row.get("status") in STATES[arm], f"{where} unexpected status")
            require(row.get("success") is (row["status"] == "success"),
                    f"{where} status and success disagree")
            require(row.get("tol", 1e-8) == tol and row.get("checker_tol", 1e-8) == tol,
                    f"{where} wrong tolerance")
            require(row.get("category") in FAMILIES, f"{where} unknown family")
            for field in ("n0", "K", "search_seed"):
                require(type(row.get(field)) is int and row[field] > 0, f"{where} invalid {field}")
            # A failed worker can exceed the deadline during shutdown.
            limit = CAP if row["success"] else math.inf
            require(bounded(row.get("elapsed_seconds"), limit), f"{where} invalid elapsed time")
            if row["success"]:
                for field in ("kl_max", "isometry"):
                    require(bounded(row.get(field), tol), f"{where} invalid {field}")
                require(type(row.get("added_qubits")) is int and row["added_qubits"] >= 0
                        and row.get("n_final") == row["n0"] + row["added_qubits"],
                        f"{where} inconsistent qubit counts")
            rows[key] = row
    require(len(rows) == size, f"{path.name} has {len(rows)} records, expected {size}")
    return rows


def check_cases(run, reference, seed, label):
    require(run.keys() == reference.keys(), f"{label} IDs differ from the reference")
    for key, row in run.items():
        old = reference[key]
        require(all(row[k] == old[k] for k in ("category", "K", "n0")),
                f"{label} inconsistent case metadata for {key}")
        require(row["search_seed"] == old["search_seed"] + seed * 10_000_000,
                f"{label} wrong seed for {key}")


def load_study(root=RESULTS):
    """Validate the 29 paper files. Fresh searches may produce different outcomes."""
    base, extra, big = (root / name for name in ("b100_v3", "seedtol", "big"))
    runs = {}
    for name, (arm, stem) in METHODS.items():
        first = read_rows(base / f"{stem}.jsonl", arm, 100)
        gd = read_rows(base / f"v3_gd_{arm}.jsonl", arm, 10)
        require(first.keys().isdisjoint(gd), f"{arm} duplicate across seed-zero files")
        require(all(r["category"] == "Global dephasing" for r in gd.values()),
                f"{arm} unexpected category in global-dephasing file")
        runs[name] = [first | gd] + [
            read_rows(extra / f"v3_s{k}_{arm}.jsonl", arm, 110) for k in (1, 2)
        ]

    reference = runs["DMGQN"][0]
    families = Counter(row["category"] for row in reference.values())
    require(all(families[f] == 10 for f in FAMILIES), "expected 11 families of ten problems")
    for name, seeds in runs.items():
        arm, _ = METHODS[name]
        for k, run in enumerate(seeds):
            check_cases(run, reference, k, f"{name} seed {k}")
            if name in ("Stiefel", "Circuit"):
                rerun = read_rows(big / f"v3_big_s{k}_{arm}.jsonl", arm, 2)
                require(rerun.keys() == LARGE_CASES, f"{name} seed {k} unexpected replacements")
                require(all(run[i]["status"] == "not_applicable" for i in LARGE_CASES),
                        f"{name} seed {k} unexpected original A20/A22 status")
                check_cases(rerun, {i: reference[i] for i in LARGE_CASES}, k, f"{name} rerun {k}")
                run.update(rerun)
        require(all(applicable(s) == applicable(seeds[0]) for s in seeds),
                f"{name} applicability varies by seed")

    ablation = read_rows(base / "v3_ours_nom1.jsonl", "ours_nom1", 110)
    check_cases(ablation, reference, 0, "Method 1 ablation")
    sweep = {6: {}, 8: {}, 10: {}}
    for name in ("DMGQN", "Stiefel", "Circuit"):
        arm, _ = METHODS[name]
        sweep[8][name] = runs[name][0]
        for exponent in (6, 10):
            path = extra / f"v3_t{exponent}_{arm}.jsonl"
            run = read_rows(path, arm, 110, 10.0 ** -exponent)
            check_cases(run, reference, 0, path.name)
            sweep[exponent][name] = run
    return Study(runs, ablation, sweep)
