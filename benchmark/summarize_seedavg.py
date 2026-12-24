"""Reproduce the comparisons, timings and sensitivity results in the paper."""

import sys
from statistics import mean, median

from records import CAP, counts, load_study, solved


def timed(run):
    """Exclude unavailable methods and proven UNSAT instances of the SAT encoding."""
    return {i for i, row in run.items() if row["status"] not in ("not_applicable", "proved_unsat")}


def capped_mean(run, subset):
    return mean(run[i]["elapsed_seconds"] if run[i]["success"] else CAP for i in subset)


def solved_median(run):
    return median(row["elapsed_seconds"] for row in run.values() if row["success"])


def comparison(study):
    common = study.common_cases()
    print(f"Problems solved (means over three seeds, {len(common)} jointly applicable problems)")
    print(f"{'Method':12} {'Seed 0':>8} {'Seed 1':>8} {'Seed 2':>8} {'Full mean':>12} {'Common mean':>14}")
    for name, seeds in study.runs.items():
        totals = counts(seeds)
        print(f"{name:12} {totals[0]:8} {totals[1]:8} {totals[2]:8} "
              f"{mean(totals):12.1f} {mean(counts(seeds, common)):14.1f}")

    print("\nPairwise comparison with DMGQN (mean counts and mean added qubits)")
    print("Qubit means use shared successes within each seed, then average across seeds.")
    print(f"{'Other':12} {'DMGQN only':>12} {'Other only':>12} {'DMGQN added':>14} {'Other added':>14}")
    baseline = study.runs["DMGQN"]
    sat = study.runs["SAT"]
    crosstalk = {i for i, row in study.reference.items() if row["category"] == "ZZ crosstalk"}
    covered = True
    for name in ("Stiefel", "Circuit", "SAT"):
        ours_only, other_only, ours_added, other_added = [], [], [], []
        for primary, other in zip(baseline, study.runs[name]):
            a, b = solved(primary), solved(other)
            ours_only.append(len(a - b))
            other_only.append(b - a)
            ours_added.append(mean(primary[i]["added_qubits"] for i in a & b))
            other_added.append(mean(other[i]["added_qubits"] for i in a & b))
        print(f"{name:12} {mean(ours_only):12.1f} {mean(map(len, other_only)):12.1f} "
              f"{mean(ours_added):14.2f} {mean(other_added):14.2f}")
        if name == "SAT":
            extra_zz = mean(len(s & crosstalk) for s in other_only)
            print(f"Mean ZZ crosstalk successes for SAT where DMGQN failed: {extra_zz:.1f}")
        else:
            covered &= all(extra <= solved(run) for extra, run in zip(other_only, sat))

    print(f"SAT covers all numqi successes missed by DMGQN in the same seed: {covered}")
    unsolved = set(study.reference)
    for seeds in study.runs.values():
        for run in seeds:
            unsolved -= solved(run)
    print(f"Unsolved by every method in all runs ({len(unsolved)}): {', '.join(sorted(unsolved))}")
    for name in ("DMGQN", "Stiefel", "Circuit", "SAT"):
        largest = max(row["n_final"] for seed in study.runs[name]
                      for row in seed.values() if row["success"])
        print(f"Largest register solved by {name}: {largest} qubits")


def timings(study):
    print(f"\nTimes in seconds (mean of three runs, charging {CAP} s per failure)")
    print("Mean times exclude inapplicable cases and SAT proofs of unsatisfiability.")
    print("Median times use only successes and are averaged across runs.")
    print(f"{'Method':12} {'Timed cases':>12} {'Mean (s)':>12} {'Median (s)':>13}")
    for name, seeds in study.runs.items():
        elapsed = mean(capped_mean(run, timed(run)) for run in seeds)
        med = mean(map(solved_median, seeds))
        print(f"{name:12} {len(timed(seeds[0])):12} {elapsed:12.1f} {med:13.3f}")
    sat = study.runs["SAT"]
    aligned = mean(capped_mean(run, timed(ref)) for run, ref in zip(study.runs["DMGQN"], sat))
    print(f"DMGQN mean over SAT's {len(timed(sat[0]))} timed cases: {aligned:.1f} s")


def sensitivity(study):
    print("\nMethod 1 ablation (seed 0)")
    for name, run in (("Full solver", study.runs["DMGQN"][0]), ("Without Method 1", study.ablation)):
        print(f"{name:18} {len(solved(run))} solved, median {solved_median(run):.3f} s on successes")
    print("\nAcceptance tolerance (seed 0, number solved)")
    print(f"{'Method':12}" + "".join(f"{'1e-' + str(e):>9}" for e in study.sweep))
    for name in study.sweep[8]:
        print(f"{name:12}" + "".join(f"{len(solved(runs[name])):9}" for runs in study.sweep.values()))


if __name__ == "__main__":
    try:
        study = load_study()
        comparison(study)
        timings(study)
        sensitivity(study)
    except (OSError, ValueError) as exc:
        sys.exit(f"Cannot summarize benchmark: {exc}")
