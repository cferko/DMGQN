"""Print Table 1 from the benchmark records. Use --latex for a tabular environment."""

import argparse
import sys
from statistics import mean, stdev

from records import counts, load_study


def table(study, latex=False):
    """Show sample standard deviations of the three totals, rounded once."""
    header = ["Error family", *study.runs]
    rows = [[family, *(f"{v:.1f}" for v in values)] for family, values in study.family_means()]
    totals = [f"{mean(t):.1f} +/- {stdev(t):.1f}" for t in map(counts, study.runs.values())]
    label = f"All (out of {len(study.reference)})"
    if latex:
        print(r"\begin{tabular}{lrrrr}")
        print(r"\hline")
        print(" & ".join(header), r"\\")
        print(r"\hline")
        for family, *values in rows:
            print(" & ".join([family.replace("ZZ", "$ZZ$"), *values]), r"\\")
        print(r"\hline")
        cells = ["$" + t.replace("+/-", r"\pm") + "$" for t in totals]
        print(" & ".join([label, *cells]), r"\\")
        print(r"\hline")
        print(r"\end{tabular}")
    else:
        layout = "{:<30}" + "{:>14}" * len(study.runs)
        rule = "-" * len(layout.format(*header))
        print(layout.format(*header))
        print(rule)
        for row in rows:
            print(layout.format(*row))
        print(rule)
        print(layout.format(label, *totals))
        print("\nEach family has 10 problems. Totals show the mean +/- sample SD over three seeds.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latex", action="store_true", help="write Table 1 as LaTeX")
    args = parser.parse_args()
    try:
        table(load_study(), args.latex)
    except (OSError, ValueError) as exc:
        sys.exit(f"Cannot build Table 1: {exc}")
