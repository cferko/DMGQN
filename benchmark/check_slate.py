"""Validate the paper problems without launching any search.

Check that each original encoder corrects the old errors and fails the combined
set at every permitted size. Cross-check small operators against literal
matrices and contract large Clifford codes without dense materialization.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import compare_varqec as cv  # Sets the thread limits before loading NumPy.
import numpy as np
import slate
from support.independent_audit import literal_matrix


def check_operators(case, rng):
    base, _, _, growth = case
    if base.n + max(growth.added_counts) > 8:
        return
    for added in growth.added_counts:
        n = base.n + added
        W = rng.normal(size=(2 ** n, 3)) + 1j * rng.normal(size=(2 ** n, 3))
        for op in cv.combined(case, added):
            literal = literal_matrix(op)
            np.testing.assert_allclose(slate.apply(op, W), literal @ W, atol=1e-10, rtol=0)
            terms = op.to_pauli_terms()
            if terms is not None:
                sparse = cv._pauli_sparse(terms, n)
                np.testing.assert_allclose(sparse.toarray(), literal, atol=1e-10, rtol=0)
            diagonal = slate.diag_of(op)
            if diagonal is not None:
                np.testing.assert_allclose(np.diag(diagonal), literal, atol=1e-10, rtol=0)


def check_case(row, rng):
    case = slate.build_case(row["id"])
    base, _, _, growth = case
    check_operators(case, rng)
    for added in growth.added_counts:
        if row["family_code"] == "A":
            # The original Clifford circuit is itself an exact compact encoder.
            result = slate.verify(row["id"], case, added, base)
        else:
            V0 = np.asarray(base.matrix, complex)
            V = (slate._padded(V0, added) if growth.convention == "msb"
                 else np.kron(np.eye(1 << added, 1, dtype=complex), V0))
            old, new = slate.union_at(case, added)
            result = slate.kl_check(V, old, new)
        if not (result["complete"] and result["isometry"] <= 1e-8
                and result["groups"]["old"] <= 1e-8):
            raise ValueError(f"original code fails old errors at +{added} qubits")
        if not (np.isfinite(result["kl_max"]) and result["kl_max"] > 1e-6):
            raise ValueError(f"combined error residual is nonfinite or too small at +{added} qubits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="Comma-separated IDs, e.g. slate:E8,slate:F15HW5")
    args = parser.parse_args()
    try:
        selected = slate.rows(args.only)
    except ValueError as exc:
        parser.error(str(exc))
    rng = np.random.default_rng(1)
    for row in selected:
        try:
            check_case(row, rng)
        except Exception as exc:
            raise SystemExit(f"FAIL {row['id']}: {exc}") from exc
        print(f"OK  {row['id']}  n={row['n0']}  K={row['K']}", flush=True)
    print(f"Checked {len(selected)} problems.")


if __name__ == "__main__":
    main()
