"""Conservative global obstructions; no generic SDP or numerical UNSAT claim.

Implemented theorems are the quantum Singleton bound for correction of all
single-qubit errors and a rank-one-projector obstruction in a recognized
commuting algebra. Hypotheses are inspected in the physical matrices.
The recognizers deliberately return UNKNOWN for spans they cannot prove exact.
"""
from __future__ import annotations

import numpy as np
from fractions import Fraction
import time


def _check_deadline(deadline):
    """Optional cooperative bound added by the integrated public adapter."""
    if deadline is not None and time.perf_counter() >= deadline:
        raise TimeoutError("exact certificate diagnostic deadline")

_PAULI = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.diag([1, -1]).astype(complex),
}


def _single_paulis(n):
    yield "I", np.eye(2**n, dtype=complex)
    for site in range(n):
        for letter in "XYZ":
            result = np.ones((1, 1), dtype=complex)
            for q in range(n):
                result = np.kron(result, _PAULI[letter if q == site else "I"])
            yield f"{letter}{site}", result


def exact_single_pauli_witnesses(errors, *, deadline=None):
    """Conservatively establish span inclusion using exact scaled members.

    Entries are the actual supplied IEEE matrices, interpreted as exact complex
    numbers. Comparisons have NO tolerance. Multiplication/division by a Pauli
    entry only changes signs and swaps real/imaginary parts, so exact membership
    is established without accepting a nearly-Pauli numerical matrix.
    """
    _check_deadline(deadline)
    errors = np.asarray(errors, dtype=complex)
    if errors.ndim != 3 or errors.shape[1] != errors.shape[2]:
        raise ValueError("errors must have shape (m,D,D)")
    D = errors.shape[1]
    if D < 2 or D & (D - 1):
        raise ValueError("physical dimension must be a power of two >= 2")
    if not np.isfinite(errors).all():
        raise ValueError("nonfinite errors cannot yield a certificate")
    n = D.bit_length() - 1
    witnesses = {}
    missing = []
    for name, P in _single_paulis(n):
        _check_deadline(deadline)
        index = tuple(np.argwhere(P != 0)[0])
        for i, E in enumerate(errors):
            _check_deadline(deadline)
            scalar = E[index] / P[index]
            if scalar != 0 and np.array_equal(E, scalar * P):
                witnesses[name] = {"error_index": i,
                                   "scalar_real": float(scalar.real),
                                   "scalar_imag": float(scalar.imag)}
                break
        else:
            missing.append(name)
    return {"n": n, "complete": not missing,
            "witnesses": witnesses, "missing": missing,
            "method": "exact scaled-Pauli membership (sufficient, not necessary)"}


def singleton_certificate(errors, K, *, deadline=None):
    """Return a global exclusion only when its hypotheses are established.

    For K>1 and all single-qubit errors, log2(K) <= n-4. K=1 is excluded
    from this nontrivial-information statement: KL is tautological for K=1.
    """
    if not isinstance(K, (int, np.integer)) or K < 1:
        raise ValueError("K must be a positive integer")
    evidence = exact_single_pauli_witnesses(errors, deadline=deadline)
    n = evidence["n"]
    answer = {
        "status": "no_certificate", "infeasible": False,
        "scope": "global over all encoders, including nonstabilizer encoders",
        "theorem": "quantum Singleton bound for arbitrary single-qubit correction",
        "reference": "https://arxiv.org/abs/quant-ph/9604034",
        "hypothesis_check": evidence, "n": n, "K": int(K),
        "minimum_n_bound": None,
        "reason": "The sufficient exact Pauli-span hypothesis was not established.",
    }
    if K == 1:
        answer["reason"] = "No nontrivial logical information is encoded when K=1."
        return answer
    if evidence["complete"]:
        # ceil(log2(K)) computed with integers, avoiding roundoff at powers of 2.
        minimum_n = (int(K) - 1).bit_length() + 4
        answer["minimum_n_bound"] = minimum_n
        if n < minimum_n:
            answer.update(status="certified_infeasible", infeasible=True,
                          reason=f"All single-qubit Paulis are in the error span; n={n} < {minimum_n}.")
        else:
            answer["reason"] = "The Singleton necessary condition permits this size; existence is unresolved."
    return answer


def certify(problem, *, deadline=None):
    """Problem metadata is intentionally not consulted."""
    _check_deadline(deadline)
    singleton = singleton_certificate(problem.errors, problem.K, deadline=deadline)
    if singleton["infeasible"]:
        return singleton
    abelian = commuting_rank_one_certificate(problem.errors, problem.K, deadline=deadline)
    if abelian["infeasible"]:
        return abelian
    singleton["additional_checks"] = [abelian]
    return singleton


def commuting_rank_one_certificate(errors, K, max_dimension=32, *, deadline=None):
    """Exact rational obstruction in a recognized real commuting X algebra.

    If span{Ei^dagger Ej} contains the entire maximal abelian X-Pauli algebra,
    it contains all D rank-one projectors onto its joint eigenvectors. Their
    compression into a K>1 code cannot be scalar except by vanishing, since
    each compression has rank <=1. Summing those zero compressions contradicts
    V^dagger V=I. This excludes every encoder, without a stabilizer assumption.

    Matrix recognition is exact and subsequent arithmetic uses Fraction on
    the supplied binary floats. This is deliberately restricted to real
    XOR-circulant matrices (linear combinations of X-only Pauli words).
    """
    _check_deadline(deadline)
    E = np.asarray(errors, complex)
    if E.ndim != 3 or E.shape[1] != E.shape[2]:
        raise ValueError("errors must have shape (m,D,D)")
    D = E.shape[1]
    result = {
        "status": "no_certificate", "infeasible": False,
        "scope": "global over all encoders, including nonstabilizer encoders",
        "theorem": "rank-one projectors in the error-product operator span",
        "reason": "The exact commuting-algebra hypothesis was not established.",
        "physical_dimension": D, "K": int(K),
        "arithmetic": "exact rational arithmetic on the supplied IEEE matrix entries",
        "minimum_n_bound": None,
    }
    if K <= 1 or D < 2 or D & (D - 1) or D > max_dimension:
        return result
    if not np.isfinite(E).all() or np.any(E.imag != 0):
        return result
    xor = np.bitwise_xor(np.arange(D)[:, None], np.arange(D)[None, :])
    coefficients = []
    for e in E.real:
        _check_deadline(deadline)
        c = e[:, 0]
        if not np.array_equal(e, c[xor]):
            return result
        coefficients.append({i: Fraction(float(x)) for i, x in enumerate(c) if x != 0})
    # Incremental exact row echelon form of product coefficients in the X-word
    # basis. For real XOR-circulants, adjoint=transpose=the same matrix.
    basis = {}
    for i, left in enumerate(coefficients):
        _check_deadline(deadline)
        for right in coefficients[i:]:
            _check_deadline(deadline)
            row = [Fraction(0) for _ in range(D)]
            for a, ca in left.items():
                _check_deadline(deadline)
                for b, cb in right.items():
                    row[a ^ b] += ca * cb
            for pivot in sorted(basis):
                if row[pivot]:
                    multiplier = row[pivot]
                    row = [x - multiplier*y for x, y in zip(row, basis[pivot])]
            pivot = next((p for p, x in enumerate(row) if x), None)
            if pivot is not None:
                scale = row[pivot]
                basis[pivot] = [x/scale for x in row]
            if len(basis) == D:
                result.update(status="certified_infeasible", infeasible=True,
                    reason="The exact error-product span contains every rank-one X-basis projector, incompatible with K>1.",
                    exact_product_span_rank=D, commuting_algebra_dimension=D)
                return result
    result.update(exact_product_span_rank=len(basis), commuting_algebra_dimension=D,
                  reason="Recognized commuting X algebra, but product span does not fill it.")
    return result
