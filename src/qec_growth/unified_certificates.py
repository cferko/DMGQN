"""Bounded exact-equation diagnostics, separate from numerical acceptance.

An exact nonexistence theorem does not exclude approximate codes at a supplied
tolerance. The public parent records these diagnostics and continues numerical
search. Callers studying exact feasibility can inspect the explicit hook, but
must never relabel a floating-point successful endpoint as exactly certified.
"""
from __future__ import annotations

import time
from types import SimpleNamespace
import numpy as np

from .unified_operators import (IdentityOperator, PauliOperator, TensorOperator,
    ScaledOperator, AdjointOperator, DenseOperator, DiagonalOperator,
    SparseOperator, UnsupportedRepresentation, guard_memory)


def _literal_pauli(operator):
    """Recognize one nonzero Pauli without materialization or approximate rank.

    Scalar values are irrelevant to the span witness; recognition requires
    each represented scalar to be nonzero. Sums and compositions are deliberately
    not expanded: a finite diagnostic must not trigger unbounded preparation.
    """
    if isinstance(operator, IdentityOperator):
        return "I" * operator.n
    if isinstance(operator, PauliOperator):
        return operator.label if operator.coefficient != 0 else None
    if isinstance(operator, ScaledOperator):
        return _literal_pauli(operator.operator) if operator.coefficient != 0 else None
    if isinstance(operator, AdjointOperator):
        return _literal_pauli(operator.operator)
    if isinstance(operator, TensorOperator):
        left, right = _literal_pauli(operator.left), _literal_pauli(operator.right)
        return None if left is None or right is None else left + right
    return None


def exact_size_diagnostic(errors, K, *, deadline, memory_bytes,
                          max_dense_dimension=16, max_errors=64):
    """Return exact-KL obstructions where cheaply recognized, never skip search.

    Dense recognition uses the restored Singleton and rational commuting-algebra
    certifiers. Materialization is bounded in size/memory and all recognizers
    have cooperative deadline checks. Unrecognized cases remain unknown.
    """
    started = time.perf_counter()
    ops = tuple(getattr(errors, "operators", errors))
    report = dict(status="not_checked", infeasible=False, n=None, K=int(K),
        scope="exact KL equations over arbitrary subspace encoders only",
        numerical_search_must_continue=True, numerical_exclusion=False,
        estimated_peak_bytes=0, checks=[])

    def finish(status, reason):
        report.update(status=status, reason=reason,
            seconds=time.perf_counter()-started,
            deadline_overrun_seconds=max(0., time.perf_counter()-deadline))
        return report

    def check_time():
        if time.perf_counter() >= deadline:
            raise TimeoutError("exact certificate diagnostic deadline")

    try:
        check_time()
        if not ops or not isinstance(K, (int, np.integer)) or K < 1:
            raise ValueError("nonempty physical errors and positive integer K required")
        d, n = ops[0].dimension, ops[0].n
        if any(op.dimension != d for op in ops):
            raise ValueError("physical certificate dimensions disagree")
        report["n"] = n
        if K == 1:
            return finish("no_certificate", "K=1 scalar-compression conditions are tautological")
        if len(ops) > max_errors or n > 128:
            return finish("not_checked", "bounded certificate input cap")
        labels = set()
        for op in ops:
            check_time()
            label = _literal_pauli(op)
            if label is not None:
                labels.add(label)
        expected = {"I"*n} | {"I"*q + axis + "I"*(n-q-1)
            for q in range(n) for axis in "XYZ"}
        if expected.issubset(labels):
            lower = (int(K)-1).bit_length()+4
            check = dict(status="certified_infeasible" if n < lower else "no_certificate",
                infeasible=n < lower, theorem="quantum Singleton bound for all single-qubit errors",
                minimum_n_bound=lower, hypotheses="exact nonzero literal Pauli members",
                scope="exact KL equations over arbitrary subspace encoders")
            report["checks"].append(check)
            report.update(infeasible=n < lower, minimum_n_bound=lower)
            if n < lower:
                return finish("exact_infeasible", "exact Singleton hypotheses establish an exact-equation exclusion only")
        if d > max_dense_dimension:
            return finish("no_certificate" if report["checks"] else "not_checked",
                          "dense exact recognizer dimension cap; numerical search remains enabled")
        literal_types = (IdentityOperator, PauliOperator, DenseOperator,
                         DiagonalOperator, SparseOperator)
        if any(type(op) not in literal_types for op in ops):
            return finish("no_certificate" if report["checks"] else "not_checked",
                          "composite operator materialization is not an exact-matrix certificate witness")
        # The caller excludes retained parent inputs from memory_bytes. This
        # includes physical matrix copies, Pauli witnesses and rational-row
        # workspaces conservatively at the bounded dimension/input cap.
        estimate = int(16*(len(ops)+16)*d*d + 1024*len(ops)*d*d)
        guard_memory(estimate, memory_bytes, "bounded exact certificate matrices and rational workspace")
        report["estimated_peak_bytes"] = estimate
        matrices = np.empty((len(ops), d, d), complex)
        for index, op in enumerate(ops):
            check_time()
            matrices[index] = op.materialize(memory_bytes=max(0, memory_bytes-matrices.nbytes))
        check_time()
        from .certificates import certify
        check = certify(SimpleNamespace(errors=matrices, K=int(K)), deadline=deadline)
        report["checks"].append(check)
        report["infeasible"] = bool(check["infeasible"])
        if check.get("minimum_n_bound") is not None:
            report["minimum_n_bound"] = check["minimum_n_bound"]
        return finish("exact_infeasible" if check["infeasible"] else "no_certificate",
                      "restored exact hypotheses checked; numerical acceptance is unchanged")
    except TimeoutError as exc:
        return finish("incomplete", str(exc))
    except (MemoryError, UnsupportedRepresentation, NotImplementedError) as exc:
        return finish("not_checked", str(exc))


__all__ = ["exact_size_diagnostic"]
