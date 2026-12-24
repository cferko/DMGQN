"""Bounded, input-only mathematical routing probes.

Exact flags establish representation facts only. Numerical probes rank searches;
they cannot accept a code, exclude a physical size, or alter the error union.
No error normalization, dense materialization, eigensolve or Pauli expansion is
requested from an input object. All costs are charged to the caller's clock.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
import numpy as np

from .unified_operators import (DiagonalOperator, IdentityOperator, SparseOperator,
    ScaledOperator, NormalizedOperator, TensorOperator, SumOperator, DenseOperator,
    PauliOperator, AdjointOperator, CompositionOperator)


FEATURE_VERSION = "qec-routing-features-1"


@dataclass(frozen=True)
class _Info:
    diagonal: bool = False
    sector_hint: bool = False
    pauli: bool = False
    sparse: bool = False
    support: int | None = None
    complete: bool = True


def _inspect(op, end, state, depth=0):
    if time.perf_counter() >= end or state[0] >= 2048 or depth >= 48:
        return _Info(complete=False)
    state[0] += 1
    if isinstance(op, IdentityOperator):
        return _Info(True, False, True, False, 0)
    if isinstance(op, PauliOperator):
        support = (op.x | op.z) if op.coefficient != 0 else 0
        diagonal = op.x == 0 or op.coefficient == 0
        return _Info(diagonal, diagonal and bool(support), True, True, support)
    if isinstance(op, DiagonalOperator):
        return _Info(True, True, False, True)
    if isinstance(op, DenseOperator):
        # Inspect existing storage only; exact equality, no tolerance/zeroing.
        if op.dimension > 512:
            return _Info()
        a = op.matrix
        diagonal = np.diag(a)
        exact = np.count_nonzero(a) == np.count_nonzero(diagonal)
        non_scalar = exact and bool(np.any(diagonal != diagonal[0]))
        return _Info(bool(exact), bool(non_scalar))
    if isinstance(op, SparseOperator):
        # CSR rows are bounded to avoid allocating a row-index vector.
        if op.dimension > 512 or op.matrix.nnz > 65536:
            return _Info(False, True, False, True)
        a, diagonal = op.matrix, True
        for row in range(op.dimension):
            if time.perf_counter() >= end:
                return _Info(False, True, False, True, complete=False)
            start, stop = a.indptr[row:row+2]
            if np.any((a.indices[start:stop] != row) & (a.data[start:stop] != 0)):
                diagonal = False
                break
        return _Info(diagonal, True, False, True)
    if isinstance(op, ScaledOperator) and op.coefficient == 0:
        return _Info(True, False, True, True, 0)
    if isinstance(op, (ScaledOperator, NormalizedOperator, AdjointOperator)):
        return _inspect(op.operator, end, state, depth+1)
    if isinstance(op, (TensorOperator, CompositionOperator)):
        left = _inspect(op.left, end, state, depth+1)
        right = _inspect(op.right, end, state, depth+1)
        support = None
        if left.support is not None and right.support is not None:
            support = ((left.support << op.right.n) | right.support
                       if isinstance(op, TensorOperator) else left.support | right.support)
        return _Info(left.diagonal and right.diagonal,
                     left.sector_hint or right.sector_hint,
                     left.pauli and right.pauli, left.sparse and right.sparse,
                     support, left.complete and right.complete)
    if isinstance(op, SumOperator):
        children = [_inspect(term, end, state, depth+1) for term in op.terms[:256]]
        complete = len(children) == len(op.terms) and all(c.complete for c in children)
        support = 0 if complete and all(c.support is not None for c in children) else None
        if support is not None:
            for child in children:
                support |= child.support
        return _Info(complete and all(c.diagonal for c in children),
                     any(c.sector_hint for c in children),
                     complete and all(c.pauli for c in children),
                     complete and all(c.sparse for c in children), support, complete)
    return _Info()


def _operators(errors):
    return tuple(getattr(errors, "operators", errors))


def structural_features(errors, *, deadline=None, max_seconds=.05):
    """Backward-compatible exact flags, now independent of common storage forms.

``explicit_diagonal_or_sparse`` means a cheap coordinate-sector hint, not a
claim of a correctable sector. A scalar identity alone supplies no such hint.
    """
    started = time.perf_counter()
    end = min(started+max(0., float(max_seconds)), float("inf") if deadline is None else deadline)
    ops = _operators(errors)
    state, flags = [0], []
    for op in ops:
        if time.perf_counter() >= end:
            break
        flags.append(_inspect(op, end, state))
    complete = len(flags) == len(ops) and all(f.complete for f in flags)
    return dict(explicit_diagonal_union=bool(flags) and complete and all(f.diagonal for f in flags),
                explicit_diagonal_or_sparse=any(f.sector_hint for f in flags),
                operator_count=len(ops))


def _small_matrix(op, end, state, depth=0):
    """Tiny bounded probe arrays, never the object's possibly expensive apply."""
    if op.dimension > 32 or depth >= 16 or state[0] >= 64 or time.perf_counter() >= end:
        return None
    state[0] += 1
    if isinstance(op, DenseOperator):
        return op.matrix
    if isinstance(op, IdentityOperator):
        return np.eye(op.dimension, dtype=complex)
    if isinstance(op, DiagonalOperator):
        return np.diag(op.diagonal)
    if isinstance(op, PauliOperator):
        # One exact term; does not invoke an expandable representation.
        ids = np.arange(op.dimension, dtype=np.int64)
        phase = op.coefficient*(1j**((op.x & op.z).bit_count()))
        signs = np.array([(-1)**((int(i) & op.z).bit_count()) for i in ids])
        a = np.zeros((op.dimension, op.dimension), complex)
        a[ids ^ op.x, ids] = phase*signs
        return a
    if isinstance(op, (ScaledOperator, NormalizedOperator, AdjointOperator)):
        a = _small_matrix(op.operator, end, state, depth+1)
        if a is None:
            return None
        if isinstance(op, AdjointOperator):
            return a.conj().T
        return a*op.coefficient if isinstance(op, ScaledOperator) else a/op.scale
    if isinstance(op, (TensorOperator, CompositionOperator)):
        a = _small_matrix(op.left, end, state, depth+1)
        b = _small_matrix(op.right, end, state, depth+1)
        if a is None or b is None:
            return None
        return np.kron(a, b) if isinstance(op, TensorOperator) else a@b
    if isinstance(op, SumOperator) and len(op.terms) <= 8:
        values = [_small_matrix(t, end, state, depth+1) for t in op.terms]
        if any(a is None for a in values):
            return None
        return sum(values)
    return None


def _product_obstruction(matrices, end):
    """Look for negative joint-diagonalization evidence in every sampled error.

    The v1 learned feature below deliberately keeps its training-time meaning.
    Its six Hermitian parts can omit the last sampled error. This separate
    diagnostic covers all at most ten upper-triangular products of the four
    available tiny matrices. Simultaneously unitarily diagonal products must
    be normal and commute. A measured violation changes routing priority only;
    a zero or unfinished probe does not establish the constructor's hypothesis.
    """
    result = dict(product_obstruction_available=0., product_obstruction_defect=0.,
                  product_obstruction_complete=False, product_obstruction_checks=0,
                  product_obstruction_operators=len(matrices))
    products = []
    for i, a in enumerate(matrices):
        for b in matrices[i:]:
            if time.perf_counter() >= end:
                return result
            products.append(a.conj().T@b)
    maximum, checks = 0., 0
    for i, a in enumerate(products):
        if time.perf_counter() >= end:
            break
        maximum = max(maximum, float(np.linalg.norm(a.conj().T@a-a@a.conj().T, "fro")))
        checks += 1
        for b in products[i+1:]:
            if time.perf_counter() >= end:
                break
            maximum = max(maximum, float(np.linalg.norm(a@b-b@a, "fro")))
            checks += 1
        else:
            continue
        break
    else:
        result["product_obstruction_complete"] = bool(products)
    result.update(product_obstruction_available=float(checks > 0),
                  product_obstruction_defect=maximum, product_obstruction_checks=checks)
    return result


def extract_routing_features(errors, *, K, added=0, old_code=None,
                             memory_bytes=512*1024**2, deadline=None, max_seconds=.05):
    """Return a flat, allowlisted feature record with a cooperative <=50ms cap.

Only tiny numerical probes (D<=32, at most four operators) are allowed. Missing
or unfinished probes are represented by availability flags, never zero defects.
No benchmark labels, code witnesses, specifications or metadata are consumed.
    """
    started = time.perf_counter()
    allowance = min(.05, max(0., float(max_seconds)))
    end = min(started+allowance, float("inf") if deadline is None else deadline)
    ops = _operators(errors)
    d = int(ops[0].dimension) if ops else 1
    n = max(1, d.bit_length()-1)
    state, flags = [0], []
    for op in ops:
        if time.perf_counter() >= end:
            break
        flags.append(_inspect(op, end, state))
    complete = len(flags) == len(ops) and all(f.complete for f in flags)
    denominator = max(1, len(ops))
    known_support = [f.support.bit_count()/n for f in flags if f.support is not None]
    # Encoder type/size are mathematical representation facts, never its name.
    compact = type(old_code).__name__ == "CliffordEncoder"
    features = dict(feature_version=FEATURE_VERSION, dimension=d, logical_dimension=int(K),
        added_qubits=int(added), operator_count=len(ops), log_dimension=math.log2(d),
        log_logical_dimension=math.log1p(int(K)), log_operator_count=math.log1p(len(ops)),
        logical_fraction=float(K)/d, explicit_diagonal_union=bool(flags) and complete and all(f.diagonal for f in flags),
        explicit_diagonal_or_sparse=any(f.sector_hint for f in flags),
        diagonal_fraction=sum(f.diagonal for f in flags)/denominator,
        pauli_fraction=sum(f.pauli for f in flags)/denominator,
        sparse_fraction=sum(f.sparse for f in flags)/denominator,
        support_known_fraction=len(known_support)/denominator,
        mean_support_fraction=float(np.mean(known_support)) if known_support else 1.,
        max_support_fraction=max(known_support, default=1.),
        compact_clifford=float(compact), one_flag=float(added == 1),
        feature_complete=bool(complete), operator_probes=len(flags),
        product_probe_available=0., product_commutation_defect=0.,
        product_obstruction_available=0., product_obstruction_defect=0.,
        product_obstruction_complete=False, product_obstruction_checks=0,
        product_obstruction_operators=0,
        normal_probe_available=0., normal_fraction=0.,
        diagonal_block_available=0., largest_diagonal_block_fraction=0.)
    # Repeated diagonal values are a sector hint, not a QEC hypothesis check.
    if d <= 512 and 64*d <= memory_bytes:
        for op, flag in zip(ops, flags):
            if time.perf_counter() >= end:
                break
            values = (op.diagonal if isinstance(op, DiagonalOperator) else
                      np.diag(op.matrix) if isinstance(op, DenseOperator) and flag.diagonal else None)
            if values is not None and len(values):
                _, counts = np.unique(values, return_counts=True)
                valid = counts[(counts >= K) & (counts < d)]
                features["diagonal_block_available"] = 1.
                features["largest_diagonal_block_fraction"] = max(features["largest_diagonal_block_fraction"],
                    float(max(valid, default=0))/d)
    if d <= 32 and 16*24*d*d <= memory_bytes and time.perf_counter() < end:
        matrices = []
        # Spread probes across the union: its prefix is usually the old errors,
        # so a first-four rule can miss every newly introduced constraint.
        probe_indices = sorted(set(np.linspace(0, len(ops)-1, min(4, len(ops)), dtype=int))) if ops else []
        for index in probe_indices:
            op = ops[index]
            if time.perf_counter() >= end:
                break
            a = _small_matrix(op, end, [0])
            if a is None or not np.isfinite(a).all():
                continue
            scale = float(np.max(np.abs(a), initial=0.))
            if scale > 0:
                a = a/scale
                a = a/max(float(np.linalg.norm(a, "fro")), 1e-300)
            matrices.append(a)
        normal, products = [], []
        for a in matrices:
            if time.perf_counter() >= end:
                break
            normal.append(float(np.linalg.norm(a.conj().T@a-a@a.conj().T, "fro")) <= 1e-10)
        if normal:
            features.update(normal_probe_available=1., normal_fraction=float(np.mean(normal)))
        for i, a in enumerate(matrices):
            for b in matrices[i:]:
                if time.perf_counter() >= end or len(products) >= 6:
                    break
                p = a.conj().T@b
                products.extend(((p+p.conj().T)/2, (p-p.conj().T)/(2j)))
        defects = []
        for i, a in enumerate(products[:6]):
            for b in products[i+1:6]:
                if time.perf_counter() >= end:
                    break
                defects.append(float(np.linalg.norm(a@b-b@a, "fro")))
        if defects:
            features.update(product_probe_available=1., product_commutation_defect=max(defects))
        # Release the legacy six-part probe before the broader diagnostic. At
        # most ten products and four input matrices are retained by that probe.
        products.clear()
        features.update(_product_obstruction(matrices, end))
    features["feature_seconds"] = time.perf_counter()-started
    features["feature_deadline_met"] = time.perf_counter() <= end
    features["feature_scope"] = "input-only bounded ranking probes; complete physical verification remains mandatory"
    return features
