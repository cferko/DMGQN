"""Bounded joint scalar-compression proposals for a prescribed error list.

The complete products E_a^* E_b must be simultaneously diagonal in a numerically
validated basis. Disjoint convex combinations of their joint spectral points
then give orthogonal codewords with equal diagonal moments. This is a sufficient
construction, not a complete search or an acceptance checker.
"""
from __future__ import annotations

from functools import partial
import time
import numpy as np
from scipy.optimize import linprog

from .unified_operators import as_operator, UnsupportedRepresentation
from .preparation_cache import prepare


def _check_deadline(deadline):
    if time.perf_counter() >= deadline:
        raise TimeoutError("constructor deadline")


def _source(errors, K):
    ops = tuple(as_operator(e) for e in getattr(errors, "operators", errors))
    if not ops or len({e.dimension for e in ops}) != 1:
        raise ValueError("construction requires a nonempty equal-dimension error list")
    d = ops[0].dimension
    if not isinstance(K, (int, np.integer)) or not 1 <= K <= d:
        raise ValueError("logical dimension must be an integer between one and D")
    return ops, d, int(K)


def _materialize_normalized(ops, d, memory_bytes, deadline, *, errors=None, K=None,
                           accounting=None, workspace_bytes=0):
    """Materialize only after the caller's simultaneous-allocation guard."""
    def build():
        matrices = []
        identity = np.eye(d, dtype=complex)
        for op in ops:
            _check_deadline(deadline)
            a = op.normalized(memory_bytes=memory_bytes).apply(identity)
            if not np.isfinite(a).all():
                raise UnsupportedRepresentation("nonfinite normalized operator action")
            matrices.append(a)
        return matrices
    if K is None:
        return build()
    return prepare(ops if errors is None else errors, K, "normalized_physical_matrices",
        build, parameters={"dtype":"complex128", "normalization":"individual_exact_spectral_v1"},
        deadline=deadline, memory_bytes=memory_bytes, workspace_bytes=workspace_bytes,
        accounting=accounting, operators=ops)


def _proposal_defect(matrices, candidate, deadline):
    """Full physical products used only to validate a proposal hypothesis."""
    k = candidate.shape[1]
    images = [a @ candidate for a in matrices]
    eye = np.eye(k)
    maximum = float(np.linalg.norm(candidate.conj().T @ candidate-eye, 2))
    for a, yi in enumerate(images):
        for yj in images[a:]:
            _check_deadline(deadline)
            block = yi.conj().T @ yj
            block -= np.trace(block)/k*eye
            maximum = max(maximum, float(np.linalg.norm(block, 2)))
    return maximum


def _partitions(d, k, rng, count):
    """Deterministic broad-spectrum splits followed by bounded random splits."""
    natural = np.arange(d)
    extremes = np.array([j for pair in zip(natural, natural[::-1]) for j in pair])
    # Retain each coordinate once, including the center of an odd-sized list.
    extremes = np.array(list(dict.fromkeys(extremes.tolist())))
    orders = [natural, extremes]
    seen = set()
    for attempt in range(count):
        order = orders[attempt] if attempt < len(orders) else rng.permutation(d)
        groups = tuple(tuple(sorted(g.tolist())) for g in np.array_split(order, k))
        key = tuple(sorted(groups))
        if key not in seen:
            seen.add(key)
            yield groups


def _finish_proposal(started, deadline, candidates, decisions, accounting, status, reason):
    accounting["seconds"] = time.perf_counter()-started
    accounting["deadline_overrun_seconds"] = max(0., time.perf_counter()-deadline)
    return dict(status=status, reason=reason, candidates=candidates, decisions=decisions, accounting=accounting)


def propose_compression(errors, K, *, rng=None, deadline=float("inf"),
                        memory_bytes=2**30, max_candidates=2,
                        max_dimension=128, max_partitions=24,
                        hypothesis_tolerance=1e-10):
    """Propose dense isometries by joint-product moment balancing.

    Inputs are the authoritative full error union. Coherent sums stay intact.
    Numerical diagonalization and rank reduction affect proposals only; every
    returned candidate still needs independent original-pair verification.
    Deadlines are cooperative around LAPACK/HiGHS calls.
    """
    started = time.perf_counter()
    candidates, decisions = [], []
    accounting = {"estimated_peak_bytes": 0, "partitions_tested": 0,
                  "products_checked": 0, "seconds": 0.0}

    finish = partial(_finish_proposal, started, deadline, candidates, decisions, accounting)

    ops, d, k = _source(errors, K)
    m = len(ops)
    if max_candidates <= 0 or max_partitions <= 0:
        return finish("skipped", "zero proposal allowance")
    if d > max_dimension:
        return finish("ineligible", "joint diagonalization dimension guard")
    # Error copies, products, eigenvectors, complete moment rows and LP work.
    # This bounds numerical arrays, not the process RSS or opaque solver state.
    peak = sum(o.storage_bytes for o in ops) + 16*((4*m+16)*d*d + 8*d*k)
    peak += 8*(4*m*m*d + 8*k*d*d + 8*d*d)
    accounting["estimated_peak_bytes"] = int(peak)
    if peak > memory_bytes:
        return finish("ineligible", "joint compression workspace exceeds memory")
    rng = np.random.default_rng(0) if rng is None else rng
    try:
        _check_deadline(deadline)
        matrices = _materialize_normalized(ops, d, memory_bytes, deadline,
            errors=errors, K=k, accounting=accounting, workspace_bytes=peak)
        # Generic Hermitian combination of all original products. If they
        # commute, this resolves their joint basis except accidental degeneracy.
        probe = np.zeros((d, d), complex)
        for i, a in enumerate(matrices):
            for b in matrices[i:]:
                _check_deadline(deadline)
                product = a.conj().T @ b
                probe += rng.normal()*(product+product.conj().T)/2
                probe += rng.normal()*(product-product.conj().T)/(2j)
        _check_deadline(deadline)
        _, basis = np.linalg.eigh(probe)
        _check_deadline(deadline)
        # Images preserve the original physical products, not projected errors.
        images = [a @ basis for a in matrices]
        rows = []
        worst_off_diagonal = 0.
        for i, yi in enumerate(images):
            for yj in images[i:]:
                _check_deadline(deadline)
                product = yi.conj().T @ yj
                diagonal = np.diag(product).copy()
                product.flat[::d+1] = 0
                off = float(np.linalg.norm(product, "fro"))
                worst_off_diagonal = max(worst_off_diagonal, off)
                accounting["products_checked"] += 1
                if off > hypothesis_tolerance:
                    return finish("ineligible", "complete product union is not jointly diagonal in probe basis")
                rows.extend((diagonal.real, diagonal.imag))
        moments = np.asarray(rows)
        moments -= moments.mean(axis=1, keepdims=True)
        _check_deadline(deadline)
        # A dependent-moment reduction makes the LP smaller, but is NOT a
        # replacement target. Every full moment and physical pair is rechecked.
        _, singular, vh = np.linalg.svd(moments, full_matrices=False)
        cutoff = hypothesis_tolerance*max(1., float(singular[0]) if len(singular) else 0.)
        rank = int(np.count_nonzero(singular > cutoff))
        reduced = vh[:rank]
        decisions.append(dict(action="joint_product_moments", dimension=d,
            original_errors=m, moment_rank=rank,
            worst_off_diagonal=worst_off_diagonal,
            hypothesis_tolerance=hypothesis_tolerance))
        for groups in _partitions(d, k, rng, int(max_partitions)):
            _check_deadline(deadline)
            aeq = np.zeros((k+(k-1)*rank, d))
            rhs = np.r_[np.ones(k), np.zeros((k-1)*rank)]
            for logical, indices in enumerate(groups):
                aeq[logical, list(indices)] = 1
                if logical:
                    sl = slice(k+(logical-1)*rank, k+logical*rank)
                    aeq[sl, list(indices)] = reduced[:, list(indices)]
                    aeq[sl, list(groups[0])] = -reduced[:, list(groups[0])]
            accounting["partitions_tested"] += 1
            options = dict(primal_feasibility_tolerance=1e-9,
                           dual_feasibility_tolerance=1e-9)
            if np.isfinite(deadline):
                options["time_limit"] = max(1e-6, deadline-time.perf_counter())
            solved = linprog(np.zeros(d), A_eq=aeq, b_eq=rhs,
                             bounds=(0., None), method="highs", options=options)
            _check_deadline(deadline)
            if not solved.success:
                continue
            weights = np.maximum(solved.x, 0.)
            active = np.zeros((d, k), complex)
            full_moments = []
            for logical, indices in enumerate(groups):
                indices = list(indices)
                total = float(weights[indices].sum())
                if total <= 0:
                    break
                w = weights[indices]/total
                active[indices, logical] = np.sqrt(w)
                full_moments.append(moments[:, indices] @ w)
            if len(full_moments) != k:
                continue
            full_moment_defect = float(np.max(np.abs(np.asarray(full_moments)-full_moments[0]), initial=0.))
            if full_moment_defect > 1e-8:
                continue
            candidate = basis @ active
            defect = _proposal_defect(matrices, candidate, deadline)
            if defect > 1e-8:
                continue
            provenance = dict(kind="joint_scalar_compression", moment_rank=rank,
                disjoint_support_sizes=[len(g) for g in groups],
                full_moment_defect=full_moment_defect,
                proposal_pair_defect=defect,
                acceptance="requires independent complete original-pair verification")
            candidates.append((candidate, provenance))
            if len(candidates) >= max_candidates:
                break
        return finish("proposed" if candidates else "unresolved", "bounded convex moment search completed")
    except TimeoutError:
        return finish("proposed" if candidates else "deadline", "constructor deadline")
    except (MemoryError, UnsupportedRepresentation) as exc:
        return finish("ineligible", str(exc))


__all__ = ["propose_compression"]
