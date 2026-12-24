"""Bounded rotated protected-factor proposals from the actual noise commutant.

The commutant of the supplied operators and their adjoints provides reducing
blocks. Polar intertwiners align equivalent blocks to construct logical columns.
This sufficient structure is stronger than general finite-list QEC; its absence
is only an unsuccessful proposal, never an impossibility certificate.
"""
from __future__ import annotations

from functools import partial
import time
import numpy as np
from scipy.linalg import eigh

from .unified_operators import UnsupportedRepresentation
from .preparation_cache import prepare
from .compression_constructor import (
    _check_deadline, _source, _materialize_normalized, _proposal_defect, _finish_proposal,
)


def _hermitian_commutant(null_vectors, d, rng):
    coefficients = rng.normal(size=null_vectors.shape[1]) + 1j*rng.normal(size=null_vectors.shape[1])
    c = (null_vectors @ coefficients).reshape((d, d), order="F")
    return (c+c.conj().T)/2


def _commutant_eigensystem(matrices, d, hypothesis_tolerance, deadline):
    """Deterministic completed preparation; no random candidate generation."""
    identity = np.eye(d)
    laplacian = np.zeros((d*d, d*d), complex)
    for a in matrices:
        for h in ((a+a.conj().T)/2, (a-a.conj().T)/(2j)):
            _check_deadline(deadline)
            h2 = h @ h
            laplacian += np.kron(identity, h2) + np.kron(h2.T, identity) - 2*np.kron(h.T, h)
    scale = max(1., float(np.linalg.norm(laplacian, np.inf)))
    cutoff = hypothesis_tolerance*scale
    _check_deadline(deadline)
    eigenvalues, null_vectors = eigh(laplacian,
        subset_by_value=(-cutoff, cutoff), driver="evr", check_finite=False)
    _check_deadline(deadline)
    return eigenvalues, null_vectors


def propose_symmetry(errors, K, *, rng=None, deadline=float("inf"),
                     memory_bytes=2**30, max_candidates=2,
                     max_dimension=32, hypothesis_tolerance=1e-9):
    """Find a small rotated protected logical factor without family labels.

    Returns dense candidate/provenance pairs. Full original-pair acceptance is
    external. Numerical commutant/nullspace thresholds are proposal heuristics,
    and every returned candidate's physical product compressions are inspected.
    """
    started = time.perf_counter()
    candidates, decisions = [], []
    accounting = {"estimated_peak_bytes": 0, "commutant_dimension": None,
                  "intertwiners_tested": 0, "seconds": 0.}

    finish = partial(_finish_proposal, started, deadline, candidates, decisions, accounting)

    ops, d, k = _source(errors, K)
    if max_candidates <= 0:
        return finish("skipped", "zero proposal allowance")
    if d > max_dimension:
        return finish("ineligible", "commutant dimension guard")
    # Hermitian superoperator, eigenvectors, eigenwork and retained matrices.
    peak = sum(o.storage_bytes for o in ops) + 16*(10*d**4 + (4*len(ops)+24)*d*d + 8*d*k)
    accounting["estimated_peak_bytes"] = int(peak)
    if peak > memory_bytes:
        return finish("ineligible", "commutant workspace exceeds memory")
    rng = np.random.default_rng(0) if rng is None else rng
    try:
        _check_deadline(deadline)
        matrices = _materialize_normalized(ops, d, memory_bytes, deadline,
            errors=errors, K=k, accounting=accounting, workspace_bytes=peak)
        eigenvalues, null_vectors = prepare(errors, k, "commutant_eigensystem",
            lambda: _commutant_eigensystem(matrices, d, hypothesis_tolerance, deadline),
            parameters={"hypothesis_tolerance":float(hypothesis_tolerance),
                        "dtype":"complex128", "laplacian":"hermitian_error_and_adjoint_v1",
                        "eigh_driver":"evr"},
            deadline=deadline, memory_bytes=memory_bytes, workspace_bytes=peak,
            accounting=accounting, operators=ops)
        nullity = len(eigenvalues)
        accounting["commutant_dimension"] = nullity
        if nullity < k*k:
            return finish("ineligible", "no sufficiently large protected factor detected")
        for draw in range(3):
            _check_deadline(deadline)
            c1 = _hermitian_commutant(null_vectors, d, rng)
            c2 = _hermitian_commutant(null_vectors, d, rng)
            commutator_defect = max((float(np.linalg.norm(c @ a-a @ c, "fro"))
                                    for c in (c1, c2) for a in matrices), default=0.)
            if commutator_defect > hypothesis_tolerance*max(1.,np.linalg.norm(c1),np.linalg.norm(c2))*10:
                continue
            values, basis = np.linalg.eigh(c1)
            gap = hypothesis_tolerance*max(1., float(np.max(np.abs(values), initial=0.)))*10
            groups = np.split(np.arange(d), np.flatnonzero(np.diff(values) > gap)+1)
            blocks = [basis[:, indices] for indices in groups]
            decisions.append(dict(action="commutant_reducing_blocks", draw=draw,
                commutant_dimension=nullity, block_dimensions=[b.shape[1] for b in blocks],
                commutator_defect=commutator_defect))
            for anchor_index, anchor in enumerate(blocks):
                _check_deadline(deadline)
                if len(blocks)-anchor_index < k:
                    break
                gauge = anchor.shape[1]
                q = rng.normal(size=gauge)+1j*rng.normal(size=gauge)
                q /= np.linalg.norm(q)
                columns = [anchor @ q]
                chosen = [anchor_index]
                for target_index in range(anchor_index+1, len(blocks)):
                    if len(columns) == k:
                        break
                    _check_deadline(deadline)
                    target = blocks[target_index]
                    if target.shape[1] != gauge:
                        continue
                    transfer = target.conj().T @ c2 @ anchor
                    accounting["intertwiners_tested"] += 1
                    u, singular, vh = np.linalg.svd(transfer, full_matrices=False)
                    if not len(singular) or singular[-1] <= hypothesis_tolerance*max(1.,singular[0]):
                        continue
                    polar = u @ vh
                    # Validate the equivalent restricted representations for
                    # every actual error; adjoints follow from unitary polar.
                    defect = 0.
                    for a in matrices:
                        lhs = target.conj().T @ a @ target @ polar
                        rhs = polar @ (anchor.conj().T @ a @ anchor)
                        defect = max(defect, float(np.linalg.norm(lhs-rhs, "fro")))
                    if defect > 1e-8:
                        continue
                    columns.append(target @ polar @ q)
                    chosen.append(target_index)
                    if len(columns) == k:
                        break
                if len(columns) != k:
                    continue
                candidate = np.column_stack(columns)
                defect = _proposal_defect(matrices, candidate, deadline)
                if defect > 1e-8:
                    continue
                candidates.append((candidate, dict(kind="rotated_protected_factor",
                    gauge_dimension=gauge, logical_dimension=k, blocks=chosen,
                    commutant_dimension=nullity, proposal_pair_defect=defect,
                    acceptance="requires independent complete original-pair verification")))
                if len(candidates) >= max_candidates:
                    return finish("proposed", "equivalent reducing blocks aligned")
        return finish("proposed" if candidates else "unresolved", "bounded commutant search completed")
    except TimeoutError:
        return finish("proposed" if candidates else "deadline", "constructor deadline")
    except (MemoryError, UnsupportedRepresentation) as exc:
        return finish("ineligible", str(exc))


__all__ = ["propose_symmetry"]
