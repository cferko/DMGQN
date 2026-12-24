"""Independent full physical ordered-pair acceptance for dense encoders.

The optimizer's compressed products or candidate subspace never enter this
checker. It evaluates E_a V and E_b V before compression, including leakage.
Normalized and raw defects are returned separately. Numerical success is not
an exact certificate. Huge implicit encoders require their proved contraction.
"""
from __future__ import annotations

import math
import time
import numpy as np

from .unified_operators import as_operator, guard_memory, DEFAULT_MEMORY
from .unified_types import DenseEncoder, ErrorSet, Tolerances


def _raw_defect(value, a, b):
    if value == 0 or a == 0 or b == 0:
        return 0.0, None
    log_value = math.log(value) + math.log(a) + math.log(b)
    if log_value > math.log(np.finfo(float).max):
        return float("inf"), log_value
    # Underflow does not affect normalized acceptance. Keep logarithmic record.
    return math.exp(log_value), log_value


def verify_encoder(encoder, errors, *, old_count=None, tolerance=Tolerances(),
                   memory_bytes=DEFAULT_MEMORY, deadline=None, reject_early=False):
    """Check physical pairs with cooperative cancellation and optional rejection.

    A completed successful result always includes every original ordered pair.
    Early rejection is a sufficient failure witness, never a successful partial
    check. Deadline checks surround actions, normalization, and pair operations;
    an individual BLAS call remains non-preemptible.
    """
    start = time.perf_counter()
    deadline = float("inf") if deadline is None else float(deadline)
    if np.isnan(deadline):
        raise ValueError("verification deadline must not be NaN")
    v = encoder.matrix if isinstance(encoder, DenseEncoder) else np.asarray(encoder, dtype=complex)
    if v.ndim != 2 or not 1 <= v.shape[1] <= v.shape[0] or not np.isfinite(v).all():
        raise ValueError("encoder must be a finite (D,K) array, 0<K<=D")
    D, K = v.shape
    ops = errors.operators if isinstance(errors, ErrorSet) else tuple(as_operator(e) for e in errors)
    M = len(ops)
    if not M:
        raise ValueError("authoritative error union must be nonempty; identity is never added silently")
    if any(op.dimension != D for op in ops):
        raise ValueError("error and encoder dimensions disagree")
    if old_count is not None and not 0 <= old_count <= M:
        raise ValueError("old_count is outside the supplied error list")
    if not isinstance(tolerance, Tolerances):
        raise ValueError("tolerance must be a Tolerances object")
    storage = sum(op.storage_bytes for op in ops)
    base = 3 * storage + 6 * v.nbytes + 8 * 16 * K * K
    norms, normalized = [], []
    cache_bytes, cached = 0, False
    orthogonality = float("inf")
    normalized_max = raw_max = squared = 0.0
    worst = worst_raw = [0, 0]
    raw_log_max = None
    checked_pairs = 0
    groups = {"old": 0.0, "new": 0.0, "mixed": 0.0}
    raw_groups = dict(groups)

    def report(status, reason=None):
        complete = status != "incomplete" and checked_pairs == M*M
        success = (complete and normalized_max <= tolerance.kl
                   and orthogonality <= tolerance.isometry)
        incomplete = status == "incomplete"
        maximum = float("inf") if incomplete else normalized_max
        elapsed = time.perf_counter()-start
        return {
            "success": bool(success), "complete": complete, "status": status,
            "reason": reason, "normalized_max": maximum,
            "observed_normalized_max": normalized_max,
            "raw_max": float("inf") if incomplete else raw_max,
            "full_residual": maximum, "residual": maximum,
            "raw_full_residual": float("inf") if incomplete else raw_max,
            "orthogonality": orthogonality,
            "old_residual": groups["old"] if old_count is not None else None,
            "new_residual": groups["new"] if old_count is not None else None,
            "cross_residual": groups["mixed"] if old_count is not None else None,
            "mixed_residual": groups["mixed"] if old_count is not None else None,
            "normalized_group_maxima": groups if old_count is not None else None,
            "raw_group_maxima": raw_groups if old_count is not None else None,
            "raw_log_max": raw_log_max,
            "raw_scaling_note": "raw defect = normalized defect times both spectral norms; logarithm retained for overflow/underflow",
            "worst_pair": worst, "worst_raw_pair": worst_raw,
            "ordered_pairs_checked": checked_pairs, "ordered_pairs_required": M*M,
            "error_count": M,
            "zero_error_count": sum(s == 0 for s in norms) if len(norms) == M else None,
            "spectral_scales": norms,
            "loss": squared/(K*M*M) if complete else float("inf"),
            "observed_loss_lower_bound": squared/(K*M*M),
            "objective_version": "original-ordered-pair-spectral-normalized-v1",
            "tol": tolerance.kl, "orthogonality_tol": tolerance.isometry,
            "residual_kind": "computed_spectral_norm" if complete else "partial_check",
            "cached_error_images": cached,
            "estimated_peak_bytes": base + (cache_bytes if cached else 0),
            "elapsed_seconds": elapsed,
            "deadline_overrun_seconds": max(0.0, start+elapsed-deadline),
            "scope": ("all original physical ordered pairs, including leakage and mixed old/new terms"
                      if complete else "partial original-pair check; no acceptance is permitted"),
            "certification": "numerical_only" if complete else "not_completed",
        }

    def expired():
        return time.perf_counter() >= deadline

    if expired():
        return report("incomplete", "deadline before verification")
    guard_memory(base, memory_bytes, "independent streaming full-pair checker")
    identity = np.eye(K, dtype=complex)
    orthogonality = float(np.linalg.norm(v.conj().T @ v - identity, 2))
    if not np.isfinite(orthogonality):
        raise ValueError("nonfinite encoder orthogonality")
    if expired():
        return report("incomplete", "deadline during orthogonality check")
    if reject_early and orthogonality > tolerance.isometry:
        return report("rejected", "isometry failure")
    for op in ops:
        if expired():
            return report("incomplete", "deadline during spectral normalization")
        resident = (sum(item.storage_bytes for item in ops)-op.storage_bytes
                    + sum(item.storage_bytes for item in normalized)
                    + 6*v.nbytes + 8*16*K*K)
        available = max(0, memory_bytes-resident)
        value = op.norm(memory_bytes=available)
        if not np.isfinite(value) or value < 0:
            raise ValueError("spectral normalization scales must be finite and nonnegative")
        norms.append(value)
        if expired():
            return report("incomplete", "deadline during spectral normalization")
        normalized.append(op.normalized(memory_bytes=available))
    # Canonicalization may retain additional bounded arrays. Recompute storage
    # after preparation before deciding whether error images can coexist.
    storage = sum(op.storage_bytes for op in ops)
    base = 3*storage + 6*v.nbytes + 8*16*K*K
    guard_memory(base, memory_bytes, "prepared independent full-pair checker")
    cache_bytes = M*v.nbytes
    cached = base+cache_bytes <= memory_bytes
    images = [] if cached else None
    if cached:
        for op in normalized:
            if expired():
                return report("incomplete", "deadline during physical error actions")
            images.append(op.apply(v))
    for i in range(M):
        if expired():
            return report("incomplete", "deadline during original-pair verification")
        yi = images[i] if cached else normalized[i].apply(v)
        for j in range(M):
            if expired():
                return report("incomplete", "deadline during original-pair verification")
            yj = images[j] if cached else normalized[j].apply(v)
            compressed = yi.conj().T @ yj
            defect = compressed - (np.trace(compressed)/K)*identity
            residual = float(np.linalg.norm(defect, 2))
            if not np.isfinite(residual):
                raise ValueError("nonfinite physical compression in final verification")
            squared += float(np.vdot(defect, defect).real)
            raw, log_raw = _raw_defect(residual, norms[i], norms[j])
            checked_pairs += 1
            if residual > normalized_max:
                normalized_max, worst = residual, [i, j]
            if raw > raw_max:
                raw_max, worst_raw = raw, [i, j]
            if log_raw is not None and (raw_log_max is None or log_raw > raw_log_max):
                raw_log_max = log_raw
            if old_count is not None:
                group = ("old" if i < old_count and j < old_count else
                         "new" if i >= old_count and j >= old_count else "mixed")
                groups[group] = max(groups[group], residual)
                raw_groups[group] = max(raw_groups[group], raw)
            if expired():
                return report("incomplete", "deadline during original-pair verification")
            if reject_early and residual > tolerance.kl:
                return report("rejected", "original pair exceeds tolerance")
    status = ("verified" if normalized_max <= tolerance.kl
              and orthogonality <= tolerance.isometry else "rejected")
    return report(status)


verify = verify_encoder
