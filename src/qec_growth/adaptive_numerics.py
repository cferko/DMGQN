"""Resource and measured-progress decisions for the conditioned search stage.

Rules use physical dimensions, actual conditioned rank, available storage and
native solve diagnostics. No target name, saved endpoint or catalogue identity
is an input. Decisions propose work; the common physical verifier accepts codes.
"""
from __future__ import annotations

import time
import numpy as np


def reflection_memory_estimate(d, k, m):
    """Bound dense input/normalization, error-image Grams and an eight-image pool."""
    return int(16*((4*m+12)*d*d + 12*m*d*k + 14*m*m*k*k + 64*d*k + 64*k*k))


def reflection_eligible(d, k, m, added, convention):
    return bool(added >= 1 and convention == "msb" and 1 < k <= 4
                and d <= 256 and m <= 64)


def choose_backend(requested, workspace, memory_bytes, *, memory_fallback=False):
    """Prefer reliable dense polishing; use lower-memory routes when necessary."""
    if requested not in ("adaptive", "dense", "matrix_free", "first_order"):
        raise ValueError("unknown conditioned backend")
    fits = {name: int(size) <= memory_bytes for name, size in workspace.items()}
    if requested == "adaptive":
        selected = next((name for name in ("dense", "matrix_free", "first_order") if fits[name]), None)
        reason = ("dense_workspace_fits" if selected == "dense" else
                  "dense_workspace_excluded_use_iterative_polish" if selected == "matrix_free" else
                  "polishing_workspaces_excluded_use_first_order" if selected == "first_order" else
                  "no_conditioned_workspace_fits")
    else:
        selected = requested if fits[requested] else (
            "first_order" if memory_fallback and fits["first_order"] else None)
        reason = "explicit_backend" if selected == requested else (
            "explicit_memory_fallback" if selected is not None else "requested_workspace_excluded")
    return selected, dict(stage="backend_admission", requested=requested,
        selected=selected, reason=reason, memory_bytes=int(memory_bytes),
        workspace_bytes={key:int(value) for key,value in workspace.items()}, fits=fits)


def _iterative_stalled(result):
    """Evidence for trying first-order at the next independent start."""
    if result.get("success"):
        return False, "native_candidate_requires_physical_verification"
    meta = result.get("metadata", {})
    polish = meta.get("polish") or {}
    detail = polish.get("metadata", {})
    reports = detail.get("linear_reports", ())
    if any(row.get("cg_info", 0) != 0 or row.get("linear_relative_residual", 0.) > 1e-3
           for row in reports):
        return True, "iterative_linear_solve_stalled"
    termination = str(detail.get("termination", "")).lower()
    if any(word in termination for word in ("limit", "failed", "stationary")):
        return True, "iterative_polish_without_verified_progress"
    return False, "no_iterative_stall_evidence"


def solve_starts(problem, *, operators, compiled, selected_backend, adaptive,
                 starts, max_iterations, deadline, rng_seed, tolerance,
                 initial_candidate=None, first_order_fits=True):
    """Bounded starts with an optional proposal, preserving original-seed fallback.

    The .20/.65 draws are generated before replacement. Backend switches use a
    remaining start and remaining time/work; no hidden third restart is added.
    All native outputs remain candidates for the adapter's physical verifier.
    """
    from .conditioned_numerics.core import perturb_encoder
    from .conditioned_numerics.hybrid import optimize

    started = time.perf_counter()
    rng = np.random.default_rng(int(rng_seed))
    initials = [perturb_encoder(problem.seed, strength, rng)
                for strength in (.20, .65)[:int(starts)]]
    if initial_candidate is not None:
        initials[0] = np.asarray(initial_candidate, complex)
    attempts, decisions = [], []
    iterations = evaluations = 0
    best = selected_index = None
    current_backend = selected_backend
    for index, initial in enumerate(initials):
        now = time.perf_counter()
        remaining_work = int(max_iterations)-iterations
        if now >= deadline or remaining_work <= 0:
            break
        left = len(initials)-index
        allowance = remaining_work//left
        if allowance <= 0:
            break
        grant = max(0., deadline-now)/left
        result = optimize(problem, initial, maxiter=allowance, tol=tolerance,
            operators=operators, evaluation_kernel=compiled,
            time_limit_seconds=grant, polish=current_backend != "first_order",
            polish_trigger=1e-6,
            polish_backend="matrix_free" if current_backend == "matrix_free" else "dense")
        used = int(result.get("iterations", 0))
        iterations += used
        evaluations += int(result.get("evaluations", 0))
        attempts.append(dict(backend=current_backend, allocated_iterations=allowance,
            allocated_seconds=grant,
            initialization="screened_reflection" if index == 0 and initial_candidate is not None
                else "original_seed_perturbation",
            **{key:value for key,value in result.items() if key != "encoder"}))
        if best is None or result["residual"] < best["residual"]:
            best, selected_index = result, index
        if used > allowance or iterations > max_iterations:
            decisions.append(dict(stage="attempt_stop", reason="native_work_overrun", attempt=index))
            break
        if result.get("success"):
            break
        if adaptive and current_backend == "matrix_free" and first_order_fits:
            stalled, reason = _iterative_stalled(result)
            if stalled and index+1 < len(initials):
                decisions.append(dict(stage="backend_progress", attempt=index,
                    previous="matrix_free", selected="first_order", reason=reason,
                    remaining_iterations=max(0,int(max_iterations)-iterations)))
                current_backend = "first_order"
    if best is None:
        best = dict(encoder=np.asarray(problem.seed, complex).copy(), success=False,
                    residual=float("inf"), loss=float("inf"), metadata={})
    answer = dict(best)
    answer.update(iterations=iterations, evaluations=evaluations,
        seconds=time.perf_counter()-started,
        metadata=dict(method="bounded_adaptive_starts", attempts=attempts,
            selected_attempt=selected_index,
            selected_attempt_metadata=best.get("metadata", {}),
            backend_decisions=decisions, last_backend=current_backend,
            work_grant_overrun=any(row.get("reason") == "native_work_overrun" for row in decisions),
            selected_backend=(attempts[selected_index]["backend"] if selected_index is not None
                              else selected_backend),
            fallback="second original-seed .65 perturbation",
            work_accounting="sum_of_all_attempts"))
    return answer


__all__ = ["reflection_memory_estimate", "reflection_eligible", "choose_backend", "solve_starts"]
