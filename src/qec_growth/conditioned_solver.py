"""Bounded production stage for conditioned L-BFGS and Grassmann LM.

The numerical kernels are kept unchanged in ``conditioned_numerics``. This
bridge adds cooperative resource boundaries and the parent's physical
acceptance rule. It consumes the already assembled physical error union and
padded old encoder; it never validates or rebuilds a second physical problem.
The conditioned residual changes numerical weighting, never accepted physics.
"""
from __future__ import annotations

import time
import numpy as np

from .unified_types import ErrorSet, Tolerances
from .adaptive_numerics import (reflection_memory_estimate, reflection_eligible,
                                choose_backend, solve_starts)


def preparation_memory_estimate(dimension, error_count, logical_dimension):
    """Conservative explicit-array bound for dense products and conditioning."""
    d, m, k = int(dimension), int(error_count), int(logical_dimension)
    rows = m * (m + 1)
    rank = min(rows, max(0, d * d - 1))
    return int(16 * (3 * m + rank + 8) * d * d
        + 8 * (3 * rows * d * d + rank * d * d + 3 * rows * rank)
        + 16 * (20 * d * k + (m + rank) * d * k))


def lm_memory_estimate(d, k, rank, errors_bytes):
    """Actual-conditioned-rank bound for the dense LM Jacobian and system."""
    variables, residuals = 2 * k * (d - k), rank * (k * k - 1)
    gram = min(variables, residuals)
    return int(3 * errors_bytes + 16 * (rank * d * d + 4 * d * d
        + 5 * rank * (k * k - 1) * (d - k) * k + 12 * d * k)
        + 8 * (3 * residuals * variables + 4 * gram * gram))


def first_order_memory_estimate(d, k, rank, errors_bytes):
    """Bound arrays retained by the dense objective and L-BFGS history.

    The 100 encoder-sized arrays include real-valued L-BFGS work/history,
    QR/retraction temporaries, candidates, and native original-pair checks.
    Like other estimates this excludes process and external BLAS overhead.
    """
    return int(3 * errors_bytes + 16 * (rank*d*d + 8*d*d + 100*d*k
        + 8*rank*d*k + 8*rank*k*k))


def matrix_free_memory_estimate(d, k, rank, errors_bytes):
    """Bound iterative LM arrays, including dense operators and logical basis."""
    iterative = int(3 * errors_bytes + 16 * (rank*d*d + 8*d*d
        + 100*d*k + 12*rank*d*k + 20*rank*k*k + 4*k**4))
    return max(iterative, first_order_memory_estimate(d, k, rank, errors_bytes))


def search_conditioned(seed, errors, *, n, old_count, deadline, memory_bytes,
                       max_iterations, max_attempts, rng_seed,
                       tolerance=Tolerances(), verify, backend="dense",
                       memory_fallback=False, proposal_mode="none", added=0,
                       convention="msb"):
    """Run native two-perturbation numerical search inside one stage grant.

    ``memory_bytes`` excludes the parent's other retained arrays. The bridge
    additionally accounts for resident physical operators. The callback is the
    parent's complete original-pair verifier, not the conditioned kernel.
    Indivisible native operations can finish late; late outputs are rejected.
    Adaptive selection prefers dense LM when its workspace fits, then iterative
    LM and first-order search under memory pressure. Bounded reflected coherent
    branches can supply a verified endpoint or replace the first start. No
    failed endpoint is retained across stages, and the conditioning cache is
    cleared before and after each call, so preparation is always charged.
    """
    started = time.perf_counter()
    answer = dict(status="unresolved_budget", encoder=None, verification=None,
                  iterations=0, refinement_attempts=0, estimated_peak_bytes=0,
                  attempts=[], configured_restarts=2, requested_backend=backend,
                  selected_backend=backend, backend_decisions=[])
    if backend not in ("adaptive", "dense", "matrix_free", "first_order"):
        raise ValueError("backend must be adaptive, dense, matrix_free, or first_order")
    if proposal_mode not in ("none", "reflections"):
        raise ValueError("proposal_mode must be none or reflections")
    if not isinstance(added, (int, np.integer)) or added < 0 or convention not in ("msb", "lsb"):
        raise ValueError("invalid growth metadata for conditioned proposals")
    if not isinstance(memory_fallback, bool):
        raise ValueError("memory_fallback must be boolean")
    if not isinstance(errors, ErrorSet):
        raise TypeError("conditioned stage requires the assembled ErrorSet")
    seed = np.asarray(seed, dtype=complex)
    d, k = seed.shape
    if d != 1 << int(n) or errors.dimension != d or not 1 <= k <= d:
        raise ValueError("conditioned input dimensions disagree")
    if not 0 <= old_count <= len(errors):
        raise ValueError("old count is outside the authoritative error union")
    if max_iterations <= 0 or max_attempts <= 0 or started >= deadline:
        answer["reason"] = "no conditioned stage time or work allowance"
        return answer
    resident = int(errors.storage_bytes)
    preflight = resident + preparation_memory_estimate(d, len(errors), k)
    screen_bytes = resident + reflection_memory_estimate(d, k, len(errors))
    screen_capability = (proposal_mode == "reflections" and
        reflection_eligible(d, k, len(errors), added, convention))
    screen_fits = screen_capability and screen_bytes <= memory_bytes
    answer["preparation_memory_upper_bytes"] = preflight
    answer["proposal_screen"] = dict(enabled=proposal_mode != "none",
        eligible=screen_capability, estimated_peak_bytes=screen_bytes,
        status="eligible" if screen_fits else "skip_memory" if screen_capability else "ineligible")
    if preflight > memory_bytes and not screen_fits:
        answer.update(status="unresolved_resource", reason="conditioned dense preparation exceeds memory")
        return answer
    answer["estimated_peak_bytes"] = screen_bytes if screen_fits else preflight

    from .conditioned_numerics import core
    from .conditioned_numerics.fast import DenseBLASObjective
    from .conditioned_numerics.hybrid import solve

    try:
        core._OPERATOR_CACHE.clear()
        if time.perf_counter() >= deadline:
            answer["reason"] = "conditioned imports exhausted stage allowance"
            return answer
        matrices = np.empty((len(errors), d, d), dtype=complex)
        for index, operator in enumerate(errors):
            if time.perf_counter() >= deadline:
                answer["reason"] = "conditioned materialization exhausted stage allowance"
                return answer
            matrices[index] = operator.materialize(
                memory_bytes=max(0, memory_bytes-resident-matrices.nbytes))
        problem = core.Problem("physical-input", int(n), k, matrices, int(old_count), seed,
                               {"added":int(added)})
        warm_candidate = None
        if screen_fits and time.perf_counter() < deadline:
            from .branch_enrichment import select_branch
            screen_started = time.perf_counter()
            screen_grant = min(.15, .12*max(0., deadline-screen_started))
            candidate, screen = select_branch(problem, rng_seed=int(rng_seed),
                tol=tolerance.kl, max_images=8,
                time_limit_seconds=screen_grant)
            screen = dict(screen)
            internal_pass = bool(screen.pop("exact", False))
            screen.update(enabled=True, eligible=True, internal_threshold_passed=internal_pass,
                estimated_peak_bytes=screen_bytes, allocated_seconds=screen_grant,
                seconds=time.perf_counter()-screen_started,
                status="proposal" if candidate is not None else "no_improvement")
            answer["proposal_screen"] = screen
            if (candidate is not None and candidate.shape == seed.shape and np.isfinite(candidate).all()
                    and np.linalg.norm(candidate.conj().T@candidate-np.eye(k), 2) <= tolerance.isometry):
                warm_candidate = candidate
                if internal_pass and time.perf_counter() < deadline:
                    checked = verify(candidate, deadline=deadline,
                                     memory_bytes=max(0, memory_bytes-matrices.nbytes))
                    screen["physical_verification"] = checked
                    if checked.get("success") and time.perf_counter() < deadline:
                        answer.update(status="verified_numerical", encoder=candidate,
                            verification=checked, selected_backend="reflection_screen")
                        screen["status"] = "verified_numerical"
                        return answer
            elif candidate is not None:
                screen["status"] = "invalid_proposal_rejected"
        if preflight > memory_bytes:
            answer.update(status="unresolved_resource",
                reason="bounded proposal completed; conditioned dense preparation exceeds memory")
            return answer
        answer["estimated_peak_bytes"] = max(answer["estimated_peak_bytes"], preflight)
        if time.perf_counter() >= deadline:
            answer["reason"] = "proposal stage exhausted conditioned allowance"
            return answer
        tick = time.perf_counter()
        operators = core.conditioned_operators(problem.errors)
        rank = len(operators)
        lm_bytes = resident + lm_memory_estimate(d, k, rank, matrices.nbytes)
        first_order_bytes = resident + first_order_memory_estimate(d, k, rank, matrices.nbytes)
        iterative_bytes = resident + matrix_free_memory_estimate(d, k, rank, matrices.nbytes)
        backend_bytes = {"dense": lm_bytes, "matrix_free": iterative_bytes,
                         "first_order": first_order_bytes}
        selected_backend, decision = choose_backend(backend, backend_bytes, memory_bytes,
                                                   memory_fallback=memory_fallback)
        answer["backend_decisions"].append(decision)
        if selected_backend == "first_order" and backend not in ("adaptive", "first_order"):
            answer["memory_fallback_reason"] = "requested polishing workspace exceeds memory; bounded first-order workspace fits"
        selected_bytes = backend_bytes[selected_backend] if selected_backend is not None else min(backend_bytes.values())
        answer.update(conditioned_rank=rank, lm_memory_upper_bytes=lm_bytes,
                      first_order_memory_upper_bytes=first_order_bytes,
                      matrix_free_memory_upper_bytes=iterative_bytes,
                      selected_backend=selected_backend,
                      conditioning_seconds=time.perf_counter()-tick)
        if selected_backend is None:
            answer.update(status="unresolved_resource", reason="no permitted conditioned backend workspace fits memory")
            return answer
        answer["estimated_peak_bytes"] = max(answer["estimated_peak_bytes"], selected_bytes)
        if time.perf_counter() >= deadline:
            answer["reason"] = "conditioning exhausted stage allowance"
            return answer
        compiled = DenseBLASObjective(operators)
        starts = min(2, int(max_attempts), int(max_iterations))
        answer.update(allocated_restarts=starts, iteration_allowance=int(max_iterations))
        if warm_candidate is not None or (backend == "adaptive" and selected_backend == "matrix_free"):
            result = solve_starts(problem, operators=operators, compiled=compiled,
                selected_backend=selected_backend, adaptive=backend == "adaptive",
                starts=starts, max_iterations=int(max_iterations), deadline=deadline,
                rng_seed=int(rng_seed), tolerance=min(tolerance.kl, tolerance.isometry),
                initial_candidate=warm_candidate, first_order_fits=first_order_bytes <= memory_bytes)
            answer["backend_decisions"].extend(result["metadata"]["backend_decisions"])
            answer["selected_backend"] = result["metadata"]["selected_backend"]
        else:
            result = solve(problem, rng_seed=int(rng_seed), budget=int(max_iterations),
                tol=min(tolerance.kl, tolerance.isometry), restarts=starts, mode="seed",
                polish=selected_backend != "first_order", polish_trigger=1e-6,
                polish_backend="matrix_free" if selected_backend == "matrix_free" else "dense",
                operators=operators, evaluation_kernel=compiled,
                time_limit_seconds=max(0., deadline-time.perf_counter()))
        answer["iterations"] = int(result.get("iterations", 0))
        answer["refinement_attempts"] = len(result.get("metadata", {}).get("attempts", []))
        answer["conditioned_result"] = {key:value for key,value in result.items() if key != "encoder"}
        answer["attempts"] = [dict(stage="conditioned", **attempt)
                              for attempt in result.get("metadata", {}).get("attempts", [])]
        work_fits = (answer["iterations"] <= max_iterations and answer["refinement_attempts"] <= max_attempts
                     and not result.get("metadata", {}).get("work_grant_overrun", False))
        if not work_fits or time.perf_counter() >= deadline:
            answer["reason"] = "native numerical operation exhausted conditioned time or work grant"
            return answer
        candidate = result["encoder"]
        # Release native preparation before common physical acceptance. The
        # callback receives the remaining stage allowance and aggregate memory.
        compiled = operators = problem = matrices = warm_candidate = None
        core._OPERATOR_CACHE.clear()
        checked = verify(candidate, deadline=deadline, memory_bytes=memory_bytes)
        answer["verification"] = checked
        if checked.get("success") and time.perf_counter() <= deadline and work_fits:
            answer.update(status="verified_numerical", encoder=candidate)
        else:
            answer["reason"] = "conditioned candidate failed complete physical acceptance within its grant"
        return answer
    except MemoryError as exc:
        answer.update(status="unresolved_resource", reason=str(exc))
        return answer
    finally:
        core._OPERATOR_CACHE.clear()
        answer["seconds"] = time.perf_counter()-started
        answer["assigned_deadline_overrun_seconds"] = max(0., time.perf_counter()-deadline)


__all__ = ["search_conditioned", "preparation_memory_estimate", "lm_memory_estimate",
           "first_order_memory_estimate", "matrix_free_memory_estimate"]
