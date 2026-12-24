"""Fixed-orbit opening with a shared budget for smaller-register search."""
from dataclasses import replace
import math
import os
from time import perf_counter

import numpy as np

from .unified_types import ErrorModel, ExtensionResult, ResourceBudget, Tolerances


def _search_smaller(incumbent, inputs, n0, budget, start, seed, tolerance, initial_seconds,
                    minimization_seconds):
    """Keep the verified incumbent during at most one bounded smaller-domain pass."""
    base, old, new, growth = inputs
    counts = growth.added_counts
    deadline = start + budget.wall_seconds
    # An optional numerical operation can overrun its grant. Leave time to return
    # the witness, and record actual elapsed time even if a kernel returns late.
    search_deadline = min(deadline - min(1.75, .075 * budget.wall_seconds),
                          perf_counter() + minimization_seconds)
    iterations = incumbent.accounting.get("iterations", 0)
    attempts = incumbent.accounting.get("refinement_attempts", 0)
    peak_bytes = incumbent.accounting.get("estimated_peak_bytes", 0)
    outcomes = list(incumbent.size_outcomes)
    decisions = list(incumbent.decisions)
    fingerprints = list(incumbent.target_fingerprints)
    initial_n = incumbent.n
    # The caller's selected-route result stays live until this helper returns.
    initial_encoder = incumbent.encoder
    witnesses = [dict(source="selected_route", n=incumbent.n, added=incumbent.n-n0,
                      verified_by_seconds=initial_seconds, verification=incumbent.verification)]
    passes = []
    stop_reason = "smallest_allowed_size"
    while incumbent.n > n0 + counts[0]:
        if passes:
            stop_reason = "one_followup_pass_complete"
            break
        smaller = tuple(m for m in counts if n0 + m < incumbent.n)
        retained_bytes = initial_encoder.storage_bytes
        if incumbent.encoder is not initial_encoder:
            retained_bytes += incumbent.encoder.storage_bytes
        available_memory = budget.memory_bytes - retained_bytes
        tick = perf_counter()
        available_time = search_deadline - tick
        if available_memory <= 0:
            stop_reason = "memory_limit"
            break
        if iterations >= budget.max_iterations or attempts >= budget.max_attempts:
            stop_reason = "work_limit"
            break
        if available_time <= max(.005, incumbent.verification.get("elapsed_seconds", 0.)):
            stop_reason = "time_limit"
            break
        # This is one general-portfolio call across all smaller allowed sizes.
        # A successful reduction does not authorize a second follow-up pass.
        pass_seed = seed
        from .relocation import numerical
        solver_time = search_deadline - perf_counter()
        if solver_time <= 0:
            stop_reason = "time_limit"
            break
        allowance = replace(budget, wall_seconds=solver_time, memory_bytes=available_memory,
                            max_iterations=budget.max_iterations-iterations,
                            max_attempts=budget.max_attempts-attempts)
        trial = numerical(base, old, new, replace(growth, added_counts=smaller),
                          allowance, tolerance, pass_seed)
        ended = perf_counter()
        used_iterations = trial.accounting.get("iterations", 0)
        used_attempts = trial.accounting.get("refinement_attempts", 0)
        iterations += used_iterations
        attempts += used_attempts
        peak_bytes = max(peak_bytes, retained_bytes +
                         trial.accounting.get("estimated_peak_bytes", 0))
        outcomes.extend(trial.size_outcomes)
        decisions.extend(trial.decisions)
        fingerprints.extend(trial.target_fingerprints)
        event = dict(added_counts=list(smaller), seed=int(pass_seed), status=trial.status,
                     message=trial.message, n=trial.n, wall_limit_seconds=available_time,
                     wall_seconds=ended-tick, iterations=used_iterations,
                     refinement_attempts=used_attempts, accepted=False)
        passes.append(event)
        if trial.status == "invalid_input":
            # A changing physical target invalidates the request as a whole.
            incumbent, stop_reason = trial, "invalid_input"
            break
        if ended > search_deadline:
            stop_reason = "time_limit"
            break
        if iterations > budget.max_iterations or attempts > budget.max_attempts:
            stop_reason = "work_limit"
            break
        if trial.success:
            if (trial.n is None or trial.n-n0 not in smaller or trial.K != incumbent.K
                    or not trial.verification or not trial.verification.get("complete")
                    or not trial.verification.get("success") or trial.encoder is None):
                raise RuntimeError("Smaller-size solver reported success without a verified smaller encoder")
            incumbent = trial
            witnesses.append(dict(source="smaller_size_search", n=trial.n, added=trial.n-n0,
                                  verified_by_seconds=ended-start, verification=trial.verification))
            event["accepted"] = True
        elif trial.status != "unresolved_budget" or not (used_iterations or used_attempts):
            stop_reason = trial.status
            break

    search = dict(initial_n=initial_n, returned_n=incumbent.n, incumbents=witnesses,
                  passes=passes, stop_reason=stop_reason, max_passes=1,
                  minimization_seconds=minimization_seconds)
    claim = dict(incumbent.minimum_size_claim, scope="declared added-qubit domain only",
                 added_domain=list(counts), allows_same_size=0 in counts,
                 smallest_verified_n=incumbent.n, global_minimum_certified=False,
                 unresolved_smaller_sizes=[n0+m for m in counts if incumbent.n is None or n0+m < incumbent.n])
    return replace(incumbent, size_outcomes=outcomes, decisions=decisions,
                   target_fingerprints=fingerprints, minimum_size_claim=claim,
                   accounting={**incumbent.accounting, "qubit_search": search,
                               "iterations": iterations, "refinement_attempts": attempts,
                               "estimated_peak_bytes": peak_bytes, "memory_limit_bytes": budget.memory_bytes})


def _extend_code(old_code, old_errors, new_errors, *, growth, budget,
                 route, tolerance, rng_seed, search_mode, minimization_seconds):
    """Search the declared registers and return a verified same-K encoder.

    The orbit opening delegates to wire relocation and unrestricted numerical
    search. When an incumbent is found, remaining resources go to smaller
    allowed sizes in a single bounded pass. The route argument accepts the
    original fixed-policy name.
    """
    if route != "fixed_orbit":
        raise ValueError("The supported route is 'fixed_orbit'")
    start = perf_counter()
    inputs = (old_code, old_errors, new_errors, growth)
    try:
        n0 = old_code.n if hasattr(old_code, "n") else int(np.shape(old_code)[0]).bit_length() - 1
        if isinstance(new_errors, ErrorModel):
            marks = {}
            def consistent(n, added):
                physical = new_errors.at_size(n, added)
                mark = physical.fingerprint()
                if marks.setdefault(added, mark) != mark:
                    raise ValueError("Physical target changed between searches at the same size")
                return physical
            inputs = (old_code, old_errors, replace(new_errors, generator=consistent), growth)
    except (AttributeError, IndexError, TypeError, ValueError) as exc:
        return ExtensionResult(status="invalid_input", message=str(exc))

    from .orbit import orbit
    remaining = replace(budget, wall_seconds=max(0., budget.wall_seconds - (perf_counter()-start)))
    result = orbit(inputs, remaining, rng_seed, tolerance)
    elapsed = perf_counter() - start
    if result.success:
        if elapsed > budget.wall_seconds:
            result = replace(result, status="unresolved_budget", n=None, encoder=None, verification=None,
                             minimum_size_claim={**result.minimum_size_claim, "smallest_verified_n": None},
                             message="Initial search exceeded the shared wall budget.")
        elif not (result.verification and result.verification.get("complete") and result.verification.get("success")):
            raise RuntimeError("Selected route reported success without complete physical verification")
        else:
            if search_mode == "minimum_qubits":
                result = _search_smaller(result, inputs, n0, budget, start, rng_seed,
                                         tolerance, elapsed, minimization_seconds)
            else:
                result.accounting["qubit_search"] = dict(initial_n=result.n, returned_n=result.n,
                    incumbents=[dict(source="selected_route", n=result.n, added=result.n-n0,
                        verified_by_seconds=elapsed, verification=result.verification)],
                    passes=[], stop_reason="first_verified", max_passes=0, minimization_seconds=0.)
            elapsed = perf_counter() - start
    result.accounting.update(route_policy="fixed_orbit", route="orbit", wall_seconds=elapsed,
                             wall_limit_seconds=budget.wall_seconds,
                             deadline_overrun_seconds=max(0., elapsed - budget.wall_seconds))
    result.policy_version = "fixed-orbit-bounded-portfolio-v4"
    return result


def extend_code(old_code, old_errors, new_errors, *, growth, budget,
                route="fixed_orbit", tolerance=Tolerances(), rng_seed=0,
                search_mode="minimum_qubits", minimization_seconds=None,
                cache_preparation=True, router_mode="adaptive",
                diverse_proposals=True, router_model_path=None):
    """Return a completely verified same-K code under one shared budget.

    ``first_verified`` returns the first accepted code. The default
    ``minimum_qubits`` permits at most ONE follow-up call across smaller
    allowed registers, retaining the incumbent on a miss. Its automatic cap
    is min(30 seconds, 20% of the original wall allowance). A finite nonnegative
    ``minimization_seconds`` overrides that cap, never the shared deadline.
    No mode certifies global size optimality. Per-call deterministic preparation
    caching is optional and reserves its capacity from the working memory.
    """
    if route != "fixed_orbit":
        raise ValueError("The supported route is 'fixed_orbit'")
    if search_mode not in ("first_verified", "minimum_qubits"):
        raise ValueError("search_mode must be 'first_verified' or 'minimum_qubits'")
    if not isinstance(budget, ResourceBudget):
        return ExtensionResult(status="invalid_input", message="budget must be ResourceBudget")
    if minimization_seconds is not None and (
            not isinstance(minimization_seconds, (int, float))
            or not math.isfinite(minimization_seconds) or minimization_seconds < 0):
        raise ValueError("minimization_seconds must be finite and nonnegative")
    if not isinstance(cache_preparation, bool):
        raise ValueError("cache_preparation must be bool")
    if router_model_path is not None:
        try:
            router_model_path = os.fspath(router_model_path)
        except TypeError as exc:
            raise ValueError("router_model_path must be a text path or None") from exc
        if not isinstance(router_model_path, str):
            raise ValueError("router_model_path must be a text path or None")
    from .policy import DEFAULT_POLICY, policy_scope
    policy = replace(DEFAULT_POLICY, router_mode=router_mode,
                     diverse_proposals=diverse_proposals,
                     router_model_path=router_model_path)
    cap = min(30., .20*budget.wall_seconds) if minimization_seconds is None else float(minimization_seconds)
    started = perf_counter()
    from .preparation_cache import scope
    with policy_scope(policy), scope(memory_bytes=budget.memory_bytes, enabled=cache_preparation,
               context={"policy": policy.version}) as cache:
        reserved = cache.capacity_bytes
        working = replace(budget, memory_bytes=budget.memory_bytes-reserved,
                          wall_seconds=max(0., budget.wall_seconds-(perf_counter()-started)))
        inner_started = perf_counter()
        result = _extend_code(old_code, old_errors, new_errors, growth=growth, budget=working,
            route=route, tolerance=tolerance, rng_seed=rng_seed, search_mode=search_mode,
            minimization_seconds=cap)
        cache_stats = cache.snapshot()
    elapsed = perf_counter()-started
    for witness in result.accounting.get("qubit_search", {}).get("incumbents", []):
        witness["verified_by_seconds"] += inner_started-started
    result.accounting.update(search_options=dict(search_mode=search_mode,
        minimization_seconds=cap if search_mode == "minimum_qubits" else 0.,
        max_smaller_passes=int(search_mode == "minimum_qubits"),
        cache_preparation=cache_preparation, router_mode=router_mode,
        diverse_proposals=diverse_proposals, router_model_path=router_model_path), preparation_cache=cache_stats,
        cache_reserved_bytes=reserved, working_memory_limit_bytes=working.memory_bytes,
        memory_limit_bytes=budget.memory_bytes, wall_seconds=elapsed,
        wall_limit_seconds=budget.wall_seconds,
        deadline_overrun_seconds=max(0., elapsed-budget.wall_seconds),
        deadline_met=elapsed <= budget.wall_seconds,
        iteration_overrun=max(0, result.accounting.get("iterations", 0)-budget.max_iterations),
        attempt_overrun=max(0, result.accounting.get("refinement_attempts", 0)-budget.max_attempts))
    result.accounting["estimated_peak_bytes"] = reserved + result.accounting.get("estimated_peak_bytes", 0)
    search = result.accounting.get("qubit_search", {})
    first = search.get("incumbents", [{}])[0]
    result.accounting["first_verified_seconds"] = first.get("verified_by_seconds")
    result.accounting["first_verified_n"] = first.get("n")
    result.accounting["returned_n"] = result.n
    result.policy_version = policy.version
    return result
