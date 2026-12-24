"""Relocate seed wires, verify the joint error union, then refine when the route permits it."""
from dataclasses import replace
from itertools import combinations, islice
from time import perf_counter

import numpy as np

from qec_growth.unified import _extend_code
from qec_growth.unified_operators import (
    AdjointOperator, CompositionOperator, DenseOperator, DiagonalOperator,
    IdentityOperator, PauliOperator, ScaledOperator, SumOperator, TensorOperator,
    UnsupportedRepresentation,
)
from qec_growth.unified_types import (
    DenseEncoder, ErrorModel, ErrorSet, ExtensionResult, GrowthSpec, ResourceBudget,
    Tolerances,
)
from qec_growth.unified_verify import verify_encoder


def numerical(base, old, new, growth, budget, tolerance, seed):
    return _extend_code(base, old, new, growth=growth, budget=budget,
                        tolerance=tolerance, rng_seed=seed)


def _support(op):
    """Physical tensor-axis support; conservative overestimates are safe for ranking."""
    if isinstance(op, IdentityOperator):
        return set()
    if isinstance(op, PauliOperator):
        return {i for i, p in enumerate(op.label) if p != "I" and op.coefficient != 0}
    if isinstance(op, (ScaledOperator, AdjointOperator)):
        return _support(op.operator)
    if isinstance(op, TensorOperator):
        return _support(op.left) | {i + op.left.n for i in _support(op.right)}
    if isinstance(op, SumOperator):
        return set().union(*(_support(term) for term in op.terms))
    if isinstance(op, CompositionOperator):
        return _support(op.left) | _support(op.right)
    if isinstance(op, DiagonalOperator):
        support = set()
        for i in range(op.n):
            a = op.diagonal.reshape(1 << i, 2, -1)
            if not np.array_equal(a[:, 0], a[:, 1]):
                support.add(i)
        return support
    if isinstance(op, DenseOperator) and op.dimension <= 256:
        support = set()
        for i in range(op.n):
            left, right = 1 << i, 1 << (op.n - 1 - i)
            a = op.matrix.reshape(left, 2, right, left, 2, right)
            if (np.any(a[:, 0, :, :, 1, :]) or np.any(a[:, 1, :, :, 0, :])
                    or not np.array_equal(a[:, 0, :, :, 0, :], a[:, 1, :, :, 1, :])):
                support.add(i)
        return support
    return set(range(op.n))


def _layouts(base, additions, added, deadline):
    """Yield the physical destination for each seed tensor axis."""
    n = base.n + added
    original = tuple(range(base.n)) if base.convention == "msb" else tuple(range(added, n))
    appended = tuple(i for i in range(n) if i not in original)
    if not added:
        yield original
        # A product wire already in the seed can be reassigned without growth.
        # This is a proposal criterion only; even a near-product wire is verified.
        v = base.matrix.reshape((2,) * n + (base.K,))
        for i in range(n):
            if perf_counter() >= deadline:
                return
            block = np.moveaxis(v, i, 0).reshape(2, -1)
            if np.linalg.eigvalsh(block @ block.conj().T / base.K)[0] > 1e-10:
                continue
            for j in range(n):
                if i != j:
                    target = list(original)
                    target[i], target[j] = target[j], target[i]
                    yield tuple(target)
        return
    supports = []
    for op in additions:
        if perf_counter() >= deadline:
            return
        s = _support(op)
        if len(s) > 1:
            supports.append(s)
    # For each layout, count the acts remaining beyond one active site per
    # bespoke error. Zero gives a sufficient support pattern for seeds that
    # correct all singles. Other seeds can still succeed under the full test.
    ranked = []
    for moved in range(min(added, base.n) + 1):
        for choice in islice(combinations(range(base.n), moved), 2048):
            if perf_counter() >= deadline:
                return
            target = list(original)
            for source, dest in zip(choice, appended):
                target[source] = dest
            active = set(target)
            excess = [max(0, len(s & active) - 1) for s in supports]
            score = (max(excess, default=0), sum(excess), moved)
            ranked.append((score, tuple(target)))
    for _, target in sorted(ranked):
        yield target


def _relocate(base, n, target):
    if target == tuple(range(base.n)) and n == base.n:
        return base
    rows = np.arange(1 << base.n)
    destinations = np.zeros_like(rows)
    for i, site in enumerate(target):
        destinations |= ((rows >> (base.n - 1 - i)) & 1) << (n - 1 - site)
    out = np.zeros((1 << n, base.K), dtype=complex)
    out[destinations] = base.matrix
    return DenseEncoder(out, convention=base.convention)


def relocate(old_code, old_errors, new_errors, *, growth, budget, tolerance=Tolerances(),
             rng_seed=0):
    """Try verified wire layouts and fall back to unrestricted search."""
    start = perf_counter()
    if not isinstance(budget, ResourceBudget) or not isinstance(growth, GrowthSpec):
        raise ValueError("growth and budget must have explicit handoff types")
    deadline = start + budget.wall_seconds
    # Leave a small guard for returning a checked result after a fallback call.
    stop_work = deadline - min(.035, .025 * budget.wall_seconds)
    outcomes, events, fingerprints = [], [], {}
    native_calls, target_fingerprints = [], []
    old_check, n0, k = None, getattr(old_code, "n", None), getattr(old_code, "K", None)
    iterations = attempts = checked_layouts = 0

    def finish(status, message="", encoder=None, verification=None, stage=None):
        elapsed = perf_counter() - start
        if status == "verified_numerical" and (elapsed > budget.wall_seconds
                or iterations > budget.max_iterations or attempts > budget.max_attempts):
            status, encoder, verification = "unresolved_budget", None, None
            message = "Verified candidate exceeded the shared wall or refinement allowance."
        n = encoder.n if encoder is not None else None
        return ExtensionResult(status=status, message=message, n=n, K=k, encoder=encoder,
            verification=verification, size_outcomes=outcomes, decisions=events,
            target_fingerprints=target_fingerprints,
            policy_version="study-v1/fast_fallback",
            minimum_size_claim={"scope": "declared added-qubit domain only", "smallest_verified_n": n,
                "unresolved_smaller_sizes": [n0+m for m in growth.added_counts if n0 is not None
                                             and (n is None or n0+m < n)],
                "global_minimum_certified": False},
            accounting={"wall_seconds": elapsed, "wall_limit_seconds": budget.wall_seconds,
                "iterations": iterations, "refinement_attempts": attempts,
                "construction_candidates": checked_layouts, "selected_stage": stage,
                "old_code_verification": old_check, "native_calls": native_calls,
                "estimated_peak_bytes": max((call["accounting"].get("estimated_peak_bytes", 0)
                                               for call in native_calls), default=0)})

    def fixed_errors(added):
        additions = new.at_size(base.n, added) if isinstance(new, ErrorModel) else new
        if isinstance(new, ErrorModel):
            key = additions.fingerprint()
            if (new.at_size(base.n, added).fingerprint() != key or
                    key != fingerprints.setdefault(added, key)):
                raise ValueError("Physical additions changed at the same size")
        if additions.dimension is not None and additions.dimension != (1 << (base.n+added)):
            raise ValueError("Physical additions act on the wrong register")
        return additions

    def scan(added, end):
        nonlocal checked_layouts
        n = base.n + added
        row = {"n": n, "added": added, "stage": "fixed_site", "status": "unresolved_budget",
               "candidate_count": 0}
        outcomes.append(row)
        if n > 14 or perf_counter() >= end:
            return None
        try:
            additions = fixed_errors(added)
            union = ErrorSet(tuple(old.lifted(added)) + tuple(additions), convention=growth.convention)
            from .portfolio_router import structural_features
            features = structural_features(union)
            if features["explicit_diagonal_union"] and features["explicit_diagonal_or_sparse"]:
                row.update(reason="explicit diagonal constraints routed to coordinate-sector search",
                           routing_features=features)
                return None
            if (base.storage_bytes + 10 * (1 << n) * base.K * 16
                    + 4 * union.storage_bytes > budget.memory_bytes):
                row["status"] = "unresolved_resource"
                return None
            seen = set()
            for target in _layouts(base, additions, added, end):
                if perf_counter() >= end or row["candidate_count"] >= 12:
                    break
                if target in seen:
                    continue
                seen.add(target)
                v = _relocate(base, n, target)
                row["candidate_count"] += 1
                checked_layouts += 1
                check = verify_encoder(v, union, old_count=len(old), tolerance=tolerance,
                    memory_bytes=budget.memory_bytes-base.storage_bytes, deadline=end, reject_early=True)
                if check["complete"] and check["success"] and perf_counter() <= end:
                    row.update(status="verified_numerical", seed_wire_destinations=target)
                    return v, check, "same_size_reuse" if not added and v is base else "fixed_site"
        except (MemoryError, UnsupportedRepresentation, NotImplementedError):
            row["status"] = "unsupported_representation"
        return None

    def fallback(counts, end):
        nonlocal iterations, attempts
        if not counts or perf_counter() >= end:
            return None
        # A single native call covers these sizes with all remaining iteration
        # and restart allowance. All repeated validation and setup are charged.
        model = (ErrorModel(lambda _n, m: fixed_errors(m), {"study": "same literal error model"},
                            tuple(counts), growth.convention) if isinstance(new, ErrorModel) else new)
        allowance = replace(budget, wall_seconds=max(0., end-perf_counter()),
            max_iterations=max(0, budget.max_iterations-iterations),
            max_attempts=max(0, budget.max_attempts-attempts))
        result = numerical(base, old, model, replace(growth, added_counts=tuple(counts)), allowance,
                         tolerance, rng_seed)
        iterations += result.accounting.get("iterations", 0)
        attempts += result.accounting.get("refinement_attempts", 0)
        outcomes.extend(result.size_outcomes)
        events.extend(result.decisions)
        target_fingerprints.extend(result.target_fingerprints)
        native_calls.append(dict(status=result.status, n=result.n, K=result.K,
                                 accounting=result.accounting, policy_version=result.policy_version))
        events.append({"stage": "native_fallback", "added_counts": list(counts), "status": result.status,
                       "wall_seconds": result.accounting.get("wall_seconds")})
        if result.success and result.verification["complete"]:
            return result.encoder, result.verification, "native_fallback"
        if result.status == "invalid_input":
            raise ValueError(result.message)
        return None

    try:
        if not isinstance(tolerance, Tolerances) or not isinstance(rng_seed, (int, np.integer)) or rng_seed < 0:
            raise ValueError("Invalid tolerance or RNG seed")
        if not isinstance(old_code, (DenseEncoder, np.ndarray)):
            return numerical(old_code, old_errors, new_errors, growth,
                replace(budget, wall_seconds=max(0., deadline-perf_counter())), tolerance, rng_seed)
        if isinstance(old_code, np.ndarray) and 3*old_code.nbytes > budget.memory_bytes:
            return finish("unresolved_resource", "Dense encoder detachment exceeds memory.")
        base = old_code if isinstance(old_code, DenseEncoder) else DenseEncoder(old_code, growth.convention)
        n0, k = base.n, base.K
        old = old_errors if isinstance(old_errors, ErrorSet) else ErrorSet(old_errors, convention=growth.convention)
        new = new_errors if isinstance(new_errors, (ErrorSet, ErrorModel)) else ErrorSet(new_errors, convention=growth.convention)
        if (not len(old) or old.dimension != base.dimension
                or any(x.convention != growth.convention for x in (base, old, new))):
            raise ValueError("Inconsistent seed, physical errors or tensor convention")
        domain = growth.added_counts
        if isinstance(new, ErrorModel) and new.allowed_added is not None and not set(domain) <= set(new.allowed_added):
            raise ValueError("Requested size outside the declared error model")
        if isinstance(new, ErrorSet) and new.dimension is not None and any(
                new.dimension != (1 << (base.n + m)) for m in domain):
            raise ValueError("Fixed additions must fit every requested size")
        old_check = verify_encoder(base, old, old_count=len(old), deadline=stop_work,
                                   tolerance=tolerance, memory_bytes=budget.memory_bytes)
        if not old_check["success"]:
            return finish("invalid_input" if old_check["complete"] else "unresolved_budget",
                          "Base encoder failed or could not finish its old-error check.")
        for i, added in enumerate(domain):
            now = perf_counter()
            if now >= stop_work:
                break
            share = (stop_work-now)/(len(domain)-i)
            end = now + share
            proposal_end = min(end, now + min(.4, max(.055, .32*share)))
            witness = scan(added, proposal_end)
            if witness:
                return finish("verified_numerical", encoder=witness[0], verification=witness[1], stage=witness[2])
        witness = fallback(domain, stop_work)
        if witness:
            return finish("verified_numerical", encoder=witness[0], verification=witness[1], stage=witness[2])
        return finish("unresolved_budget", "No fully verified witness within the bounded search.")
    except (ValueError, TypeError) as exc:
        return finish("invalid_input", str(exc))
    except (MemoryError, UnsupportedRepresentation, NotImplementedError) as exc:
        return finish("unresolved_resource", str(exc))
