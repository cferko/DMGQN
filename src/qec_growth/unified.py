"""Budgeted structural and unrestricted numerical search under fixed orbit."""
from __future__ import annotations

import time
import numpy as np

from .policy import DEFAULT_POLICY, current_policy
from .global_controller import BudgetController
from .portfolio_router import make_plan, physical_progress
from .unified_operators import UnsupportedRepresentation
from .unified_types import (DenseEncoder, ErrorSet, ErrorModel, GrowthSpec,
                            ResourceBudget, Tolerances, ExtensionResult,
                            pad_encoder, dense_memory_estimate)


def _stream(seed, added, stage, ordinal=0):
    return np.random.default_rng(np.random.SeedSequence(
        [int(seed), int(added), int(stage), int(ordinal)]))


def _extend_code(old_code, old_errors, new_errors, *, growth, budget,
                 tolerance=Tolerances(), rng_seed=0):
    """Search under the fixed production policy."""
    policy = current_policy(DEFAULT_POLICY)
    started = time.perf_counter()
    decisions, outcomes, fingerprints = [], [], []
    iterations_used = 0
    attempts_used = 0
    peak_estimate = 0
    old_check = None
    controller = None
    best_encoder, best_check, best_n = None, None, None

    def record(stage, feature, rule, action, **details):
        row = dict(stage=stage, feature=feature, rule=rule, action=action,
                   elapsed_seconds=time.perf_counter()-started, **details)
        decisions.append(row)
        return row

    def emit(event, encoder=None):
        # No artifact sink in the winning public API.
        pass

    def finish(status, message="", encoder=None, check=None, n=None):
        elapsed = time.perf_counter()-started
        time_overrun = max(0.0, elapsed-getattr(budget, "wall_seconds", elapsed))
        iteration_overrun = max(0, iterations_used-getattr(budget, "max_iterations", iterations_used))
        attempt_overrun = max(0, attempts_used-getattr(budget, "max_attempts", attempts_used))
        if status == "verified_numerical" and not (
                encoder is not None and check and check.get("complete") and check.get("success")
                and n is not None and n-getattr(old_code, "n", n) in growth.added_counts
                and encoder.K == old_code.K):
            message = "Candidate lacks complete physical verification or has an invalid output size."
            status, encoder, check, n = "unresolved_budget", None, None, None
        if status == "verified_numerical" and (time_overrun or iteration_overrun or attempt_overrun):
            message = "Verified candidate exceeded the global time or work allowance."
            if outcomes:
                outcomes[-1].update(status="late_verified", reason=message,
                                    global_time_overrun_seconds=time_overrun,
                                    global_iteration_overrun=iteration_overrun,
                                    global_attempt_overrun=attempt_overrun)
            status, encoder, check, n = "unresolved_budget", None, None, None
        successful_n = n if status == "verified_numerical" else None
        domain = list(getattr(growth, "added_counts", ()))
        n0 = getattr(old_code, "n", None)
        unresolved = [o["n"] for o in outcomes
                      if o.get("status") != "certified_infeasible"
                      and (successful_n is None or o["n"] < successful_n)]
        claim = {"scope": "declared added-qubit domain only",
                 "added_domain": domain, "allows_same_size": 0 in domain,
                 "smallest_verified_n": successful_n,
                 "unresolved_smaller_sizes": unresolved,
                 "global_minimum_certified": False,
                 "statement": ("Smallest verified size found; search failures are unresolved."
                               if successful_n is not None else
                               "No verified endpoint returned; no global exclusion proved.")}
        accounting = {"wall_seconds": elapsed,
                      "wall_limit_seconds": getattr(budget, "wall_seconds", None),
                      "artifact_io_seconds": 0.0,
                      "imports_inside_call_charged": True,
                      "adapter_construction": "outside call; runner must charge separately",
                      "deadline_overrun_seconds": time_overrun,
                      "iteration_overrun": iteration_overrun,
                      "attempt_overrun": attempt_overrun,
                      "estimated_peak_bytes": peak_estimate,
                      "memory_limit_bytes": getattr(budget,"memory_bytes",None),
                      "memory_scope": "explicit numerical allocations; not process RSS or BLAS workspace",
                      "iterations": iterations_used, "refinement_attempts": attempts_used,
                      "old_code_verification": old_check,
                      "allocation_strategy": "adaptive",
                      "stage_allocations": [] if controller is None else controller.events,
                      "stage_observations": {} if controller is None else controller.observations}
        result = ExtensionResult(status=status, encoder=encoder, n=n,
                    K=getattr(old_code,"K",None), verification=check,
                    decisions=decisions,size_outcomes=outcomes,accounting=accounting,
                    target_fingerprints=fingerprints,policy_version=policy.version,
                    minimum_size_claim=claim,message=message)
        exact_diagnostics = [dict(n=o["n"], added=o["added"],
                                 diagnostic=o["exact_certificate_diagnostic"])
                             for o in outcomes if "exact_certificate_diagnostic" in o]
        if exact_diagnostics:
            result.certification = {
                "status": "exact_equation_diagnostics_only",
                "endpoint_exactly_certified": False,
                "numerical_search_skipped": False,
                "size_diagnostics": exact_diagnostics,
                "scope": "Exact-KL exclusions do not exclude approximate solutions at the numerical tolerance."}
        return result

    try:
        from .unified_verify import verify_encoder
        from .unified_implicit import CliffordEncoder, verify_implicit, search_implicit
        from .unified_sector import SectorEncoder, verify_sector, search_sectors, sector_capability
        from .unified_search import search_dense
        if not isinstance(growth, GrowthSpec) or not isinstance(budget, ResourceBudget):
            raise ValueError("growth and budget must be explicit typed specifications")
        if not isinstance(tolerance, Tolerances):
            raise ValueError("tolerance must be Tolerances")
        if not isinstance(rng_seed, (int,np.integer)) or rng_seed < 0:
            raise ValueError("rng_seed must be a nonnegative integer")
        if not isinstance(old_code, (DenseEncoder, CliffordEncoder, SectorEncoder)):
            if isinstance(old_code,np.ndarray) and 2*old_code.nbytes>budget.memory_bytes:
                raise MemoryError("detaching the supplied dense encoder exceeds memory")
            old_code = DenseEncoder(old_code, convention=growth.convention)
        if not isinstance(old_errors, ErrorSet):
            old_errors = ErrorSet(old_errors, convention=growth.convention)
        if not isinstance(new_errors, (ErrorSet,ErrorModel)):
            new_errors = ErrorSet(new_errors, convention=growth.convention)
        if not len(old_errors):
            raise ValueError("supply the authoritative nonempty old-error list explicitly")
        if any(x.convention != growth.convention for x in (old_code,old_errors,new_errors)):
            raise ValueError("old code, errors, model and growth register conventions must agree")
        if old_errors.dimension != 1 << old_code.n:
            raise ValueError("old errors and old encoder dimensions disagree")
        if isinstance(new_errors, ErrorSet):
            if new_errors.dimension is not None and any(
                new_errors.dimension != 1 << (old_code.n+m) for m in growth.added_counts):
                raise ValueError("fixed-register errors do not define every requested growth size")
        elif new_errors.allowed_added is not None and any(
                m not in new_errors.allowed_added for m in growth.added_counts):
            raise ValueError("growth asks for sizes outside the declared physical model")
        deadline = started+budget.wall_seconds
        global_deadline = deadline
        controller = BudgetController(deadline)
        implicit = isinstance(old_code, CliffordEncoder)

        def check(v, es, count, *, memory_bytes=None, deadline=None, reject_early=True):
            available = budget.memory_bytes if memory_bytes is None else memory_bytes
            check_deadline = global_deadline if deadline is None else min(global_deadline, deadline)
            tick = time.perf_counter()
            try:
                if isinstance(v, CliffordEncoder):
                    checked = verify_implicit(v,es,old_count=count,kl_tolerance=tolerance.kl,
                            isometry_tolerance=tolerance.isometry,memory_bytes=available,
                            deadline=check_deadline,reject_early=reject_early)
                elif isinstance(v, SectorEncoder):
                    checked = verify_sector(v,es,old_count=count,tolerance=tolerance,
                            memory_bytes=available,deadline=check_deadline,reject_early=reject_early)
                else:
                    checked = verify_encoder(v,es,old_count=count,tolerance=tolerance,
                            memory_bytes=available,deadline=check_deadline,reject_early=reject_early)
            except TimeoutError:
                checked = {"success":False,"complete":False,"status":"incomplete",
                           "reason":"verification deadline exhausted","normalized_max":float("inf")}
            controller.note_verification(time.perf_counter()-tick)
            return checked

        old_check = check(old_code,old_errors,len(old_errors),reject_early=False)
        if not old_check["success"]:
            if old_check.get("status") == "incomplete":
                return finish("unresolved_budget","Old-code validation could not finish within the budget.")
            return finish("invalid_input","The supplied old encoder does not correct the old errors.")
        record("validation",{"n0":old_code.n,"K":old_code.K,"old_errors":len(old_errors)},
               "complete original-pair verification", "old_input_valid",
               embedding=growth.old_lift_rule,appended_noise=growth.appended_noise,
               random_stream_rule="SeedSequence(global_seed,added,stage,ordinal); conditioned stage uses native default_rng(global_seed) per size")
        for index,added in enumerate(growth.added_counts):
            n = old_code.n+added
            if time.perf_counter() >= deadline:
                outcomes.append({"n":n,"added":added,"status":"unresolved_budget",
                                 "reason":"global deadline before size preparation"})
                continue
            size_started = time.perf_counter()
            size_iterations_started = iterations_used
            size_attempts_started = attempts_used
            sizes_left = len(growth.added_counts)-index
            size_deadline = controller.grant("growth", estimated_seconds=controller.verification_seconds*(2**added),
                competitors=sizes_left-1, terminal=sizes_left==1)
            size_iteration_limit = iterations_used + max(0, (budget.max_iterations-iterations_used+sizes_left-1)//sizes_left)
            size_attempt_limit = attempts_used + max(0, (budget.max_attempts-attempts_used+sizes_left-1)//sizes_left)
            row = {"n":n,"added":added,"attempts":[],"status":"unresolved_budget"}
            structural_proposals = []
            outcomes.append(row)
            try:
                # Repeated evaluation checks purity; both are charged. Immutable
                # operators returned the first time become the authoritative list.
                additions = new_errors.at_size(old_code.n,added) if isinstance(new_errors,ErrorModel) else new_errors
                if isinstance(new_errors,ErrorModel):
                    frozen_fingerprint = additions.fingerprint()
                    repeat = new_errors.at_size(old_code.n,added)
                    if repeat.fingerprint() != frozen_fingerprint or additions.fingerprint() != frozen_fingerprint:
                        raise ValueError("error generation changed at the same size; declare a pure frozen model")
                lifted = old_errors.lifted(added)
                union = ErrorSet(tuple(lifted)+tuple(additions),
                    {"old_fingerprint":old_errors.fingerprint(),"added":added,
                     "new_specification":additions.specification,
                     "appended_noise":growth.appended_noise}, growth.convention)
                fingerprints.append({"n":n,"added":added,"target":union.fingerprint(),
                    "old":old_errors.fingerprint(),"new":additions.fingerprint(),
                    "operators":[op.specification() for op in union],
                    "old_count":len(old_errors),"convention":growth.convention,
                    "generation_rule":getattr(new_errors,"specification",{}),
                    "nested_declaration":growth.nested})
                if time.perf_counter() < size_deadline:
                    from .unified_certificates import exact_size_diagnostic
                    diagnostic_started = time.perf_counter()
                    diagnostic_deadline = min(size_deadline, diagnostic_started + min(
                        .05, .02*max(0., size_deadline-diagnostic_started)))
                    diagnostic = exact_size_diagnostic(union, old_code.K,
                        deadline=diagnostic_deadline,
                        memory_bytes=max(0, budget.memory_bytes-old_code.storage_bytes-union.storage_bytes))
                    row["exact_certificate_diagnostic"] = diagnostic
                    peak_estimate = max(peak_estimate, old_code.storage_bytes+union.storage_bytes+
                        int(diagnostic.get("estimated_peak_bytes", 0)))
                    controller.observe("exact_certificate_diagnostic", time.perf_counter()-diagnostic_started,
                        complete=diagnostic["status"] != "incomplete")
                    record("exact_certificate_diagnostic", {"n":n, "K":old_code.K},
                        "exact equation exclusions are advisory for finite-tolerance numerical search",
                        diagnostic["status"], details=diagnostic)
                estimates = dense_memory_estimate(1<<n,old_code.K,len(union),union.storage_bytes)
                dense_ok = estimates["estimated_peak_bytes"] <= budget.memory_bytes
                implicit_eligible = implicit and all(op.to_pauli_terms() is not None for op in union)
                plan = make_plan(now=time.perf_counter(), deadline=size_deadline,
                    dense_available=dense_ok, iterations_used=iterations_used, attempts_used=attempts_used,
                    iteration_limit=size_iteration_limit, attempt_limit=size_attempt_limit,
                    errors=union, policy=policy)
                row["portfolio_plan"] = plan.snapshot()
                record("portfolio_router", plan.features,
                    "structure eligibility with protected full-space time and work",
                    "plan", **plan.snapshot())
                peak_estimate = max(peak_estimate, estimates["estimated_peak_bytes"] if dense_ok else 0)
                record("representation",{"n":n,"K":old_code.K,"dense_estimate":estimates,
                       "validated_clifford_encoder":implicit,"exact_pauli_contraction_available":implicit_eligible},
                       "compare peak allocation estimate to declared memory",
                       "implicit_decoded" if implicit_eligible else ("dense_actions" if dense_ok else "resource_skip"))
                # Features are bounded input measurements, never target names or witnesses.
                from .portfolio_router import extract_routing_features, rank_stages, load_model
                feature_started = time.perf_counter()
                routing_features = extract_routing_features(union, K=old_code.K, added=added,
                    old_code=old_code, memory_bytes=budget.memory_bytes,
                    deadline=min(plan.structured_deadline, feature_started+.05))
                model, model_error = None, None
                if policy.router_mode == "adaptive":
                    try:
                        model = load_model(policy.router_model_path)
                    except (OSError, ValueError) as exc:
                        # A missing or incompatible predictor cannot suppress QEC search.
                        model_error = str(exc)
                row["outer_router"] = dict(mode=policy.router_mode, features=routing_features,
                    feature_seconds=time.perf_counter()-feature_started, model_error=model_error,
                    schedule=[], rankings=[])
                dense_seed = transferred = transferred_check = None
                pending = []
                active_priority = {}

                def workspace():
                    retained = old_code.storage_bytes + sum(v.nbytes for v, _, _ in structural_proposals)
                    if dense_seed is not None:
                        retained += dense_seed.nbytes
                    if transferred is not None:
                        retained += transferred.nbytes
                    return retained, max(1, budget.memory_bytes-retained)

                def stage_grant(kind, **kwargs):
                    item = active_priority.get(kind, {})
                    kwargs["priority"] = item.get("priority", 1.)
                    if item.get("predicted_cost") is not None:
                        kwargs["estimated_seconds"] = max(kwargs.get("estimated_seconds", 0.),
                            min(5., float(item["predicted_cost"])))
                    return plan.grant(controller, kind, **kwargs)

                retained_stage_bytes, stage_memory_bytes = workspace()
                if isinstance(old_code,SectorEncoder):
                    compact_transfer = old_code.grown(added,growth.convention)
                    transferred_check = check(compact_transfer,union,len(old_errors),deadline=size_deadline,
                        memory_bytes=stage_memory_bytes)
                    row["transferred_check"] = transferred_check
                    emit({"n":n,"added":added,"stage":"compact_transfer","check":transferred_check},compact_transfer)
                    if transferred_check["success"]:
                        row.update(status="verified_numerical",verification=transferred_check)
                        return finish("verified_numerical",encoder=compact_transfer,check=transferred_check,n=n)

                def ensure_dense():
                    nonlocal dense_seed, transferred, transferred_check
                    nonlocal best_encoder, best_check, best_n
                    if transferred is not None:
                        return None
                    dense_seed = (old_code.materialize(memory_bytes=workspace()[1])
                        if isinstance(old_code, (SectorEncoder, CliffordEncoder)) else old_code.matrix)
                    transferred = pad_encoder(dense_seed, added, growth.convention, workspace()[1])
                    transferred_check = check(transferred, union, len(old_errors), deadline=size_deadline,
                                              memory_bytes=workspace()[1])
                    row["transferred_check"] = transferred_check
                    best_encoder, best_check, best_n = transferred, transferred_check, n
                    if transferred_check["success"]:
                        row.update(status="verified_numerical", verification=transferred_check)
                        return finish("verified_numerical", encoder=DenseEncoder(transferred,growth.convention),
                                      check=transferred_check,n=n)
                    return None

                def run_intertwiner():
                    nonlocal peak_estimate
                    retained_stage_bytes, stage_memory_bytes = workspace()
                    from .unified_intertwiner import propose_intertwiner
                    algebra_started = time.perf_counter()
                    algebra_deadline = stage_grant("intertwiner", estimated_seconds=max(.05,
                        4*controller.verification_seconds), competitors=1)
                    algebra = propose_intertwiner(old_code.matrix,old_errors,additions,added,
                        convention=growth.convention,deadline=algebra_deadline,
                        memory_bytes=max(1,budget.memory_bytes-retained_stage_bytes),
                        rng=_stream(rng_seed,added,130),max_candidates=2)
                    controller.observe("intertwiner",time.perf_counter()-algebra_started,
                        progress=len(algebra.get("candidates",())),
                        complete=algebra.get("status") not in ("deadline","unresolved_budget"))
                    record("intertwiner",algebra.get("accounting",{}),
                        "verified factorization and completion-aware global allocation",
                        algebra.get("status","no_proposal"),details=algebra.get("decisions",[]))
                    peak_estimate=max(peak_estimate,retained_stage_bytes+
                        int(algebra.get("accounting",{}).get("estimated_peak_base_bytes",0)))
                    for candidate, provenance in algebra.get("candidates",()):
                        structural_proposals.append((candidate,provenance,"intertwiner"))
                        retained_bytes=workspace()[0]+sum(
                            c.nbytes for c,_ in algebra.get("candidates",()))
                        try:
                            checked=check(candidate,union,len(old_errors),deadline=plan.structured_deadline,
                                memory_bytes=max(1,budget.memory_bytes-retained_bytes))
                        except MemoryError:
                            # Preserve a proposal for a later phase with less
                            # resident work; this cannot bypass full acceptance.
                            continue
                        if checked["success"]:
                            row.update(status="verified_numerical",verification=checked)
                            emit({"n":n,"added":added,"stage":"intertwiner","check":checked},candidate)
                            return finish("verified_numerical",encoder=DenseEncoder(candidate,growth.convention),
                                          check=checked,n=n)

                def run_sector():
                    nonlocal iterations_used, attempts_used, peak_estimate
                    retained_stage_bytes, stage_memory_bytes = workspace()
                    capability = sector_capability(union,memory_bytes=stage_memory_bytes,
                        deadline=min(plan.structured_deadline,time.perf_counter()+.05))
                    if (not capability["eligible"] and plan.features["explicit_diagonal_or_sparse"]
                            and 64*(1<<n) <= stage_memory_bytes):
                        capability = dict(eligible=True, dimension=1<<n,
                            reason="explicit diagonal/sparse structure through exact tensor, scale or sum wrappers")
                    record("sector",capability,"affordable exact diagonal or sparse structure",
                           "eligible" if capability["eligible"] else "skip")
                    if capability["eligible"]:
                        sector_deadline = stage_grant("sector",estimated_seconds=max(.05,
                            controller.verification_seconds),competitors=int(dense_ok),
                            terminal=not dense_ok)
                        # A sparse operator alone does not establish a common
                        # scalar sector for the full error union. Keep a short
                        # exploratory opportunity on small dense registers,
                        # preserving the longer grants for exact diagonal unions
                        # and larger/compact searches.
                        if (dense_ok and (1 << n) <= policy.sector_max_dimension
                                and not plan.features["explicit_diagonal_union"]):
                            pilot_now = time.perf_counter()
                            sector_deadline = min(sector_deadline,
                                pilot_now + policy.speculative_sector_seconds)
                            controller.events[-1].update(
                                grant_seconds=min(controller.events[-1]["grant_seconds"],
                                    max(0., sector_deadline-pilot_now)),
                                speculative_sector_cap_seconds=policy.speculative_sector_seconds)
                        stage_started = time.perf_counter()
                        answer = search_sectors(old_code,union,old_count=len(old_errors),n_total=n,
                            deadline=sector_deadline,memory_bytes=stage_memory_bytes,rng_seed=rng_seed,
                            max_iterations=max(0,plan.structured_iteration_limit-iterations_used),
                            max_attempts=min(policy.max_sector_candidates,
                                max(0,plan.structured_attempt_limit-attempts_used)),
                            tolerance=tolerance.kl,isometry_tolerance=tolerance.isometry,
                            convention=growth.convention,adaptive=policy.adaptive_refinement,
                            max_candidates=policy.max_sector_candidates,controller=controller)
                        controller.observe("sector",time.perf_counter()-stage_started,
                            progress=float(answer.get("verification",{}).get("success",False)) if answer.get("verification") else 0.,
                            complete=answer.get("status") in ("verified_numerical","unsupported_representation"))
                        iterations_used += int(answer.get("iterations",0))
                        attempts_used += int(answer.get("refinement_attempts",0))
                        peak_estimate = max(peak_estimate,retained_stage_bytes+int(answer.get("estimated_peak_bytes",0)))
                        decisions.extend(answer.get("decisions",[]))
                        row["sector_search"] = {key:value for key,value in answer.items()
                                                if key not in ("encoder","decisions")}
                        candidate = answer.get("encoder")
                        sector_verified = (answer.get("verification") or {}).get("success",False)
                        if candidate is not None and sector_verified:
                            checked = answer["verification"]
                            emit({"n":n,"added":added,"stage":"sector","check":checked},candidate)
                            if checked["success"]:
                                row.update(status="verified_numerical",verification=checked)
                                return finish("verified_numerical",encoder=candidate,check=checked,n=n)

                def run_implicit():
                    nonlocal iterations_used, attempts_used, peak_estimate
                    retained_stage_bytes, stage_memory_bytes = workspace()
                    implicit_deadline = stage_grant("implicit",estimated_seconds=max(.05,
                        controller.verification_seconds),competitors=int(dense_ok),
                        terminal=not dense_ok)
                    implicit_iterations=max(0,plan.structured_iteration_limit-iterations_used)
                    implicit_attempts=max(0,plan.structured_attempt_limit-attempts_used)
                    stage_started = time.perf_counter()
                    answer = search_implicit(old_code,union,old_count=len(old_errors),n_total=n,
                        deadline=implicit_deadline,memory_bytes=stage_memory_bytes,rng_seed=rng_seed,
                        max_iterations=implicit_iterations,tolerance=tolerance.kl,
                        isometry_tolerance=tolerance.isometry,
                        max_attempts=implicit_attempts,
                        adaptive=policy.adaptive_refinement,controller=controller)
                    controller.observe("implicit",time.perf_counter()-stage_started,
                        progress=float((answer.get("verification") or {}).get("success",False)),
                        complete=answer.get("status")=="verified_numerical")
                    iterations_used += int(answer.get("iterations",0))
                    attempts_used += int(answer.get("refinement_attempts",len(answer.get("attempts",[]))))
                    peak_estimate = max(peak_estimate,retained_stage_bytes+int(answer.get("estimated_peak_bytes",answer.get("estimated_memory_bytes",0))))
                    decisions.extend(answer.get("decisions",[]))
                    row.update({key:value for key,value in answer.items()
                                if key not in ("encoder","decisions","check","verification")})
                    candidate = answer.get("encoder")
                    if candidate is not None and (answer.get("verification") or {}).get("success",False):
                        checked = answer["verification"]
                        row["verification"] = checked
                        emit({"n":n,"added":added,"stage":"implicit","check":checked},candidate)
                        if checked["success"]:
                            row["status"]="verified_numerical"
                            row["seconds"]=time.perf_counter()-size_started
                            return finish("verified_numerical",encoder=candidate,check=checked,n=n)
                        row["status"]="unresolved_budget"
                    row.setdefault("reason","automatic restricted search unresolved")
                    row["unrestricted_fallback_available"] = dense_ok

                def run_conditioned(final_structured=False):
                    nonlocal iterations_used, attempts_used, peak_estimate
                    from .conditioned_solver import search_conditioned, preparation_memory_estimate
                    from .adaptive_numerics import reflection_memory_estimate, reflection_eligible
                    retained = (old_code.storage_bytes + dense_seed.nbytes + transferred.nbytes
                                + sum(v.nbytes for v, _, _ in structural_proposals))
                    # At most one complete physically measured endpoint may
                    # survive this pilot. Reserve both old/new copies during
                    # replacement, independently of native kernel workspace.
                    checkpoint_reserve = 2*transferred.nbytes
                    available = max(0, budget.memory_bytes-retained-checkpoint_reserve)
                    estimate = union.storage_bytes + preparation_memory_estimate(1 << n, len(union), old_code.K)
                    proposal_mode = "reflections"
                    proposal_estimate = union.storage_bytes + reflection_memory_estimate(
                        1 << n, old_code.K, len(union))
                    proposal_fits = (reflection_eligible(
                        1 << n, old_code.K, len(union), added, growth.convention)
                        and proposal_estimate <= available)
                    feature = dict(n=n, K=old_code.K, error_count=len(union),
                                   preparation_memory_upper_bytes=estimate,
                                   retained_bytes=retained, memory_available_bytes=available,
                                   requested_backend=policy.conditioned_backend,
                                   proposal_mode=proposal_mode, proposal_memory_upper_bytes=proposal_estimate,
                                   proposal_admitted=proposal_fits)
                    if estimate > available and not proposal_fits:
                        record("conditioned", feature,
                               "dense normalization/product/SVD workspace must fit", "skip_memory")
                        row["conditioned_search"] = dict(status="unresolved_resource",
                            reason="conditioned dense preparation exceeds aggregate memory",
                            preparation_memory_upper_bytes=estimate, iterations=0,
                            refinement_attempts=0)
                        return None
                    remaining_iterations = max(0, plan.structured_iteration_limit-iterations_used)
                    remaining_attempts = max(0, plan.structured_attempt_limit-attempts_used)
                    if not remaining_iterations or not remaining_attempts or time.perf_counter() >= plan.structured_deadline:
                        record("conditioned", feature, "shared time and work limits", "skip_budget")
                        return None
                    tick = time.perf_counter()
                    stage_deadline = stage_grant("conditioned", estimated_seconds=max(.01,
                        controller.verification_seconds), final_structured=final_structured)
                    stage_deadline = min(stage_deadline,
                        tick + policy.conditioned_fraction*max(0., size_deadline-tick))
                    baseline = transferred_check if transferred_check.get("complete") else None
                    if baseline is None:
                        try:
                            baseline = check(transferred, union, len(old_errors), reject_early=False,
                                memory_bytes=available,
                                deadline=min(stage_deadline, tick+min(.1, .05*max(0., stage_deadline-tick))))
                        except MemoryError:
                            # Progress measurement is optional, unlike final
                            # acceptance. It must not suppress general fallback.
                            baseline = None
                    checkpoint, checkpoint_check = None, None

                    def conditioned_check(candidate, **kwargs):
                        nonlocal checkpoint, checkpoint_check
                        kwargs["reject_early"] = False
                        checked = check(candidate, union, len(old_errors), **kwargs)
                        improvement = physical_progress(baseline, checked)
                        if (checked.get("complete") and not checked.get("success")
                                and checked.get("orthogonality", float("inf")) <= tolerance.isometry
                                and improvement >= .01 and time.perf_counter() < stage_deadline
                                and (checkpoint_check is None or checked["normalized_max"] < checkpoint_check["normalized_max"])):
                            checkpoint = np.array(candidate, dtype=complex, copy=True)
                            checkpoint_check = checked
                        return checked

                    # The remaining structured ceiling already excludes the
                    # general reserve. A second wall-ratio scaling can stop a
                    # cheap iteration loop before its measured time grant.
                    work = remaining_iterations
                    starts = min(2, remaining_attempts)
                    record("conditioned", feature,
                        "bounded conditioned numerical stage with original-pair acceptance",
                        "run", position="before_dense",
                        random_stream_rule="native default_rng(global_seed), seeded .20/.65 perturbations",
                        grant_seconds=max(0., stage_deadline-time.perf_counter()),
                        allocated_iterations=work, allocated_restarts=starts)
                    answer = search_conditioned(transferred, union, n=n, old_count=len(old_errors),
                        deadline=stage_deadline, memory_bytes=available,
                        max_iterations=work, max_attempts=starts, rng_seed=rng_seed,
                        tolerance=tolerance, backend=policy.conditioned_backend,
                        memory_fallback=policy.conditioned_memory_fallback,
                        proposal_mode=proposal_mode, added=added, convention=growth.convention,
                        verify=conditioned_check)
                    iterations_used += int(answer.get("iterations", 0))
                    attempts_used += int(answer.get("refinement_attempts", 0))
                    peak_estimate = max(peak_estimate, retained+checkpoint_reserve+int(answer.get("estimated_peak_bytes", 0)))
                    physical_after = checkpoint_check or answer.get("verification")
                    controller.observe("conditioned", time.perf_counter()-tick,
                        progress=physical_progress(baseline, physical_after),
                        complete=answer.get("status") in ("verified_numerical", "unresolved_resource"))
                    row["conditioned_search"] = {key:value for key,value in answer.items() if key != "encoder"}
                    row["conditioned_search"]["physical_progress"] = dict(
                        metric="complete original-pair normalized maximum",
                        baseline_complete=bool(baseline and baseline.get("complete")),
                        endpoint_complete=bool(physical_after and physical_after.get("complete")),
                        log_reduction=physical_progress(baseline, physical_after),
                        retained_candidate=checkpoint is not None,
                        optimizer_state_resumed=False)
                    if checkpoint is not None:
                        structural_proposals.append((checkpoint,
                            dict(source="conditioned_pilot", physical_verification=checkpoint_check,
                                 baseline_physical_max=baseline["normalized_max"]), "conditioned"))
                        record("conditioned_checkpoint", row["conditioned_search"]["physical_progress"],
                            "complete physical residual improvement; canonical rescore and full acceptance required",
                            "retain_one_proposal", storage_bytes=checkpoint.nbytes)
                    row["attempts"].extend(answer.get("attempts", []))
                    candidate = answer.get("encoder")
                    checked = answer.get("verification") or {}
                    if candidate is not None and checked.get("success"):
                        row.update(status="verified_numerical", verification=checked,
                                   numerical_engine=("conditioned_lm" if answer.get("selected_backend", "dense") == "dense"
                                        else "conditioned_" + answer["selected_backend"]))
                        emit({"n":n, "added":added, "stage":"conditioned", "check":checked}, candidate)
                        return candidate, checked
                    return None


                def run_constructor(kind):
                    nonlocal peak_estimate
                    if kind == "compression":
                        from .compression_constructor import propose_compression as constructor
                        stream_id = 151
                    else:
                        from .symmetry_constructor import propose_symmetry as constructor
                        stream_id = 152
                    retained = (old_code.storage_bytes + dense_seed.nbytes + transferred.nbytes
                                + sum(v.nbytes for v, _, _ in structural_proposals))
                    available = budget.memory_bytes-retained
                    if available <= 0:
                        record(kind, {"retained_bytes": retained}, "aggregate memory guard", "skip_memory")
                        return None
                    constructor_deadline = stage_grant(kind,
                        estimated_seconds=max(.01, controller.verification_seconds),
                        competitors=max(1, len(pending)))
                    tick = time.perf_counter()
                    proposed = constructor(union, old_code.K, rng=_stream(rng_seed, added, stream_id),
                        deadline=constructor_deadline, memory_bytes=available, max_candidates=2)
                    controller.observe(kind, time.perf_counter()-tick,
                        progress=len(proposed.get("candidates", ())),
                        complete=proposed.get("status") not in ("deadline", "unresolved"))
                    peak_estimate = max(peak_estimate, retained+
                        int(proposed.get("accounting", {}).get("estimated_peak_bytes", 0)))
                    record(kind, proposed.get("accounting", {}),
                        "bounded verified operator structure and completion-aware allocation",
                        proposed.get("status", "no_proposal"), reason=proposed.get("reason"),
                        details=proposed.get("decisions", []))
                    candidate_storage = sum(v.nbytes for v, _ in proposed.get("candidates", ()))
                    for candidate, provenance in proposed.get("candidates", ()):
                        check_memory = budget.memory_bytes-retained-candidate_storage
                        if check_memory <= 0 or time.perf_counter() >= plan.structured_deadline:
                            break
                        checked = check(candidate, union, len(old_errors),
                                        memory_bytes=check_memory, deadline=plan.structured_deadline)
                        if checked["success"]:
                            row.update(status="verified_numerical", verification=checked,
                                       constructor=kind)
                            emit({"n": n, "added": added, "stage": kind,
                                  "provenance": provenance, "check": checked}, candidate)
                            return finish("verified_numerical", encoder=DenseEncoder(candidate, growth.convention),
                                          check=checked, n=n)
                        structural_proposals.append((candidate, provenance, kind))
                    # Failed hypotheses cannot accept a code, but their proposed
                    # isometries may be useful starts in unrestricted refinement.
                    proposed = None

                if (added == 1 and isinstance(old_code, DenseEncoder) and dense_ok
                        and not plan.features["explicit_diagonal_union"]):
                    pending.append("intertwiner")
                if implicit_eligible:
                    pending.append("implicit")
                    record("sector", {"exact_pauli_contraction_available": True},
                           "prefer supplied compact coordinates", "skip_for_compact_representation")
                elif ((1 << n) > policy.sector_max_dimension or isinstance(old_code, SectorEncoder)
                      or plan.features["explicit_diagonal_or_sparse"]):
                    pending.append("sector")
                if dense_ok:
                    if (1 << n) <= 128:
                        pending.append("compression")
                    if (1 << n) <= 32:
                        pending.append("symmetry")
                    pending.append("conditioned")
                row["outer_router"]["eligible_stages"] = list(pending)
                while pending and time.perf_counter() < plan.structured_deadline:
                    if policy.router_mode == "fixed":
                        ranked = dict(order=list(pending), decisions=[], model="fixed")
                    else:
                        ranked = rank_stages(pending, routing_features,
                            max(0., plan.structured_deadline-time.perf_counter()),
                            observations=controller.observations, model=model)
                    order = ranked.get("order", [])
                    # A predictor may change priority, never grant eligibility.
                    if not order or set(order) != set(pending) or len(order) != len(pending):
                        order = list(pending)
                        ranked = dict(order=order, decisions=[], model="invalid_ranking_fallback")
                    row["outer_router"]["rankings"].append(ranked)
                    active_priority = {item.get("stage"): item for item in ranked.get("decisions", [])}
                    kind = order[0]
                    pending.remove(kind)
                    record("outer_router", routing_features, "budget-aware eligible stage ranking",
                           "select", stage_selected=kind, ranking=ranked)
                    if kind in ("compression", "symmetry", "conditioned"):
                        ready = ensure_dense()
                        if ready is not None:
                            return ready
                    tick = time.perf_counter()
                    outcome = None
                    try:
                        if kind == "intertwiner":
                            outcome = run_intertwiner()
                        elif kind == "sector":
                            outcome = run_sector()
                        elif kind == "implicit":
                            outcome = run_implicit()
                        elif kind == "conditioned":
                            result = run_conditioned(final_structured=not pending)
                            if result is not None:
                                candidate, checked = result
                                outcome = finish("verified_numerical", encoder=DenseEncoder(candidate,growth.convention),
                                                 check=checked, n=n)
                        else:
                            outcome = run_constructor(kind)
                    except (TimeoutError, MemoryError, UnsupportedRepresentation, NotImplementedError) as exc:
                        record(kind, {}, "bounded stage failure retains fallback", "unresolved", reason=str(exc))
                    event = dict(stage=kind, seconds=time.perf_counter()-tick,
                        verified=bool(outcome is not None and outcome.success),
                        observation=controller.observations.get(kind, {}))
                    row["outer_router"]["schedule"].append(event)
                    if outcome is not None:
                        return outcome
                row["outer_router"]["untried_stages"] = list(pending)
                if not dense_ok:
                    row.update(status="unresolved_resource",
                        reason="compact searches unresolved; unrestricted encoder/action workspace exceeds memory")
                    continue
                ready = ensure_dense()
                if ready is not None:
                    return ready
                if time.perf_counter() >= size_deadline or size_iteration_limit <= iterations_used or size_attempt_limit <= attempts_used:
                    row["reason"]="validation/preparation exhausted assigned search resources"
                    continue
                answer = search_dense(dense_seed,old_errors,additions,union,transferred,
                    added=added,convention=growth.convention,policy=policy,tolerance=tolerance,
                    deadline=size_deadline,memory_bytes=budget.memory_bytes,
                    max_iterations=max(0,size_iteration_limit-iterations_used),
                    max_attempts=max(0,size_attempt_limit-attempts_used),rng_seed=rng_seed,
                    max_starts=budget.max_fallback_starts,
                    verify=lambda candidate, **kw: check(candidate,union,len(old_errors),**kw),
                    emit=lambda event,candidate: emit({"n":n,**event},candidate),record=record,
                    proposals=structural_proposals,controller=controller)
                iterations_used += int(answer.get("iterations",0))
                attempts_used += int(answer.get("refinement_attempts",0))
                peak_estimate = max(peak_estimate,int(answer.get("estimated_peak_bytes",0)))
                prior_attempts = row.get("attempts",[])
                row.update({key:value for key,value in answer.items() if key != "encoder"})
                row["attempts"] = prior_attempts+answer.get("attempts",[])
                candidate = answer.get("encoder")
                if candidate is not None and answer.get("verification",{}).get("success"):
                    row["status"]="verified_numerical"
                    return finish("verified_numerical",encoder=DenseEncoder(candidate,growth.convention),
                                  check=answer["verification"],n=n)
                row["best_verification"]=best_check
            except TimeoutError as exc:
                row.update(status="unresolved_budget",reason=str(exc))
            except MemoryError as exc:
                row.update(status="unresolved_resource",reason=str(exc))
            except (NotImplementedError, UnsupportedRepresentation) as exc:
                row.update(status="unsupported_representation",reason=str(exc))
            finally:
                row["iterations"] = iterations_used-size_iterations_started
                row["refinement_attempts"] = attempts_used-size_attempts_started
                controller.observe("growth",time.perf_counter()-size_started,
                    progress=float(row.get("status")=="verified_numerical"),complete=row.get("status")!="unresolved_budget")
                row["seconds"]=time.perf_counter()-size_started
                row["assigned_deadline_overrun_seconds"]=max(0.0,time.perf_counter()-size_deadline)
        statuses={o["status"] for o in outcomes}
        status=("unresolved_resource" if statuses=={"unresolved_resource"} else
                "unsupported_representation" if statuses=={"unsupported_representation"} else "unresolved_budget")
        return finish(status,"No candidate passed complete original-pair verification.")
    except TimeoutError as exc:
        return finish("unresolved_budget",str(exc))
    except UnsupportedRepresentation as exc:
        return finish("unsupported_representation",str(exc))
    except (ValueError, TypeError) as exc:
        return finish("invalid_input",str(exc))
    except MemoryError as exc:
        return finish("unresolved_resource",str(exc))
    except NotImplementedError as exc:
        return finish("unsupported_representation",str(exc))
