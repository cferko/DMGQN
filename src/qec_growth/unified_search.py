"""Input-only dense proposals and resumable refinement scheduling.

The physical checker is supplied by the parent. Neither proposal scores nor
optimizer states can accept a code without that checker.
"""
from __future__ import annotations
import time
import numpy as np


def search_dense(old_matrix, old_errors, additions, union, transferred, *,
                 added, convention, policy, tolerance, deadline, memory_bytes,
                 max_iterations, max_attempts, rng_seed, verify, emit, record,
                 proposals=(), controller=None, max_starts=6):
    from .unified_objective import FastCanonicalObjective
    from .unified_proposals import branch_candidates, spectral_candidates
    from .unified_refine import refine, haar, perturb
    from .refinement_session import RefinementSession
    from .unified_scheduler import ProgressScheduler, MathematicalFeatures, ArmState
    from .candidate_pool import CandidatePool, pilot_complete, start_descriptions

    started = time.perf_counter()
    d, k = transferred.shape
    proposals = tuple(proposals)
    diverse = getattr(policy, "diverse_proposals", True)
    structural_capacity = (min(3, max(1, max_attempts-2),
                               max(1, int(getattr(policy, "max_structural_starts", 3))))
                           if diverse else 1)
    candidate_pool = CandidatePool(structural_capacity, diverse=diverse)
    # Caller-owned encoders, selected proposals and returned endpoint copies
    # coexist with objective/session work. Keep this conservative fixed reserve
    # outside every per-stage allocation estimate (not process RSS/BLAS memory).
    # Caller-provided constructor candidates remain live throughout this call.
    # Count them even if aliases coincide.
    supplied_proposal_bytes = sum(candidate.nbytes for candidate, _, _ in proposals)
    # Extra owned proposals and replacement-copy scratch stay inside the same
    # caller memory limit, reducing the available numerical workspace.
    # One additional frame can retain a promising endpoint whose independent
    # check must wait for other numerical sessions to release their workspace.
    candidate_reserve = (2*old_matrix.nbytes + (11+2*(structural_capacity-1))*transferred.nbytes
                         + supplied_proposal_bytes)
    working_memory = int(memory_bytes)-candidate_reserve
    if working_memory <= 0:
        raise MemoryError("retained seed and candidate copies exceed memory budget")
    objective = FastCanonicalObjective(union, memory_bytes=working_memory)
    objective_peak = objective.memory_estimate(d, k)["objective_bytes"]
    if objective_peak > working_memory:
        raise MemoryError("objective and retained candidates exceed memory budget")
    operator_resident = int(getattr(objective, "operator_storage_bytes", 0))
    remaining = max(0., deadline-time.perf_counter())
    search_deadline = deadline-policy.verification_reserve*remaining
    proposal_deadline = min(search_deadline, (controller.grant("dense_proposals",
        estimated_seconds=max(.01, .1*remaining), competitors=2, deadline=search_deadline)
        if controller is not None else time.perf_counter()+policy.proposal_fraction*remaining),
        time.perf_counter()+min(policy.structured_pilot_seconds, policy.proposal_fraction*remaining))
    used, launched, peak = 0, 0, candidate_reserve+objective_peak
    attempts = []
    best_proposal_loss = float("inf")
    proposal_count = 0
    proposal_started = time.perf_counter()
    live = {}
    deferred_endpoint = None

    def screened_check(candidate, loss, *, proposal_resident=0):
        """A failed necessary condition can reject; only a full check accepts."""
        if loss is None or not np.isfinite(loss):
            return dict(success=False, complete=False, status="unscored",
                        reason="no completed finite objective evaluation")
        if loss > 1.01*tolerance.kl**2:
            return dict(success=False, complete=False, status="screen_rejected",
                        canonical_loss=float(loss), reason="necessary canonical loss condition failed")
        if time.perf_counter() >= deadline:
            return dict(success=False, complete=False, status="incomplete",
                        canonical_loss=float(loss), reason="deadline before verification")
        return full_check(candidate, proposal_resident=proposal_resident)

    def resident_total():
        return sum(arm["session"].storage_bytes for arm in live.values())

    def clear_cache():
        if hasattr(objective, "clear_cache"):
            objective.clear_cache()

    def full_check(candidate, *, proposal_resident=0):
        nonlocal peak
        # Acceptance may allocate its own normalized operators and actions.
        # Release recomputable objective arrays, then deduct all remaining
        # shared operators, live numerical arms and suspended proposal work.
        clear_cache()
        retained = candidate_reserve+operator_resident+resident_total()+proposal_resident
        available = int(memory_bytes)-retained
        if available <= 0:
            raise MemoryError("retained search state leaves no independent checker workspace")
        checked = verify(candidate, memory_bytes=available, deadline=deadline, reject_early=True)
        peak = max(peak, retained+int(checked.get("estimated_peak_bytes", 0)))
        return checked

    def stream(stage, ordinal=0):
        return np.random.default_rng(np.random.SeedSequence([int(rng_seed), int(added), stage, ordinal]))

    def result(encoder=None, check=None, reason="budget or bounded attempts exhausted"):
        return dict(encoder=encoder, verification=check, iterations=used,
                    refinement_attempts=launched, estimated_peak_bytes=peak,
                    attempts=attempts, proposal_count=proposal_count, reason=reason,
                    proposal_pool=candidate_pool.snapshot(),
                    objective=type(objective).__name__,
                    compression=getattr(objective, "compression_info", None))

    def consider(candidate, provenance, kind, *, proposal_resident=0):
        nonlocal best_proposal_loss, proposal_count
        proposal_count += 1
        loss = float(objective.loss(candidate))
        # If all spectral defects pass eps, the canonical mean-square loss is
        # at most eps**2. This is only a rejection screen; it never accepts.
        checked = None
        if loss <= 1.01*tolerance.kl**2:
            try:
                checked = full_check(candidate, proposal_resident=proposal_resident)
            except MemoryError:
                # A suspended generator can temporarily occupy the checker's
                # workspace. Keep the candidate and check after closing it.
                record("proposal", {"kind": kind},
                       "independent checker must fit alongside retained state",
                       "defer_check_until_generator_released")
        retained = candidate_pool.add(candidate, loss, kind, provenance)
        best_proposal_loss = candidate_pool.best_loss
        emit({"stage": "proposal", "added": added, "kind": kind,
              "provenance": provenance, "canonical_loss": loss,
              "retained_for_refinement": retained,
              "verification": checked, "screen": "canonical necessary condition"},
             candidate if checked is not None and checked["success"] else None)
        return checked

    for candidate, provenance, kind in proposals:
        if time.perf_counter() >= search_deadline:
            break
        checked = consider(candidate, provenance, kind)
        if checked is not None and checked["success"]:
            return result(candidate, checked, "verified provided mathematical proposal")

    pools = []
    # A generator remains suspended while its candidate is scored. Reserve
    # the full objective workspace alongside its bounded construction cap.
    proposal_memory = max(0, working_memory-objective_peak)
    branch_eligible = added and k <= policy.branch_max_K and convention == "msb"
    spectral_eligible = d <= policy.sector_max_dimension
    # Reserve an opportunity for both proposal origins instead of letting the
    # first generator consume the entire proposal prefix. The ablation retains
    # the old shared deadline, while still correcting spectral attribution.
    branch_deadline = (time.perf_counter()+max(0., proposal_deadline-time.perf_counter())/2
                       if diverse and branch_eligible and spectral_eligible else proposal_deadline)
    if branch_eligible:
        pools.append(("branch", branch_candidates(old_matrix, old_errors, added,
            deadline=branch_deadline, max_candidates=policy.max_branch_candidates,
            memory_bytes=proposal_memory)))
    if spectral_eligible:
        pools.append(("spectral", spectral_candidates(tuple(additions)+tuple(old_errors.lifted(added)), k,
            rng=stream(120), deadline=proposal_deadline, memory_bytes=proposal_memory,
            max_candidates=policy.max_sector_candidates)))
    for pool_kind, pool in pools:
        pool_count, stale_count = 0, 0
        pool_started = time.perf_counter()
        for candidate, provenance in pool:
            if time.perf_counter() >= proposal_deadline:
                break
            previous_best = best_proposal_loss
            checked = consider(candidate, provenance, pool_kind, proposal_resident=proposal_memory)
            pool_count += 1
            meaningful_gain = (np.isfinite(best_proposal_loss) and
                (not np.isfinite(previous_best) or
                 previous_best-best_proposal_loss > 1e-3*max(previous_best, tolerance.kl**2)))
            stale_count = 0 if meaningful_gain else stale_count+1
            if checked is not None and checked["success"]:
                return result(candidate, checked, "verified structural proposal")
            if (pool_count >= 8
                    and stale_count >= 4):
                record("proposal", {"pilot_candidates": pool_count,
                    "candidates_without_meaningful_gain": stale_count,
                    "best_canonical_loss": best_proposal_loss,
                    "elapsed_seconds": time.perf_counter()-pool_started},
                    "after eight probes, stop four without 0.1 percent best-loss reduction",
                    "stop_low_marginal_progress")
                break
    # Explicitly close suspended generators before refinement and checking.
    for _, pool in pools:
        pool.close()
    pools.clear()
    retained_proposals = candidate_pool.candidates
    for item in retained_proposals:
        if item.loss <= 1.01*tolerance.kl**2 and time.perf_counter() < deadline:
            checked = full_check(item.frame)
            if checked["success"]:
                return result(item.frame, checked, "verified released-workspace proposal")
    if controller is not None:
        controller.observe("dense_proposals", time.perf_counter()-proposal_started,
                           progress=0., complete=True)
    record("proposal", {"count": proposal_count, "lowest_loss": best_proposal_loss if proposal_count else None,
                        "retained": candidate_pool.snapshot()},
           "bounded structural pool, cheap loss screen, mandatory full acceptance check",
           "screen_complete", seconds=time.perf_counter()-started)

    # Candidate descriptions are lazy: unstarted arms allocate no encoders.
    total_slots = min(max_attempts, max_starts)
    descriptions = start_descriptions(total_slots, retained_proposals, max_slots=max_starts)

    def initial(kind, ordinal):
        if kind == "warm":
            return perturb(transferred, policy.perturbations[ordinal % len(policy.perturbations)], stream(200, ordinal))
        if kind == "haar":
            return haar(d, k, stream(210, ordinal))
        return retained_proposals[ordinal].frame.copy()

    # Single-step work budgets use the batch engine.
    if max_iterations <= 1:
        for index, (kind, ordinal) in enumerate(descriptions):
            now = time.perf_counter()
            if now >= search_deadline or used >= max_iterations:
                break
            slots_left = len(descriptions)-index
            seconds = (search_deadline-now)/slots_left
            answer = refine(objective, initial(kind, ordinal),
                deadline=min(search_deadline, now+seconds),
                max_iterations=max(1, (max_iterations-used)//slots_left),
                tolerance=tolerance.kl, adaptive=policy.adaptive_refinement,
                memory_bytes=working_memory)
            used += int(answer.get("iterations", 0))
            launched += 1
            candidate = answer["encoder"]
            estimates = answer.get("memory_estimate", {})
            peak = max(peak, candidate_reserve+int(estimates.get(
                "lm_bytes" if answer.get("linear_solves", 0) else "objective_bytes", objective_peak)))
            checked = screened_check(candidate, answer.get("loss"))
            entry = {key: value for key, value in answer.items() if key != "encoder"}
            entry.update(kind=kind, ordinal=ordinal, verification=checked)
            attempts.append(entry)
            emit({"stage": "refinement", "added": added, **entry}, candidate if checked["success"] else None)
            if checked["success"]:
                return result(candidate, checked, "verified equal-allocation refinement")
        return result()

    scheduler = ProgressScheduler(MathematicalFeatures(d, k, len(union)), seed=rng_seed+added,
        chunk_iterations=policy.scheduler_chunk_iterations)
    next_description = 0
    max_live = min(policy.max_live_sessions, total_slots)

    def piloted(arm):
        return pilot_complete(iterations=arm["session"].iterations, chunks=arm["chunks"],
                              seconds=arm["seconds"], chunk_iterations=policy.scheduler_chunk_iterations)

    def pilot_quality(arm):
        """Compare completed short trials by measured progress, then endpoint."""
        progress = sum(row[0] for row in arm["recent"])
        seconds = sum(row[1] for row in arm["recent"])
        loss = arm["session"].loss
        return (progress/max(seconds, arm["step_seconds"], 1e-3),
                -float("inf") if loss is None else -loss)

    def fill():
        nonlocal next_description, launched, peak
        while len(live) < max_live and next_description < len(descriptions):
            if time.perf_counter() >= search_deadline or used >= max_iterations:
                return
            kind, ordinal = descriptions[next_description]
            arm_id = str(next_description)
            # Full objective estimates include shared normalized operators and
            # cached actions; each arm additionally retains its own solver state.
            available = working_memory-resident_total()
            if objective.memory_estimate(d, k)["objective_bytes"]+4*transferred.nbytes > available:
                if live:
                    return
                next_description += 1
                record("scheduler", {"kind": kind, "available_bytes": available},
                       "aggregate retained state and scratch guard", "skip_memory")
                continue
            candidate = initial(kind, ordinal)
            try:
                session = RefinementSession(objective, candidate, tolerance=tolerance.kl,
                    adaptive=policy.adaptive_refinement, memory_bytes=available,
                    first_order_limit=40)
            except MemoryError:
                if live:
                    return
                next_description += 1
                continue
            next_description += 1
            launched += 1
            live[arm_id] = dict(session=session, kind=kind, ordinal=ordinal,
                initial_loss=None, seconds=0., step_seconds=0., chunks=0,
                recent=[], plateau_chunks=0)
            peak = max(peak, candidate_reserve+resident_total()-session.storage_bytes+session.next_peak_bytes)

    def close_arm(arm_id, reason):
        """Release numerical state before a possibly affordable acceptance check."""
        nonlocal deferred_endpoint
        a = live.pop(arm_id)
        session = a.pop("session")
        loss = session.loss
        need_candidate = loss is not None and np.isfinite(loss) and loss <= 1.01*tolerance.kl**2
        candidate = session.encoder if need_candidate else None
        entry = dict(kind=a["kind"], ordinal=a["ordinal"], iterations=session.iterations,
            evaluations=session.evaluations, seconds=a["seconds"], chunks=a["chunks"],
            loss=loss, termination=reason, history=session.history,
            decisions=session.decisions, plateau_chunks=a["plateau_chunks"],
            pilot_complete=piloted({**a, "session": session}) if diverse else None,
            optimizer_state="preserved_between_chunks")
        del session
        try:
            checked = screened_check(candidate, loss)
        except MemoryError:
            # Other paused arms can occupy workspace needed by the physical
            # checker. Preserve one best-scoring endpoint until finalization;
            # never discard the entire search or accept an optimizer score.
            checked = dict(success=False, complete=False, status="deferred_memory",
                           reason="independent check awaits release of paused sessions")
            if deferred_endpoint is None or loss < deferred_endpoint[1]:
                deferred_endpoint = (candidate, loss, arm_id, entry)
            record("scheduler", {"arm_id": arm_id, "canonical_loss": loss},
                   "one reserved endpoint survives temporary checker workspace exhaustion",
                   "defer_independent_verification")
        entry["verification"] = checked
        attempts.append(entry)
        emit({"stage": "scheduled_endpoint", "added": added, "arm_id": arm_id, **entry},
             candidate if checked["success"] else None)
        return candidate, checked

    fill()
    while live and used < max_iterations and time.perf_counter() < search_deadline:
        # The live registry owns paused numerical states. Do not retain a
        # removed arm through aliases from the preceding scheduling round.
        session = arm = None
        # A fixed live-session cap must not hide every later structural start
        # behind indefinitely running warm arms. Once the current arms have
        # bounded real pilots, retire the weakest measured trial to admit the
        # next start. Keep an unrestricted live arm for the half-chunk reserve.
        if (diverse and len(retained_proposals) > 1 and next_description < len(descriptions)
                and all(piloted(a) for a in live.values())):
            unrestricted_count = sum(a["kind"] in ("warm", "haar") for a in live.values())
            victims = [key for key, a in live.items()
                       if a["kind"] not in ("warm", "haar") or unrestricted_count > 1]
            if victims:
                victim = min(victims, key=lambda key: (*pilot_quality(live[key]), key))
                record("scheduler", {"arm_id": victim, "kind": live[victim]["kind"],
                       "next_kind": descriptions[next_description][0],
                       "pilot_seconds": live[victim]["seconds"],
                       "pilot_iterations": live[victim]["session"].iterations},
                       "bounded pilots admit diverse starts within the existing session and attempt caps",
                       "retire_after_pilot")
                candidate, checked = close_arm(victim, "retired_after_bounded_pilot")
                if checked["success"]:
                    return result(candidate, checked, "verified bounded pilot endpoint")
                fill()
        states = [ArmState(arm_id, a["kind"], estimated_peak_bytes=a["session"].next_peak_bytes,
            resident_bytes=a["session"].storage_bytes, initial_loss=a["initial_loss"],
            current_loss=a["session"].loss, elapsed_seconds=a["seconds"],
            step_seconds=a["step_seconds"], iterations=a["session"].iterations,
            finished=a["session"].finished,
            recent_log_reduction=sum(r[0] for r in a["recent"]) if a["recent"] else None,
            recent_seconds=sum(r[1] for r in a["recent"]), plateau_chunks=a["plateau_chunks"],
            target_loss=tolerance.kl**2, stage=a["session"].stage,
            pilot_complete=piloted(a) if diverse and len(retained_proposals) > 1 else True)
            for arm_id, a in live.items()]
        decision = scheduler.choose(states, remaining_seconds=max(0., search_deadline-time.perf_counter()),
            memory_bytes=working_memory, remaining_iterations=max_iterations-used)
        if decision is None:
            # Free only recomputable scratch, retaining numerical state.
            released = sum(a["session"].release_cached_workspace() for a in live.values())
            if released:
                continue
            # One active arm can fit even when every arm plus the other
            # residents cannot. Retire a paused resident instead of ending the
            # whole search. Do not evict for a depleted time/work budget.
            total_resident = resident_total()
            memory_blocked = any(total_resident-s.resident_bytes+s.estimated_peak_bytes > working_memory
                                 for s in states)
            if memory_blocked and len(live) > 1:
                victim = max(live, key=lambda key: (live[key]["session"].storage_bytes,
                                                   live[key]["plateau_chunks"], key))
                record("scheduler", {"arm_id": victim, "resident_bytes": total_resident},
                       "release a paused resident so an eligible numerical stage can run",
                       "retire_for_workspace")
                candidate, checked = close_arm(victim, "retired_for_workspace")
                if checked["success"]:
                    return result(candidate, checked, "verified released-workspace endpoint")
                continue
            break
        arm = live[decision.arm_id]
        session = arm["session"]
        record("scheduler", decision.features, decision.rule, "resume_arm",
               arm_id=decision.arm_id, kind=arm["kind"], scores=decision.scores,
               masks=decision.masks, quantum_seconds=decision.quantum_seconds)
        tick = time.perf_counter()
        previous_stage = session.stage
        chunk_deadline = min(search_deadline, tick+decision.quantum_seconds)
        answer = session.advance(max_iterations=min(decision.chunk_iterations, max_iterations-used),
            deadline=chunk_deadline,
            memory_bytes=working_memory-(resident_total()-session.storage_bytes))
        elapsed = time.perf_counter()-tick
        delta = int(answer.get("delta_iterations", 0))
        used += delta
        arm["seconds"] += elapsed
        arm["chunks"] += 1
        arm["step_seconds"] = elapsed/max(1, delta)
        progress = max(0., float(answer.get("progress", {}).get("log_reduction", 0.)))
        arm["recent"].append((progress, elapsed, delta))
        arm["recent"] = arm["recent"][-3:]
        # Failed/incomplete line searches are not completed plateau evidence.
        if progress >= 1e-4:
            arm["plateau_chunks"] = 0
        elif delta >= 4 and previous_stage == "gauss_newton":
            arm["plateau_chunks"] += 1
        if arm["initial_loss"] is None:
            arm["initial_loss"] = answer.get("progress", {}).get("initial_loss", session.loss)
        peak = max(peak, candidate_reserve+resident_total()-session.storage_bytes+session.next_peak_bytes)
        candidate = None
        checked = None
        retire_plateau = (session.iterations >= 64
            and arm["plateau_chunks"] >= 3 and session.loss is not None
            and sum(r[0] for r in arm["recent"]) < 3e-4
            and session.loss > 1e4*tolerance.kl**2)
        if session.finished or retire_plateau:
            reason = "recent_progress_plateau" if retire_plateau else answer.get("termination")
            # Drop local references before close_arm computes resident memory.
            session = arm = None
            candidate, checked = close_arm(decision.arm_id, reason)
            if checked["success"]:
                return result(candidate, checked, "verified resumable refinement")
            fill()
            continue
        if session.loss is not None and session.loss <= 1.01*tolerance.kl**2:
            candidate = session.encoder
            try:
                checked = screened_check(candidate, session.loss)
            except MemoryError:
                # Its released-state endpoint will be considered at finalization.
                checked = dict(success=False, complete=False, status="deferred_memory")
            emit({"stage": "scheduled_endpoint", "kind": arm["kind"], "added": added,
                  "arm_id": decision.arm_id, "verification": checked,
                  "iterations": session.iterations, "chunks": arm["chunks"]}, candidate if checked["success"] else None)
            if checked["success"]:
                attempts.append(dict(kind=arm["kind"], ordinal=arm["ordinal"],
                    iterations=session.iterations, evaluations=session.evaluations,
                    chunks=arm["chunks"], seconds=arm["seconds"], verification=checked,
                    termination=answer.get("termination"), history=session.history,
                    decisions=session.decisions, optimizer_state="preserved_between_chunks"))
                return result(candidate, checked, "verified resumable refinement")
    # Unscored or provably failing candidates do not need an expensive checker.
    # Every potentially accepted endpoint still requires every physical pair.
    session = arm = None
    for arm_id in list(live):
        candidate, checked = close_arm(arm_id, "scheduler_budget_or_resource_stop")
        if checked["success"]:
            return result(candidate, checked, "verified final scheduled endpoint")
    if deferred_endpoint is not None:
        candidate, loss, arm_id, entry = deferred_endpoint
        try:
            checked = screened_check(candidate, loss)
        except MemoryError:
            checked = dict(success=False, complete=False, status="unresolved_memory",
                           reason="independent checker exceeds workspace even after releasing sessions")
        entry["verification"] = checked
        entry["verification_retried_after_releasing_sessions"] = True
        emit({"stage": "deferred_endpoint", "added": added, "arm_id": arm_id,
              "kind": entry["kind"], "verification": checked},
             candidate if checked["success"] else None)
        if checked["success"]:
            return result(candidate, checked, "verified endpoint after releasing numerical sessions")
    return result()
