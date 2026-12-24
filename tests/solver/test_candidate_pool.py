"""Diverse proposal admission, bounded pilots and independent acceptance."""
import os
import time
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from qec_growth.candidate_pool import CandidatePool, pilot_complete, start_descriptions, subspace_distance
from qec_growth.policy import DEFAULT_POLICY
from qec_growth.unified_operators import IdentityOperator, PauliOperator
from qec_growth.unified_refine import haar
from qec_growth.unified_scheduler import ArmState, MathematicalFeatures, ProgressScheduler
from qec_growth.unified_search import search_dense
from qec_growth.unified_types import ErrorSet, Tolerances
from qec_growth.unified_verify import verify_encoder


def frame(first, dimension=8):
    return np.eye(dimension, dtype=complex)[:, first:first+2]


class CandidatePoolTests(unittest.TestCase):
    def test_preserves_best_plus_distinct_sources_and_subspaces(self):
        pool = CandidatePool(3)
        pool.add(frame(0), .01, "branch", {"source": 0})
        near = frame(0)*np.cos(.01) + frame(2)*np.sin(.01)
        pool.add(near, .011, "branch", {"source": 1})
        pool.add(frame(2), .1, "spectral", {"source": 2})
        pool.add(frame(4), .2, "conditioned", {"source": 3})
        self.assertEqual([item.kind for item in pool.candidates], ["branch", "spectral", "conditioned"])
        self.assertEqual(pool.best_loss, .01)
        self.assertEqual(pool.storage_bytes, 3*frame(0).nbytes)

    def test_deduplicates_logical_gauge_and_owns_frames(self):
        pool = CandidatePool(3)
        original = frame(0)
        pool.add(original, .1, "branch", {})
        rotation = np.array([[0, 1j], [1, 0]], dtype=complex)
        self.assertLess(subspace_distance(original, original @ rotation), 1e-12)
        pool.add(original @ rotation, .1, "spectral", {})
        self.assertEqual(len(pool.candidates), 1)
        self.assertEqual(pool.candidates[0].sources, ("branch", "spectral"))
        original[:] = 0
        np.testing.assert_allclose(pool.candidates[0].frame.conj().T @ pool.candidates[0].frame, np.eye(2))
        self.assertFalse(pool.candidates[0].frame.flags.writeable)

    def test_ablation_keeps_only_lowest_loss(self):
        pool = CandidatePool(3, diverse=False)
        for index, loss in enumerate((.2, .1, .3)):
            pool.add(frame(2*index), loss, ("branch", "spectral", "conditioned")[index], {})
        self.assertEqual(len(pool.candidates), 1)
        self.assertEqual(pool.candidates[0].kind, "spectral")

    def test_attempt_cap_and_both_unrestricted_origins(self):
        pool = CandidatePool(3)
        for index, kind in enumerate(("branch", "spectral", "conditioned")):
            pool.add(frame(2*index), .1+index, kind, {})
        for count in range(8):
            starts = start_descriptions(count, pool.candidates)
            self.assertEqual(len(starts), min(count, 6))
            if count >= 2:
                self.assertEqual(starts[:2], [("warm", 0), ("haar", 0)])
        self.assertEqual([kind for kind, _ in start_descriptions(6, pool.candidates)],
                         ["warm", "haar", "branch", "spectral", "conditioned", "warm"])

    def test_pilot_is_more_than_an_initial_score_but_bounded(self):
        self.assertFalse(pilot_complete(iterations=8, chunks=1, seconds=.01, chunk_iterations=8))
        self.assertTrue(pilot_complete(iterations=16, chunks=2, seconds=.02, chunk_iterations=8))
        self.assertTrue(pilot_complete(iterations=0, chunks=4, seconds=.01, chunk_iterations=8))
        self.assertTrue(pilot_complete(iterations=0, chunks=1, seconds=.25, chunk_iterations=8))

    def test_scheduler_preserves_half_chunks_during_structured_pilots(self):
        scheduler = ProgressScheduler(MathematicalFeatures(8, 2, 1), seed=4)
        selected = []
        for _ in range(20):
            arms = [ArmState(str(i), kind, pilot_complete=False, step_seconds=.001,
                             estimated_peak_bytes=1, current_loss=.1)
                    for i, kind in enumerate(("warm", "haar", "spectral"))]
            decision = scheduler.choose(arms, remaining_seconds=5, memory_bytes=1024,
                                        remaining_iterations=160)
            selected.append(arms[int(decision.arm_id)].kind)
            self.assertGreaterEqual(sum(kind in ("warm", "haar") for kind in selected),
                                    (len(selected)+1)//2)
        self.assertIn("spectral", selected)


class FakeObjective:
    operator_storage_bytes = 0
    def __init__(self, *args, **kwargs):
        pass
    def memory_estimate(self, *args):
        return {"objective_bytes": 1024}
    def loss(self, candidate):
        return .1 + float(np.sum(np.arange(candidate.shape[0])[:, None]*abs(candidate)**2))/100
    def clear_cache(self):
        pass


class FakeSession:
    def __init__(self, objective, initial, **kwargs):
        self._frame = initial.copy()
        self._loss = objective.loss(initial)
        self.iterations = self.evaluations = 0
        self.storage_bytes = self.next_peak_bytes = self.estimated_peak_bytes = 1024
        self.history = self.decisions = []
        self.stage = "first_order"
        self.finished = False
    @property
    def encoder(self):
        return self._frame.copy()
    @property
    def loss(self):
        return self._loss
    def release_cached_workspace(self):
        return 0
    def advance(self, *, max_iterations, deadline, memory_bytes):
        count = min(8, max_iterations)
        before = self._loss
        self._loss *= .9
        self.iterations += count
        self.evaluations += count
        return dict(delta_iterations=count, progress=dict(initial_loss=before, log_reduction=.1),
                    termination="pilot")


class DenseAdmissionTests(unittest.TestCase):
    def run_search(self, *, diverse=True, attempts=6, iterations=160, verify=None,
                   generated=False, seconds=10, objective=FakeObjective, session=FakeSession,
                   start_limit=None):
        policy = SimpleNamespace(**vars(DEFAULT_POLICY))
        policy.diverse_proposals = diverse
        policy.max_structural_starts = 3
        proposals = [(frame(2*i), {"source": kind}, kind)
                     for i, kind in enumerate(("branch", "spectral", "conditioned"))]
        events, decisions, checks = [], [], []
        def checker(candidate, **kwargs):
            checks.append(kwargs)
            return dict(success=False, complete=True, estimated_peak_bytes=512)
        def branch(*args, **kwargs):
            yield frame(0), {"kind": "coherent_flag"}
        def spectral(*args, **kwargs):
            yield frame(2), {"kind": "spectral_block"}
        def empty(*args, **kwargs):
            yield from ()
        old = ErrorSet([IdentityOperator(2)])
        union = ErrorSet([IdentityOperator(3)])
        with (patch("qec_growth.unified_objective.FastCanonicalObjective", objective),
              patch("qec_growth.refinement_session.RefinementSession", session),
              patch("qec_growth.unified_proposals.branch_candidates", branch if generated else empty),
              patch("qec_growth.unified_proposals.spectral_candidates", spectral if generated else empty)):
            answer = search_dense(frame(0, 4), old, union, union, frame(0), added=1,
                convention="msb", policy=policy, tolerance=Tolerances(),
                deadline=time.perf_counter()+seconds, memory_bytes=2**20,
                max_iterations=iterations, max_attempts=attempts, rng_seed=7,
                verify=checker if verify is None else verify,
                emit=lambda event, encoder=None: events.append(event),
                record=lambda *args, **kwargs: decisions.append((args, kwargs)),
                proposals=() if generated else proposals,
                **({} if start_limit is None else {"max_starts": start_limit}))
        return answer, events, decisions, checks

    def test_queued_structural_starts_receive_real_pilots_with_three_live_slots(self):
        answer, events, decisions, checks = self.run_search()
        self.assertEqual(answer["refinement_attempts"], 6)
        self.assertLessEqual(answer["iterations"], 160)
        by_kind = {entry["kind"]: entry for entry in answer["attempts"]}
        for kind in ("branch", "spectral", "conditioned"):
            self.assertIn(kind, by_kind)
            self.assertGreaterEqual(by_kind[kind]["iterations"], 16)
        scheduled = [kw["kind"] for args, kw in decisions if args[0] == "scheduler" and args[3] == "resume_arm"]
        for end in range(1, len(scheduled)+1):
            self.assertGreaterEqual(sum(kind in ("warm", "haar") for kind in scheduled[:end]), (end+1)//2)
        self.assertIsNone(answer["encoder"])

    def test_branch_and_spectral_generators_have_distinct_attribution(self):
        answer, events, decisions, checks = self.run_search(generated=True)
        proposal_events = [event for event in events if event["stage"] == "proposal"]
        self.assertEqual([event["kind"] for event in proposal_events], ["branch", "spectral"])
        self.assertEqual({entry["kind"] for entry in answer["proposal_pool"]["candidates"]}, {"branch", "spectral"})

    def test_ablation_retains_previous_single_proposal_behavior(self):
        answer, events, decisions, checks = self.run_search(diverse=False)
        self.assertEqual(len(answer["proposal_pool"]["candidates"]), 1)
        self.assertFalse(any(args[3] == "retire_after_pilot" for args, kw in decisions))

    def test_start_limit_respects_remaining_attempts(self):
        for attempts, limit, expected in ((10, None, 6), (10, 8, 8), (4, 8, 4), (10, 0, 0)):
            with self.subTest(attempts=attempts, limit=limit):
                answer, *_ = self.run_search(
                    attempts=attempts, start_limit=limit, iterations=512,
                )
                self.assertEqual(answer["refinement_attempts"], expected)

    def test_attempt_and_expired_deadline_limits(self):
        answer, *_ = self.run_search(attempts=2, iterations=17)
        self.assertLessEqual(answer["refinement_attempts"], 2)
        self.assertLessEqual(answer["iterations"], 17)
        answer, *_ = self.run_search(seconds=-1)
        self.assertEqual(answer["refinement_attempts"], 0)
        self.assertEqual(answer["iterations"], 0)

    def test_zero_optimizer_loss_cannot_bypass_full_verification(self):
        class ZeroObjective(FakeObjective):
            def loss(self, candidate):
                return 0.
        answer, events, decisions, checks = self.run_search(objective=ZeroObjective, iterations=32)
        self.assertTrue(checks)
        self.assertIsNone(answer["encoder"])
        self.assertIsNone(answer["verification"])
        self.assertTrue(all(check["memory_bytes"] < 2**20 for check in checks))

    def test_promising_endpoint_waits_for_other_sessions_to_release_memory(self):
        class TerminalSession(FakeSession):
            created = 0
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.ordinal = type(self).created
                type(self).created += 1
            def advance(self, **kwargs):
                answer = super().advance(**kwargs)
                self.finished = True
                if self.ordinal == 0:
                    self._loss = 0.
                return answer
        for accepted in (True, False, None):
            with self.subTest(physical_checker_accepts=accepted):
                TerminalSession.created = 0
                calls = []
                def checker(candidate, **kwargs):
                    calls.append(kwargs["memory_bytes"])
                    if accepted is None or kwargs["memory_bytes"] < 2**20-4864-512:
                        raise MemoryError("checker cannot coexist with retained workspace")
                    return dict(success=accepted, complete=True, estimated_peak_bytes=2**20-4864-512)
                answer, events, decisions, _ = self.run_search(
                    session=TerminalSession, verify=checker)
                if accepted:
                    self.assertIsNotNone(answer["encoder"])
                    self.assertTrue(answer["verification"]["success"])
                    self.assertTrue(answer["verification"]["complete"])
                else:
                    self.assertIsNone(answer["encoder"])
                    self.assertIsNone(answer["verification"])
                self.assertGreaterEqual(len(calls), 2)
                self.assertLess(calls[0], calls[-1])
                self.assertLessEqual(answer["estimated_peak_bytes"], 2**20)
                self.assertEqual(answer["refinement_attempts"], 6)
                self.assertEqual(answer["iterations"], 48)
                self.assertTrue(any(event["stage"] == "deferred_endpoint" for event in events))

    def test_real_refinement_keeps_complete_physical_acceptance(self):
        old = ErrorSet([IdentityOperator(2)])
        new = ErrorSet([PauliOperator("IX"), PauliOperator("IZ")])
        union = ErrorSet([*old, *new])
        base = frame(0, 4)
        proposals = [(haar(4, 2, np.random.default_rng(seed)), {"seed": seed}, kind)
                     for seed, kind in ((31, "branch"), (32, "spectral"), (33, "conditioned"))]
        answer = search_dense(base, old, new, union, base, added=0, convention="msb",
            policy=replace(DEFAULT_POLICY, sector_max_dimension=1), tolerance=Tolerances(),
            deadline=time.perf_counter()+5, memory_bytes=64*2**20,
            max_iterations=512, max_attempts=6, rng_seed=23,
            verify=lambda candidate, **kwargs: verify_encoder(candidate, union, old_count=1, **kwargs),
            emit=lambda *args, **kwargs: None, record=lambda *args, **kwargs: None,
            proposals=proposals)
        self.assertIsNotNone(answer["verification"])
        self.assertTrue(answer["verification"]["success"])
        self.assertTrue(answer["verification"]["complete"])
        self.assertEqual(answer["verification"]["ordered_pairs_checked"], 9)
        self.assertLessEqual(answer["iterations"], 512)
        self.assertLessEqual(answer["refinement_attempts"], 6)
        self.assertLessEqual(answer["estimated_peak_bytes"], 64*2**20)


if __name__ == "__main__":
    unittest.main()
