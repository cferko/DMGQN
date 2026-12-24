"""Production routing invariants and independent physical acceptance checks."""
import os
import unittest
from unittest.mock import patch

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from qec_growth import DenseEncoder, ErrorSet, GrowthSpec, ResourceBudget, Tolerances
from qec_growth.policy import DEFAULT_POLICY
from qec_growth.global_controller import BudgetController
from qec_growth.portfolio_router import make_plan, structural_features, physical_progress
from qec_growth.unified_operators import (DiagonalOperator, IdentityOperator, DenseOperator,
                                        TensorOperator, ScaledOperator)
from qec_growth.unified import _extend_code


class RouterTests(unittest.TestCase):
    def plan(self, **changes):
        args = dict(now=10., deadline=110., dense_available=True,
            iterations_used=10, attempts_used=2, iteration_limit=110, attempt_limit=14,
            errors=[IdentityOperator(2)], policy=DEFAULT_POLICY)
        args.update(changes)
        return make_plan(**args)

    def test_protected_limits_and_measured_pilots(self):
        plan = self.plan()
        self.assertEqual(plan.structured_deadline, 60.)
        self.assertEqual(plan.structured_iteration_limit, 60)
        self.assertEqual(plan.structured_attempt_limit, 8)
        now = [10.]
        controller = BudgetController(110., clock=lambda: now[0])
        for index in range(12):
            end = plan.grant(controller, "stage"+str(index), estimated_seconds=100., competitors=1)
            self.assertLessEqual(end, min(now[0]+5., 60.))
            now[0] = max(now[0], end)
        self.assertLessEqual(now[0], 60.)

    def test_tiny_and_compact_only_budgets(self):
        tiny = self.plan(iteration_limit=11, attempt_limit=3)
        self.assertEqual(tiny.structured_iteration_limit, 10)
        self.assertEqual(tiny.structured_attempt_limit, 2)
        compact = self.plan(dense_available=False)
        self.assertEqual(compact.structured_deadline, 110.)
        self.assertEqual(compact.structured_iteration_limit, 110)
        self.assertEqual(compact.structured_attempt_limit, 14)

    def test_pilot_cap_is_applied_after_full_prefix_allocation(self):
        plan = self.plan()
        controller = BudgetController(110., clock=lambda: 10.)
        end = plan.grant(controller, "constructor", estimated_seconds=.01, competitors=1)
        self.assertEqual(end, 15.)
        self.assertEqual(controller.events[-1]["grant_seconds"], 5.)
        self.assertGreater(controller.events[-1]["uncapped_grant_seconds"], 24.)
        self.assertFalse(controller.events[-1]["final_structured_stage"])

    def test_final_structured_stage_uses_prefix_not_general_reserve(self):
        plan = self.plan()
        controller = BudgetController(110., clock=lambda: 25.)
        end = plan.grant(controller, "conditioned", estimated_seconds=.01, final_structured=True)
        self.assertGreater(end, 59.9)
        self.assertLessEqual(end, plan.structured_deadline)
        self.assertGreaterEqual(plan.deadline-end, 50.)
        self.assertTrue(controller.events[-1]["final_structured_stage"])
        self.assertIsNone(controller.events[-1]["pilot_cap_seconds"])

    def test_structural_features_handle_lifts_without_dense_conversion(self):
        diagonal = DiagonalOperator(np.array([0., 1., 2., 3.]))
        lifted = TensorOperator(ScaledOperator(diagonal, 2), IdentityOperator(1))
        flags = structural_features([IdentityOperator(3), lifted])
        self.assertTrue(flags["explicit_diagonal_union"])
        self.assertTrue(flags["explicit_diagonal_or_sparse"])
        dense = structural_features([DenseOperator(np.eye(8))])
        self.assertFalse(dense["explicit_diagonal_or_sparse"])

    def test_small_diagonal_sector_routes_and_checks_every_physical_product(self):
        # Unknown protected coordinates are inferred from the literal operator.
        # The starting encoder is random and does not satisfy the new errors.
        rng = np.random.default_rng(73)
        n, k = 4, 3
        q = np.linalg.qr(rng.normal(size=(16, k))+1j*rng.normal(size=(16, k)))[0]
        base = DenseEncoder(q)
        values = np.arange(16, dtype=float)
        values[[2, 5, 9, 12]] = -.7
        old = ErrorSet([IdentityOperator(n)])
        new = ErrorSet([DiagonalOperator(values)])
        result = _extend_code(base, old, new, growth=GrowthSpec(),
            budget=ResourceBudget(5., max_attempts=12, max_iterations=500),
            tolerance=Tolerances(), rng_seed=24)
        self.assertTrue(result.success, result.message)
        self.assertIn("sector_search", result.size_outcomes[0])
        v = result.encoder.materialize()
        self.assertLess(np.linalg.norm(v.conj().T@v-np.eye(k), 2), 1e-8)
        matrices = (np.eye(16), np.diag(values)/np.max(abs(values)))
        for a in matrices:
            for b in matrices:
                compression = v.conj().T@a.conj().T@b@v
                defect = compression-np.eye(k)*np.trace(compression)/k
                self.assertLess(np.linalg.norm(defect, 2), 1e-8)
        self.assertTrue(result.verification["complete"])
        self.assertEqual(result.verification["ordered_pairs_checked"], 4)

    def test_structured_work_cannot_consume_general_refinement_allowance(self):
        rng = np.random.default_rng(73)
        old = ErrorSet([IdentityOperator(3)])
        new = ErrorSet([DenseOperator(rng.normal(size=(8, 8))+1j*rng.normal(size=(8, 8)))])
        grants = {}

        def conditioned(*args, **kwargs):
            grants["structured"] = kwargs
            return dict(status="unresolved_budget", iterations=kwargs["max_iterations"],
                        refinement_attempts=kwargs["max_attempts"])

        def general(*args, **kwargs):
            grants["general"] = kwargs
            return dict(iterations=kwargs["max_iterations"], refinement_attempts=kwargs["max_attempts"])

        no_proposals = dict(status="no_proposal", candidates=(), accounting={})
        with (patch("qec_growth.compression_constructor.propose_compression", return_value=no_proposals),
              patch("qec_growth.symmetry_constructor.propose_symmetry", return_value=no_proposals),
              patch("qec_growth.conditioned_solver.search_conditioned", side_effect=conditioned),
              patch("qec_growth.unified_search.search_dense", side_effect=general)):
            result = _extend_code(DenseEncoder(np.eye(8)[:, :2]), old, new, growth=GrowthSpec(),
                budget=ResourceBudget(5., max_attempts=12, max_iterations=1000), rng_seed=24)
        self.assertEqual(result.accounting["iterations"], 1000)
        self.assertEqual(result.accounting["refinement_attempts"], 12)
        self.assertLessEqual(grants["structured"]["max_iterations"], 500)
        self.assertEqual(grants["structured"]["max_iterations"], 500)
        self.assertLessEqual(grants["structured"]["max_attempts"], 6)
        self.assertGreaterEqual(grants["general"]["max_iterations"], 500)
        self.assertGreaterEqual(grants["general"]["max_attempts"], 6)
        self.assertGreater(grants["general"]["deadline"], grants["structured"]["deadline"])
        self.assertFalse(result.success)

    def test_incomplete_checker_never_accepts_a_sector_result(self):
        old = ErrorSet([IdentityOperator(3)])
        new = ErrorSet([DiagonalOperator(np.arange(8))])
        candidate = DenseEncoder(np.eye(8)[:, :2])
        forged = dict(encoder=candidate, verification=dict(success=True, complete=False))
        with patch("qec_growth.unified_sector.search_sectors", return_value=forged):
            result = _extend_code(candidate, old, new, growth=GrowthSpec(),
                budget=ResourceBudget(2., max_attempts=12, max_iterations=100), rng_seed=24)
        self.assertFalse(result.success)
        self.assertIsNone(result.encoder)

    def test_physical_progress_requires_two_completed_common_metrics(self):
        before = dict(complete=True, normalized_max=.5)
        self.assertEqual(physical_progress(before, dict(complete=False, normalized_max=.01)), 0.)
        self.assertEqual(physical_progress(before, dict(complete=True, normalized_max=float("inf"))), 0.)
        self.assertEqual(physical_progress(before, dict(complete=True, normalized_max=.6)), 0.)
        self.assertGreater(physical_progress(before, dict(complete=True, normalized_max=.05)), 2.)

    def test_checked_conditioned_improvement_is_proposal_not_acceptance(self):
        old = ErrorSet([IdentityOperator(3)])
        new = ErrorSet([DenseOperator(np.diag(np.repeat(np.arange(4), 2)))])
        seed = np.eye(8, dtype=complex)[:, [0, 4]]
        candidate = np.zeros((8, 2), dtype=complex)
        candidate[0, 0], candidate[2, 0] = np.cos(.1), np.sin(.1)
        candidate[1, 1], candidate[3, 1] = np.cos(.2), np.sin(.2)
        received = {}

        def conditioned(*args, **kwargs):
            checked = kwargs["verify"](candidate, deadline=kwargs["deadline"],
                                        memory_bytes=kwargs["memory_bytes"])
            self.assertTrue(checked["complete"])
            self.assertFalse(checked["success"])
            return dict(status="unresolved_budget", verification=checked,
                        iterations=2, refinement_attempts=1)

        def general(*args, **kwargs):
            received.update(kwargs)
            return dict(iterations=0, refinement_attempts=0)

        no_proposals = dict(status="no_proposal", candidates=(), accounting={})
        # Exact dense diagonals now legitimately route through sector search.
        # Isolate the conditioned checkpoint contract from that earlier success.
        with (patch("qec_growth.unified_sector.search_sectors", return_value={"status":"unresolved_budget"}),
              patch("qec_growth.compression_constructor.propose_compression", return_value=no_proposals),
              patch("qec_growth.symmetry_constructor.propose_symmetry", return_value=no_proposals),
              patch("qec_growth.conditioned_solver.search_conditioned", side_effect=conditioned),
              patch("qec_growth.unified_search.search_dense", side_effect=general)):
            result = _extend_code(DenseEncoder(seed), old, new, growth=GrowthSpec(),
                budget=ResourceBudget(5., max_attempts=12, max_iterations=1000), rng_seed=24)
        self.assertFalse(result.success)
        self.assertEqual(len(received["proposals"]), 1)
        proposed, provenance, kind = received["proposals"][0]
        np.testing.assert_array_equal(proposed, candidate)
        self.assertIsNot(proposed, candidate)
        self.assertEqual(kind, "conditioned")
        self.assertFalse(provenance["physical_verification"]["success"])
        self.assertEqual(provenance["physical_verification"]["ordered_pairs_checked"], 4)
        progress = result.size_outcomes[0]["conditioned_search"]["physical_progress"]
        self.assertGreater(progress["log_reduction"], .01)
        self.assertTrue(progress["retained_candidate"])
        self.assertFalse(progress["optimizer_state_resumed"])


if __name__ == "__main__":
    unittest.main()
