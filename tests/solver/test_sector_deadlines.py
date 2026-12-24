"""Sector acceptance may borrow pilot time, but never bypass the full check."""
import os
import time
import unittest
from unittest.mock import patch

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from qec_growth import DenseEncoder, ErrorSet
from qec_growth.global_controller import BudgetController
from qec_growth.unified_operators import IdentityOperator, DiagonalOperator
from qec_growth.unified_sector import search_sectors, verify_sector


class SectorDeadlineTests(unittest.TestCase):
    def run_sector(self, callback):
        real_clock = time.perf_counter
        offset = [0.]
        clock = lambda: real_clock()+offset[0]
        deadline = clock()+5.
        controller = BudgetController(deadline, clock=clock)
        original_grant = controller.grant
        local_cuts = []

        def short_slice(*args, **kwargs):
            original_grant(*args, **kwargs)
            end = min(deadline, clock()+.25)
            local_cuts.append(end)
            return end

        def check(*args, **kwargs):
            return callback(args, kwargs, offset, clock, deadline, local_cuts)

        errors = ErrorSet([IdentityOperator(3),
                           DiagonalOperator(np.array([1., 1., 2., 3., 4., 5., 6., 7.]))])
        base = DenseEncoder(np.eye(8, dtype=complex)[:, :2])
        with (patch("qec_growth.unified_sector.time.perf_counter", side_effect=clock),
              patch.object(controller, "grant", side_effect=short_slice),
              patch("qec_growth.unified_sector.verify_sector", side_effect=check)):
            answer = search_sectors(base, errors, old_count=1, n_total=3,
                deadline=deadline, memory_bytes=64*2**20, rng_seed=73,
                max_iterations=100, max_attempts=4, controller=controller)
        self.assertLessEqual(answer["iterations"], 100)
        self.assertLessEqual(answer["refinement_attempts"], 4)
        return answer, controller

    def test_complete_check_can_finish_after_candidate_slice_inside_parent_pilot(self):
        def callback(args, kwargs, offset, clock, deadline, cuts):
            self.assertEqual(kwargs["deadline"], deadline)
            offset[0] = .5
            self.assertGreater(clock(), cuts[-1])
            return verify_sector(*args, **kwargs)
        answer, controller = self.run_sector(callback)
        self.assertEqual(answer["status"], "verified_numerical")
        self.assertTrue(answer["verification"]["success"] and answer["verification"]["complete"])
        self.assertEqual(answer["verification"]["ordered_pairs_checked"], 4)
        self.assertEqual(answer["refinement_attempts"], 1)
        self.assertTrue(answer["attempts"][0]["verification_budget"]["parent_deadline_met"])
        self.assertIn("sector_verification", controller.observations)

    def test_false_physical_check_cannot_accept_objective_trigger(self):
        def callback(args, kwargs, *unused):
            checked = verify_sector(*args, **kwargs)
            self.assertTrue(checked["success"])
            return dict(checked, success=False)
        answer, _ = self.run_sector(callback)
        self.assertNotEqual(answer["status"], "verified_numerical")
        self.assertFalse(answer["verification"]["success"])

    def test_incomplete_physical_check_cannot_accept(self):
        def callback(args, kwargs, *unused):
            return dict(verify_sector(*args, **kwargs), complete=False)
        answer, _ = self.run_sector(callback)
        self.assertNotEqual(answer["status"], "verified_numerical")
        self.assertFalse(answer["verification"]["success"])

    def test_completed_check_returned_after_parent_deadline_cannot_accept(self):
        def callback(args, kwargs, offset, *unused):
            checked = verify_sector(*args, **kwargs)
            offset[0] = 6.
            return checked
        answer, _ = self.run_sector(callback)
        self.assertNotEqual(answer["status"], "verified_numerical")
        self.assertFalse(answer["verification"]["success"])
        self.assertFalse(answer["attempts"][0]["verification_budget"]["parent_deadline_met"])

    def test_necessary_loss_failure_never_calls_physical_checker(self):
        # Patch only the optimizer's score. Even a valid physical frame is not
        # allowed to bypass the existing necessary-loss screen through this path.
        with patch("qec_growth.unified_refine.refine", return_value=dict(
                encoder=np.eye(2, dtype=complex), loss=1., iterations=0,
                history=[], termination="stationary_candidate")):
            answer, _ = self.run_sector(lambda *args: self.fail("checker must not be called"))
        self.assertNotEqual(answer["status"], "verified_numerical")
        self.assertIsNone(answer["verification"])


if __name__ == "__main__":
    unittest.main()
