"""Public fixed-orbit checks for resource accounting, compact inputs and numerical fallback."""
import os
import unittest
from unittest.mock import patch

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from qec_growth import (CliffordEncoder, DenseEncoder, ErrorModel, ErrorSet, ExtensionResult,
                        GrowthSpec, ResourceBudget, SectorEncoder, extend_code)
from qec_growth.unified_operators import DenseOperator, IdentityOperator, PauliOperator
from qec_growth.unified_types import pad_encoder
from qec_growth.unified_verify import verify_encoder


class QubitSearchTests(unittest.TestCase):
    route = "fixed_orbit"

    def setUp(self):
        # Store the logical qubit on the first site. All physical faults act on the second.
        self.base = DenseEncoder(np.eye(4, dtype=complex)[:, ::2])
        self.old = ErrorSet([IdentityOperator(2), PauliOperator("IX")])
        self.new = ErrorModel.from_mapping(
            {m: ErrorSet([PauliOperator("IZ" + "I" * m)]) for m in (0, 1, 2)},
            specification={"fault": "dephasing on site two"},
        )
        self.budget = ResourceBudget(wall_seconds=10, max_iterations=16, max_attempts=6)

    def witness(self, added):
        encoder = DenseEncoder(pad_encoder(self.base, added))
        errors = ErrorSet([*self.old.lifted(added), *self.new.at_size(self.base.n, added)])
        report = verify_encoder(encoder, errors, old_count=len(self.old))
        self.assertTrue(report["success"])
        return ExtensionResult(status="verified_numerical", encoder=encoder, verification=report,
                               n=encoder.n, K=encoder.K, accounting={"iterations": 2, "refinement_attempts": 1})

    def simulate(self, initial, *trials, counts=(0, 1, 2), initial_seconds=1, **options):
        now = 0
        replies = iter(trials)

        def first(*args):
            nonlocal now
            now += initial_seconds
            return initial

        def smaller(*args):
            nonlocal now
            result, seconds = next(replies)
            now += seconds
            return result

        with (patch("qec_growth.fixed_orbit.perf_counter", side_effect=lambda: now),
              patch("qec_growth.orbit.orbit", side_effect=first),
              patch("qec_growth.relocation.numerical", side_effect=smaller) as calls):
            result = extend_code(self.base, self.old, self.new,
                                 growth=GrowthSpec(counts, appended_noise="noiseless"),
                                 budget=self.budget, rng_seed=37, route=self.route, **options)
        return result, calls

    def test_optional_miss_keeps_verified_incumbent(self):
        initial = self.witness(2)
        result, calls = self.simulate(initial, (ExtensionResult(status="unresolved_resource"), 1))
        calls.assert_called_once()
        self.assertIs(result.encoder, initial.encoder)
        self.assertIs(result.verification, initial.verification)
        self.assertEqual(result.minimum_size_claim["unresolved_smaller_sizes"], [2, 3])

    def test_late_smaller_witness_cannot_replace_timely_incumbent(self):
        initial = self.witness(2)
        result, _ = self.simulate(initial, (self.witness(0), 11))
        self.assertTrue(result.success)
        self.assertIs(result.encoder, initial.encoder)
        self.assertEqual(result.accounting["qubit_search"]["incumbents"][0]["verified_by_seconds"], 1)
        self.assertEqual(result.accounting["deadline_overrun_seconds"], 2)
        self.assertFalse(result.accounting["deadline_met"])
        self.assertFalse(result.accounting["qubit_search"]["passes"][0]["accepted"])

    def test_late_initial_witness_is_a_miss(self):
        result, calls = self.simulate(self.witness(1), initial_seconds=11)
        calls.assert_not_called()
        self.assertFalse(result.success)
        self.assertIsNone(result.encoder)

    def test_invalid_request_propagates_even_after_initial_witness(self):
        invalid = ExtensionResult(status="invalid_input", message="Physical target changed")
        result, _ = self.simulate(self.witness(1), (invalid, 1))
        self.assertEqual(result.status, "invalid_input")
        self.assertIsNone(result.encoder)

    def test_minimum_allowed_size_returns_immediately(self):
        initial = self.witness(1)
        result, calls = self.simulate(initial, counts=(1, 2))
        calls.assert_not_called()
        self.assertIs(result.encoder, initial.encoder)
        self.assertEqual(result.minimum_size_claim["unresolved_smaller_sizes"], [])

    def test_successful_reduction_still_stops_after_one_followup_pass(self):
        first, middle, smallest = (self.witness(m) for m in (2, 1, 0))
        result, calls = self.simulate(first, (middle, .5), (smallest, .5))
        self.assertIs(result.encoder, middle.encoder)
        calls.assert_called_once()
        self.assertEqual(calls.call_args.args[3].added_counts, (0, 1))
        self.assertEqual(calls.call_args.args[6], 37)
        grants = [call.args[4] for call in calls.call_args_list]
        self.assertEqual([(g.max_iterations, g.max_attempts) for g in grants], [(14, 5)])
        free_with_first = self.budget.memory_bytes - result.accounting["cache_reserved_bytes"] - first.encoder.storage_bytes
        self.assertEqual(grants[0].memory_bytes, free_with_first)
        self.assertEqual(grants[0].wall_seconds, 2.)
        self.assertEqual(result.accounting["iterations"], 4)
        self.assertEqual(result.accounting["refinement_attempts"], 2)
        self.assertEqual(result.minimum_size_claim["unresolved_smaller_sizes"], [2])
        self.assertEqual(result.accounting["qubit_search"]["stop_reason"], "one_followup_pass_complete")

    def test_unresolved_numerical_pass_is_not_repeated(self):
        initial = self.witness(2)
        miss = ExtensionResult(status="unresolved_budget", accounting={"iterations": 1, "refinement_attempts": 1})
        result, calls = self.simulate(initial, (miss, .1))
        calls.assert_called_once()
        self.assertIs(result.encoder, initial.encoder)
        self.assertEqual(result.accounting["qubit_search"]["stop_reason"], "one_followup_pass_complete")

    def test_first_verified_never_calls_smaller_search(self):
        initial = self.witness(2)
        result, calls = self.simulate(initial, search_mode="first_verified")
        calls.assert_not_called()
        self.assertIs(result.encoder, initial.encoder)
        self.assertEqual(result.accounting["qubit_search"]["max_passes"], 0)
        self.assertEqual(result.accounting["first_verified_n"], 4)

    def test_explicit_minimization_cap_and_zero_cap(self):
        initial = self.witness(2)
        result, calls = self.simulate(initial, (self.witness(1), .1), minimization_seconds=.25)
        self.assertEqual(calls.call_args.args[4].wall_seconds, .25)
        self.assertEqual(result.n, 3)
        result, calls = self.simulate(self.witness(2), minimization_seconds=0)
        calls.assert_not_called()
        self.assertTrue(result.success)

    def test_automatic_minimization_cap_scales_but_has_absolute_ceiling(self):
        from dataclasses import replace
        miss = ExtensionResult(status="unresolved_budget", accounting={"iterations": 1, "refinement_attempts": 1})
        for wall, expected in ((119.5, 23.9), (200., 30.)):
            with self.subTest(wall=wall):
                self.budget = replace(self.budget, wall_seconds=wall)
                result, calls = self.simulate(self.witness(2), (miss, .1))
                calls.assert_called_once()
                self.assertAlmostEqual(calls.call_args.args[4].wall_seconds, expected)
                self.assertAlmostEqual(result.accounting["search_options"]["minimization_seconds"], expected)

    def test_optional_over_work_candidate_cannot_replace_incumbent(self):
        initial, smaller = self.witness(2), self.witness(0)
        smaller.accounting["refinement_attempts"] = self.budget.max_attempts
        result, calls = self.simulate(initial, (smaller, .1))
        calls.assert_called_once()
        self.assertIs(result.encoder, initial.encoder)
        self.assertEqual(result.accounting["qubit_search"]["stop_reason"], "work_limit")

    def test_invalid_options_are_rejected_before_search(self):
        for options in (dict(search_mode="unknown"), dict(minimization_seconds=-1),
                        dict(minimization_seconds=float("nan")), dict(cache_preparation="yes")):
            with self.subTest(options=options), patch("qec_growth.orbit.orbit") as called:
                with self.assertRaises(ValueError):
                    self.simulate(self.witness(2), **options)
                called.assert_not_called()


class DefaultRouteTest(unittest.TestCase):
    def test_default(self):
        base = DenseEncoder(np.eye(4)[:, ::2])
        old = ErrorSet([IdentityOperator(2)])
        new = ErrorSet([PauliOperator("IX")])
        result = extend_code(base, old, new, growth=GrowthSpec(), budget=ResourceBudget(2.))
        self.assertTrue(result.success)
        self.assertEqual(result.accounting["route"], "orbit")
        self.assertEqual(result.accounting["route_policy"], "fixed_orbit")

    def test_compact_inputs_through_public_entry(self):
        frames = (SectorEncoder(3, np.array([0, 1]), np.eye(2)), CliffordEncoder(3, 1, ()))
        for base in frames:
            with self.subTest(representation=type(base).__name__):
                old = ErrorSet([IdentityOperator(3)], convention=base.convention)
                new = ErrorSet([PauliOperator("ZII")], convention=base.convention)
                result = extend_code(base, old, new, growth=GrowthSpec(convention=base.convention),
                                     budget=ResourceBudget(5.), rng_seed=294)
                self.assertTrue(result.success)
                self.assertIsInstance(result.encoder, type(base))
                checked = verify_encoder(result.encoder.materialize(), (*old, *new), old_count=1)
                self.assertTrue(checked["success"] and checked["complete"])
                self.assertEqual(checked["ordered_pairs_checked"], 4)

    def test_unrestricted_numerical_fallback(self):
        # An array input uses the native fallback. The larger instance has
        # enough memory for resumable full-space refinement, but not dense LM.
        for n, memory in ((3, 64 << 20), (6, 1 << 20)):
            with self.subTest(n=n):
                d = 1 << n
                rng = np.random.default_rng(4682)
                fault = rng.normal(size=(d, d)) + 1j*rng.normal(size=(d, d))
                old = ErrorSet([IdentityOperator(n)])
                new = ErrorSet([DenseOperator(fault)])
                result = extend_code(np.eye(d, dtype=complex)[:, :2], old, new, growth=GrowthSpec(),
                    budget=ResourceBudget(10., memory_bytes=memory, max_iterations=500, max_attempts=12),
                    rng_seed=294)
                self.assertTrue(result.success, result.message)
                self.assertEqual(result.accounting["selected_stage"], "native_fallback")
                self.assertGreater(result.accounting["refinement_attempts"], 0)
                checked = verify_encoder(result.encoder, (*old, *new), old_count=1)
                self.assertTrue(checked["success"] and checked["complete"])
                self.assertEqual(checked["ordered_pairs_checked"], 4)


if __name__ == "__main__":
    unittest.main()
