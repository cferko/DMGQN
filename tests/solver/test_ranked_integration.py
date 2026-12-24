"""Behavioral checks for ranking, fallback, public options and physical acceptance."""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"
import unittest
import json
from pathlib import Path
import time
from unittest.mock import patch
import numpy as np

from qec_growth import DenseEncoder, ErrorSet, GrowthSpec, ResourceBudget, extend_code
from qec_growth.unified import _extend_code
from qec_growth.unified_operators import IdentityOperator, DenseOperator, PauliOperator, DiagonalOperator
from qec_growth.policy import current_policy, policy_scope, DEFAULT_POLICY
from dataclasses import replace


class RankedIntegrationTests(unittest.TestCase):
    def problem(self):
        rng = np.random.default_rng(145)
        base = DenseEncoder(np.eye(8, dtype=complex)[:, :2])
        return base, ErrorSet([IdentityOperator(3)]), ErrorSet([
            DenseOperator(rng.normal(size=(8, 8))+1j*rng.normal(size=(8, 8)))])

    def test_requested_order_runs_and_failure_keeps_general_fallback(self):
        seen = []
        def rank(stages, *args, **kwargs):
            preferred = [s for s in ("symmetry", "compression", "conditioned") if s in stages]
            return dict(order=preferred, decisions=[], model="test")
        def symmetry(*args, **kwargs):
            seen.append("symmetry")
            raise MemoryError("bounded constructor unavailable")
        def compression(*args, **kwargs):
            seen.append("compression")
            return dict(candidates=[], status="no_proposal", accounting={})
        def conditioned(*args, **kwargs):
            seen.append("conditioned")
            return dict(status="unresolved_budget", iterations=0, refinement_attempts=0)
        def general(*args, **kwargs):
            seen.append("general")
            self.assertGreaterEqual(kwargs["max_iterations"], 100)
            self.assertGreaterEqual(kwargs["max_attempts"], 6)
            return dict(iterations=0, refinement_attempts=0)
        with (patch("qec_growth.portfolio_router.rank_stages", side_effect=rank),
              patch("qec_growth.symmetry_constructor.propose_symmetry", side_effect=symmetry),
              patch("qec_growth.compression_constructor.propose_compression", side_effect=compression),
              patch("qec_growth.conditioned_solver.search_conditioned", side_effect=conditioned),
              patch("qec_growth.unified_search.search_dense", side_effect=general)):
            result = _extend_code(*self.problem(), growth=GrowthSpec(),
                budget=ResourceBudget(5, max_iterations=200, max_attempts=12))
        self.assertEqual(seen, ["symmetry", "compression", "conditioned", "general"])
        self.assertFalse(result.success)
        self.assertEqual([x["stage"] for x in result.size_outcomes[0]["outer_router"]["schedule"]], seen[:-1])

    def test_equivalent_diagonal_representations_receive_sector_route(self):
        rng = np.random.default_rng(21)
        seed = np.linalg.qr(rng.normal(size=(16, 3))+1j*rng.normal(size=(16, 3)))[0]
        diagonal = np.r_[np.ones(8), -np.ones(8)]
        for error in (DiagonalOperator(diagonal), DenseOperator(np.diag(diagonal)), PauliOperator("ZIII")):
            with self.subTest(representation=type(error).__name__):
                result = extend_code(DenseEncoder(seed), ErrorSet([IdentityOperator(4)]), ErrorSet([error]),
                    growth=GrowthSpec(), budget=ResourceBudget(5, max_iterations=500, max_attempts=12),
                    search_mode="first_verified", router_mode="rules", rng_seed=9)
                self.assertTrue(result.success, result.message)
                self.assertTrue(any("sector_search" in row for row in result.size_outcomes))
                frame = result.encoder.materialize()
                for a in (np.eye(16), np.diag(diagonal)):
                    for b in (np.eye(16), np.diag(diagonal)):
                        block = frame.conj().T @ a.conj().T @ b @ frame
                        self.assertLess(np.linalg.norm(block-np.trace(block)*np.eye(3)/3, 2), 1e-8)
                self.assertEqual(result.accounting["qubit_search"]["passes"], [])

    def test_public_options_validate_and_policy_scope_restores(self):
        for kwargs in (dict(router_mode="unknown"), dict(diverse_proposals="yes"),
                       dict(router_model_path=17), dict(router_model_path=b"model.json")):
            with self.assertRaises(ValueError):
                extend_code(*self.problem(), growth=GrowthSpec(), budget=ResourceBudget(1), **kwargs)
        self.assertEqual(current_policy().router_mode, "adaptive")
        with self.assertRaises(RuntimeError):
            with policy_scope(replace(DEFAULT_POLICY, router_mode="rules")):
                self.assertEqual(current_policy().router_mode, "rules")
                with policy_scope(replace(DEFAULT_POLICY, router_mode="fixed")):
                    self.assertEqual(current_policy().router_mode, "fixed")
                self.assertEqual(current_policy().router_mode, "rules")
                raise RuntimeError("test")
        self.assertEqual(current_policy().router_mode, "adaptive")

    def test_production_import_and_path_option_remain_serializable(self):
        import demogorqen
        self.assertIs(demogorqen.extend_code, extend_code)
        self.assertEqual(demogorqen.__version__, "1.0.1")
        base = DenseEncoder(np.eye(4, dtype=complex)[:, :2])
        result = demogorqen.extend_code(base, ErrorSet([IdentityOperator(2)]),
            ErrorSet([IdentityOperator(2)]), growth=GrowthSpec(),
            budget=ResourceBudget(5), search_mode="first_verified",
            router_model_path=Path("missing-optional-router-model.json"))
        self.assertTrue(result.success)
        self.assertEqual(result.policy_version, "DEMOGORQEN-1.0.1")
        self.assertEqual(result.accounting["search_options"]["router_model_path"],
                         "missing-optional-router-model.json")
        json.dumps(result.to_dict())

    def test_speculative_sector_cap_preserves_diagonal_and_large_searches(self):
        for n, diagonal, short in ((3, False, True), (3, True, False), (10, False, False)):
            with self.subTest(n=n, diagonal=diagonal):
                v = np.zeros((1 << n, 2), complex)
                v[0, 0] = v[1, 1] = 1
                errors = [PauliOperator("I"*(n-1)+"Z")]
                if not diagonal:
                    errors.append(PauliOperator("X"+"I"*(n-1)))
                grants, fallback = [], []
                def sector(*args, **kwargs):
                    grants.append(kwargs["deadline"]-time.perf_counter())
                    return dict(status="unresolved_budget", iterations=0, refinement_attempts=0)
                def general(*args, **kwargs):
                    fallback.append(True)
                    return dict(iterations=0, refinement_attempts=0)
                def rank(stages, *args, **kwargs):
                    return dict(order=sorted(stages, key=lambda s: s != "sector"), decisions=[])
                with (patch("qec_growth.portfolio_router.rank_stages", side_effect=rank),
                      patch("qec_growth.unified_sector.search_sectors", side_effect=sector),
                      patch("qec_growth.compression_constructor.propose_compression", return_value=dict(candidates=[])),
                      patch("qec_growth.symmetry_constructor.propose_symmetry", return_value=dict(candidates=[])),
                      patch("qec_growth.conditioned_solver.search_conditioned", return_value=dict(iterations=0, refinement_attempts=0)),
                      patch("qec_growth.unified_search.search_dense", side_effect=general)):
                    result = _extend_code(DenseEncoder(v), ErrorSet([IdentityOperator(n)]),
                        ErrorSet(errors), growth=GrowthSpec(), budget=ResourceBudget(40))
                self.assertFalse(result.success)
                self.assertTrue(fallback)
                self.assertEqual(len(grants), 1)
                if short:
                    self.assertLessEqual(grants[0], 2.)
                    event = next(e for e in result.accounting["stage_allocations"] if e["stage"] == "sector")
                    self.assertEqual(event["speculative_sector_cap_seconds"], 2.)
                    self.assertLessEqual(event["grant_seconds"], 2.)
                else:
                    self.assertGreater(grants[0], 3.)


if __name__ == "__main__":
    unittest.main()
