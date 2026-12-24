"""Representation invariance, bounded probes and censored-learning contracts."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import tempfile
import time
import unittest
from pathlib import Path
import numpy as np
from scipy import sparse

from qec_growth.routing_features import structural_features, extract_routing_features
from qec_growth.portfolio_router import rank_stages
from qec_growth.router_model import (train_router_model, save_router_model, load_router_model,
                                    predict_stage, MODEL_FEATURES)
from qec_growth.unified_operators import (DenseOperator, DiagonalOperator, PauliOperator,
    IdentityOperator, SparseOperator, TensorOperator, SumOperator, ScaledOperator,
    NormalizedOperator, AdjointOperator, CompositionOperator, Operator)


class FeaturesTests(unittest.TestCase):
    def test_exact_diagonal_representations_agree(self):
        z = np.diag([1., -1.])
        representations = [DenseOperator(z), DiagonalOperator(np.diag(z)),
                           PauliOperator("Z"), SparseOperator(sparse.csr_matrix(z))]
        for op in representations:
            flags = structural_features([IdentityOperator(1), op])
            self.assertTrue(flags["explicit_diagonal_union"])
            self.assertTrue(flags["explicit_diagonal_or_sparse"])

    def test_exactness_does_not_erase_small_offdiagonal(self):
        a = np.diag([1., -1.]).astype(complex)
        a[0, 1] = 1e-250
        self.assertFalse(structural_features([DenseOperator(a)])["explicit_diagonal_union"])
        self.assertFalse(structural_features([SparseOperator(a)])["explicit_diagonal_union"])

    def test_wrappers_preserve_safe_exact_recognition(self):
        op = TensorOperator(AdjointOperator(NormalizedOperator(ScaledOperator(PauliOperator("Z"), 2), 2)),
                            IdentityOperator(1))
        op = SumOperator([op, CompositionOperator(PauliOperator("IZ"), PauliOperator("ZI"))])
        flags = structural_features([op])
        self.assertTrue(flags["explicit_diagonal_union"])
        self.assertTrue(flags["explicit_diagonal_or_sparse"])

    def test_identity_alone_has_no_nontrivial_coordinate_hint(self):
        for op in [IdentityOperator(3), PauliOperator("III"), DenseOperator(np.eye(8))]:
            flags = structural_features([op])
            self.assertTrue(flags["explicit_diagonal_union"])
            self.assertFalse(flags["explicit_diagonal_or_sparse"])

    def test_expired_probe_has_no_fabricated_structure(self):
        result = extract_routing_features([PauliOperator("Z")], K=1, deadline=time.perf_counter()-1)
        self.assertFalse(result["feature_complete"])
        self.assertFalse(result["explicit_diagonal_union"])
        self.assertEqual(result["product_probe_available"], 0.)

    def test_unknown_representation_never_materializes_or_reads_metadata(self):
        class Opaque(Operator):
            dimension = 4
            @property
            def metadata(self):
                raise AssertionError("metadata accessed")
            def apply(self, block):
                raise AssertionError("unknown action materialized")
            def to_pauli_terms(self):
                raise AssertionError("unknown expansion requested")
        result = extract_routing_features([Opaque()], K=2)
        self.assertFalse(result["explicit_diagonal_union"])
        self.assertEqual(result["normal_probe_available"], 0.)

    def test_numerical_product_probe_is_flagged_as_available(self):
        result = extract_routing_features([IdentityOperator(2), PauliOperator("ZI"), PauliOperator("IX")], K=2)
        self.assertEqual(result["product_probe_available"], 1.)
        self.assertLess(result["product_commutation_defect"], 1e-12)
        self.assertIn("verification remains mandatory", result["feature_scope"])

    def test_last_sampled_error_can_supply_negative_product_evidence(self):
        # Legacy first-six Hermitian parts see only I, ZI, IZ. The fourth
        # sampled error XI must still expose the noncommuting products.
        result = extract_routing_features([IdentityOperator(2), PauliOperator("ZI"),
                                          PauliOperator("IZ"), PauliOperator("XI")], K=2)
        self.assertLess(result["product_commutation_defect"], 1e-12)
        self.assertEqual(result["product_obstruction_available"], 1.)
        self.assertTrue(result["product_obstruction_complete"])
        self.assertEqual(result["product_obstruction_operators"], 4)
        self.assertGreater(result["product_obstruction_defect"], 1e-8)

    def test_product_obstruction_checks_nonnormal_products(self):
        lowering = DenseOperator([[0, 1], [0, 0]])
        result = extract_routing_features([IdentityOperator(1), lowering], K=1)
        self.assertGreater(result["product_obstruction_defect"], 1e-8)

    def test_commuting_and_unavailable_product_probes_are_distinguished(self):
        result = extract_routing_features([IdentityOperator(2), PauliOperator("ZI"),
                                          PauliOperator("IZ"), PauliOperator("ZZ")], K=2)
        self.assertTrue(result["product_obstruction_complete"])
        self.assertEqual(result["product_obstruction_defect"], 0.)
        expired = extract_routing_features([PauliOperator("X"), PauliOperator("Z")], K=1,
                                          deadline=time.perf_counter()-1)
        self.assertFalse(expired["product_obstruction_available"])
        self.assertFalse(expired["product_obstruction_complete"])

    def test_scalar_blocks_are_only_proposal_features(self):
        result = extract_routing_features([DiagonalOperator([0, 0, 2, 3])], K=2)
        self.assertEqual(result["largest_diagonal_block_fraction"], .5)
        self.assertNotIn("success", result)


class ModelTests(unittest.TestCase):
    def features(self):
        return extract_routing_features([PauliOperator("ZI")], K=2)

    def records(self, duration=1.):
        features = self.features()
        return [dict(features=features, stage="compression", attempted=True,
                     elapsed_seconds=duration, verified=(i % 3 == 0), complete=True)
                for i in range(24)]

    def test_untried_samples_never_become_failures(self):
        rows = self.records()
        fitted = train_router_model(rows)
        again = train_router_model(rows+[dict(features=self.features(), stage="compression",
                attempted=False, elapsed_seconds=100000, verified=False)]*100)
        self.assertEqual(fitted["stages"], again["stages"])
        self.assertEqual(again["ignored_records"]["untried"], 100)

    def test_unsuccessful_time_is_censored_exposure(self):
        rows = self.records()
        short = train_router_model(rows)
        for row in rows:
            if not row["verified"]:
                row["elapsed_seconds"] = 10.
        long = train_router_model(rows)
        a = predict_stage(short, "compression", self.features(), 1.)
        b = predict_stage(long, "compression", self.features(), 1.)
        self.assertTrue(a["available"])
        self.assertEqual(a["censored"], 16)
        self.assertLess(b["probability"], a["probability"])

    def test_incomplete_check_cannot_train_as_success(self):
        rows = self.records()
        for row in rows:
            row["complete"] = False
        result = train_router_model(rows)["stages"]["compression"]
        self.assertEqual(result["events"], 0)
        self.assertEqual(result["censored"], 24)
        self.assertEqual(result["status"], "prior_only")

    def test_model_roundtrip_and_feature_schema_validation(self):
        fitted = train_router_model(self.records())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"model.json"
            save_router_model(fitted, path)
            self.assertEqual(load_router_model(path), fitted)
            fitted["features"] = list(MODEL_FEATURES)+["instance_name"]
            with self.assertRaises(ValueError):
                save_router_model(fitted, path)

    def test_out_of_distribution_falls_back(self):
        fitted = train_router_model(self.records())
        features = self.features()
        features["log_dimension"] = 24.
        prediction = predict_stage(fitted, "compression", features, 5.)
        self.assertFalse(prediction["available"])

    def test_ranker_preserves_every_eligible_stage_and_budgets(self):
        features = extract_routing_features([DiagonalOperator([0, 0, 1, 1])], K=2)
        stages = ["symmetry", "conditioned", "compression", "sector"]
        for allowance in (0., .01, 10.):
            ranked = rank_stages(stages, features, allowance)
            self.assertCountEqual(ranked["order"], stages)
            self.assertTrue(all(d["evaluated_grant_seconds"] <= allowance for d in ranked["decisions"]))
            self.assertTrue(all(.75 <= d["priority"] <= 1.25 for d in ranked["decisions"]))
        self.assertEqual(rank_stages(stages, features, 10.)["order"][0], "sector")

    def test_compact_priority_and_model_is_not_acceptance(self):
        features = self.features()
        features["compact_clifford"] = 1.
        ranked = rank_stages(["compression", "implicit"], features, 5., model=train_router_model(self.records()))
        self.assertEqual(ranked["order"][0], "implicit")
        self.assertTrue(all("no feasibility" in d["estimated_probability_scope"] for d in ranked["decisions"]))

    def test_negative_product_evidence_overrides_only_compression_prediction(self):
        features = self.features()
        fitted = train_router_model(self.records())
        stages = ["compression", "sector", "conditioned"]
        before = rank_stages(stages, features, 5., model=fitted)
        features.update(product_obstruction_available=1., product_obstruction_defect=.1)
        after = rank_stages(stages, features, 5., model=fitted)
        self.assertCountEqual(after["order"], stages)
        old = {row["stage"]: row for row in before["decisions"]}
        new = {row["stage"]: row for row in after["decisions"]}
        self.assertLess(new["compression"]["probability"], old["compression"]["probability"])
        self.assertEqual(new["compression"]["source"], "rules")
        for stage in ["sector", "conditioned"]:
            self.assertEqual(new[stage]["probability"], old[stage]["probability"])

    def test_speculative_small_sector_cost_includes_numerical_pilot(self):
        features = extract_routing_features([PauliOperator("ZI"), PauliOperator("XI")], K=2)
        ranked = rank_stages(["sector", "conditioned"], features, 5.)
        rows = {row["stage"]: row for row in ranked["decisions"]}
        self.assertGreaterEqual(rows["sector"]["predicted_cost"], 2.)
        diagonal = extract_routing_features([PauliOperator("ZI")], K=2)
        exact = rank_stages(["sector", "conditioned"], diagonal, 5.)
        self.assertEqual(exact["order"][0], "sector")
        self.assertLess(exact["decisions"][0]["predicted_cost"], 2.)


if __name__ == "__main__":
    unittest.main()
