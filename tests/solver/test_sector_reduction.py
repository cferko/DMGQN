"""Check the packaged router and exact reductions used for Method 4."""

from hashlib import sha256
import math
import unittest

import numpy as np

from demogorqen import ErrorSet, ResourceBudget, SectorEncoder
from qec_growth.router_model import DEFAULT_MODEL_PATH, load_router_model
from qec_growth.unified_operators import DiagonalOperator, IdentityOperator, PauliOperator
from qec_growth.unified_sector import SectorObjective, discover_sectors, verify_sector
from qec_growth.unified_verify import verify_encoder


class PublicPackageTests(unittest.TestCase):
    def test_packaged_router(self):
        # Read as text to allow either checkout newline convention.
        contents = DEFAULT_MODEL_PATH.read_text(encoding="utf-8").encode("utf-8")
        self.assertEqual(
            sha256(contents).hexdigest(),
            "e16ce47a5b3ff84db3f4b575b8e4d55aad8b73c6ff2ca44fc5079f1ab3711eca",
        )
        stages = load_router_model()["stages"]
        for name in ("sector", "compression", "symmetry", "conditioned"):
            self.assertEqual(stages[name]["status"], "fitted")

    def test_fallback_starts_budget(self):
        self.assertEqual(ResourceBudget().max_fallback_starts, 6)
        for invalid in (-1, 1.5):
            with self.assertRaises(ValueError):
                ResourceBudget(max_fallback_starts=invalid)


class SectorReductionTests(unittest.TestCase):
    def test_constraints_after_first_96_errors_are_probed(self):
        # Only the last diagonal has a repeated nontrivial eigenspace.
        errors = ErrorSet([IdentityOperator(3)] * 96 + [
            DiagonalOperator(np.array([1, 1, 2, 3, 4, 5, 6, 7], dtype=float))
        ])
        sectors, info = discover_sectors(errors, 2, deadline=math.inf)
        self.assertEqual(info["operators_probed"], 97)
        self.assertEqual(len(sectors), 1)
        np.testing.assert_array_equal(sectors[0]["indices"], [0, 1])

    def setUp(self):
        self.indices = np.arange(4)
        # The first two actions differ by phase on the sector. The last
        # vanishes there, although it is nonzero on the full register.
        self.errors = ErrorSet([
            IdentityOperator(3),
            PauliOperator("ZII", 1j),
            PauliOperator("IIZ"),
            DiagonalOperator(np.array([0, 0, 0, 0, 1, 2, 3, 4], dtype=float)),
        ])

    def test_objective_preserves_gradient_and_gauss_newton_action(self):
        full = SectorObjective(self.indices, self.errors)
        reduced = SectorObjective(self.indices, self.errors, compress=True)
        self.assertEqual(reduced.count, 2)
        self.assertEqual(reduced.acceptance_scale, 4)
        self.assertEqual(reduced.compression_info["zero_action_count"], 1)
        rng = np.random.default_rng(1701)
        q, _ = np.linalg.qr(rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2)))
        z = rng.normal(size=q.shape) + 1j * rng.normal(size=q.shape)
        z -= q @ (q.conj().T @ z)
        loss, gradient = full.loss_gradient(q)
        compact_loss, compact_gradient = reduced.loss_gradient(q)
        self.assertGreater(loss, 0)
        self.assertAlmostEqual(loss, compact_loss, places=13)
        np.testing.assert_allclose(gradient, compact_gradient, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(
            full.vjp(q, full.jvp(q, z)),
            reduced.vjp(q, reduced.jvp(q, z)),
            rtol=1e-12, atol=1e-14,
        )

    def test_zero_action_pair_accounting_matches_direct_verification(self):
        for columns, expected in (([0, 2], True), ([0, 1], False)):
            with self.subTest(columns=columns):
                q = np.eye(4, dtype=complex)[:, columns]
                encoder = SectorEncoder(3, self.indices, q)
                direct = verify_encoder(encoder.materialize(), self.errors, old_count=2)
                sector = verify_sector(encoder, self.errors, old_count=2)
                self.assertTrue(sector["complete"])
                self.assertEqual(sector["ordered_pairs_checked"], len(self.errors) ** 2)
                self.assertEqual(sector["success"], expected)
                self.assertEqual(sector["success"], direct["success"])
                for key in ("normalized_max", "raw_max", "loss"):
                    self.assertAlmostEqual(sector[key], direct[key], places=13)


if __name__ == "__main__":
    unittest.main()
