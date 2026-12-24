"""Adapt the five-qubit code from single-site dephasing to a two-site fault."""
import argparse
import json
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from demogorqen import DenseEncoder, ErrorModel, ErrorSet, GrowthSpec, ResourceBudget, extend_code
# Load the numerical backends before starting the solver's wall-clock budget.
from qec_growth import orbit, portfolio_router  # noqa: F401
from qec_growth.hook_models import known_seed
from qec_growth.unified_verify import verify_encoder
from qec_growth.unified_operators import IdentityOperator, PauliOperator, SumOperator, TensorOperator


def problem():
    frame, _ = known_seed("five")
    base = DenseEncoder(frame)
    # The specified old error set consists of identity and single-site dephasing.
    singles = [PauliOperator("I" * i + "Z" + "I" * (4 - i)) for i in range(5)]
    old = ErrorSet([IdentityOperator(5), *singles])
    # The correlated interaction XX + XZ/2 is a single physical alternative.
    fault = SumOperator([PauliOperator("XXIII"), PauliOperator("XZIII", 0.5)])
    appended_faults = [PauliOperator("IIIII" + p) for p in "XYZ"]
    new = ErrorModel.from_mapping(
        {0: ErrorSet([fault]), 1: ErrorSet([TensorOperator(fault, IdentityOperator(1)), *appended_faults])},
        specification={"fault": "coherent two-site error", "appended_noise": "XYZ"},
    )
    return base, old, new, GrowthSpec((0, 1), appended_noise="explicit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=15, help="Wall budget for search and verification")
    parser.add_argument("--seed", type=int, default=88021, help="Nonnegative numerical search seed")
    parser.add_argument("--out", type=Path, help="Save the verified dense encoder in a new NPZ file")
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds <= 0 or args.seed < 0:
        parser.error("Provide a positive finite deadline and nonnegative seed")
    if args.out and args.out.exists():
        parser.error("Choose a new output path")
    base, old, new, growth = problem()
    before = verify_encoder(base, ErrorSet([*old, *new.at_size(base.n, 0)]))
    result = extend_code(base, old, new, growth=growth, rng_seed=args.seed,
                         budget=ResourceBudget(wall_seconds=args.seconds, memory_bytes=1536 * 2**20,
                                               max_iterations=30000, max_attempts=48))
    print(json.dumps(dict(status=result.status, n=result.n, K=result.K,
                          original_max_defect=before["normalized_max"],
                          policy=result.accounting.get("route_policy"), route=result.accounting.get("route"),
                          complete_pairs=result.verification["ordered_pairs_checked"] if result.success else 0,
                          max_defect=result.verification["normalized_max"] if result.success else None,
                          unresolved_smaller_sizes=result.minimum_size_claim.get("unresolved_smaller_sizes")),
                     indent=2))
    if not result.success or not result.verification["complete"]:
        raise SystemExit(1)
    if args.out:
        with args.out.open("xb") as stream:
            np.savez_compressed(stream, encoder=result.encoder.materialize(memory_bytes=1536 * 2**20),
                                convention=result.encoder.convention)


if __name__ == "__main__":
    main()
