# Adapting a code

Start with an isometry whose columns represent the old codewords. The solver keeps their number $K$ fixed. It can change the subspace, the encoding and the number of physical qubits within the supplied growth limits.

## A complete two-qubit request

This example starts with the span of $|00\rangle$ and $|10\rangle$. A flip on the second qubit takes the code to an orthogonal subspace. The added $ZZ$ fault acts differently on the two codewords, so the original encoding cannot correct the expanded error set. We allow one extra qubit and specify its faults.

```python
import numpy as np
from demogorqen import (
    DenseEncoder, ErrorModel, ErrorSet, GrowthSpec, ResourceBudget, extend_code,
)
from qec_growth import orbit, portfolio_router  # Load backends before timing
from qec_growth.unified_operators import IdentityOperator, PauliOperator

base = DenseEncoder(np.eye(4, dtype=complex)[:, ::2])
old = ErrorSet([IdentityOperator(2), PauliOperator("IX")])
new = ErrorModel.from_mapping(
    {
        0: [PauliOperator("ZZ")],
        1: [PauliOperator("ZZI"), *(PauliOperator("II" + p) for p in "XYZ")],
    },
    specification={"original_fault": "ZZ", "appended_site_faults": "XYZ"},
)
result = extend_code(
    base, old, new,
    growth=GrowthSpec((0, 1), appended_noise="explicit"),
    rng_seed=31,
    budget=ResourceBudget(wall_seconds=15, max_iterations=30_000, max_attempts=48),
)
print(result.status)
if result.success:
    print(result.n, result.K, result.verification["normalized_max"])
    print(result.minimum_size_claim["unresolved_smaller_sizes"])
```

The [five-qubit example](../examples/adapt.py) shows a coherent sum of Pauli strings and optional export of the verified encoder. Run `python examples/adapt.py --seconds 15 --out encoder.npz` from the project root with a new output filename.

## Specifying a physical model

- **Code.** Use a dense array of shape `(2**n, K)`, a `DenseEncoder`, a compact `CliffordEncoder` or a `SectorEncoder`. The available procedures depend on the representation.
- **Errors.** Include identity when the no-fault alternative matters. A coherent sum is one physical error. List its terms separately only if each term must also be corrected. Include simultaneous or sequential fault products explicitly when required.
- **Register growth.** Supply a sorted, finite list of distinct allowed added-qubit counts. At each size the new errors act on the full register. The old errors lift as $E\otimes I$ in `msb` order and $I\otimes E$ in `lsb` order. Specify noise on added sites, or declare them noiseless.
- **Resources.** `ResourceBudget` controls time, estimated numerical workspace, iterations and attempts. The dense fallback also accepts `max_fallback_starts` per register size, with a default of six, subject to the remaining attempt budget. The solver observes cooperative deadlines. A parent process supervises the timed experiments.

## Search and verification

The solver first tries to reuse the supplied code through local changes. A router then chooses among eligible structural procedures. The numerical fallback compares several starting points and allocates further effort using their measured progress. By default, a verified solution can be followed by a bounded search over smaller allowed registers. Set `search_mode="first_verified"` to stop at the first verified code.

| Paper | Role | Source |
|---|---|---|
| Methods 1–2 | Change local bases, permute wires and relocate the code | [Orbit](../src/qec_growth/orbit.py), [relocation](../src/qec_growth/relocation.py) |
| Methods 3–8 | Try structured constructions selected from the code and errors | [Router](../src/qec_growth/portfolio_router.py), [sector search](../src/qec_growth/unified_sector.py), [Clifford repair](../src/qec_growth/unified_implicit.py) |
| Methods 9–11 | Generate and refine candidate subspaces | [Starting points](../src/qec_growth/candidate_pool.py), [dense search](../src/qec_growth/unified_search.py), [scheduler](../src/qec_growth/unified_scheduler.py) |
| Acceptance | Check physical errors on the returned encoder | [Dense verifier](../src/qec_growth/unified_verify.py), [benchmark checker](../benchmark/slate.py) |

Each nonzero error is divided by its spectral norm. For an encoder $V$ and normalized errors $E_a$, the verifier forms $B_{ab}=(E_a V)^\dagger(E_b V)$ for the ordered pairs of old and new errors. It checks the worst spectral norm of $B_{ab}-\operatorname{tr}(B_{ab})I_K/K$ and the isometry defect $\lVert V^\dagger V-I_K\rVert_2$. Both default tolerances are $10^{-8}$. Compact representations evaluate the corresponding conditions without forming a full dense encoder.

Inspect `result.verification` and `result.minimum_size_claim` when reporting a success. A small optimization loss alone is insufficient. A smaller register that exhausted its budget may still admit a code.

[Return to the project](../README.md) · [Run the paper benchmark](../benchmark/README.md)
