# Benchmark for *Adapting Quantum Codes to New Errors*

Each [problem](problems.json) specifies an existing code, the errors it corrects, additional errors and the allowed register sizes. The task is to find an encoder for the same logical dimension that corrects both error sets. The 110 problems span 11 families and reach 32 physical qubits with compact Clifford representations.

Run all commands on this page from the repository root.

## Reproduce the reported numbers

These commands read the included JSON Lines records and use only the Python standard library.

```sh
python benchmark/check_records.py
python benchmark/make_table.py
python benchmark/make_table.py --latex
python benchmark/summarize_seedavg.py
```

The checker validates case IDs, dimensions, seeds, coverage, replacement rules, success diagnostics and expected totals. On Linux, `sha256sum -c benchmark/SHA256SUMS` also verifies every raw file. The stored diagnostics suffice to regenerate the statistics. Rechecking an encoder from first principles requires the encoder itself, which the timed harness verifies during a search.

### Table 1

Entries are the mean number solved out of ten per family over three random seeds. Totals use the unrounded counts. The last row gives the mean and sample standard deviation out of 110.

| Error family | DMGQN | Stiefel | Circuit | SAT |
|:---|---:|---:|---:|---:|
| Hook errors | 10.0 | 9.0 | 4.0 | 10.0 |
| ZZ crosstalk | 4.7 | 3.3 | 4.0 | 10.0 |
| Correlated two-qubit faults | 9.7 | 9.3 | 8.3 | 10.0 |
| Coherent two-qubit gate errors | 10.0 | 9.0 | 1.7 | 10.0 |
| Amplitude damping | 10.0 | 9.0 | 4.0 | 10.0 |
| Pauli-combination errors | 8.3 | 8.3 | 5.7 | 8.0 |
| Device noise models | 10.0 | 10.0 | 6.7 | 10.0 |
| Global dephasing | 9.0 | 3.7 | 3.3 | 0.0 |
| Random Pauli and Haar errors | 5.0 | 5.0 | 2.7 | 5.0 |
| Dephasing on groups of levels | 10.0 | 2.3 | 0.0 | 0.0 |
| Large Clifford codes | 10.0 | 3.7 | 1.0 | 7.0 |
| **All** | **96.7 ± 0.6** | **72.7 ± 2.9** | **41.3 ± 2.1** | **80.0 ± 0.0** |

The first eight families model hardware-motivated errors. The ninth is a control. The last two target structure exploited by the solver, so their results should be interpreted in that context. During benchmark design, pilot global-dephasing cases with larger logical dimensions remained unsolved. Four final high-rate-code variants use $K=2$. The archive includes the reported variants.

## Run a fresh search

### One problem

Install the [solver](../README.md#try-the-solver) first. The input check and DEMOGORQEN search require only the solver’s numerical dependencies.

```sh
python benchmark/check_slate.py --only slate:E8
python benchmark/compare_varqec.py --arm ours --only slate:E8 --workers 1 --out runs/e8.jsonl
```

`--only` accepts a comma-separated list of IDs, including the `slate:` prefix. Omit it to select all 110 problems. The [preflight](check_slate.py) checks that the existing code corrects its old errors and fails to correct the combined set. The [harness](compare_varqec.py) writes one JSON record per trial and a companion settings file. Choose a fresh path under `runs/` each time. The directory is ignored by Git.

### All methods

Use Linux x86-64 and a dedicated Python 3.12 environment for the complete comparison. The circuit and SAT workers use POSIX address-space limits. Install the CPU build of PyTorch first.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
python -m pip install . -r benchmark/requirements.txt
python benchmark/check_slate.py
```

| `--arm` | Search | Starting information |
|:---|:---|:---|
| `ours` | DEMOGORQEN | Existing code and both error sets |
| `unitary_warm` | numqi `VarQECUnitary` on the Stiefel manifold | Initialized near the existing code |
| `varqec` | numqi `VarQEC` circuit | Fresh starts, depths 2, 3 and 4 |
| `sat_cold` | Stabilizer search using [qodesign](vendor/README_qodesign.md) clause builders | Discovery from scratch |
| `ours_nom1` | DEMOGORQEN ablation | Method 1 disabled |

A full campaign is compute-intensive. Each command in the loop runs 110 problems with up to four concurrent workers. The three seed indices add 0, 10,000,000 and 20,000,000 to each problem’s base search seed.

```sh
for seed in 0 1 2; do
  for arm in ours unitary_warm varqec sat_cold; do
    python benchmark/compare_varqec.py --arm "$arm" --seed "$seed" \
      --out "runs/s${seed}_${arm}.jsonl"
  done
done
```

The two numqi searches also ran A20 and A22 on a 300 GB node with a higher limit for sparse operator entries. Only run this step on a suitable machine. It selects those two cases and defaults to a single worker.

```sh
for seed in 0 1 2; do
  for arm in unitary_warm varqec; do
    python benchmark/compare_varqec.py --big --arm "$arm" --seed "$seed" \
      --out "runs/big_s${seed}_${arm}.jsonl"
  done
done
```

The ablation and tolerance sweep use seed 0. The sweep uses the ordinary resource limits for the two additional tolerances.

```sh
python benchmark/compare_varqec.py --arm ours_nom1 --out runs/nom1.jsonl
for tol in 1e-6 1e-10; do
  for arm in ours unitary_warm varqec; do
    python benchmark/compare_varqec.py --arm "$arm" --tol "$tol" \
      --out "runs/t${tol}_${arm}.jsonl"
  done
done
```

## Protocol

- **Budget.** Each search has 300 seconds including verification. The parent stops a worker after a further 30 seconds. A return after the deadline counts as a miss. Loading problems, importing packages and preparing method-specific inputs take place before timing. The paper used CPU nodes on Northeastern’s Explorer cluster, four problems at a time on 16 cores and one numerical thread per problem.
- **DEMOGORQEN.** Each call has a 6 GiB numerical workspace, up to 48 attempts and 30,000 iterations. The solver uses adaptive routing, diverse proposals and a maximum of six dense starts per size. If a call finishes early without success, the next call adds 1,000 to the seed and uses the remaining time.
- **Other methods.** Both numqi optimizers use L-BFGS-B restarts. SAT expands non-Pauli errors into Pauli terms. Correcting each term can impose a stronger requirement than correcting their sum. A proof of unsatisfiability applies to this stabilizer formulation.
- **Acceptance.** All methods use the [independent checker](slate.py) with unit-spectral-norm errors. The worst ordered-pair Knill–Laflamme residual and the isometry defect must both be at most $10^{-8}$ for the main benchmark. The [compact checker](support/implicit.py) evaluates the large Clifford cases.
- **Applicability.** The ordinary sparse limit is $10^8$ nonzeros. The large reruns raise it to $10^{10}$ and raise the circuit address-space allowance from 28 to 280 GiB. Stiefel solved A20 in two seeds. Neither numqi method solved A22. A24 through A32 are outside both dense representations. SAT excludes 14 cases. This leaves 92 problems common to all four methods.
- **Timing.** Table 1 counts unavailable cases as unsolved. Mean capped times exclude unavailable cases and charge 300 seconds per other miss. For SAT, the timing calculation also excludes F01RP3 and F06HU3, where the solver proved its formulation unsatisfiable. SAT global-dephasing timeouts count as misses. The solved-case medians use successful trials only.

## Record provenance

The paper used Python 3.12.4, NumPy 2.2.6, SciPy 1.15.3, numqi 0.6.0, CPU PyTorch 2.15.0, stim 1.15.0 and python-sat 1.9.dev25. The [requirements file](requirements.txt) specifies these package versions.

The archived searches used solver revision `e5a9ea57b1557ddd3b5e4ad3ac21a52b405dfd86`. The included package exposes the dense fallback start limit as a parameter and keeps the paper’s default of six. The fitted router coefficients are unchanged. The package, problem definitions and runner are bundled here so fresh runs use a single checkout. Hardware and scheduling can change the outcomes of time-limited searches. The reported statistics always come from the saved records.

| Directory | Contents |
|:---|:---|
| [results/b100_v3](results/b100_v3/) | Seed 0 in two parts per method, with 100 problems and ten global-dephasing problems. Also contains the separate 110-problem Method 1 ablation. |
| [results/seedtol](results/seedtol/) | Seeds 1 and 2 for all four methods and the seed-0 tolerance sweeps for the three numerical methods. |
| [results/big](results/big/) | A20 and A22 reruns for both numqi methods at all three seeds. |

The [shared loader](records.py) merges the two seed-0 parts and replaces only the twelve A20/A22 entries in the main comparison. This yields 1,320 scored records. The ablation and tolerance sweeps are separate. The reporting commands read this archive exclusively.

[Back to DEMOGORQEN](../README.md)
