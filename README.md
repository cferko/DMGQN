# DEMOGORQEN

**Adapting Quantum Codes to New Errors**

Ning Bao, Christian Ferko and Jacob March

DEMOGORQEN searches for a quantum code that corrects additional physical errors while keeping the errors the original code could correct. It preserves the logical dimension and tries to use as few extra physical qubits as possible. A learned router ranks specialized constructions. If those fail, the solver minimizes a Knill–Laflamme loss over encoders.

This repository contains the solver, its fitted router, the 110 benchmark problems, the four search methods and the records behind the paper. **[Try an example](#try-the-solver)** · **[Reproduce Table 1](#reproduce-table-1)** · **[Run the benchmark](benchmark/README.md)** · **[Use your own code](docs/solver.md)**

## Reproduce Table 1

Clone the repository and run the following commands with Python 3.12. Reading the saved records needs only the standard library.

```sh
git clone https://github.com/cferko/DEMOGORQEN-paper.git
cd DEMOGORQEN-paper
python benchmark/make_table.py
python benchmark/summarize_seedavg.py
```

Each method had five minutes per problem. The table shows verified solutions out of 110, averaged over three seeds. The uncertainty is the sample standard deviation across those runs.

| Method | Seed 0 | Seed 1 | Seed 2 | Mean ± SD |
|:---|---:|---:|---:|---:|
| **DEMOGORQEN** | **96** | **97** | **97** | **96.7 ± 0.6** |
| Stiefel search · numqi | 71 | 76 | 71 | 72.7 ± 2.9 |
| Circuit search · numqi | 39 | 42 | 43 | 41.3 ± 2.1 |
| SAT · qodesign | 80 | 80 | 80 | 80.0 ± 0.0 |

Table 1 counts cases outside a method’s input or resource limits as unsolved. On the 92 problems to which all four methods apply, DEMOGORQEN solves 79.7 and SAT solves 79.0 on average. The benchmark includes two families chosen to exercise specific solver capabilities. See the [protocol and per-family results](benchmark/README.md) for the scope of the comparison.

Use `python benchmark/make_table.py --latex` for the table rows or `python benchmark/check_records.py` to validate the archive. Running a fresh search is optional.

## Try the solver

From the repository root, create an environment with Python 3.12.

```sh
python -m venv .venv
source .venv/bin/activate
```

In Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. Then install the local package and run the [five-qubit example](examples/adapt.py).

```sh
python -m pip install .
python examples/adapt.py --seconds 15
```

The example starts with single-site dephasing on the five-qubit code and adds the coherent fault $XX + XZ/2$ on the first two qubits. It allows one extra qubit and includes noise on that qubit. Compare `original_max_defect` with `max_defect` in the output. The solver needs NumPy and SciPy. The optional comparison methods have [additional dependencies](benchmark/README.md).

The public entry point is `demogorqen.extend_code`. Every accepted encoder must pass numerical isometry and Knill–Laflamme checks on the combined errors, including cross terms. A success gives an upper bound on the required qubits. An exhausted budget leaves feasibility unresolved.

## Where to look

| Question | Start here |
|:---|:---|
| How do I specify a code, faults and allowed growth? | [Solver guide](docs/solver.md) |
| How are candidates generated and verified? | [Implementation guide](docs/solver.md#search-and-verification) · [source](src/qec_growth/) |
| How do I run one problem or all four methods? | [Benchmark guide](benchmark/README.md) |
| Which records and settings produced the paper’s numbers? | [Reproduction notes](benchmark/README.md#record-provenance) · [raw records](benchmark/results/) |

## Citation and license

Please cite **Ning Bao, Christian Ferko and Jacob March, *Adapting Quantum Codes to New Errors*** and include the version used. [Citation metadata](CITATION.cff) is available for reference managers.

DEMOGORQEN is short for **DE**sign via **MO**del-**G**uided **OR**bit search for **Q**uantum **EN**coders. The project is distributed under the [MIT License](LICENSE). The bundled [qodesign sources](benchmark/vendor/qodesign/) retain their [Apache 2.0 license](benchmark/vendor/qodesign/LICENSE).
