# Vendored: qodesign (SAT stabilizer-code design)

`vendor/qodesign/` holds four files of https://github.com/bdalfavero/qodesign at commit
dc1c782d0b3daca170e0f212337189051d286149 (2026-08-26), unmodified: `__init__.py`, `sat.py`,
`stabilizer_code.py`, `code_distance.py`. This is the code of DalFavero et al., "Satisfying Quantum
Codes", [arXiv:2608.23460](https://arxiv.org/abs/2608.23460).
The [upstream project](https://github.com/bdalfavero/qodesign/tree/dc1c782d0b3daca170e0f212337189051d286149)
identifies the [Apache License 2.0](qodesign/LICENSE). The benchmark uses
the clause builders from `sat.py` through [sat_arm.py](../sat_arm.py).
The Python dependencies are NumPy, stim and python-sat.
