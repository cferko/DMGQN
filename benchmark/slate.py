"""Build the 110 paper problems and verify accepted codes independently.

problems.json records each case's recipe, dimensions and random seeds. Physical
inputs are deterministic functions of those records. The verifier normalizes
errors by spectral norm and checks all ordered old, new and cross pairs.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

TOL = 1e-8
_PHYSICAL = {}  # Physical Clifford error terms used by the independent verifier.

STABILIZERS = {
    "steane7": ("IIIXXXX", "IXXIIXX", "XIXIXIX", "IIIZZZZ", "IZZIIZZ", "ZIZIZIZ"),
    # Gottesman [[8,3,3]].
    "g833": ("XXXXXXXX", "ZZZZZZZZ", "IXIXYZYZ", "IXZYIXZY", "IYXZXZIY"),
    # Error Correction Zoo stab_9_3_3.
    "q933": ("YXXYXXIII", "ZZXIIIXYX", "ZIZZZIZYI", "IXZYIZIZZ", "XZZXZZIII", "XIXXXIXZI"),
    # Distance-3 codes from our GF(2) search.
    "s1043": ("X1X2Y4Z6X7X8Z10", "Y1X2X5Y6Z7X8Z9X10", "Z1Y3X4X5Y6X7Z8Y9", "Z2Z3X5Z6Y7X8Y9",
              "Z1Z2Y4Z5X6Z8Z9Z10", "X1Z2Z4Z5Y6Y7Y8X9X10"),
    "s1153": ("Z1X2Y5Z6Y8X11", "Z1Z2Z3X4X5X6Z8X10", "Z1X2X3X4X5X7Y9X10Z11", "X1Z2X3X5Y8X9Z10Z11",
              "Y3Y4X5Z7Y8Z9Y10Y11", "X2X3X5Z6Y7Z8Y9Y10"),
    # codetables.de [[12,6,3]].
    "g1263": ("XIIYIXIZYXYX", "ZIIXIZIYXZXZ", "IXIYZYYXIZZI", "IZIXYXXZIYYI", "IIXXXXXXXXXX",
              "IIZZZZZZZZZZ"),
}
STAB_N = {"steane7": 7, "g833": 8, "q933": 9, "s1043": 10, "s1153": 11, "g1263": 12}


def _imports():
    from qec_growth import DenseEncoder, ErrorSet, ErrorModel, GrowthSpec, CliffordEncoder
    from qec_growth.unified_operators import (DenseOperator, DiagonalOperator, IdentityOperator,
                                             PauliOperator, ScaledOperator, SumOperator,
                                             TensorOperator, lift_operator)
    return locals()


# ------------------------------------------------------------------ operator action and norms
def pauli_apply(x, z, coef, W):
    """P W for P = coef * i^{|x&z|} X^x Z^z, with bit j of x, z and of the row index referring to
    the same qubit (bit j <-> label position n-1-j, the literal_matrix convention)."""
    r = np.arange(W.shape[0])
    phase = complex(coef) * (1j ** (bin(x & z).count("1") % 4))
    if z:
        sign = (1.0 - 2.0 * (np.bitwise_count(r & z) & 1).astype(float))
        vals = (phase * sign)[:, None] * W
    else:
        vals = phase * W
    out = np.empty_like(W)
    out[r ^ x] = vals
    return out


def apply(op, W):
    """op @ W for W of shape (op.dimension, R), without forming a dense matrix where avoidable."""
    O = _imports()
    if isinstance(op, O["IdentityOperator"]):
        return W.copy()
    if isinstance(op, O["ScaledOperator"]):
        return op.coefficient * apply(op.operator, W)
    if isinstance(op, O["DiagonalOperator"]):
        return op.diagonal[:, None] * W
    if isinstance(op, O["DenseOperator"]):
        return op.matrix @ W
    if isinstance(op, O["PauliOperator"]):
        return pauli_apply(op.x, op.z, op.coefficient, W)
    if isinstance(op, O["SumOperator"]):
        out = np.zeros_like(W)
        for t in op.terms:
            out += apply(t, W)
        return out
    if isinstance(op, O["TensorOperator"]):
        dl, dr = op.left.dimension, op.right.dimension
        R = W.shape[1]
        T = W.reshape(dl, dr, R)
        T = apply(op.right, T.transpose(1, 0, 2).reshape(dr, dl * R)).reshape(dr, dl, R).transpose(1, 0, 2)
        T = apply(op.left, np.ascontiguousarray(T).reshape(dl, dr * R)).reshape(dl, dr, R)
        return T.reshape(dl * dr, R)
    from support.independent_audit import literal_matrix
    return literal_matrix(op) @ W


def diag_of(op):
    """The diagonal of op if op is diagonal in the computational basis, else None."""
    O = _imports()
    if isinstance(op, O["IdentityOperator"]):
        return np.ones(op.dimension, complex)
    if isinstance(op, O["DiagonalOperator"]):
        return np.asarray(op.diagonal, complex)
    if isinstance(op, O["ScaledOperator"]):
        d = diag_of(op.operator)
        return None if d is None else op.coefficient * d
    if isinstance(op, O["PauliOperator"]):
        if op.x:
            return None
        r = np.arange(op.dimension)
        return op.coefficient * (1.0 - 2.0 * (np.bitwise_count(r & op.z) & 1).astype(float)).astype(complex)
    if isinstance(op, O["TensorOperator"]):
        a, b = diag_of(op.left), diag_of(op.right)
        return None if a is None or b is None else np.kron(a, b)
    if isinstance(op, O["SumOperator"]):
        ds = [diag_of(t) for t in op.terms]
        return None if any(d is None for d in ds) else sum(ds)
    return None


def spectral_norm(op):
    from support.independent_audit import known_spectral_norm, literal_matrix
    v = known_spectral_norm(op)
    if v is not None and np.isfinite(v):
        return float(v)
    d = diag_of(op)
    if d is not None:
        return float(np.max(np.abs(d)))
    O = _imports()
    if isinstance(op, O["DenseOperator"]):
        return float(np.linalg.norm(op.matrix, 2))
    if isinstance(op, O["TensorOperator"]):
        return spectral_norm(op.left) * spectral_norm(op.right)
    terms = op.to_pauli_terms()
    if terms is not None and len(terms) == 1:
        return float(abs(next(iter(terms.values()))))
    if terms is not None and len(terms) == 2:
        # c P + d Q for Hermitian Paulis P, Q (exact for both commuting and anticommuting pairs).
        ((x1, z1), c), ((x2, z2), d) = terms.items()
        c, d = complex(c), complex(d)
        if (bin(x1 & z2).count("1") + bin(z1 & x2).count("1")) % 2 == 0:
            return float(max(abs(c + d), abs(c - d)))
        return float(np.sqrt(abs(c) ** 2 + abs(d) ** 2 + 2 * abs((c.conjugate() * d).imag)))
    if op.dimension <= 2 ** 11:
        return float(np.linalg.norm(literal_matrix(op), 2))
    raise ValueError("no spectral norm for operator")


def union_at(case, added):
    base, old, new, growth = case
    adds = new.at_size(base.n, added) if hasattr(new, "at_size") else new
    return list(old.lifted(added)), list(adds)


def kl_check(V, old_ops, new_ops):
    """Worst traceless part of V^dag E_a^dag E_b V over all ordered pairs of normalized errors,
    split into old/new/mixed groups, and the isometry defect."""
    import scipy.sparse as sp
    ops = list(old_ops) + list(new_ops)
    D, K = V.shape
    eye = np.eye(K)
    diags = [diag_of(o) for o in ops]
    norms = [spectral_norm(o) for o in ops]
    groups = dict(old=0.0, new=0.0, mixed=0.0)
    nold = len(old_ops)

    def grp(a, b):
        return "old" if a < nold and b < nold else "new" if a >= nold and b >= nold else "mixed"

    if all(d is not None for d in diags):
        # Diagonal errors: sparse images, and only overlapping pairs give nonzero blocks.
        cols, rows, vals = [], [], []
        for a, (d, s) in enumerate(zip(diags, norms)):
            if s == 0:
                continue
            idx = np.nonzero(np.abs(d) > 0)[0]
            img = (d[idx] / s)[:, None] * V[idx]
            rr = np.repeat(idx, K)
            cc = np.tile(a * K + np.arange(K), len(idx))
            rows.append(rr); cols.append(cc); vals.append(img.ravel())
        A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(D, len(ops) * K))
        G = (A.conj().T @ A).tocoo()
        blocks = {}
        for i, j, v in zip(G.row, G.col, G.data):
            blocks.setdefault((i // K, j // K), np.zeros((K, K), complex))[i % K, j % K] = v
        for (a, b), blk in blocks.items():
            g = grp(a, b)
            groups[g] = max(groups[g], float(np.linalg.norm(blk - np.trace(blk) / K * eye, 2)))
    else:
        imgs = np.empty((D, len(ops) * K), complex)
        for a, (o, s) in enumerate(zip(ops, norms)):
            imgs[:, a * K:(a + 1) * K] = 0 if s == 0 else apply(o, V) / s
        G = imgs.conj().T @ imgs
        for a in range(len(ops)):
            for b in range(len(ops)):
                blk = G[a * K:(a + 1) * K, b * K:(b + 1) * K]
                g = grp(a, b)
                groups[g] = max(groups[g], float(np.linalg.norm(blk - np.trace(blk) / K * eye, 2)))
    iso = float(np.linalg.norm(V.conj().T @ V - eye, 2))
    kl = max(groups.values())
    return dict(success=bool(kl <= TOL and iso <= TOL), kl_max=kl, isometry=iso, groups=groups,
                complete=True, pairs=len(ops) ** 2)


def verify(identifier, case, added, encoder):
    """Check a candidate at the requested size against the complete physical error set."""
    base = case[0]
    if added not in case[3].added_counts:
        return dict(success=False, complete=False, reason="size outside the allowed range")
    if hasattr(encoder, "gates") and hasattr(encoder, "active_isometry"):
        from support import implicit
        c = implicit.independent_verify(encoder, _PHYSICAL[identifier], len(case[1]))
        return dict(c, complete=True, pairs=c.get("ordered_pairs"))
    V = (encoder.materialize(memory_bytes=8 * 2 ** 30) if hasattr(encoder, "materialize")
         else np.asarray(encoder, complex))
    V = np.asarray(V, complex)
    if V.shape != (1 << (base.n + added), base.K):
        return dict(success=False, complete=False, reason=f"encoder shape {V.shape}")
    old_ops, new_ops = union_at(case, added)
    return kl_check(V, old_ops, new_ops)


# ------------------------------------------------------------------ existing codes
def _label_string(g, n):
    if len(g) == n and all(c in "IXYZ" for c in g):
        return g
    s = ["I"] * n
    i = 0
    while i < len(g):
        p = g[i]; j = i + 1
        while j < len(g) and g[j].isdigit():
            j += 1
        s[int(g[i + 1:j]) - 1] = p
        i = j
    return "".join(s)


def stabilizer_code(name, seed=0):
    """Dense msb encoder of the joint +1 eigenspace, from random vectors projected and orthonormalized."""
    O = _imports()
    n = STAB_N[name]
    gens = [O["PauliOperator"](_label_string(g, n)) for g in STABILIZERS[name]]
    K = 2 ** (n - len(gens))
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(2 ** n, K + 8)) + 1j * rng.normal(size=(2 ** n, K + 8))
    for g in gens:
        W = 0.5 * (W + apply(g, W))
    U, s, _ = np.linalg.svd(W, full_matrices=False)
    if not (s[K - 1] > 1e-6 * s[0] and (K == W.shape[1] or s[K] < 1e-9 * s[0])):
        raise ValueError(f"{name}: code space is not {K}-dimensional")
    V = U[:, :K]
    for g in gens:
        assert np.max(np.abs(apply(g, V) - V)) < 1e-9
    return V


def existing_code(kind):
    if kind in STABILIZERS:
        return stabilizer_code(kind)
    from qec_growth.hook_models import known_seed
    return np.asarray(known_seed(kind)[0], complex)


def _xyz_old(n):
    O = _imports()
    ops = [O["IdentityOperator"](n)]
    for q in range(n):
        for p in "XYZ":
            ops.append(O["PauliOperator"]("I" * q + p + "I" * (n - q - 1)))
    return ops


# ------------------------------------------------------------------ family builders
def build_A(row):
    """Create a Clifford encoding and transformed physical errors on up to 32 qubits."""
    O = _imports()
    from support import implicit as imp
    n, k = row["n0"], row["k"]
    gates = imp.circuit(n, row["circuit_seed"])
    old_terms = [[imp.monomial(n, {})]] + [[imp.monomial(n, {q: "X"})] for q in range(k, n)]
    if k == 1:
        new_terms = [[imp.monomial(n, {0: "Z", 1: "Z"})], [imp.monomial(n, {0: "X", 2: "Z"})]]
    else:
        a = imp.monomial(n, {0: "Z", 2: "Z"})
        b = imp.monomial(n, {1: "Y", 4: "Z"})
        new_terms = [[a], [imp.monomial(n, {1: "X", 3: "Z"})], [(np.cos(.37), a[1]), (1j * np.sin(.37), b[1])]]
    decoded = old_terms + new_terms
    physical = [[imp.transform(term, gates) for term in error] for error in decoded]
    native = []
    for error in physical:
        ops = [O["PauliOperator"]("".join(reversed(p)), coefficient=c) for c, p in error]
        native.append(ops[0] if len(ops) == 1 else O["SumOperator"](ops))
    base = O["CliffordEncoder"](n, k, gates)
    old = O["ErrorSet"](tuple(native[:len(old_terms)]), convention="lsb")
    new_set = O["ErrorSet"](tuple(native[len(old_terms):]), convention="lsb")
    new = O["ErrorModel"].from_mapping({0: new_set}, convention="lsb",
                                       specification=dict(family="slate_clifford", case=row["id"]))
    _PHYSICAL[row["id"]] = physical
    return base, old, new, O["GrowthSpec"]((0,), convention="lsb")


def _padded(V, added):
    e0 = np.zeros((1 << added, 1), complex)
    e0[0] = 1
    return np.kron(V, e0)


def build_B(row):
    O = _imports()
    V0 = existing_code(row["code"])
    n = int(round(np.log2(V0.shape[0])))
    old = _xyz_old(n)
    rng = np.random.default_rng(row["physics_seed"])
    qubits = rng.permutation(n)
    pairs = [tuple(sorted(int(q) for q in qubits[2 * i:2 * i + 2])) for i in range(row["pairs"])]
    faults = []
    for (i, j) in pairs:
        # Draw letters until the existing code fails on this fault (rule fixed in advance).
        for _ in range(200):
            a, b = rng.choice(list("XYZ"), size=2)
            s = ["I"] * n
            s[i], s[j] = a, b
            f = O["PauliOperator"]("".join(s))
            if kl_check(V0, old, [f])["kl_max"] > 1e-6:
                break
        faults.append(f)
    allowed = tuple(range(row["pairs"] + 1))
    mapping = {m: O["ErrorSet"](tuple(O["lift_operator"](f, m) for f in faults)) for m in allowed}
    new = O["ErrorModel"].from_mapping(mapping, specification=dict(family="slate_relocation", case=row["id"],
                                                                   pairs=pairs))
    growth = O["GrowthSpec"](allowed, appended_noise="noiseless", nested=True)
    return O["DenseEncoder"](V0), O["ErrorSet"](tuple(old)), new, growth


def _haar_cols(rows, cols, rng):
    z = rng.normal(size=(rows, cols)) + 1j * rng.normal(size=(rows, cols))
    q, r = np.linalg.qr(z, mode="reduced")
    ph = np.diag(r)
    return q * (ph / np.abs(ph))


def build_C(row):
    """Generate grouped diagonal dephasing errors with a protected sector."""
    O = _imports()
    rng = np.random.default_rng(row["physics_seed"])
    n, k = row["n0"], row["K"]
    d = 2 ** n
    perm = rng.permutation(d)
    halves = [perm[:d // 2], perm[d // 2:]]
    base = np.zeros((d, k), complex)
    for idx, w in zip(halves, (.43, .57)):
        base[idx] = np.sqrt(w) * _haar_cols(len(idx), k, rng)
    old = [O["IdentityOperator"](n)]
    for idx in halves:
        v = np.zeros(d, complex); v[idx] = 1
        old.append(O["DiagonalOperator"](v))
    protected = halves[0][:row["protected"]]
    groups = [protected]
    for idx in (halves[0][len(protected):], halves[1]):
        cur = 0
        while cur < len(idx):
            size = int(rng.integers(max(2, k // 2), k))
            groups.append(idx[cur:cur + size])
            cur += size
    rng.shuffle(groups)
    new_ops = []
    for idx in groups:
        v = np.zeros(d, complex); v[idx] = 1
        new_ops.append(O["DiagonalOperator"](v))
    new = O["ErrorModel"].from_mapping({0: O["ErrorSet"](tuple(new_ops))},
                                       specification=dict(family="slate_sectors", case=row["id"]))
    return O["DenseEncoder"](base), O["ErrorSet"](tuple(old)), new, O["GrowthSpec"]((0,))


def _local(n, left, block):
    O = _imports()
    op = O["DenseOperator"](block)
    right = n - left - op.n
    if right:
        op = O["TensorOperator"](op, O["IdentityOperator"](right))
    return O["TensorOperator"](O["IdentityOperator"](left), op) if left else op


def _rep(n):
    v = np.zeros((2 ** n, 2), complex); v[0, 0] = v[-1, 1] = 1
    return v


def _phase(n):
    parity = np.fromiter(((-1) ** i.bit_count() for i in range(2 ** n)), dtype=float)
    return np.stack([np.ones(2 ** n), parity], axis=1).astype(complex) / np.sqrt(2 ** n)


def _with_growth(V0, old, faults, row, allowed=(0, 1), axes="XYZ"):
    O = _imports()
    n = int(round(np.log2(V0.shape[0])))
    mapping = {}
    for a in allowed:
        lifted = [O["lift_operator"](e, a) for e in faults]
        appended = [O["PauliOperator"]("I" * q + p + "I" * (n + a - q - 1)) for q in range(n, n + a) for p in axes]
        mapping[a] = O["ErrorSet"](tuple(lifted + appended))
    new = O["ErrorModel"].from_mapping(mapping, specification=dict(family="slate", case=row["id"]))
    growth = O["GrowthSpec"](tuple(allowed), appended_noise="explicit", nested=True)
    return O["DenseEncoder"](V0), O["ErrorSet"](tuple(old)), new, growth


def _single_old(n, axes):
    O = _imports()
    return [O["IdentityOperator"](n)] + [O["PauliOperator"]("I" * q + p + "I" * (n - q - 1))
                                          for q in range(n) for p in axes]


def build_D(row):
    from scipy.linalg import expm
    I = np.eye(2, dtype=complex); X = np.array([[0, 1], [1, 0]], complex)
    Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1., -1.]).astype(complex)
    LOWER = np.array([[0, 1], [0, 0]], complex)
    rng = np.random.default_rng(row["physics_seed"])
    kind, n = row["code"], row["n0"]
    if kind == "rep":
        V0, old = _rep(n), _single_old(n, "X")
    elif kind == "phase":
        V0, old = _phase(n), _single_old(n, "Z")
    elif kind == "blocks":
        V0, old = np.kron(_rep(n // 2), _rep(n - n // 2)), _single_old(n, "X")
    else:
        V0, old = existing_code(kind), _single_old(n, "XYZ")
    f = row["fault"]
    if f == "cross_resonance":
        m = expm(-1j * (.19 * np.kron(Z, X) + .11 * np.kron(I, X) + .15 * np.kron(Z, Z)))
        faults = [_local(n, p, m) for p in row["bonds"]]
    elif f == "exchange":
        m = expm(-1j * (.28 * np.kron(X, X) + .28 * np.kron(Y, Y) + .16 * np.kron(Z, I)))
        faults = [_local(n, p, m) for p in row["bonds"]]
    elif f == "pair_damping":
        jump = np.sqrt(.31) * np.kron(LOWER, LOWER)
        vals, vecs = np.linalg.eigh(np.eye(4) - jump.conj().T @ jump)
        k0 = (vecs * np.sqrt(vals.clip(0))) @ vecs.conj().T
        faults = [_local(n, p, m) for p in row["bonds"] for m in (k0, jump)]
    elif f == "pulse":
        hx, zz, iz = np.kron(X, I), np.kron(Z, Z), np.kron(I, Z)
        m = expm(-.43j * (-hx + .32 * zz)) @ expm(-.37j * (hx + .39 * iz + .24 * zz))
        faults = [_local(n, p, m) for p in row["bonds"]]
    elif f == "haar":
        faults = [_local(n, p, _haar_cols(4, 4, rng)) for p in row["bonds"]]
    else:
        raise KeyError(f)
    return _with_growth(V0, old, faults, row)


def _hooks(name):
    """Hook errors: each generator restricted to the last two qubits of its support."""
    O = _imports()
    n = STAB_N[name]
    out = []
    for g in STABILIZERS[name]:
        s = _label_string(g, n)
        supp = [q for q in range(n) if s[q] != "I"]
        h = ["I"] * n
        for q in supp[-2:]:
            h[q] = s[q]
        out.append(O["PauliOperator"]("".join(h)))
    return out


def build_E(row):
    O = _imports()
    V0 = existing_code(row["code"])
    n = int(round(np.log2(V0.shape[0])))
    old = _single_old(n, "XYZ")
    if row["fault"] == "zz_chain":
        bonds = [(q, q + 1) for q in range(n - 1)]
    elif row["fault"] == "zz_cycle":
        bonds = [(q, (q + 1) % n) for q in range(n)]
    else:
        bonds = None
    if bonds is not None:
        faults = []
        for (a, b) in bonds:
            s = ["I"] * n; s[a] = s[b] = "Z"
            faults.append(O["PauliOperator"]("".join(s)))
    else:
        faults = _hooks(row["code"])
    return _with_growth(V0, old, faults, row)



def _fails(V0, old, faults):
    return kl_check(V0, old, faults)["kl_max"] > 1e-6


def build_F(row):
    """Redraw faults until the existing code fails on the combined error list."""
    from scipy.linalg import expm
    from support import noise as pn
    n, kind, cat = row["n0"], row["code"], row["recipe"]
    base, old = pn._initial(dict(id="F", n0=n, initial=kind))
    V0 = np.asarray(base.matrix, complex)
    old_ops = list(old)
    rng = np.random.default_rng(row["physics_seed"])
    X, Y, Z, I, LOWER = pn.X, pn.Y, pn.Z, pn.I, pn.LOWER

    def bonds(count):
        return sorted(int(b) for b in rng.choice(n - 1, size=count, replace=False))

    def draw():
        if cat == "RP":
            return pn._random_words(dict(n0=n, initial=kind), rng)
        if cat == "HU":
            return pn._haar_errors(n, rng)
        if cat == "HW":
            h = [(np.kron(Z, X), .19), (np.kron(I, X), .11), (np.kron(Z, Z), .15)] if rng.integers(2) else \
                [(np.kron(X, X), .28), (np.kron(Y, Y), .28), (np.kron(Z, I), .16)]
            m = expm(-1j * sum(c * rng.uniform(.5, 1.5) * a for a, c in h))
            return [pn._local(n, b, m) for b in bonds(int(rng.integers(1, min(3, n - 1) + 1)))]
        if cat == "DC":
            g = float(rng.uniform(.15, .4))
            jump = [np.sqrt(g) * LOWER, np.sqrt(g) * np.kron(LOWER, LOWER),
                    np.sqrt(g) * (np.kron(LOWER, I) + np.kron(I, LOWER)) / np.sqrt(2)][row["variant"]]
            sites = sorted(int(q) for q in rng.choice(n - (jump.shape[0] // 2) + 1,
                                                      size=row.get("sites", 1), replace=False))
            return [pn._local(n, q, m) for q in sites for m in pn._channel(jump)]
        raise KeyError(cat)

    for _ in range(50):
        faults = draw()
        if _fails(V0, old_ops, faults):
            break
    return _with_growth(V0, old_ops, faults, row)


def build_G(row):
    """A subspace of a distance-3 stabilizer code (still distance 3) plus nearest-neighbour ZZ."""
    O = _imports()
    V0 = stabilizer_code(row["code"])[:, :row["K"]]
    V0 = np.linalg.qr(V0)[0]
    n = int(round(np.log2(V0.shape[0])))
    faults = []
    for q in range(n - 1):
        s_ = ["I"] * n; s_[q] = s_[q + 1] = "Z"
        faults.append(O["PauliOperator"]("".join(s_)))
    return _with_growth(V0, _single_old(n, "XYZ"), faults, row)


def _pauli_sum(n, terms):
    """sum c * P for [(c, {qubit: letter})]."""
    O = _imports()
    ops = []
    for c, mp in terms:
        s_ = ["I"] * n
        for q, l in mp.items():
            s_[q] = l
        ops.append(O["PauliOperator"]("".join(s_), coefficient=c))
    return ops[0] if len(ops) == 1 else O["SumOperator"](ops)


def build_H(row):
    """Errors that are fixed combinations of Paulis."""
    O = _imports()
    kind, n = row["code"], row["n0"]
    if kind == "rep":
        V0, old = _rep(n), _single_old(n, "X")
    elif kind == "phase":
        V0, old = _phase(n), _single_old(n, "Z")
    else:
        V0 = existing_code(kind)
        old = _single_old(n, "XYZ")
    f = row["fault"]
    ring = row.get("ring", False)
    bonds = [(q, (q + 1) % n) for q in range(n if ring else n - 1)]
    if f == "collective_z":
        faults = [_pauli_sum(n, [(1.0, {q: "Z"}) for q in range(n)])]
    elif f == "collective_x":
        faults = [_pauli_sum(n, [(1.0, {q: "X"}) for q in range(n)])]
    elif f == "collective_lowering":
        low = np.array([[0, 1], [0, 0]], complex)
        L = sum(np.kron(np.kron(np.eye(2 ** q), low), np.eye(2 ** (n - q - 1))) for q in range(n))
        faults = [O["DenseOperator"](L), O["DenseOperator"](L @ L)]
    elif f == "exchange":
        faults = [_pauli_sum(n, [(.5, {a: "X", b: "X"}), (.5, {a: "Y", b: "Y"})]) for a, b in bonds]
    elif f == "conditional_phase":
        faults = [_pauli_sum(n, [(.25, {}), (-.25, {a: "Z"}), (-.25, {b: "Z"}), (.25, {a: "Z", b: "Z"})])
                  for a, b in bonds]
    else:
        raise KeyError(f)
    return _with_growth(V0, old, faults, row)


def rotated_surface_d3():
    """Stabilizers of the rotated d=3 surface code on a 3x3 grid (qubit 3r+c), with each weight-4
    face's corners in the order TL, TR, BL, BR."""
    gens, faces = [], []
    for r in range(-1, 3):
        for c in range(-1, 3):
            kind = "X" if (r + c) % 2 == 0 else "Z"
            corners = [(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)]
            data = [3 * a + b for a, b in corners if 0 <= a < 3 and 0 <= b < 3]
            inside = 0 <= r < 2 and 0 <= c < 2
            boundary = len(data) == 2 and ((r in (-1, 2) and kind == "X") or (c in (-1, 2) and kind == "Z"))
            if not (inside or boundary):
                continue
            s_ = ["I"] * 9
            for q in data:
                s_[q] = kind
            gens.append("".join(s_))
            if inside:
                faces.append((kind, data))
    return tuple(gens), faces


ORDERS = {"Z": (0, 1, 2, 3), "N": (0, 2, 1, 3), "rZ": (3, 2, 1, 0), "rN": (3, 1, 2, 0)}


def build_I(row):
    """Rotated d=3 surface code plus the hook errors of a given CNOT schedule: an ancilla fault after
    the second CNOT of a weight-4 face spreads its Pauli onto the face's last two qubits."""
    O = _imports()
    gens, faces = rotated_surface_d3()
    STABILIZERS["rsc3"], STAB_N["rsc3"] = gens, 9
    V0 = stabilizer_code("rsc3")
    faults = []
    for kind, data in faces:
        order = ORDERS[row["x_order"] if kind == "X" else row["z_order"]]
        last = [data[i] for i in order[2:]]
        s_ = ["I"] * 9
        for q in last:
            s_[q] = kind
        faults.append(O["PauliOperator"]("".join(s_)))
    return _with_growth(V0, _single_old(9, "XYZ"), faults, row, allowed=(0, 1, 2))


def build_J(row):
    """A synthetic sparse Pauli-Lindblad device model on a patch (not a published model): rates are
    log-normal, and the problem adds the m most likely two-qubit terms to a distance-3 code."""
    O = _imports()
    rng = np.random.default_rng(row["physics_seed"])
    if row["device"] == "hex7":
        n, edges, code = 7, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (1, 5)], "steane"
        V0 = existing_code(code)
    else:
        n, code = 9, "rsc3"
        edges = [(3 * r + c, 3 * r + c + 1) for r in range(3) for c in range(2)] + \
                [(3 * r + c, 3 * (r + 1) + c) for r in range(2) for c in range(3)]
        gens, _ = rotated_surface_d3()
        STABILIZERS["rsc3"], STAB_N["rsc3"] = gens, 9
        V0 = stabilizer_code("rsc3")
    terms = []
    for a, b in edges:
        for pa in "XYZ":
            for pb in "XYZ":
                terms.append((float(rng.lognormal(np.log(1e-3), 1.0)), a, b, pa + pb))
    terms.sort(key=lambda t: -t[0])
    faults = []
    for lam, a, b, pp in terms[:row["m"]]:
        s_ = ["I"] * n; s_[a], s_[b] = pp[0], pp[1]
        faults.append(O["PauliOperator"]("".join(s_)))
    return _with_growth(V0, _single_old(n, "XYZ"), faults, row)


def _collective_phases(n):
    O = _imports()
    w = np.bitwise_count(np.arange(2 ** n)).astype(float)
    lam = (n - 2 * w) / 2
    return [O["DiagonalOperator"](np.exp(-1j * 0.61 * j * lam)) for j in range(1, n + 1)]


def _grown(V0, old, new_at, local_at, allowed):
    """Existing code, old errors, and new errors new_at(N) + local_at(n0, N) at each size N."""
    O = _imports()
    n0 = int(round(np.log2(V0.shape[0])))
    mapping = {a: O["ErrorSet"](tuple(new_at(n0 + a) + local_at(n0, n0 + a))) for a in allowed}
    new = O["ErrorModel"].from_mapping(mapping, specification=dict(family="slate_side"))
    growth = O["GrowthSpec"](tuple(allowed), appended_noise="explicit", nested=True)
    return O["DenseEncoder"](V0), O["ErrorSet"](tuple(old)), new, growth


def _paulis_on(axes):
    O = _imports()

    def f(n0, N):
        return [O["PauliOperator"]("I" * q + p + "I" * (N - q - 1)) for q in range(n0, N) for p in axes]
    return f


def build_GD(row):
    kind, n = row["code"], row["n0"]
    if kind == "rep":
        V0, axes = _rep(n), "X"
    else:
        V0, axes = existing_code(kind), "XYZ"
    if V0.shape[1] > row["K"]:  # Use a K-dimensional subspace of the code.
        V0 = np.linalg.qr(V0[:, :row["K"]])[0]
    return _grown(V0, _single_old(n, axes), _collective_phases, _paulis_on(axes), (0, 1, 2, 3))


BUILD = {"A": build_A, "B": build_B, "C": build_C, "D": build_D, "E": build_E,
         "F": build_F, "G": build_G, "H": build_H, "I": build_I, "J": build_J,
         "GD": build_GD}

_ROWS = json.loads(Path(__file__).with_name("problems.json").read_text(encoding="utf-8"))
_BY_ID = {row["id"]: row for row in _ROWS}
_FAMILIES = Counter(row["category"] for row in _ROWS)
if len(_ROWS) != 110 or len(_BY_ID) != 110 or sorted(_FAMILIES.values()) != [10] * 11:
    raise ValueError("Expected 110 distinct problem IDs in eleven families of ten")


def rows(only=None):
    """Return the problem list or a validated comma-separated subset."""
    if only is None:
        return [dict(row) for row in _ROWS]
    requested = [key.strip() for key in only.split(",")]
    if len(set(requested)) != len(requested):
        raise ValueError("Duplicate problem ID in --only")
    missing = sorted(set(requested) - _BY_ID.keys())
    if missing:
        raise ValueError(f"Unknown problem IDs {missing}. Use IDs such as slate:E8")
    return [dict(_BY_ID[key]) for key in requested]


def build_case(identifier):
    row = _BY_ID[identifier]
    case = BUILD[row["family_code"]](row)
    if (case[0].n, case[0].K) != (row["n0"], row["K"]):
        raise ValueError(f"{identifier} produced unexpected input dimensions")
    return case
