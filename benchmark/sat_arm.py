"""SAT discovery for the stabilizer-code comparison.

Use the vendored qodesign clause builders of DalFavero et al.,
arXiv:2608.23460. See vendor/README_qodesign.md for source information.

We split the errors into Pauli terms. A code correcting the terms separately
corrects the original errors. The converse need not hold. The split field
reports whether the transformation changed the problem.

For each allowed size, search for n-k commuting generators such that each
pairwise Pauli product anticommutes with a generator or belongs to their group
up to phase. This permits degenerate codes. MapleCM solves the hard clauses.

Input conversion precedes timing. Clause generation, solving, encoder
construction and independent verification share the time budget. Try sizes
in ascending order, giving each a fair share of the remaining time.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))

PROD_CAP = 300_000  # Maximum number of distinct products
SPLIT_MAX_SUPPORT = 10        # widest non-Pauli, non-diagonal error that is split by a dense transform
DENSE_MAX_N = 22              # widest code built as a dense encoder for the shared check


class TooLarge(Exception):
    pass


# ------------------------------------------------------------------ Pauli terms as bit masks
# A Pauli is (x, z) with bit j of x, z referring to label position n-1-j, P(x, z) = i^{|x&z|} X^x Z^z
# (slate.pauli_apply). In stim strings, index q is label position q, so bit n-1-q.

def _wht(a, axis=-1):
    """Unnormalized Walsh-Hadamard transform along an axis of length 2^m: out[z] = sum_r (-1)^{z.r} a[r]."""
    a = np.array(a, dtype=complex, copy=True)
    a = np.moveaxis(a, axis, -1)
    L = a.shape[-1]
    h = 1
    while h < L:
        v = a.reshape(a.shape[:-1] + (L // (2 * h), 2, h))
        x, y = v[..., 0, :].copy(), v[..., 1, :].copy()
        v[..., 0, :], v[..., 1, :] = x + y, x - y
        h *= 2
    return np.moveaxis(a, -1, axis)


def _matrix_terms(M, s):
    """Nonzero Pauli terms (x, z) of a 2^s x 2^s matrix, bits in the matrix's own index order."""
    D = 1 << s
    r = np.arange(D)
    G = np.stack([M[r ^ x, r] for x in range(D)])     # G[x, r] = M[r^x, r]; (X^x Z^z)[r^x, r] = (-1)^{z.r}
    C = _wht(G, axis=1) / D                           # coefficient of X^x Z^z
    tol = 1e-11 * max(1.0, float(np.max(np.abs(C))))
    xs, zs = np.nonzero(np.abs(C) > tol)
    return [(int(x), int(z)) for x, z in zip(xs, zs)]


def pauli_split(op, slate, cv):
    """Set of Pauli terms (x, z) of op on op.n qubits."""
    n = op.n
    try:
        t = op.to_pauli_terms()
    except Exception:
        t = None
    if t is not None:
        tol = 1e-11 * max([1.0] + [abs(complex(c)) for c in t.values()])
        return {(int(x), int(z)) for (x, z), c in t.items() if abs(complex(c)) > tol}
    d = slate.diag_of(op)
    if d is not None:
        c = _wht(np.asarray(d, complex)) / len(d)
        tol = 1e-11 * max(1.0, float(np.max(np.abs(c))))
        zs = np.nonzero(np.abs(c) > tol)[0]
        if len(zs) > PROD_CAP:
            raise TooLarge(f"a diagonal error has {len(zs)} Pauli terms")
        return {(0, int(z)) for z in zs}
    support, M = cv.local_form(op)
    s = len(support)
    if s > SPLIT_MAX_SUPPORT:
        raise TooLarge(f"a non-Pauli error acts on {s} qubits")
    out = set()
    for lx, lz in _matrix_terms(np.asarray(M, complex), s):
        x = z = 0
        for i, q in enumerate(support):          # local bit s-1-i <-> label support[i] <-> global bit n-1-q
            if (lx >> (s - 1 - i)) & 1:
                x |= 1 << (n - 1 - q)
            if (lz >> (s - 1 - i)) & 1:
                z |= 1 << (n - 1 - q)
        out.add((x, z))
    return out


def split_at(case, added, slate, cv):
    """Pauli terms of the combined set at a size, whether the split changed anything, and the
    distinct products of two different terms (identity dropped)."""
    ops = cv.combined(case, added)
    terms, split = set(), False
    for op in ops:
        t = pauli_split(op, slate, cv)
        split |= len(t) > 1           # not a single Pauli up to a scalar
        terms |= t
    terms = sorted(terms)
    if len(terms) * (len(terms) - 1) // 2 > 4 * PROD_CAP:
        raise TooLarge(f"{len(terms)} Pauli terms")
    prods = set()
    for a in range(len(terms)):
        xa, za = terms[a]
        for b in range(a + 1, len(terms)):
            xb, zb = terms[b]
            p = (xa ^ xb, za ^ zb)
            if p != (0, 0):
                prods.add(p)
        if len(prods) > PROD_CAP:
            raise TooLarge(f"more than {PROD_CAP} distinct products of {len(terms)} Pauli terms")
    return dict(terms=len(terms), split=bool(split), products=sorted(prods), ops=len(ops))


def to_stim(x, z, n, sign=1):
    import stim
    xs = np.array([(x >> (n - 1 - q)) & 1 for q in range(n)], bool)
    zs = np.array([(z >> (n - 1 - q)) & 1 for q in range(n)], bool)
    p = stim.PauliString.from_numpy(xs=xs, zs=zs)
    return p if sign > 0 else -p


def from_stim(p, n):
    xs, zs = p.to_numpy()
    x = z = 0
    for q in range(n):
        if xs[q]:
            x |= 1 << (n - 1 - q)
        if zs[q]:
            z |= 1 << (n - 1 - q)
    return x, z


def independent(gens, n):
    """An independent subset of the generators, generating the same group up to phases. A dependent
    set taken with arbitrary signs can contain -I and so have no common +1 eigenspace; an independent
    subset never does, and SAT's conditions (detected, or in the group up to a phase) still hold."""
    basis, keep = {}, []
    for g in gens:
        w = (g[0] << n) | g[1]
        while w:
            h = w.bit_length() - 1
            if h not in basis:
                basis[h] = w
                keep.append(g)
                break
            w ^= basis[h]
    return keep


# ------------------------------------------------------------------ encoders from stabilizers
def dense_encoder(gens, n, K, seed):
    """Orthonormal basis of a K-dimensional subspace of the joint +1 eigenspace of the generators
    (sign * P(x, z)). If the generators are dependent the eigenspace is larger, and any K-dimensional
    subspace of it is a code with the same correction properties."""
    from slate import pauli_apply
    gens = independent(gens, n)
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(1 << n, K + 4)) + 1j * rng.normal(size=(1 << n, K + 4))
    for x, z, s in gens:
        W = 0.5 * (W + pauli_apply(x, z, s, W))
    U, sv, _ = np.linalg.svd(W, full_matrices=False)
    if not sv[K - 1] > 1e-6 * sv[0]:
        raise ValueError("code space smaller than K")
    return U[:, :K]


def clifford_encoder(gens, n, k):
    """CliffordEncoder (lsb wires: wire w is bit w) whose ancilla wires k..n-1 map to the
    generators, from stim's tableau synthesis (gates H, S, CX). Dependent generators are completed to
    n-k independent ones by the tableau, which gives a subcode."""
    import stim
    from qec_growth import CliffordEncoder

    def wire_string(x, z):
        xs = np.array([(x >> w) & 1 for w in range(n)], bool)
        zs = np.array([(z >> w) & 1 for w in range(n)], bool)
        return stim.PauliString.from_numpy(xs=xs, zs=zs)

    stabs = [wire_string(x, z) for x, z, _ in independent(gens, n)]
    T = stim.Tableau.from_stabilizers(stabs, allow_redundant=True, allow_underconstrained=True)
    # T maps Z_i to the generators (then completions) for i < n-k. Send wire k+i to wire i first.
    perm = list(range(k, n)) + list(range(k))          # input wire perm[i] -> tableau qubit i
    gates = []
    where = {w: w for w in range(n)}
    content = list(range(n))                           # content[q]: input wire now on qubit q
    for i, w in enumerate(perm):
        q = where[w]
        if q != i:
            gates += [("CX", i, q), ("CX", q, i), ("CX", i, q)]    # a SWAP; the checker knows H, S, CX
            a, b = content[i], content[q]
            content[i], content[q] = b, a
            where[a], where[b] = q, i
    for ins in T.to_circuit("elimination"):
        name, ts = ins.name, [t.value for t in ins.targets_copy()]
        if name in ("H", "S"):
            gates += [(name, q) for q in ts]
        elif name == "CX":
            gates += [("CX", ts[i], ts[i + 1]) for i in range(0, len(ts), 2)]
        else:
            raise ValueError(f"unexpected gate {name}")
    return CliffordEncoder(n, k, tuple(gates))


def _deadline_check(deadline):
    if time.perf_counter() >= deadline:
        raise TimeoutError


def _solve(builder, name, deadline):
    from pysat.solvers import Solver
    _deadline_check(deadline)
    S = Solver(name=name, bootstrap_with=builder.clauses)
    t = threading.Timer(max(0.0, deadline - time.perf_counter()), S.interrupt)
    t.start()
    try:
        res = S.solve_limited(expect_interrupt=True)
        model = S.get_model() if res else None
    finally:
        t.cancel()
        S.delete()
    return res, model


def discovery(n, k, prods, deadline):
    """n-k free commuting stabilizers with every product detected or in the group."""
    from qodesign import sat as Q
    builder = Q._CnfBuilder()
    strings = [Q._CnfVarString.fresh(n, builder) for _ in range(n - k)]
    for c in strings:
        builder.add([v for q in range(n) for v in (c.xs[q], c.zs[q]) if not isinstance(v, bool)])
    for i in range(len(strings)):
        for j in range(i):
            lits, const = Q._symplectic_terms(builder, strings[i], strings[j])
            builder.assert_parity(lits, const, False)
    for idx, (x, z) in enumerate(prods):
        if idx % 256 == 0:
            _deadline_check(deadline)
        builder.add(Q._detect_or_trivial_clause(builder, strings, [], to_stim(x, z, n), n))
    info = dict(vars=builder.num_vars, clauses=len(builder.clauses), constrained_products=len(prods))
    res, model = _solve(builder, "maplecm", deadline)
    if not res:
        return res, None, info
    pos = set(l for l in model if l > 0)
    return True, [from_stim(c.to_stim(pos), n) + (1,) for c in strings], info


def prepare(case, slate, cv):
    """Compute Pauli products before timing and identify inapplicable cases."""
    base, growth = case[0], case[3]
    K = base.K
    k = int(round(np.log2(K)))
    if 1 << k != K:
        return None, f"K = {K} is not a power of two"
    sizes = sorted(growth.added_counts)
    per = {}
    try:
        for a in sizes:
            per[a] = split_at(case, a, slate, cv)
    except TooLarge as exc:
        return None, f"Pauli split too large: {exc}"
    return dict(sizes=sizes, per=per, k=k), None


def sat_arm(row, case, start, verify, prep, cap):
    base = case[0]
    n0, K, k = base.n, base.K, prep["k"]
    deadline_all = start + cap
    log = []
    sizes = prep["sizes"]
    for i, a in enumerate(sizes):
        now = time.perf_counter()
        if now >= deadline_all:
            break
        deadline = now + (deadline_all - now) / (len(sizes) - i)
        n = n0 + a
        entry = dict(added=a, terms=prep["per"][a]["terms"], products=len(prep["per"][a]["products"]))
        try:
            res, gens, info = discovery(n, k, prep["per"][a]["products"], deadline)
        except TimeoutError:
            entry.update(result="timeout_building", t=time.perf_counter() - start)
            log.append(entry)
            continue
        entry.update(info)
        entry["result"] = "sat" if res else "unsat" if res is False else "timeout"
        entry["t"] = time.perf_counter() - start
        log.append(entry)
        if not res:
            continue
        try:
            if n <= DENSE_MAX_N:
                enc = cv_dense(gens, n, K, int(row["search_seed"]))
            else:
                enc = clifford_encoder(gens, n, k)
        except Exception as exc:
            entry["encoder_error"] = repr(exc)
            continue
        c = verify(row["id"], case, a, enc)
        entry.update(kl_max=c.get("kl_max"), isometry=c.get("isometry"), checked=bool(c.get("success")))
        if c.get("success") and c.get("complete", True):
            return dict(status="success", success=True, added_qubits=a, n_final=n, kl_max=c.get("kl_max"),
                        isometry=c.get("isometry"), split=any(v["split"] for v in prep["per"].values()),
                        sizes=log)
        entry["result"] = "verification_failed"
    status = "proved_unsat" if log and len(log) == len(sizes) and all(e["result"] == "unsat" for e in log) \
        else "no_verified_code"
    return dict(status=status, success=False, split=any(v["split"] for v in prep["per"].values()), sizes=log)


def cv_dense(gens, n, K, seed):
    from qec_growth import DenseEncoder
    return DenseEncoder(dense_encoder(gens, n, K, seed))
