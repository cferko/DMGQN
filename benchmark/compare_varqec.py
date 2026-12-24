"""Run one method on the 110 problems of Adapting Quantum Codes to New Errors.

The paper allocates 300 seconds per problem after input conversion, with one
numerical thread per worker. Every solver uses the same independent check.
The worker process receives a 30-second grace period for cleanup. Late results
count as failures. Use --help to select a subset, seed, tolerance or method.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import slate

CAP = 300.0
TOL = 1e-8
MAX_NNZ = 1e8
CHECK = 1e-14
DEPTHS = (2, 3, 4)
STALL = 200  # Iterations over which a numqi start must halve its loss.
UMAX = 6     # Widest product of two errors that is multiplied out locally.
ARMS = ("ours", "unitary_warm", "varqec", "sat_cold", "ours_nom1")

# ------------------------------------------------------------------ local forms of the errors
_PAULI = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]),
          "Z": np.diag([1., -1.])}


def _from_terms(terms, n):
    """{(x, z): c} with bit j <-> label position n-1-j, P(x,z) = i^{|x&z|} X^x Z^z."""
    support = sorted({n - 1 - j for (x, z) in terms for j in range(n) if ((x | z) >> j) & 1})
    mat = np.zeros((1 << len(support),) * 2, complex)
    for (x, z), c in terms.items():
        m = np.ones((1, 1), complex)
        for q in support:
            j = n - 1 - q
            xb, zb = (x >> j) & 1, (z >> j) & 1
            m = np.kron(m, _PAULI["Y" if xb and zb else "X" if xb else "Z" if zb else "I"])
        mat += complex(c) * m
    return support, mat


def _dense_support(M, n, rtol=1e-13):
    T = np.asarray(M, complex).reshape((2,) * (2 * n))
    scale = float(np.max(np.abs(T))) or 1.0
    trivial = []
    for q in range(n):
        def sl(a, b):
            idx = [slice(None)] * (2 * n)
            idx[q], idx[n + q] = a, b
            return T[tuple(idx)]
        if (np.max(np.abs(sl(0, 1))) <= rtol * scale and np.max(np.abs(sl(1, 0))) <= rtol * scale
                and np.max(np.abs(sl(0, 0) - sl(1, 1))) <= rtol * scale):
            trivial.append(q)
    support = [q for q in range(n) if q not in trivial]
    idx = [0 if (a % n) in trivial else slice(None) for a in range(2 * n)]
    R = T[tuple(idx)]
    s = len(support)
    return support, np.asarray(R).reshape(1 << s, 1 << s)


def local_form(op):
    from qec_growth.unified_operators import IdentityOperator, ScaledOperator, TensorOperator
    from support.independent_audit import literal_matrix
    n = op.n
    if isinstance(op, IdentityOperator):
        return [], np.eye(1, dtype=complex)
    if isinstance(op, ScaledOperator):
        s, m = local_form(op.operator)
        return s, complex(op.coefficient) * m
    if isinstance(op, TensorOperator):
        sl, ml = local_form(op.left)
        sr, mr = local_form(op.right)
        return sl + [q + op.left.n for q in sr], np.kron(ml, mr)
    terms = op.to_pauli_terms()
    if terms is not None:
        return _from_terms(terms, n)
    return _dense_support(literal_matrix(op), n)


def combined(case, added):
    base, old, new, growth = case
    adds = new.at_size(base.n, added) if hasattr(new, "at_size") else new
    return list(old.lifted(added)) + list(adds)


def _embed(s, m, U):
    """Matrix m acting on qubits s, as an operator on the ordered qubit list U (a superset of s)."""
    rest = [q for q in U if q not in s]
    full = np.kron(m, np.eye(1 << len(rest)))
    order = list(s) + rest
    u = len(U)
    perm = [order.index(q) for q in U]
    T = full.reshape((2,) * (2 * u)).transpose(perm + [u + i for i in perm])
    return T.reshape(1 << u, 1 << u)


def op_list_reduced(case, added):
    """The Hermitian and anti-Hermitian parts of every product E_a^dagger E_b (a <= b), each as one
    operator on its own support, with multiples of the identity and repeats up to scale removed.
    They span the same operator space as all ordered products, so the conditions are unchanged.
    Products on more than UMAX qubits are kept as the two ordered sequences instead."""
    locs = []
    for op in combined(case, added):
        s, m = local_form(op)
        nrm = float(np.linalg.norm(m, 2))
        if nrm > 0:
            locs.append((list(s), m / nrm))
    seen, seqs = set(), []
    for a in range(len(locs)):
        sa, ma = locs[a]
        for b in range(a, len(locs)):
            sb, mb = locs[b]
            U = sorted(set(sa) | set(sb))
            if not U:
                continue
            if len(U) > UMAX:
                # Too wide to multiply out cheaply. Keep both ordered pairs as two-step sequences,
                # which together fix every entry of the matrix.
                for (s1, m1), (s2, m2) in (((sa, ma), (sb, mb)), ((sb, mb), (sa, ma))) if a != b else (((sa, ma), (sb, mb)),):
                    seqs.append([q for q in ((list(s2), m2), (list(s1), m1.conj().T)) if q[0]])
                continue
            O = _embed(sa, ma, U).conj().T @ _embed(sb, mb, U)
            parts = (O + O.conj().T,) if a == b else (O + O.conj().T, 1j * (O - O.conj().T))
            for X in parts:
                if np.max(np.abs(X)) < 1e-12:
                    continue
                loc, R = _dense_support(X, len(U))
                if not loc:
                    continue
                supp = [U[i] for i in loc]
                v = R.ravel()
                k = int(np.argmax(np.abs(v) > 0.999 * np.max(np.abs(v))))
                key = (tuple(supp), (np.round(v / v[k], 8) + 0j).tobytes())
                if key in seen:
                    continue
                seen.add(key)
                seqs.append([(supp, R / np.linalg.norm(R, 2))])
    return seqs, len(locs)


def build_circuit(numqi, depth, n):
    circ = numqi.sim.Circuit(default_requires_grad=True)
    strides = [x for x in range(3, n) if np.gcd(x, n) == 1]
    stride = strides[0] if strides else 1
    for _ in range(depth):
        for x in range(n):
            circ.u3(x)
        if n >= 2:
            t = np.mod(-np.arange(n + 1), n)
            for x, y in zip(t[:-1], t[1:]):
                circ.cu3(int(x), int(y))
        for x in range(n):
            circ.u3(x)
        if n >= 2:
            t = np.mod(-np.arange(n + 1) * stride, n)
            for x, y in zip(t[:-1], t[1:]):
                circ.cu3(int(x), int(y))
    return circ


class _OutOfTime(Exception):
    pass


def old_residual(V, case, added):
    """Traceless residual of the old errors at the selected size."""
    return float(slate.kl_check(V, list(case[1].lifted(added)), [])["kl_max"])


def seed_codes(case):
    """The existing code with the added qubits in |0>, at each allowed size, in the convention of
    the error operators. Both qubit orders of the stored matrix are tried, and the one that
    corrects the old errors is kept."""
    base = case[0]
    M = np.asarray(base.materialize() if hasattr(base, "materialize") else base.matrix, complex)
    n0, K = base.n, M.shape[1]
    flipped = M.reshape((2,) * n0 + (K,)).transpose(list(range(n0))[::-1] + [n0]).reshape(-1, K)
    out = {}
    for added in sorted(case[3].added_counts):
        e0 = np.zeros((1 << added, 1), complex)
        e0[0] = 1
        # Registers in the lsb convention lift old errors as I_added tensor E_old, so the added
        # qubits come first there.
        tried = []
        for name, A in (("stored", M), ("reversed", flipped)):
            for place in ("added last", "added first"):
                V = np.kron(A, e0) if place == "added last" else np.kron(e0, A)
                r = old_residual(V, case, added)
                tried.append((r, f"{name}, {place}", V))
                if r < 1e-8:
                    break
            if tried[-1][0] < 1e-8:
                break
        r, name, V = min(tried, key=lambda x: x[0])
        out[added] = dict(V=V, order=name, old_residual=r)
    return out


def _sparse_model(numqi, torch, circuit, K, T):
    """numqi's VarQEC circuit ansatz with the Knill-Laflamme products taken from a stacked sparse
    tensor of Hermitian operators (the input of VarQECUnitary, built by _fast_parts) instead of from
    sequences of dense local matrices. Same circuit, same parameters, same knill_laflamme_loss; the
    operators span the same space as the products of op_list_reduced, so the loss has the same zeros.
    This avoids dense matrices for the large diagonal and Clifford problems."""
    from numqi.qec._grad import knill_laflamme_hermite_mul
    from numqi.qec._varqec import knill_laflamme_loss

    class SparseVarQEC(numqi.qec.VarQEC):
        def __init__(self):
            super().__init__(circuit, K, [], loss_type="L2")
            self.T = T

        def forward(self):
            q0 = self._run_circuit()
            psi = q0[:self.num_logical_dim].T.contiguous()
            return knill_laflamme_loss(knill_laflamme_hermite_mul(self.T, psi), self.loss_type)
    return SparseVarQEC()


def _torch_csr(mats):
    import scipy.sparse as sp
    import torch
    S = sp.vstack(mats, format="csr")
    return torch.sparse_csr_tensor(torch.from_numpy(S.indptr.astype(np.int64)),
                                   torch.from_numpy(S.indices.astype(np.int64)),
                                   torch.from_numpy(S.data.astype(np.complex128)), size=S.shape)


UNITARY_SIGMAS = (0.02, 0.2, 0.65)   # relative perturbations of the existing code, as in Method 11


def _sparse_embed(supp, R, n):
    """The matrix R on qubits supp (qubit 0 most significant) as a sparse operator on n qubits."""
    import scipy.sparse as sp
    s = len(supp)
    R = np.where(np.abs(R) > 1e-14, R, 0)
    M0 = sp.kron(sp.csr_matrix(R), sp.identity(1 << (n - s), format="csr"), format="csr")
    order = list(supp) + [q for q in range(n) if q not in supp]
    x = np.arange(1 << n)
    w = 1 << (n - 1 - np.arange(n))
    bits = (x[:, None] >> (n - 1 - np.arange(n))) & 1
    y = (bits[:, order] * w).sum(1)
    return M0[y][:, y].tocsr()


def _pauli_sparse(terms, n):
    """Sum of c * P(x, z) as a sparse matrix, P(x, z) = i^{|x&z|} X^x Z^z in the literal convention."""
    import scipy.sparse as sp
    D = 1 << n
    r = np.arange(D)
    rows, cols, vals = [], [], []
    for (x, z), c in terms.items():
        sign = (1.0 - 2.0 * (np.bitwise_count(r & z) & 1).astype(float)) if z else np.ones(D)
        rows.append(r ^ x); cols.append(r)
        vals.append(complex(c) * (1j ** (bin(x & z).count("1") % 4)) * sign)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(D, D))


def _keep(X, seen, D):
    """Drop zero operators, multiples of the identity and repeats up to scale."""
    X = X.tocsr()
    X.eliminate_zeros()
    if X.nnz == 0:
        return None
    C = X.tocoo()
    if np.all(C.row == C.col) and X.nnz == D and np.ptp(np.abs(C.data)) < 1e-12 and \
            np.allclose(C.data, C.data[0], atol=1e-12):
        return None
    v = X.data
    k = int(np.argmax(np.abs(v)))
    key = (X.indices.tobytes(), X.indptr.tobytes(), (np.round(v / v[k], 8) + 0j).tobytes())
    if key in seen:
        return None
    seen.add(key)
    return X / abs(v[k])


def _fast_parts(case, added):
    """Hermitian and anti-Hermitian parts of every product E_a^dagger E_b, for error sets whose errors
    are all diagonal, all Pauli sums, or each one or the other (mixed), without dense
    local matrices. None otherwise."""
    import scipy.sparse as sp
    n = case[0].n + added
    D = 1 << n
    if D > 2 ** 22:
        raise MemoryError(f"a dense code on {n} qubits does not fit")
    ops = combined(case, added)
    diags = [slate.diag_of(o) for o in ops]
    seen, mats = set(), []
    if all(d is not None for d in diags):
        ds = [d / np.max(np.abs(d)) for d in diags if np.max(np.abs(d)) > 0]
        for a in range(len(ds)):
            for b in range(a, len(ds)):
                w = ds[a].conj() * ds[b]
                if not np.any(w):
                    continue
                for part in ((2 * w.real,) if a == b else (2 * w.real, -2 * w.imag)):
                    X = _keep(sp.diags(part.astype(complex), format="csr"), seen, D)
                    if X is not None:
                        mats.append(X)
        return mats, len(ops)
    terms = [o.to_pauli_terms() for o in ops]
    if all(t is not None for t in terms):
        norms = [slate.spectral_norm(o) for o in ops]
        est = sum(2 * D * len(terms[a]) * len(terms[b]) for a in range(len(ops)) for b in range(a, len(ops)))
        if est > 4 * MAX_NNZ:
            raise MemoryError(f"operator stack would exceed {MAX_NNZ:.0e} nonzeros")
        Es = [_pauli_sparse(t, n) / s for t, s in zip(terms, norms) if s > 0]
        nnz = 0
        for a in range(len(Es)):
            for b in range(a, len(Es)):
                O = Es[a].conj().T @ Es[b]
                for part in ((O + O.conj().T,) if a == b else (O + O.conj().T, 1j * (O - O.conj().T))):
                    X = _keep(part, seen, D)
                    if X is not None:
                        mats.append(X)
                        nnz += X.nnz
                        if nnz > MAX_NNZ:
                            raise MemoryError(f"operator stack exceeds {MAX_NNZ:.0e} nonzeros")
        return mats, len(ops)
    # Mixed sets: every error diagonal or a Pauli sum, as in global dephasing with
    # local Pauli noise. Diagonals stay diagonal, so a field on all n qubits costs D nonzeros.
    if all(d is not None or tm is not None for d, tm in zip(diags, terms)):
        Es, sizes = [], []
        for o, d, tm in zip(ops, diags, terms):
            if d is not None:
                m = float(np.max(np.abs(d)))
                if m > 0:
                    Es.append(sp.diags(d / m, format="csr").astype(complex)); sizes.append(1)
            else:
                s = slate.spectral_norm(o)
                if s > 0:
                    Es.append(_pauli_sparse(tm, n) / s); sizes.append(len(tm))
        est = sum(2 * D * sizes[a] * sizes[b] for a in range(len(Es)) for b in range(a, len(Es)))
        if est > 4 * MAX_NNZ:
            raise MemoryError(f"operator stack would exceed {MAX_NNZ:.0e} nonzeros")
        nnz = 0
        for a in range(len(Es)):
            for b in range(a, len(Es)):
                O = Es[a].conj().T @ Es[b]
                for part in ((O + O.conj().T,) if a == b else (O + O.conj().T, 1j * (O - O.conj().T))):
                    X = _keep(part, seen, D)
                    if X is not None:
                        mats.append(X)
                        nnz += X.nnz
                        if nnz > MAX_NNZ:
                            raise MemoryError(f"operator stack exceeds {MAX_NNZ:.0e} nonzeros")
        return mats, len(ops)
    return None


def op_tensor_unitary(case, added):
    """The Hermitian operators of op_list_reduced as one stacked sparse tensor of shape (N*D, D), the
    input format of numqi.qec.VarQECUnitary. Two-step sequences are multiplied out and split into
    their Hermitian and anti-Hermitian parts, so every operator is Hermitian. All-diagonal and
    all-Pauli error sets take a direct sparse path."""
    import scipy.sparse as sp
    import torch
    n = case[0].n + added
    fast = _fast_parts(case, added)
    if fast is not None:
        mats, M = fast
        if sum(m.nnz for m in mats) > MAX_NNZ:
            raise MemoryError(f"operator stack exceeds {MAX_NNZ:.0e} nonzeros")
        S = sp.vstack(mats, format="csr")
        T = torch.sparse_csr_tensor(torch.from_numpy(S.indptr.astype(np.int64)),
                                    torch.from_numpy(S.indices.astype(np.int64)),
                                    torch.from_numpy(S.data.astype(np.complex128)), size=S.shape)
        return T, len(mats), M
    seqs, M = op_list_reduced(case, added)
    mats, nnz = [], 0
    for seq in seqs:
        O = None
        for supp, R in seq:          # the first element of a sequence is applied first
            E = _sparse_embed(list(supp), R, n)
            O = E if O is None else E @ O
        if O is None:
            continue
        herm = len(seq) == 1 and (O.nnz == 0 or abs(O - O.conj().T).max() < 1e-12)
        for X in ([O] if herm else [O + O.conj().T, 1j * (O - O.conj().T)]):
            X = X.tocsr()
            X.eliminate_zeros()
            if X.nnz == 0 or abs(X).max() < 1e-12:
                continue
            mats.append(X)
            nnz += X.nnz
            if nnz > MAX_NNZ:
                raise MemoryError(f"operator stack exceeds {MAX_NNZ:.0e} nonzeros")
    S = sp.vstack(mats, format="csr")
    T = torch.sparse_csr_tensor(torch.from_numpy(S.indptr.astype(np.int64)),
                                torch.from_numpy(S.indices.astype(np.int64)),
                                torch.from_numpy(S.data.astype(np.complex128)), size=S.shape)
    return T, len(mats), M


def unitary_arm(row, case, start, tens, seeds):
    """Stiefel search initialized by perturbing the existing code."""
    import scipy.optimize
    import torch
    import numqi
    from qec_growth import DenseEncoder
    torch.set_num_threads(1)
    base = case[0]
    K = base.K
    sizes = sorted(case[3].added_counts)
    rng = np.random.default_rng(int(row["search_seed"]) % 2**32)
    log = []
    deadline = start + CAP

    def code(model, D):
        with torch.no_grad():
            return np.asarray(model.manifold().detach().numpy()).reshape(D, K).copy()

    r = 0
    while time.perf_counter() < deadline:
        added = sizes[r % len(sizes)]
        n = base.n + added
        D = 1 << n
        T, nops, M = tens[added]
        model = numqi.qec.VarQECUnitary(n, K, T)
        hf = numqi.optimize.hf_model_wrapper(model)
        npar = len(numqi.optimize.get_model_flat_parameter(model))
        sigma = UNITARY_SIGMAS[(r // len(sizes)) % len(UNITARY_SIGMAS)]
        V = seeds[added]["V"]
        Z = rng.normal(size=V.shape) + 1j * rng.normal(size=V.shape)
        A = V + sigma * np.linalg.norm(V) * Z / np.linalg.norm(Z)
        theta0 = np.concatenate([A.real.ravel(), A.imag.ravel()])
        state = dict(loss=np.inf, last_checked=np.inf, best=np.inf, checked=None, solved=False, it=0, hist=[],
                     stalled=False)

        def fun(theta):
            if time.perf_counter() >= deadline:
                raise _OutOfTime
            f, g = hf(theta)
            state["loss"] = float(f)
            state["best"] = min(state["best"], float(f))
            return f, g

        def callback(xk):
            L = state["loss"]
            state["it"] += 1
            state["hist"].append(L)
            if state["it"] > STALL and L > 0.5 * state["hist"][-1 - STALL]:
                state["stalled"] = True
                raise _OutOfTime
            if L < CHECK and L < state["last_checked"] / 10:
                state["last_checked"] = L
                numqi.optimize.set_model_flat_parameter(model, xk)
                c = independent(row["id"], case, added, DenseEncoder(code(model, D)))
                state["checked"] = c
                if c.get("success"):
                    state["solved"] = True
                    raise _OutOfTime

        result = None
        try:
            result = scipy.optimize.minimize(fun, theta0, jac=True, method="L-BFGS-B", callback=callback,
                                             options=dict(maxiter=10**6, maxfun=10**7, ftol=0, gtol=0))
        except _OutOfTime:
            pass
        if not state["solved"] and result is not None and result.fun < 1e-12 * (TOL / 1e-8) ** 2 and time.perf_counter() < deadline:
            numqi.optimize.set_model_flat_parameter(model, result.x)
            c = independent(row["id"], case, added, DenseEncoder(code(model, D)))
            state["checked"] = c
            state["solved"] = bool(c.get("success"))
        log.append(dict(restart=r, added=added, sigma=sigma, params=npar, ops=nops, errors=M, iters=state["it"],
                        stalled=state["stalled"], best_loss=state["best"], solved=state["solved"],
                        t=time.perf_counter() - start))
        if state["solved"]:
            c = state["checked"]
            return dict(status="success", success=True, added_qubits=added, n_final=n,
                        kl_max=c.get("kl_max"), isometry=c.get("isometry"), restarts=log)
        r += 1
    return dict(status="no_verified_code", success=False, restarts=log)


def varqec_arm(row, case, start, lists):
    import scipy.optimize
    import torch
    import numqi
    from qec_growth import DenseEncoder
    torch.set_num_threads(1)
    base = case[0]
    K = base.K
    sizes = sorted(case[3].added_counts)
    rng = np.random.default_rng(int(row["search_seed"]) % 2**32)
    log = []
    deadline = start + CAP

    def verify(model, added):
        V = model.get_code().T.copy()
        checked = independent(row["id"], case, added, DenseEncoder(V))
        return checked

    r = 0
    while time.perf_counter() < deadline:
        added = sizes[r % len(sizes)]
        n = base.n + added
        entry = lists[added]
        sparse = entry[0] == "sparse"
        if sparse:
            _, T, nops, M = entry
        else:
            seqs, M = entry
            nops = len(seqs)
        if sparse:
            depth = DEPTHS[(r // len(sizes)) % len(DEPTHS)]
            model = _sparse_model(numqi, torch, build_circuit(numqi, depth, n), K, T)
        else:
            depth = DEPTHS[(r // len(sizes)) % len(DEPTHS)]
            model = numqi.qec.VarQEC(build_circuit(numqi, depth, n), K, seqs, loss_type="L2")
        hf = numqi.optimize.hf_model_wrapper(model)
        npar = len(numqi.optimize.get_model_flat_parameter(model))
        theta0 = rng.uniform(0, 2 * np.pi, size=npar)
        state = dict(loss=np.inf, last_checked=np.inf, best=np.inf, checked=None, solved=False, it=0, hist=[],
                     stalled=False)

        def fun(theta):
            if time.perf_counter() >= deadline:
                raise _OutOfTime
            f, g = hf(theta)
            state["loss"] = float(f)
            state["best"] = min(state["best"], float(f))
            return f, g

        def callback(xk):
            L = state["loss"]
            state["it"] += 1
            state["hist"].append(L)
            # Abandon a start whose loss has fallen by less than half over the last STALL iterations.
            if state["it"] > STALL and L > 0.5 * state["hist"][-1 - STALL]:
                state["stalled"] = True
                raise _OutOfTime
            if L < CHECK and L < state["last_checked"] / 10:
                state["last_checked"] = L
                numqi.optimize.set_model_flat_parameter(model, xk)
                c = verify(model, added)
                state["checked"] = c
                if c.get("success"):
                    state["solved"] = True
                    raise _OutOfTime

        result = None
        try:
            result = scipy.optimize.minimize(fun, theta0, jac=True, method="L-BFGS-B", callback=callback,
                                             options=dict(maxiter=10**6, maxfun=10**7, ftol=0, gtol=0))
        except _OutOfTime:
            pass
        if not state["solved"] and result is not None and result.fun < 1e-12 * (TOL / 1e-8) ** 2 and time.perf_counter() < deadline:
            numqi.optimize.set_model_flat_parameter(model, result.x)
            c = verify(model, added)
            state["checked"] = c
            state["solved"] = bool(c.get("success"))
        log.append(dict(restart=r, added=added, depth=depth, sigma=None, params=npar, ops=nops, sparse=sparse, errors=M,
                        iters=state["it"], stalled=state["stalled"], best_loss=state["best"], solved=state["solved"],
                        t=time.perf_counter() - start))
        if state["solved"]:
            c = state["checked"]
            return dict(status="success", success=True, added_qubits=added, n_final=n,
                        kl_max=c.get("kl_max"), isometry=c.get("isometry"), restarts=log)
        r += 1
    return dict(status="no_verified_code", success=False, restarts=log)


def ours_arm(row, case, start):
    """Run DEMOGORQEN with a fresh seed after an unresolved attempt."""
    from demogorqen import ResourceBudget, Tolerances, extend_code
    calls = []
    while True:
        seed = int(row["search_seed"]) + 1000 * len(calls)
        result = extend_code(*case[:3], growth=case[3], rng_seed=seed, tolerance=Tolerances(kl=TOL, isometry=TOL),
                             budget=ResourceBudget(wall_seconds=max(0., start + CAP - .5 - time.perf_counter()),
                                                   memory_bytes=6 * 2**30,
                                                   max_attempts=48, max_iterations=30000),
                             search_mode="minimum_qubits", router_mode="adaptive", diverse_proposals=True)
        calls.append(dict(seed=seed, status=result.status, t=round(time.perf_counter() - start, 3)))
        out = dict(status=result.status, success=False)
        if result.success:
            added = result.n - case[0].n
            c = independent(row["id"], case, added, result.encoder)
            ok = bool(c["success"] and c["complete"])
            out = dict(status="success" if ok else "verification_failed", success=ok, added_qubits=added,
                       n_final=result.n, kl_max=c.get("kl_max"), isometry=c.get("isometry"),
                       stage=(result.accounting or {}).get("selected_stage"))
        out["calls"] = calls
        if out["success"] or start + CAP - .5 - time.perf_counter() < 1.0:
            return out


def independent(identifier, case, added, encoder):
    """Use the same acceptance threshold for every arm and seed."""
    import math

    check = slate.verify(identifier, case, added, encoder)
    kl, iso = check.get("kl_max"), check.get("isometry")
    finite = all(isinstance(x, (int, float)) and math.isfinite(x) for x in (kl, iso))
    success = bool(check.get("complete") and finite and kl <= TOL and iso <= TOL)
    return dict(check, success=success, tol=TOL)


def disable_method1():
    """Method 1 ablation (arm "ours_nom1"). The orbit opening (qec_growth.orbit.orbit,
    Method 1: relabelled and locally re-oriented copies of the old code and of the five-qubit template) is
    replaced by a direct call to wire relocation (Method 2) with the whole budget, which is what orbit()
    itself does when it delegates. The router, Methods 2-10, the fallback and the size-reduction pass are
    unchanged. fixed_orbit imports orbit at call time, so patching the module attribute is enough."""
    from qec_growth import orbit as om
    from qec_growth.relocation import relocate

    def no_orbit(inputs, budget, seed, tolerance=None):
        from qec_growth import Tolerances
        base, old, new, growth = inputs
        tolerance = Tolerances() if tolerance is None else tolerance
        return relocate(base, old, new, growth=growth, budget=budget, rng_seed=seed, tolerance=tolerance)
    om.orbit = no_orbit



def _set_memory_limit(big):
    """Apply the paper's per-process address-space limit for circuit and SAT."""
    import resource
    limit = (280 if big else 28) * 2**30
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def _circuit_inputs(case):
    """Construct sparse stacks where possible and local products otherwise."""
    sizes = sorted(case[3].added_counts)
    n = case[0].n + max(sizes)
    if n > 22:
        raise MemoryError(f"a dense code on {n} qubits does not fit")
    fast = {a: _fast_parts(case, a) for a in sizes}
    if all(f is not None for f in fast.values()):
        for mats, _ in fast.values():
            if sum(m.nnz for m in mats) > MAX_NNZ:
                raise MemoryError(f"operator stack exceeds {MAX_NNZ:.0e} nonzeros")
        return {a: ("sparse", _torch_csr(mats), len(mats), count)
                for a, (mats, count) in fast.items()}
    return {a: op_list_reduced(case, a) for a in sizes}


def child(conn, row, arm, seconds, tol, big):
    """One isolated worker per problem so deadlines and the ablation are local."""
    global CAP, TOL, MAX_NNZ, CHECK
    CAP, TOL = seconds, tol
    MAX_NNZ = 1e10 if big else 1e8
    CHECK = 1e-14 * (TOL / 1e-8) ** 2
    try:
        # Load the libraries and prepare the physical inputs before starting the clock.
        import demogorqen
        from qec_growth import orbit, relocation, unified_implicit, unified_objective, unified_refine
        if arm in ("varqec", "unitary_warm"):
            import torch
            import numqi
            import scipy.optimize
        if arm == "sat_cold":
            import stim
            import pysat.solvers
            import sat_arm
            from qodesign import sat
            _set_memory_limit(big)
        case = slate.build_case(row["id"])
        too_large = None
        seeds = None
        if arm == "varqec":
            try:
                lists = _circuit_inputs(case)
            except MemoryError as exc:
                too_large = str(exc)
            _set_memory_limit(big)
        if arm == "unitary_warm":
            try:
                tens = {a: op_tensor_unitary(case, a) for a in sorted(case[3].added_counts)}
            except MemoryError as exc:
                too_large = str(exc)
            if too_large is None:
                seeds = seed_codes(case)
        if arm == "sat_cold":
            sat_prep, too_large = sat_arm.prepare(case, slate, sys.modules[__name__])
        if arm == "ours_nom1":
            disable_method1()

        conn.send(("ready", None))
        conn.recv()
        start = time.perf_counter()
        if too_large is not None:
            out = dict(status="not_applicable", success=False, reason=too_large)
        elif arm in ("ours", "ours_nom1"):
            out = ours_arm(row, case, start)
        elif arm == "sat_cold":
            out = sat_arm.sat_arm(row, case, start, independent, sat_prep, CAP)
        elif arm == "unitary_warm":
            out = unitary_arm(row, case, start, tens, seeds)
        else:
            out = varqec_arm(row, case, start, lists)
        if seeds is not None:
            out["seed"] = {str(a): dict(order=s["order"], old_residual=s["old_residual"])
                           for a, s in seeds.items()}
        out["elapsed_seconds"] = time.perf_counter() - start
        if out["success"] and out["elapsed_seconds"] > CAP:
            out.update(status="timeout", success=False)
        if TOL != 1e-8:
            out["checker_tol"] = TOL
        conn.send(("done", out))
    except Exception:
        conn.send(("error", traceback.format_exc()))
    finally:
        conn.close()


def run_one(row, args):
    import multiprocessing as mp
    base = dict(id=row["id"], category=row["category"], family=row["category"], arm=args.arm,
                n0=row["n0"], K=row["K"], search_seed=row["search_seed"], tol=args.tol)
    ctx = mp.get_context("spawn")
    a, b = ctx.Pipe()
    proc = ctx.Process(target=child, args=(b, row, args.arm, args.seconds, args.tol, args.big))
    proc.start()
    b.close()
    try:
        if not a.poll(600):
            raise TimeoutError("child did not load in 600 s")
        kind, message = a.recv()
        if kind != "ready":
            return dict(base, status="error", success=False, error=message)
        t0 = time.perf_counter()
        a.send("go")
        if a.poll(args.seconds + 30):
            kind, data = a.recv()
            if kind == "done":
                return dict(base, **data)
            return dict(base, status="error", success=False, error=data)
        return dict(base, status="killed", success=False, elapsed_seconds=time.perf_counter() - t0)
    except Exception as e:
        return dict(base, status="error", success=False, error=f'{e!r} (worker exit {proc.exitcode})')
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join(5)
        a.close()


def main():
    from concurrent.futures import as_completed
    from importlib.metadata import PackageNotFoundError, version
    from importlib.util import find_spec

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--out", type=Path, required=True, help="New JSONL file outside benchmark/results")
    ap.add_argument("--only", help="Comma-separated IDs, e.g. slate:E8,slate:F15HW5")
    ap.add_argument("--seed", type=int, choices=(0, 1, 2), default=0,
                    help="Paper seed index. The offset is 10,000,000 times this index.")
    ap.add_argument("--tol", type=float, choices=(1e-8, 1e-6, 1e-10), default=TOL)
    ap.add_argument("--workers", type=int, help="Parallel problems (default 4, 1 for --big)")
    ap.add_argument("--seconds", type=float, default=CAP, help="Budget per problem in seconds (default 300)")
    ap.add_argument("--big", action="store_true",
                    help="A20 and A22 reruns with the higher nonzero and memory limits")
    args = ap.parse_args()
    if args.big:
        if args.only is not None or args.arm not in ("varqec", "unitary_warm"):
            ap.error("--big selects A20 and A22 for varqec or unitary_warm. Omit --only.")
        args.only = "slate:A20,slate:A22"
    if args.workers is None:
        args.workers = 1 if args.big else 4
    if args.workers < 1 or not np.isfinite(args.seconds) or args.seconds <= 0.5:
        ap.error("Use at least one worker and a finite budget above 0.5 seconds")
    try:
        rows = slate.rows(args.only)
    except ValueError as exc:
        ap.error(str(exc))
    for row in rows:
        row["search_seed"] += 10_000_000 * args.seed

    import demogorqen
    packages = ["numpy", "scipy"]
    if args.arm in ("unitary_warm", "varqec"):
        packages.extend(("numqi", "torch"))
    if args.arm == "sat_cold":
        packages.extend(("stim", "python-sat"))
    if args.arm in ("sat_cold", "varqec") and find_spec("resource") is None:
        ap.error("The paper's SAT and circuit memory limits require Linux")
    try:
        versions = {package: version(package) for package in packages}
    except PackageNotFoundError as exc:
        ap.error(f"{exc}. Install the dependencies in benchmark/requirements.txt")
    versions.update(demogorqen=demogorqen.__version__, python=sys.version.split()[0])

    out = args.out.resolve()
    archived = Path(__file__).resolve().parent / "results"
    meta = out.with_name(out.name + ".settings.json")
    if out.is_relative_to(archived.resolve()) or out.exists() or meta.exists():
        ap.error("Choose a fresh output path outside benchmark/results")
    out.parent.mkdir(parents=True, exist_ok=True)
    settings = dict(arm=args.arm, seed=args.seed, tolerance=args.tol, seconds=args.seconds,
                    workers=args.workers, big=args.big, versions=versions, ids=[r["id"] for r in rows])
    with meta.open("x", encoding="utf-8") as stream:
        json.dump(settings, stream, indent=2)
        stream.write("\n")

    print(f"{args.arm}: {len(rows)} problems, {args.workers} workers", flush=True)
    failures = 0
    with out.open("x", encoding="utf-8") as stream, ThreadPoolExecutor(args.workers) as pool:
        for fut in as_completed([pool.submit(run_one, row, args) for row in rows]):
            result = fut.result()
            stream.write(json.dumps(result, default=float) + "\n")
            stream.flush()
            print(result["id"], result["status"], result.get("n_final"),
                  f"{result.get('elapsed_seconds', 0):.2f}s", result.get("kl_max"), flush=True)
            if result["status"] in ("error", "invalid_input", "verification_failed"):
                print(result.get("error", result["status"]), file=sys.stderr)
                failures += 1
    if failures:
        raise SystemExit(f"{failures} benchmark workers failed. See {out}")


if __name__ == "__main__":
    main()
