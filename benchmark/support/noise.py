"""Physical noise generators for the seeded random and hardware-inspired cases."""
import numpy as np

from qec_growth import DenseEncoder, ErrorSet
from qec_growth.hook_models import known_seed
from qec_growth.unified_operators import DenseOperator, IdentityOperator, PauliOperator, TensorOperator

I, X, Y, Z = (np.asarray(a, dtype=complex) for a in (
    [[1,0],[0,1]], [[0,1],[1,0]], [[0,-1j],[1j,0]], [[1,0],[0,-1]]))
LOWER = np.asarray([[0,1],[0,0]], dtype=complex)


def _single(n, pos, letter):
    return PauliOperator("I"*pos + letter + "I"*(n-pos-1))


def _word(n, positions, letters):
    s = ["I"]*n
    for q, a in zip(positions, letters, strict=True):
        s[int(q)] = a
    return PauliOperator("".join(s))


def _local(n, left, block):
    op = DenseOperator(block)
    right = n - left - op.n
    if right:
        op = TensorOperator(op, IdentityOperator(right))
    return TensorOperator(IdentityOperator(left), op) if left else op


def _rep(n):
    v = np.zeros((2**n, 2), complex)
    v[0, 0] = v[-1, 1] = 1
    return v


def _initial(row):
    n, kind = row["n0"], row["initial"]
    axes = "X"
    sites = range(n)
    if kind in {"five", "steane", "shor"}:
        v = known_seed(kind)[0]
        axes = "XYZ"
    elif kind == "phase":
        parity = np.fromiter(((-1)**i.bit_count() for i in range(2**n)), dtype=float)
        v = np.stack([np.ones(2**n), parity], axis=1).astype(complex)/np.sqrt(2**n)
        axes = "Z"
    elif kind == "blocks":
        v = np.kron(_rep(n//2), _rep(n-n//2))
    elif kind == "rep":
        v = _rep(n)
    else:
        raise ValueError(f"Unknown seed code {kind}")
    old = [IdentityOperator(n), *(_single(n,q,p) for q in sites for p in axes)]
    return DenseEncoder(v), ErrorSet(tuple(old))


def _random_words(row, rng):
    n = row["n0"]
    count, wmin, wmax = {3:(3,1,2), 4:(4,1,3), 5:(4,2,3), 7:(5,2,4),
                         9:(6,2,4), 12:(7,1,5)}[n]
    labels = set()
    # For repetition/phase seeds, plant one randomly located conjugate error
    # to exercise growth. The remaining alternatives are unconditioned draws.
    if row["initial"] in {"rep", "blocks", "phase"}:
        labels.add(_single(n, int(rng.integers(n)), "X" if row["initial"]=="phase" else "Z").label)
    elif row["initial"] == "shor":
        block = int(rng.integers(3))*3
        labels.add(_word(n, block+rng.choice(3, size=2, replace=False), "XX").label)
    while len(labels) < count:
        w = int(rng.integers(wmin,wmax+1))
        pos = rng.choice(n, size=w, replace=False)
        letters = rng.choice(list("XYZ"), size=w)
        labels.add(_word(n,pos,letters).label)
    return [PauliOperator(s) for s in sorted(labels)]


def _haar(d, rng):
    z = rng.normal(size=(d,d)) + 1j*rng.normal(size=(d,d))
    q, r = np.linalg.qr(z)
    phases = np.diag(r)
    return q * (phases / np.abs(phases))


def _haar_errors(n, rng):
    widths = {3:[2], 4:[2,2], 5:[3], 6:[3,2], 8:[2,3,2], 10:[3,3,3]}[n]
    chosen = set()
    ops = []
    for w in widths:
        pos = int(rng.choice([q for q in range(n-w+1) if q not in chosen]))
        chosen.add(pos)
        ops.append(_local(n,pos,_haar(2**w,rng)))
    return ops


def _channel(jump):
    # Kraus completeness for K1=jump and positive K0=sqrt(I-K1†K1).
    d = len(jump)
    vals, vecs = np.linalg.eigh(np.eye(d) - jump.conj().T @ jump)
    if vals.min() < -1e-12:
        raise ValueError("Invalid loss branch")
    return [(vecs*np.sqrt(vals.clip(0))) @ vecs.conj().T, jump]
