"""Independent Clifford contractions for the large-register benchmark family."""
import itertools
import math

import numpy as np

PAULIS = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], complex),
    "Y": np.array([[0, -1j], [1j, 0]], complex),
    "Z": np.diag([1., -1.]).astype(complex),
}


def tensor_lsb(labels):
    result = np.ones((1, 1), complex)
    for p in reversed(labels):
        result = np.kron(result, PAULIS[p])
    return result


def identify(matrix):
    n = int(round(math.log2(matrix.shape[0])))
    for labels in itertools.product(PAULIS, repeat=n):
        p = tensor_lsb(labels)
        coefficient = np.trace(p.conj().T @ matrix) / len(p)
        if abs(coefficient) > .99:
            phase = min((1, -1, 1j, -1j), key=lambda z: abs(z-coefficient))
            assert np.max(abs(matrix-phase*p)) < 1e-13
            return labels, phase
    raise AssertionError("Gate failed Pauli closure")


# Tiny-matrix conjugation tables derived independently of the solver.
H = (PAULIS["X"] + PAULIS["Z"]) / np.sqrt(2)
S = np.diag([1., 1j])
CX = np.zeros((4, 4), complex)
for _j in range(4):
    CX[_j ^ (((_j >> 0) & 1) << 1), _j] = 1
GATES = {"H": H, "S": S, "SDG": S.conj().T, "CX": CX}
CONJ = {}
for _name, _u in GATES.items():
    for _inverse in (False, True):
        _v = _u.conj().T if _inverse else _u
        for _labels in itertools.product(PAULIS, repeat=1 if len(_u)==2 else 2):
            CONJ[_name, _inverse, _labels] = identify(_v @ tensor_lsb(_labels) @ _v.conj().T)
MULTIPLY = {(a, b): identify(PAULIS[a] @ PAULIS[b]) for a in PAULIS for b in PAULIS}


def transform(term, gates, inverse=False):
    coefficient, labels = term
    labels = list(labels)
    for gate in reversed(gates) if inverse else gates:
        kind, *wires = gate
        local, phase = CONJ[kind, inverse, tuple(labels[q] for q in wires)]
        coefficient *= phase
        for q, p in zip(wires, local):
            labels[q] = p
    return complex(coefficient), tuple(labels)


def multiply_terms(a, b):
    c, p = a
    d, q = b
    coefficient = c.conjugate() * d
    out = []
    for x, y in zip(p, q):
        labels, phase = MULTIPLY[x, y]
        out.append(labels[0])
        coefficient *= phase
    return coefficient, tuple(out)


def monomial(n, changes):
    labels = ["I"] * n
    for q, p in changes.items():
        labels[q] = p
    return (1.+0j, tuple(labels))


def circuit(n, seed):
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(3):
        for q in range(n):
            result.append(("H", q))
            if rng.integers(2):
                result.append(("S", q))
        order = rng.permutation(n).tolist()
        for a, b in zip(order, order[1:]+order[:1]):
            result.append(("CX", a, b))
    return tuple(result)



def decoded_compression(labels, encoder, cache):
    active = tuple(encoder.active_wires)
    key = labels
    if key in cache:
        return cache[key]
    K, k = encoder.K, encoder.k
    if any(labels[q] in "XY" for q in range(k,encoder.n) if q not in active):
        result = np.zeros((K,K),complex)
    else:
        local = tensor_lsb(tuple(labels[q] for q in active))
        block = encoder.active_isometry.conj().T @ local @ encoder.active_isometry
        active_logical = [q for q in range(k) if q in active]
        spectator = [q for q in range(k) if q not in active]
        indices = [sum(((i>>q)&1)<<j for j,q in enumerate(active_logical)) for i in range(K)]
        result = np.empty((K,K),complex)
        for i in range(K):
            for j in range(K):
                result[i,j] = block[indices[i],indices[j]] * np.prod(
                    [PAULIS[labels[q]][(i>>q)&1,(j>>q)&1] for q in spectator])
    cache[key] = result
    return result


def independent_verify(encoder, physical, old_count, *, return_blocks=False):
    """Coherently contract all original ordered products with full K×K blocks."""
    decoded = [[transform(term, encoder.gates, inverse=True) for term in error] for error in physical]
    cache, groups, worst, blocks = {}, {"old":0.,"mixed":0.,"new":0.}, None, []
    eye = np.eye(encoder.K)
    for i, a in enumerate(decoded):
        for j, b in enumerate(decoded):
            block = np.zeros((encoder.K,encoder.K),complex)
            for aa in a:
                for bb in b:
                    coefficient, labels = multiply_terms(aa,bb)
                    block += coefficient * decoded_compression(labels,encoder,cache)
            value = float(np.linalg.norm(block-np.trace(block)/encoder.K*eye,2))
            group = "old" if i<old_count and j<old_count else "new" if i>=old_count and j>=old_count else "mixed"
            if value > max(groups.values()):
                worst = (i,j)
            groups[group] = max(groups[group],value)
            if return_blocks:
                blocks.append(block)
    gram = encoder.active_isometry.conj().T @ encoder.active_isometry
    isometry = float(np.linalg.norm(gram-np.eye(len(gram)),2))
    result = dict(success=max(groups.values())<=1e-8 and isometry<=1e-8,
        kl_max=max(groups.values()), isometry=isometry, groups=groups,
        ordered_pairs=len(physical)**2, worst_pair=worst, exact_error_spectral_norms=1,
        method="independent Clifford lookup with coherent pair products and logical spectral norms")
    return (result,blocks) if return_blocks else result
