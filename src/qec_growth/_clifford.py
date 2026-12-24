"""Exact Pauli pullbacks and gate application for supplied Clifford encoders.

Wire 0 is the least significant computational bit. A Hermitian Pauli is
P(x,z)=i**popcount(x&z) X**x Z**z. Gates are chronological forward gates.
Clifford gates here specify a fixed coordinate system, never the optimization
ansatz for the repaired code.
"""
from dataclasses import dataclass
from collections import defaultdict
import numpy as np
from .unified_operators import _faithful_complex_sum


@dataclass
class SeedCode:
    name: str
    n: int
    k: int
    gates: list


def pauli_multiply(a, b):
    x, z = map(int, a)
    u, v = map(int, b)
    q = (x ^ u, z ^ v)
    power = (x & z).bit_count() + (u & v).bit_count() - (q[0] & q[1]).bit_count()
    return q, (1j)**power * (-1)**((z & u).bit_count())


def conjugate_gate(p, gate, inverse=False):
    """Return G^dagger P G if inverse, else G P G^dagger."""
    x, z = map(int, p)
    kind, *args = gate
    if kind == 'H':
        q = args[0]
        a, b = (x >> q) & 1, (z >> q) & 1
        return (x ^ ((a ^ b) << q), z ^ ((a ^ b) << q)), (-1)**(a*b)
    if kind in ('CX', 'CNOT'):
        c, t = args
        xc, xt, zc, zt = (x >> c)&1, (x >> t)&1, (z >> c)&1, (z >> t)&1
        return (x ^ (xc << t), z ^ (zt << c)), (-1)**(xc*zt*(xt ^ zc ^ 1))
    if kind == 'SWAP':
        a, b = args
        dx, dz = ((x >> a) ^ (x >> b)) & 1, ((z >> a) ^ (z >> b)) & 1
        return (x ^ (dx << a) ^ (dx << b), z ^ (dz << a) ^ (dz << b)), 1
    if kind in ('S', 'SDG'):
        q = args[0]
        a, b = (x >> q)&1, (z >> q)&1
        dagger = bool(inverse) ^ (kind == 'SDG')
        return (x, z ^ (a << q)), (-1)**(a * ((1-b) if dagger else b))
    raise ValueError(f'unsupported gate {gate}')


def conjugate_pauli(seed, p, inverse=True):
    """C0^dagger P C0 by default, with all Hermitian Pauli signs preserved."""
    phase = 1
    gates = reversed(seed.gates) if inverse else seed.gates
    for gate in gates:
        p, sign = conjugate_gate(p, gate, inverse=inverse)
        phase *= sign
    return p, phase


def error_product(a, b):
    """A^dagger B, including interference terms inside coherent errors."""
    contributions = defaultdict(list)
    for p, c in a.items():
        for q, d in b.items():
            r, phase = pauli_multiply(p, q)
            contributions[r].append(complex(c).conjugate() * d * phase)
    out = {p: _faithful_complex_sum(values) for p, values in contributions.items()}
    return {p: c for p, c in out.items() if c != 0}


def apply_gates_to_encoder(v, gates):
    """Small dense reference only; avoids full unitary construction."""
    v = np.array(v, dtype=complex, copy=True)
    ids = np.arange(v.shape[0])
    for kind, *args in gates:
        if kind in ('CX', 'CNOT'):
            c, t = args
            v = v[ids ^ (((ids >> c)&1) << t)]
        elif kind == 'SWAP':
            a, b = args
            delta = ((ids >> a) ^ (ids >> b)) & 1
            v = v[ids ^ (delta << a) ^ (delta << b)]
        elif kind == 'H':
            q = args[0]
            old = v.copy()
            partner = ids ^ (1 << q)
            v = np.where(((ids >> q)&1)[:, None] == 0,
                         old + old[partner], old[partner] - old) / np.sqrt(2)
        elif kind in ('S', 'SDG'):
            q = args[0]
            v *= ((-1j if kind == 'SDG' else 1j)**((ids >> q)&1))[:, None]
        else:
            raise ValueError(kind)
    return v
