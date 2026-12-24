"""Exact original-pair constraints for unrestricted seed-decoded patches.

No error is projected before forming E_i^dagger E_j. Frozen syndrome bits are
contracted only after complete seed conjugation. Spectator logical identity
requires scalar compression; each nonidentity spectator Pauli requires ZERO.
"""
from collections import defaultdict
from dataclasses import dataclass, field
import numpy as np
from ._clifford import (conjugate_pauli, error_product,
                        apply_gates_to_encoder)
from .unified_operators import _faithful_complex_sum


def compress_bits(mask, wires):
    return sum(((int(mask) >> q)&1) << j for j, q in enumerate(wires))


def sparse_key(terms):
    return tuple(sorted((int(x), int(z), float(complex(c).real), float(complex(c).imag))
                        for (x, z), c in terms.items() if c != 0))


def build_decoded_products(seed, errors):
    cache = {}
    products = []
    for i, a in enumerate(errors):
        for j, b in enumerate(errors):
            contributions = defaultdict(list)
            for p, c in error_product(a, b).items():
                if p not in cache:
                    cache[p] = conjugate_pauli(seed, p)
                q, sign = cache[p]
                contributions[q].append(c * sign)
            terms = {p: _faithful_complex_sum(values) for p, values in contributions.items()}
            products.append({'pair': (i, j),
                             'terms': {p: c for p, c in terms.items() if c != 0}})
    return products


def initial_active_encoder(seed, active_wires):
    active_logical = sorted(q for q in active_wires if q < seed.k)
    v = np.zeros((1 << len(active_wires), 1 << len(active_logical)), complex)
    locations = {q: j for j, q in enumerate(active_wires)}
    for a in range(1 << len(active_logical)):
        row = sum(((a >> j)&1) << locations[q] for j, q in enumerate(active_logical))
        v[row, a] = 1
    return v


@dataclass
class DecodedConstraints:
    operators: np.ndarray
    zero_flags: np.ndarray
    weights: np.ndarray
    initial_encoder: np.ndarray
    active_wires: list
    active_logical_wires: list
    spectator_logical_wires: list
    frozen_syndrome_wires: list
    n_total: int
    seed_n: int
    seed_k: int
    raw_pairs: list
    raw_group_operators: np.ndarray
    raw_group_zero_flags: np.ndarray
    pair_group_indices: list
    metadata: dict = field(default_factory=dict)

    def loss(self, t):
        if len(self.operators) == 0:
            return 0.0
        c = np.einsum('da,gde,eb->gab', t.conj(), self.operators, t, optimize=True)
        k = t.shape[1]
        c[~self.zero_flags] -= (np.trace(c[~self.zero_flags], axis1=1, axis2=2)/k)[:, None, None]*np.eye(k)
        return float(np.sum(self.weights * np.sum(abs(c)**2, axis=(1,2))) / k)

    def verify(self, t, tol=1e-8):
        """Sufficient original-pair spectral bound, without full 2^k matrices.

        Original products and all coherent spectator groups are retained. For
        each pair, ||sum_beta C_beta tensor P_beta||_2 <= sum_beta ||C_beta||_2.
        This is conservative and may reject a near-solution, but cannot make
        false acceptance through cancellation or dropping pair constraints.
        """
        t = np.asarray(t)
        orth = float(np.linalg.norm(t.conj().T@t-np.eye(t.shape[1]), 2))
        bounds = []
        if len(self.raw_group_operators):
            c = np.einsum('da,gde,eb->gab', t.conj(), self.raw_group_operators, t, optimize=True)
            k = t.shape[1]
            c[~self.raw_group_zero_flags] -= (np.trace(c[~self.raw_group_zero_flags], axis1=1, axis2=2)/k)[:, None, None]*np.eye(k)
            norms = np.linalg.norm(c, ord=2, axis=(1,2))
            bounds = [float(np.sum(norms[idx])) if len(idx) else 0.0
                      for idx in self.pair_group_indices]
        else:
            bounds = [0.0 for _ in self.raw_pairs]
        worst = int(np.argmax(bounds)) if bounds else None
        maximum = bounds[worst] if worst is not None else 0.0
        return {'success': bool(maximum <= tol and orth <= tol),
                'max_bound': maximum, 'max_residual': maximum,
                'orthogonality': orth, 'ordered_pair_count': len(self.raw_pairs),
                'worst_pair': self.raw_pairs[worst]['pair'] if worst is not None else None,
                'verification': 'all original pairs; exact grouping; conservative spectral norm bound',
                'tol': float(tol)}


def compile_constraints(seed, errors, active_wires, n_total=None, decoded_products=None,
                        max_dense_bytes=512*1024**2):
    n_total = seed.n if n_total is None else int(n_total)
    active = list(map(int, active_wires))
    if len(active) != len(set(active)) or any(q < 0 or q >= n_total for q in active):
        raise ValueError('active_wires must be distinct valid decoded wire indices')
    if any(q not in active for q in range(seed.n, n_total)):
        raise ValueError('all appended qubits must be editable and explicitly noisy in the supplied union')
    logical = sorted(q for q in active if q < seed.k)
    spectator = [q for q in range(seed.k) if q not in active]
    frozen = [q for q in range(seed.k, seed.n) if q not in active]
    fmask = sum(1 << q for q in frozen)
    p, k = len(active), len(logical)
    d = 1 << p
    products = build_decoded_products(seed, errors) if decoded_products is None else decoded_products
    matrix_cache = {}
    physical_indices = np.arange(d,dtype=np.int64)

    def budget_check(extra_dense=0,extra_actions=0):
        # Stacking lists into the returned arrays temporarily duplicates all
        # dense constraint matrices. Include that peak before allocating them.
        dense_count=len(canon_ops)+len(raw_ops)+extra_dense
        peak=(2*dense_count+4)*16*d*d + (len(matrix_cache)+extra_actions)*24*d
        if max_dense_bytes is not None and peak>max_dense_bytes:
            raise MemoryError(f'compiled active constraints would exceed the '
                f'{max_dense_bytes/1024**2:.1f} MiB construction budget '
                f'(estimated peak {peak/1024**2:.1f} MiB, p={p}); '
                f'use a smaller patch or a matrix-free constraint backend')

    def matrix_of(terms):
        budget_check(extra_dense=1)
        out = np.zeros((d,d), complex)
        for q, c in terms.items():
            if q not in matrix_cache:
                budget_check(extra_dense=1,extra_actions=1)
                x,z=q
                sign=np.fromiter(((-1)**((int(j)&z).bit_count()) for j in physical_indices),
                                 dtype=np.float64,count=d).astype(complex)
                sign *= (1j)**((x&z).bit_count())
                matrix_cache[q]=(physical_indices^x,sign)
            permutation,values=matrix_cache[q]
            out[permutation,physical_indices] += c*values
        return out

    # Deduplication only combines algebraically identical objectives. All raw
    # original pairs remain separately represented for acceptance.
    canon_lookup, canon_ops, canon_zero, canon_weights = {}, [], [], []
    raw_lookup, raw_ops, raw_zero, raw_pairs, pair_indices = {}, [], [], [], []
    obstructions = []
    scalar_identity_dropped = 0
    term_count = 0
    for item in products:
        grouped = defaultdict(lambda: defaultdict(list))
        for (x,z), c in item['terms'].items():
            if x & fmask:
                continue
            beta = (compress_bits(x,spectator), compress_bits(z,spectator))
            local = (compress_bits(x,active), compress_bits(z,active))
            grouped[beta][local].append(c)
        groups = {beta: {q: _faithful_complex_sum(values) for q, values in terms.items()}
                  for beta, terms in grouped.items()}
        groups = {beta: {q: c for q, c in terms.items() if c != 0}
                  for beta, terms in groups.items()}
        groups = {beta: terms for beta, terms in groups.items() if terms}
        raw_pairs.append({'pair': item['pair'], 'groups': groups})
        indices = []
        for beta, terms in groups.items():
            zero = beta != (0,0)
            if not zero and set(terms) == {(0,0)}:
                scalar_identity_dropped += 1
                continue
            # An active identity times nonidentity spectator is an exact fixed-
            # patch obstruction, including nonzero purely imaginary coefficients.
            if zero and set(terms) == {(0,0)}:
                coefficient = complex(terms[(0,0)])
                obstructions.append({'pair': item['pair'], 'spectator': beta,
                                     'coefficient': coefficient,
                                     'certificate': 'nonzero identity must have zero compression'})
            raw_key = (zero, sparse_key(terms))
            if raw_key not in raw_lookup:
                raw_lookup[raw_key] = len(raw_ops)
                raw_ops.append(matrix_of(terms))
                raw_zero.append(zero)
            indices.append(raw_lookup[raw_key])
            term_count += len(terms)
            # For Hermitian Pauli basis, real and imaginary coefficient parts
            # are Hermitian matrices and their squared Frobenius losses add.
            for component in ('real','imag'):
                values = {q: float(getattr(complex(c),component)) for q,c in terms.items()
                          if getattr(complex(c),component) != 0}
                if not values:
                    continue
                if not zero:
                    # Identity has exactly zero scalar KL residual; remove it
                    # before conditioning/deduplication, preserving the loss.
                    values.pop((0,0),None)
                if not values:
                    continue
                first = sorted(values)[0]
                scale = values[first]
                normalized = {q:c/scale for q,c in values.items()}
                key = (zero, tuple(sorted((q[0],q[1],float(c).hex()) for q,c in normalized.items())))
                if key not in canon_lookup:
                    canon_lookup[key] = len(canon_ops)
                    canon_ops.append(matrix_of(normalized))
                    canon_zero.append(zero)
                    canon_weights.append(0.0)
                canon_weights[canon_lookup[key]] += scale**2
        pair_indices.append(indices)
    return DecodedConstraints(
        operators=np.array(canon_ops,complex).reshape((-1,d,d)),
        zero_flags=np.array(canon_zero,bool), weights=np.array(canon_weights,float),
        initial_encoder=initial_active_encoder(seed,active),active_wires=active,
        active_logical_wires=logical,spectator_logical_wires=spectator,
        frozen_syndrome_wires=frozen,n_total=n_total,seed_n=seed.n,seed_k=seed.k,
        raw_pairs=raw_pairs,raw_group_operators=np.array(raw_ops,complex).reshape((-1,d,d)),
        raw_group_zero_flags=np.array(raw_zero,bool),pair_group_indices=pair_indices,
        metadata={'physical_qubits':n_total,'logical_qubits':seed.k,
                  'active_physical_wires':p,'active_logical_qubits':k,
                  'constraint_count':len(canon_ops),'raw_unique_groups':len(raw_ops),
                  'raw_ordered_pairs':len(products),'surviving_term_count':term_count,
                  'zero_constraint_count':int(np.sum(canon_zero)),
                  'scalar_identity_groups_removed':scalar_identity_dropped,
                  'identity_obstructions':obstructions,
                  'identity_obstruction_count':len(obstructions)})


def dense_full_encoder(seed, active_wires, t, n_total=None, max_n=10):
    """Independent small-reference embedding in original logical bit ordering."""
    n_total = seed.n if n_total is None else n_total
    if n_total > max_n:
        raise ValueError('dense full encoder reference disabled above max_n')
    active = list(active_wires)
    logical = sorted(q for q in active if q < seed.k)
    spectator = [q for q in range(seed.k) if q not in active]
    out = np.zeros((1 << n_total,1 << seed.k),complex)
    for col in range(1 << seed.k):
        acol = compress_bits(col,logical)
        spectator_bits = sum(((col >> q)&1) << q for q in spectator)
        for row in range(1 << len(active)):
            physical = spectator_bits | sum(((row >> j)&1) << q for j,q in enumerate(active))
            out[physical,col] = t[row,acol]
    return apply_gates_to_encoder(out,seed.gates)
