"""Exact finite-register operator actions for the unified search.

Labels use conventional matrix order (the left label is the most significant
tensor factor). Symplectic masks use bit 0 as the least significant bit and
P(x,z)=i**popcount(x&z) X**x Z**z. No class expands a coherent sum into errors.
Norms are spectral norms, not upper-bound surrogates. Unsupported expensive
norms raise before materialization instead of weakening the acceptance test.
"""
from __future__ import annotations

import hashlib
import json
import math
from functools import cached_property
import numpy as np
from scipy import sparse

DEFAULT_MEMORY = 1 << 30


class ResourceLimit(MemoryError):
    """A declared memory bound would be exceeded."""


class UnsupportedRepresentation(ValueError):
    """An exact required operation is unavailable at the declared resources."""


def guard_memory(required, memory_bytes, purpose):
    if int(required) > int(memory_bytes):
        raise ResourceLimit(f"{purpose} needs at least {int(required)} bytes; limit {int(memory_bytes)}")


def qubit_count(dimension):
    d = int(dimension)
    if d < 1 or d & (d - 1):
        raise ValueError("physical dimension must be a positive power of two")
    return d.bit_length() - 1


def _complex(c):
    return [float(complex(c).real), float(complex(c).imag)]


def _safe_product(a, b):
    value = a * b
    if a != 0 and b != 0 and (value == 0 or not np.isfinite(value)):
        raise UnsupportedRepresentation("nonzero composite coefficient is outside floating-point scale; exact symbolic rescaling required")
    return value


def _array_spec(a):
    a = np.ascontiguousarray(a)
    return {"shape": list(a.shape), "dtype": a.dtype.str,
            "sha256": hashlib.sha256(a.tobytes()).hexdigest()}


def pauli_multiply(a, b):
    """Hermitian-mask product, including its exact fourth-root-of-unity phase."""
    x, z = a
    u, v = b
    out = (x ^ u, z ^ v)
    exponent = ((x & z).bit_count() + (u & v).bit_count()
                - (out[0] & out[1]).bit_count() + 2 * (z & u).bit_count()) % 4
    return (1, 1j, -1, -1j)[exponent], out


class Operator:
    def __setattr__(self, name, value):
        if not name.startswith("_") and hasattr(self, name):
            raise AttributeError("operator mathematical data are immutable")
        object.__setattr__(self, name, value)

    @property
    def n(self):
        return qubit_count(self.dimension)

    @property
    def shape(self):
        return (self.dimension, self.dimension)

    @property
    def storage_bytes(self):
        return 0

    def _block(self, block):
        a = np.asarray(block, dtype=complex)
        if a.ndim not in (1, 2) or a.shape[0] != self.dimension:
            raise ValueError("operator action has incompatible block dimensions")
        return a

    def apply(self, block):
        raise NotImplementedError

    def adjoint_apply(self, block):
        raise NotImplementedError

    def materialize(self, memory_bytes=DEFAULT_MEMORY):
        guard_memory(3 * 16 * self.dimension ** 2 + self.storage_bytes,
                     memory_bytes, "operator materialization")
        return self.apply(np.eye(self.dimension, dtype=complex))

    def norm(self, memory_bytes=DEFAULT_MEMORY):
        # LAPACK's SVD needs multiple dense work arrays, not merely the output.
        guard_memory(8 * 16 * self.dimension ** 2 + self.storage_bytes,
                     memory_bytes, "exact spectral normalization")
        return _stable_norm(self.materialize(memory_bytes))

    def normalized(self, memory_bytes=DEFAULT_MEMORY):
        scale = self.norm(memory_bytes)
        return self if scale == 0 else NormalizedOperator(self, scale)

    def to_pauli_terms(self):
        return None

    def specification(self):
        raise NotImplementedError

    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.specification(), sort_keys=True,
                                       separators=(",", ":")).encode()).hexdigest()


def _divide_by_real(array, divisor):
    """Scale complex components without a potentially overflowing reciprocal."""
    source = np.asarray(array, dtype=complex)
    result = np.empty_like(source)
    np.divide(source.real, divisor, out=result.real)
    np.divide(source.imag, divisor, out=result.imag)
    return result


def _stable_norm(matrix):
    peak = float(np.max(np.abs(matrix), initial=0))
    if peak == 0:
        return 0.0
    # Scaling first avoids declaring a tiny nonzero matrix to be numerical zero.
    value = peak * float(np.linalg.norm(_divide_by_real(matrix, peak), 2))
    if not np.isfinite(value):
        raise ValueError("operator norm is not representable as a finite float")
    return value


class DenseOperator(Operator):
    def __init__(self, matrix):
        a = np.array(matrix, dtype=complex, copy=True)
        if a.ndim != 2 or a.shape[0] != a.shape[1] or not np.isfinite(a).all():
            raise ValueError("dense operator must be a finite square matrix")
        self.dimension = a.shape[0]
        qubit_count(self.dimension)
        a = np.frombuffer(a.tobytes(), dtype=np.complex128).reshape(a.shape)
        self.matrix = a
        self._norm = None

    @property
    def storage_bytes(self):
        return self.matrix.nbytes

    def apply(self, block):
        return self.matrix @ self._block(block)

    def adjoint_apply(self, block):
        return self.matrix.conj().T @ self._block(block)

    def norm(self, memory_bytes=DEFAULT_MEMORY):
        if self._norm is None:
            guard_memory(8 * self.matrix.nbytes, memory_bytes, "dense spectral normalization")
            self._norm = _stable_norm(self.matrix)
        return self._norm

    def normalized(self, memory_bytes=DEFAULT_MEMORY):
        guard_memory(8 * self.matrix.nbytes, memory_bytes, "dense spectral normalization")
        peak = float(np.max(np.abs(self.matrix), initial=0))
        if peak == 0:
            return self
        # Two stages avoid quantizing a subnormal norm before division.
        scaled = _divide_by_real(self.matrix, peak)
        return DenseOperator(_divide_by_real(scaled, float(np.linalg.norm(scaled, 2))))

    def materialize(self, memory_bytes=DEFAULT_MEMORY):
        guard_memory(2 * self.matrix.nbytes, memory_bytes, "dense operator copy")
        return self.matrix.copy()

    def specification(self):
        return {"type": "dense", **_array_spec(self.matrix)}


class DiagonalOperator(Operator):
    def __init__(self, diagonal, symbolic=None):
        a = np.array(diagonal, dtype=complex, copy=True)
        if a.ndim != 1 or not np.isfinite(a).all():
            raise ValueError("diagonal must be a finite vector")
        self.dimension = len(a)
        qubit_count(self.dimension)
        a = np.frombuffer(a.tobytes(), dtype=np.complex128).reshape(a.shape)
        self.diagonal = a
        self.symbolic = json.loads(json.dumps(symbolic)) if symbolic is not None else None

    @property
    def storage_bytes(self):
        return self.diagonal.nbytes

    def apply(self, block):
        a = self._block(block)
        return self.diagonal[:, None] * a if a.ndim == 2 else self.diagonal * a

    def adjoint_apply(self, block):
        a = self._block(block)
        return self.diagonal.conj()[:, None] * a if a.ndim == 2 else self.diagonal.conj() * a

    def norm(self, memory_bytes=DEFAULT_MEMORY):
        return float(np.max(np.abs(self.diagonal), initial=0))

    def normalized(self, memory_bytes=DEFAULT_MEMORY):
        peak = float(np.max(np.abs(self.diagonal), initial=0))
        if peak == 0:
            return self
        scaled = _divide_by_real(self.diagonal, peak)
        return DiagonalOperator(_divide_by_real(scaled, float(np.max(np.abs(scaled)))))

    def specification(self):
        return {"type": "diagonal", **_array_spec(self.diagonal), "symbolic": self.symbolic}


class SparseOperator(Operator):
    def __init__(self, matrix):
        a = sparse.csr_matrix(matrix, dtype=complex, copy=True)
        if a.shape[0] != a.shape[1] or not np.isfinite(a.data).all():
            raise ValueError("sparse operator must be finite and square")
        a.sum_duplicates()
        a.sort_indices()
        self.dimension = a.shape[0]
        qubit_count(self.dimension)
        a.data.setflags(write=False)
        a.indices.setflags(write=False)
        a.indptr.setflags(write=False)
        self.matrix = a
        self._norm = None

    @property
    def storage_bytes(self):
        return self.matrix.data.nbytes + self.matrix.indices.nbytes + self.matrix.indptr.nbytes

    def apply(self, block):
        return self.matrix @ self._block(block)

    def adjoint_apply(self, block):
        return self.matrix.conj().T @ self._block(block)

    def materialize(self, memory_bytes=DEFAULT_MEMORY):
        guard_memory(self.storage_bytes + 16 * self.dimension ** 2, memory_bytes,
                     "sparse materialization")
        return self.matrix.toarray()

    def norm(self, memory_bytes=DEFAULT_MEMORY):
        if not self.matrix.nnz or not np.any(self.matrix.data != 0):
            return 0.0
        if self._norm is None:
            # A permutation/monomial matrix has exact norm max |entry|.
            row_counts = np.diff(self.matrix.indptr)
            nonzero = self.matrix != 0
            if np.max(row_counts, initial=0) <= 1 and np.max(np.asarray(nonzero.sum(axis=0)), initial=0) <= 1:
                self._norm = float(np.max(np.abs(self.matrix.data), initial=0))
            else:
                self._norm = super().norm(memory_bytes)
        return self._norm

    def normalized(self, memory_bytes=DEFAULT_MEMORY):
        peak = float(np.max(np.abs(self.matrix.data), initial=0))
        if peak == 0:
            return self
        # Divide entries before the action; E@V can underflow for tiny E.
        normalized = self.matrix.copy()
        normalized.data = _divide_by_real(normalized.data, peak)
        unit_scale = SparseOperator(normalized).norm(memory_bytes)
        normalized.data = _divide_by_real(normalized.data, unit_scale)
        return SparseOperator(normalized)

    def specification(self):
        return {"type": "sparse_csr", "dimension": self.dimension,
                "data": _array_spec(self.matrix.data), "indices": _array_spec(self.matrix.indices),
                "indptr": _array_spec(self.matrix.indptr)}


class IdentityOperator(Operator):
    def __init__(self, n):
        if int(n) != n or n < 0:
            raise ValueError("identity qubit count must be a nonnegative integer")
        self.dimension = 1 << int(n)

    def apply(self, block):
        return self._block(block).copy()

    adjoint_apply = apply

    def norm(self, memory_bytes=DEFAULT_MEMORY):
        return 1.0

    def normalized(self, memory_bytes=DEFAULT_MEMORY):
        return self

    def to_pauli_terms(self):
        return {(0, 0): 1.0}

    def specification(self):
        return {"type": "identity", "n": self.n}


class PauliOperator(Operator):
    def __init__(self, label, coefficient=1):
        if not isinstance(label, str) or any(p not in "IXYZ" for p in label):
            raise ValueError("Pauli labels contain only I, X, Y, Z")
        c = complex(coefficient)
        if not np.isfinite(c):
            raise ValueError("Pauli coefficient must be finite")
        self.label = label
        self.coefficient = c
        self.dimension = 1 << len(label)
        self.x = sum((1 << j) for j, p in enumerate(reversed(label)) if p in "XY")
        self.z = sum((1 << j) for j, p in enumerate(reversed(label)) if p in "ZY")

    @classmethod
    def from_masks(cls, n, x, z, coefficient=1):
        if x < 0 or z < 0 or (x | z) >= (1 << n):
            raise ValueError("Pauli masks outside register")
        label = "".join("IXZY"[((x >> j) & 1) + 2 * ((z >> j) & 1)]
                        for j in range(n - 1, -1, -1))
        return cls(label, coefficient)

    def apply(self, block):
        a = self._block(block)
        indices = np.arange(self.dimension, dtype=np.uint64)
        bits = indices & np.uint64(self.z)
        parity = np.zeros(self.dimension, dtype=np.uint8)
        while np.any(bits):
            parity ^= (bits & 1).astype(np.uint8)
            bits >>= 1
        signs = (1 - 2 * parity.astype(np.int8)) * (1j ** ((self.x & self.z).bit_count()))
        out = np.empty_like(a)
        out[(indices ^ np.uint64(self.x)).astype(np.intp)] = (
            self.coefficient * signs[:, None] * a if a.ndim == 2
            else self.coefficient * signs * a)
        return out

    def adjoint_apply(self, block):
        return PauliOperator(self.label, self.coefficient.conjugate()).apply(block)

    def norm(self, memory_bytes=DEFAULT_MEMORY):
        return abs(self.coefficient)

    def normalized(self, memory_bytes=DEFAULT_MEMORY):
        c = self.coefficient
        return self if c == 0 else PauliOperator(self.label, c / abs(c))

    def to_pauli_terms(self):
        return {} if self.coefficient == 0 else {(self.x, self.z): self.coefficient}

    def specification(self):
        return {"type": "pauli", "label": self.label, "coefficient": _complex(self.coefficient)}


class ScaledOperator(Operator):
    def __init__(self, operator, coefficient):
        self.operator = as_operator(operator)
        self.coefficient = complex(coefficient)
        if not np.isfinite(self.coefficient):
            raise ValueError("coefficient must be finite")
        self.dimension = self.operator.dimension

    @property
    def storage_bytes(self):
        return self.operator.storage_bytes

    def apply(self, block):
        return self.coefficient * self.operator.apply(block)

    def adjoint_apply(self, block):
        return self.coefficient.conjugate() * self.operator.adjoint_apply(block)

    def norm(self, memory_bytes=DEFAULT_MEMORY):
        return _safe_product(abs(self.coefficient), self.operator.norm(memory_bytes))

    def normalized(self, memory_bytes=DEFAULT_MEMORY):
        if self.coefficient == 0:
            return self
        return ScaledOperator(self.operator.normalized(memory_bytes),
                              self.coefficient / abs(self.coefficient))

    def to_pauli_terms(self):
        t = self.operator.to_pauli_terms()
        return None if t is None else {p: _safe_product(self.coefficient, c) for p, c in t.items()
                                      if self.coefficient != 0 and c != 0}

    def specification(self):
        return {"type": "scaled", "coefficient": _complex(self.coefficient),
                "operator": self.operator.specification()}


class NormalizedOperator(Operator):
    def __init__(self, operator, scale):
        self.operator = operator
        self.scale = float(scale)
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("normalization divisor must be finite and positive")
        self.dimension = operator.dimension

    @property
    def storage_bytes(self):
        return self.operator.storage_bytes

    def apply(self, block):
        return self.operator.apply(block) / self.scale

    def adjoint_apply(self, block):
        return self.operator.adjoint_apply(block) / self.scale

    def norm(self, memory_bytes=DEFAULT_MEMORY):
        # Do not trust a caller-supplied scale to be an exact spectral norm.
        return self.operator.norm(memory_bytes) / self.scale

    def normalized(self, memory_bytes=DEFAULT_MEMORY):
        return self.operator.normalized(memory_bytes)

    def to_pauli_terms(self):
        t = self.operator.to_pauli_terms()
        return None if t is None else {p: c / self.scale for p, c in t.items()}

    def specification(self):
        return {"type": "spectral_normalized", "scale": self.scale,
                "operator": self.operator.specification()}


def _faithful_complex_sum(values):
    """Sum represented coefficients without losing a small surviving term."""
    values = tuple(complex(value) for value in values)
    if not all(np.isfinite(value) for value in values):
        raise UnsupportedRepresentation("coherent coefficients must remain finite")
    try:
        return complex(math.fsum(value.real for value in values),
                       math.fsum(value.imag for value in values))
    except OverflowError:
        # fsum can overflow an intermediate even when the exact sum is finite.
        # This slow path concerns scalar coefficients, never physical arrays.
        from fractions import Fraction
        try:
            result = complex(float(sum((Fraction(value.real) for value in values), Fraction())),
                             float(sum((Fraction(value.imag) for value in values), Fraction())))
        except OverflowError as exc:
            raise UnsupportedRepresentation("coherent coefficient sum is outside floating-point scale") from exc
        if not np.isfinite(result):
            raise UnsupportedRepresentation("coherent coefficient sum is outside floating-point scale")
        return result


def _compensated_arrays(arrays, shape):
    """Streaming componentwise Neumaier summation with bounded workspace."""
    total = np.zeros(shape, dtype=complex)
    correction = np.zeros(shape, dtype=complex)
    for value in arrays:
        value = np.asarray(value, dtype=complex)
        if value.shape != shape or not np.isfinite(value).all():
            raise UnsupportedRepresentation("nonfinite coherent term action; rescaling is required")
        # Real and imaginary components need separate magnitude comparisons.
        for part in ("real", "imag"):
            accum = getattr(total, part)
            item = getattr(value, part)
            update = accum + item
            if not np.isfinite(update).all():
                raise UnsupportedRepresentation("coherent accumulation overflow; symbolic rescaling is required")
            getattr(correction, part)[:] += np.where(
                np.abs(accum) >= np.abs(item), (accum-update)+item, (item-update)+accum)
            accum[:] = update
    result = total + correction
    if not np.isfinite(result).all():
        raise UnsupportedRepresentation("coherent accumulation is not finite")
    return result


def _exact_small_linear_combination(weighted, shape):
    """Resolve severe cancellation of supplied finite matrix entries exactly.

    IEEE input scalars are treated as their exact rational values. This fallback
    is deliberately bounded; custom action backends and larger unstable sums
    remain unsupported rather than returning a potentially spurious zero.
    """
    if int(np.prod(shape))*len(weighted) > 16384:
        raise UnsupportedRepresentation("generic coherent cancellation exceeds the bounded exact fallback")
    if not all(isinstance(op, (DenseOperator, DiagonalOperator, SparseOperator, IdentityOperator))
               for op, coefficient in weighted):
        raise UnsupportedRepresentation("generic coherent cancellation needs canonical symbolic input")
    from fractions import Fraction
    coefficients = [(op, Fraction(c.real), Fraction(c.imag)) for op, c in weighted]
    result = np.empty(shape, dtype=complex)
    for index in np.ndindex(shape):
        i, j = (index[0], index[0]) if len(shape) == 1 else index
        real, imag = Fraction(), Fraction()
        for op, cr, ci in coefficients:
            if isinstance(op, IdentityOperator):
                value = complex(i == j)
            elif isinstance(op, DiagonalOperator):
                value = complex(op.diagonal[i] if i == j else 0)
            else:
                value = complex(op.matrix[i, j])
            ar, ai = Fraction(value.real), Fraction(value.imag)
            real += cr*ar-ci*ai
            imag += cr*ai+ci*ar
        try:
            re, im = float(real), float(imag)
        except OverflowError as exc:
            raise UnsupportedRepresentation("canonical coherent entries are outside floating-point scale") from exc
        if (real and re == 0) or (imag and im == 0):
            raise UnsupportedRepresentation("nonzero canonical coherent entry underflows; rescale the input")
        result[index] = complex(re, im)
    return result


class SumOperator(Operator):
    """One coherent error, evaluated through one cancellation-stable operator.

    Pauli coefficients are combined before action and normalization. For generic
    terms an affordable canonical matrix (or diagonal) is formed before action;
    term-by-term matrix products are not trusted after severe cancellation.
    No term is promoted to a separately corrected error.
    """
    def __init__(self, terms):
        parsed = []
        for term in terms:
            if isinstance(term, tuple) and len(term) == 2 and np.isscalar(term[0]):
                parsed.append(ScaledOperator(term[1], term[0]))
            else:
                parsed.append(as_operator(term))
        if not parsed or len({t.dimension for t in parsed}) != 1:
            raise ValueError("coherent sum requires nonempty equal-dimension terms")
        self.terms = tuple(parsed)
        self.dimension = self.terms[0].dimension
        self._norm = None
        self._pauli_cache = None
        self._pauli_checked = False
        self._generic_cache = None
        self._weighted_cache = None

    @property
    def storage_bytes(self):
        original = sum(t.storage_bytes for t in self.terms)
        # A canonical generic matrix may coexist with the supplied terms.
        cached = self._generic_cache
        return original + (cached.storage_bytes if cached is not None else 0)

    def _weighted_terms(self):
        if self._weighted_cache is None:
            grouped = {}
            def collect(op, coefficient=1):
                if isinstance(op, ScaledOperator):
                    collect(op.operator, _safe_product(coefficient, op.coefficient))
                elif isinstance(op, PauliOperator) and op.coefficient != 1:
                    collect(PauliOperator.from_masks(op.n, op.x, op.z),
                            _safe_product(coefficient, op.coefficient))
                elif isinstance(op, SumOperator):
                    for item in op.terms:
                        collect(item, coefficient)
                elif coefficient != 0:
                    key = op.fingerprint()
                    if key not in grouped:
                        grouped[key] = [op, []]
                    grouped[key][1].append(coefficient)
            for term in self.terms:
                collect(term)
            self._weighted_cache = tuple((op, c) for op, coefficients in grouped.values()
                if (c := _faithful_complex_sum(coefficients)) != 0)
        return self._weighted_cache

    def to_pauli_terms(self):
        if not self._pauli_checked:
            out = {}
            for op, coefficient in self._weighted_terms():
                values = op.to_pauli_terms()
                if values is None:
                    self._pauli_checked = True
                    return None
                for p, c in values.items():
                    out.setdefault(p, []).append(_safe_product(coefficient, c))
            self._pauli_cache = {p: c for p, values in out.items()
                                 if (c := _faithful_complex_sum(values)) != 0}
            self._pauli_checked = True
        return None if self._pauli_cache is None else dict(self._pauli_cache)

    def _prepare_generic(self, memory_bytes):
        if self._generic_cache is not None:
            return self._generic_cache
        weighted = self._weighted_terms()
        if len(weighted) == 1:
            op, c = weighted[0]
            self._generic_cache = ScaledOperator(op, c)
            return self._generic_cache
        original = sum(t.storage_bytes for t in self.terms)
        diagonal = all(isinstance(op, (DiagonalOperator, IdentityOperator)) for op, _ in weighted)
        if diagonal:
            guard_memory(original + 12*16*self.dimension, memory_bytes,
                         "cancellation-stable coherent diagonal")
            magnitudes = []
            def arrays():
                for op, c in weighted:
                    array = (op.diagonal if isinstance(op, DiagonalOperator)
                             else np.ones(self.dimension, complex))
                    magnitudes.append(abs(c)*float(np.max(np.abs(array), initial=0)))
                    yield c*array
            combined = _compensated_arrays(arrays(), (self.dimension,))
            if np.max(np.abs(combined), initial=0) <= 64*np.finfo(float).eps*sum(magnitudes):
                combined = _exact_small_linear_combination(weighted, (self.dimension,))
            self._generic_cache = DiagonalOperator(combined)
        else:
            guard_memory(original + 12*16*self.dimension**2, memory_bytes,
                         "cancellation-stable coherent matrix")
            magnitudes = []
            def arrays():
                for op, c in weighted:
                    array = op.materialize(memory_bytes=memory_bytes-original)
                    magnitudes.append(abs(c)*float(np.max(np.abs(array), initial=0)))
                    yield c*array
            combined = _compensated_arrays(arrays(), self.shape)
            if np.max(np.abs(combined), initial=0) <= 64*np.finfo(float).eps*sum(magnitudes):
                combined = _exact_small_linear_combination(weighted, self.shape)
            self._generic_cache = DenseOperator(combined)
        return self._generic_cache

    def _action(self, block, adjoint=False):
        a = self._block(block)
        terms = self.to_pauli_terms()
        if terms is not None:
            if not terms:
                return np.zeros_like(a)
            if len(terms) == 1:
                (x, z), c = next(iter(terms.items()))
                return PauliOperator.from_masks(self.n, x, z,
                    c.conjugate() if adjoint else c).apply(a)
            actions = (PauliOperator.from_masks(self.n, x, z,
                       c.conjugate() if adjoint else c).apply(a)
                       for (x, z), c in terms.items())
            return _compensated_arrays(actions, a.shape)
        canonical = self._generic_cache
        if canonical is None:
            weighted = self._weighted_terms()
            if len(weighted) == 1:
                op, coefficient = weighted[0]
                action = op.adjoint_apply(a) if adjoint else op.apply(a)
                return (coefficient.conjugate() if adjoint else coefficient)*action
            raise UnsupportedRepresentation(
                "generic coherent action requires norm(memory_bytes=...) or materialize(memory_bytes=...) preparation")
        return canonical.adjoint_apply(a) if adjoint else canonical.apply(a)

    def apply(self, block):
        return self._action(block)

    def adjoint_apply(self, block):
        return self._action(block, True)

    def materialize(self, memory_bytes=DEFAULT_MEMORY):
        if self.to_pauli_terms() is None:
            return self._prepare_generic(memory_bytes).materialize(memory_bytes)
        return super().materialize(memory_bytes)

    def norm(self, memory_bytes=DEFAULT_MEMORY):
        if self._norm is None:
            terms = self.to_pauli_terms()
            if terms is not None and len(terms) <= 1:
                self._norm = float(abs(next(iter(terms.values()), 0)))
            elif terms is not None:
                self._norm = _pauli_sum_norm(terms, self.n, memory_bytes)
            else:
                canonical = self._prepare_generic(memory_bytes)
                original = sum(t.storage_bytes for t in self.terms)
                self._norm = canonical.norm(max(0, memory_bytes-original))
        return self._norm

    def normalized(self, memory_bytes=DEFAULT_MEMORY):
        s = self.norm(memory_bytes)
        terms = self.to_pauli_terms()
        if terms is not None:
            # Divide coefficients before action, including subnormal errors.
            # Keep a zero coherent error in its authoritative input-list slot.
            if not terms:
                return PauliOperator("I"*self.n, 0)
            operators = [PauliOperator.from_masks(self.n, x, z, c/s)
                         for (x, z), c in terms.items()]
            return operators[0] if len(operators) == 1 else SumOperator(operators)
        canonical = self._prepare_generic(memory_bytes)
        original = sum(t.storage_bytes for t in self.terms)
        guard_memory(original + 4*canonical.storage_bytes, memory_bytes,
                     "normalizing the canonical coherent operator")
        return canonical.normalized(max(0, memory_bytes-original))

    def specification(self):
        return {"type": "coherent_sum", "terms": [t.specification() for t in self.terms]}


class TensorOperator(Operator):
    def __init__(self, left, right):
        self.left, self.right = as_operator(left), as_operator(right)
        self.dimension = self.left.dimension * self.right.dimension

    @property
    def storage_bytes(self):
        return self.left.storage_bytes + self.right.storage_bytes

    def _action(self, block, adjoint):
        a = self._block(block)
        was_vector = a.ndim == 1
        a = a[:, None] if was_vector else a
        dl, dr, k = self.left.dimension, self.right.dimension, a.shape[1]
        left_action = self.left.adjoint_apply if adjoint else self.left.apply
        right_action = self.right.adjoint_apply if adjoint else self.right.apply
        a = left_action(a.reshape(dl, dr * k)).reshape(dl, dr, k)
        a = right_action(a.transpose(1, 0, 2).reshape(dr, dl * k))
        a = a.reshape(dr, dl, k).transpose(1, 0, 2).reshape(self.dimension, k)
        return a[:, 0] if was_vector else a

    def apply(self, block):
        return self._action(block, False)

    def adjoint_apply(self, block):
        return self._action(block, True)

    def norm(self, memory_bytes=DEFAULT_MEMORY):
        return _safe_product(self.left.norm(memory_bytes), self.right.norm(memory_bytes))

    def normalized(self, memory_bytes=DEFAULT_MEMORY):
        return TensorOperator(self.left.normalized(memory_bytes), self.right.normalized(memory_bytes))

    def to_pauli_terms(self):
        a, b = self.left.to_pauli_terms(), self.right.to_pauli_terms()
        if a is None or b is None:
            return None
        return {((x << self.right.n) | u, (z << self.right.n) | v): _safe_product(c, d)
                for (x, z), c in a.items() for (u, v), d in b.items() if c != 0 and d != 0}

    def specification(self):
        return {"type": "tensor", "left": self.left.specification(), "right": self.right.specification()}


class CompositionOperator(Operator):
    def __init__(self, left, right):
        self.left, self.right = as_operator(left), as_operator(right)
        if self.left.dimension != self.right.dimension:
            raise ValueError("composition dimension mismatch")
        self.dimension = self.left.dimension
        self._norm = None
        self._pauli_checked = False
        self._pauli_cache = None

    @property
    def storage_bytes(self):
        return self.left.storage_bytes + self.right.storage_bytes

    def _pauli_operator(self):
        terms = self.to_pauli_terms()
        if terms is None:
            return None
        if not terms:
            return PauliOperator("I"*self.n, 0)
        operators = [PauliOperator.from_masks(self.n, x, z, c)
                     for (x, z), c in terms.items()]
        return operators[0] if len(operators) == 1 else SumOperator(operators)

    def apply(self, block):
        canonical = self._pauli_operator()
        return (canonical.apply(block) if canonical is not None else
                self.left.apply(self.right.apply(block)))

    def adjoint_apply(self, block):
        canonical = self._pauli_operator()
        return (canonical.adjoint_apply(block) if canonical is not None else
                self.right.adjoint_apply(self.left.adjoint_apply(block)))

    def to_pauli_terms(self):
        if not self._pauli_checked:
            a, b = self.left.to_pauli_terms(), self.right.to_pauli_terms()
            if a is None or b is None:
                self._pauli_checked = True
                return None
            out = {}
            for p, c in a.items():
                for q, d in b.items():
                    phase, r = pauli_multiply(p, q)
                    out.setdefault(r, []).append(_safe_product(c, d)*phase)
            self._pauli_cache = {p: c for p, values in out.items()
                                 if (c := _faithful_complex_sum(values)) != 0}
            self._pauli_checked = True
        return None if self._pauli_cache is None else dict(self._pauli_cache)

    def norm(self, memory_bytes=DEFAULT_MEMORY):
        if self._norm is None:
            terms = self.to_pauli_terms()
            if terms is not None and len(terms) <= 1:
                self._norm = float(abs(next(iter(terms.values()), 0)))
            elif terms is not None:
                self._norm = _pauli_sum_norm(terms, self.n, memory_bytes)
            else:
                left_norm, right_norm = self.left.norm(memory_bytes), self.right.norm(memory_bytes)
                if left_norm == 0 or right_norm == 0:
                    self._norm = 0.0
                else:
                    scaled = CompositionOperator(self.left.normalized(memory_bytes),
                                                 self.right.normalized(memory_bytes))
                    unit_norm = Operator.norm(scaled, memory_bytes)
                    if unit_norm <= 64*np.finfo(float).eps*self.dimension:
                        raise UnsupportedRepresentation(
                            "generic product is cancellation dominated; supply a canonical operator for reliable normalization")
                    self._norm = (0.0 if unit_norm == 0 else
                                  _safe_product(_safe_product(left_norm, right_norm), unit_norm))
        return self._norm

    def normalized(self, memory_bytes=DEFAULT_MEMORY):
        canonical = self._pauli_operator()
        if canonical is not None:
            return canonical.normalized(memory_bytes)
        # Divide factors before action so tiny composed errors remain visible.
        scaled = CompositionOperator(self.left.normalized(memory_bytes),
                                     self.right.normalized(memory_bytes))
        scale = scaled.norm(memory_bytes)
        return scaled if scale == 0 else NormalizedOperator(scaled, scale)

    def specification(self):
        return {"type": "composition", "left": self.left.specification(), "right": self.right.specification()}


class AdjointOperator(Operator):
    def __init__(self, operator):
        self.operator = as_operator(operator)
        self.dimension = self.operator.dimension

    @property
    def storage_bytes(self):
        return self.operator.storage_bytes

    def apply(self, block):
        return self.operator.adjoint_apply(block)

    def adjoint_apply(self, block):
        return self.operator.apply(block)

    def norm(self, memory_bytes=DEFAULT_MEMORY):
        return self.operator.norm(memory_bytes)

    def normalized(self, memory_bytes=DEFAULT_MEMORY):
        return AdjointOperator(self.operator.normalized(memory_bytes))

    def to_pauli_terms(self):
        t = self.operator.to_pauli_terms()
        return None if t is None else {p: c.conjugate() for p, c in t.items()}

    def specification(self):
        return {"type": "adjoint", "operator": self.operator.specification()}


def as_operator(value):
    if isinstance(value, Operator):
        return value
    if sparse.issparse(value):
        return SparseOperator(value)
    return DenseOperator(value)


def _pauli_sum_norm(terms, n, memory_bytes):
    """Exact identity-spectator removal before an affordable spectral norm."""
    if len(terms) == 2:
        # A^dag A is scalar plus one Hermitian Pauli, even for complex
        # coefficients and anticommuting terms. This covers large rotations.
        ((x, z), a), ((u, v), b) = tuple(terms.items())
        scale = max(abs(a), abs(b))
        aa, bb = a / scale, b / scale
        anti = ((x & v).bit_count() + (z & u).bit_count()) % 2
        cross = (aa.conjugate() * bb).imag if anti else (aa.conjugate() * bb).real
        return scale * float(np.sqrt(abs(aa) ** 2 + abs(bb) ** 2 + 2 * abs(cross)))
    support = 0
    for x, z in terms:
        support |= x | z
    sites = [j for j in range(n) if (support >> j) & 1]
    d = 1 << len(sites)
    guard_memory(8 * 16 * d * d, memory_bytes,
                 "exact norm on Pauli support after identity-spectator removal")
    peak = max((abs(c) for c in terms.values()), default=0)
    if peak == 0:
        return 0.0
    matrix = np.zeros((d, d), complex)
    identity = np.eye(d, dtype=complex)
    for (x, z), c in terms.items():
        xr = sum(((x >> j) & 1) << r for r, j in enumerate(sites))
        zr = sum(((z >> j) & 1) << r for r, j in enumerate(sites))
        matrix += PauliOperator.from_masks(len(sites), xr, zr, c / peak).apply(identity)
    return peak * _stable_norm(matrix)


def lift_operator(operator, added, convention="msb"):
    if int(added) != added or added < 0:
        raise ValueError("added qubit count must be a nonnegative integer")
    op = as_operator(operator)
    if convention not in ("msb", "lsb"):
        raise ValueError("register convention must be msb or lsb")
    if added == 0:
        return op
    ancilla = IdentityOperator(added)
    return TensorOperator(op, ancilla) if convention == "msb" else TensorOperator(ancilla, op)


# Readable aliases for callers; representations have one implementation each.
Dense = DenseOperator
Diagonal = DiagonalOperator
Pauli = PauliOperator
Sparse = SparseOperator
CoherentSum = SumOperator
Tensor = TensorOperator
Composition = CompositionOperator
