"""Versioned complete-pair KL residuals shared by all numerical refinements.

The reference class uses no whitening, numerical rank truncation or deduplication.
FastCanonicalObjective applies only proved phase-duplicate reuse, preserving
the multiplicity of every original ordered pair in the same scalar objective.
The physical objective is sum_ab ||tl(V* Ea* Eb V)||_F^2 / (K M^2),
with each original error normalized by its exact spectral norm. An exact zero
has denominator one and still counts towards M. Coherent sums remain one error.
"""
from __future__ import annotations

import numpy as np
import hashlib
from .coordinates import pack as _pack, unpack as _unpack

OBJECTIVE_VERSION = "original-normalized-ordered-pairs-v1"


def _tl(blocks):
    k = blocks.shape[-1]
    return blocks - np.trace(blocks, axis1=-2, axis2=-1)[..., None, None] * np.eye(k) / k


def _horizontal(v):
    return np.linalg.qr(v, mode="complete")[0][:, v.shape[1]:]


def _jacobian_from_cross(cross, k, zero_flags=None, weights=None):
    """Cross shape (..., physical-complement, logical); analytic real chart."""
    eye = np.eye(k)
    if cross.ndim == 4:
        first = np.einsum("iq,abpj->abijpq", eye, cross, optimize=True)
        second = np.einsum("jq,bapi->abijpq", eye, cross.conj(), optimize=True)
    else:
        first = np.einsum("iq,apj->aijpq", eye, cross, optimize=True)
        second = np.einsum("jq,api->aijpq", eye, cross.conj(), optimize=True)
    real = first + second
    imag = 1j * (second - first)
    # Logical indices sit four and three positions from the end.
    if zero_flags is None:
        trace_r = np.trace(real, axis1=-4, axis2=-3)
        trace_i = np.trace(imag, axis1=-4, axis2=-3)
        real -= np.einsum("ij,...pq->...ijpq", eye / k, trace_r)
        imag -= np.einsum("ij,...pq->...ijpq", eye / k, trace_i)
    else:
        for a, zero in enumerate(zero_flags):
            if not zero:
                real[a] -= np.einsum("ij,pq->ijpq", eye / k, np.trace(real[a], axis1=0, axis2=1))
                imag[a] -= np.einsum("ij,pq->ijpq", eye / k, np.trace(imag[a], axis1=0, axis2=1))
    if weights is not None:
        real *= weights.reshape((-1,) + (1,) * (real.ndim - 1))
        imag *= weights.reshape((-1,) + (1,) * (imag.ndim - 1))
    rows = int(np.prod(real.shape[:-2]))
    cols = int(np.prod(real.shape[-2:]))
    real, imag = real.reshape(rows, cols), imag.reshape(rows, cols)
    return np.block([[real.real, imag.real], [real.imag, imag.imag]])


class CanonicalObjective:
    """Action-only physical residual; full products are represented by images."""

    version = OBJECTIVE_VERSION

    def __init__(self, errors, *, memory_bytes=2**30, scales=None):
        from .unified_operators import as_operator
        source = getattr(errors, "operators", errors)
        self.original = tuple(as_operator(op) for op in source)
        if not self.original:
            raise ValueError("the authoritative error list must be nonempty")
        self.dimension = self.original[0].dimension
        if any(op.dimension != self.dimension for op in self.original):
            raise ValueError("inconsistent error dimensions")
        self.memory_bytes = int(memory_bytes)
        self.operators = tuple(op.normalized(memory_bytes=self.memory_bytes) for op in self.original)
        self.count = len(self.operators)
        # scales is deliberately rejected: caller estimates cannot weaken KL.
        if scales is not None:
            raise ValueError("normalization is established by operator contracts, not supplied scales")

    @property
    def acceptance_scale(self):
        return self.count

    def memory_estimate(self, d, k):
        m, p = self.count, max(0, d-k)
        residuals, variables = 2*m*m*k*k, 2*p*k
        base = 16*(4*m*d*k + 5*m*m*k*k + 12*d*k)
        # Includes full QR, error actions on complement, complex derivative
        # temporaries, Jacobian, smaller damped Gram and factorization workspace.
        lm = base + 16*(3*d*d + m*d*p + m*m*p*k + 5*m*m*k*k*p*k)
        lm += 8*(3*residuals*variables + 4*min(residuals, variables)**2)
        return {"objective_bytes": int(base), "lm_bytes": int(lm),
                "residual_coordinates": residuals, "horizontal_variables": variables}

    def _images(self, v):
        estimate = self.memory_estimate(*v.shape)["objective_bytes"]
        if estimate > self.memory_bytes:
            raise MemoryError(f"canonical objective workspace needs {estimate} bytes")
        return np.asarray([op.apply(v) for op in self.operators])

    def _blocks(self, images):
        return _tl(np.einsum("adi,bdj->abij", images.conj(), images, optimize=True))

    def residual(self, v):
        return _pack(self._blocks(self._images(v))) / (self.count*np.sqrt(v.shape[1]))

    def loss(self, v):
        """Objective-only scoring: no adjoint operator actions or gradient."""
        blocks = self._blocks(self._images(v))
        return float(np.vdot(blocks, blocks).real / (v.shape[1] * self.count**2))


    def loss_gradient(self, v):
        images = self._images(v)
        blocks = self._blocks(images)
        m, d, k = images.shape
        scale = k*self.count*self.count
        value = float(np.vdot(blocks, blocks).real / scale)
        yf = images.transpose(1, 0, 2).reshape(d, m*k)
        bf = blocks.transpose(0, 2, 1, 3).reshape(m*k, m*k)
        gradient_images = (4/scale)*(yf @ bf)
        gradient_images = gradient_images.reshape(d, m, k).transpose(1, 0, 2)
        gradient = sum((op.adjoint_apply(g) for op, g in zip(self.operators, gradient_images)), np.zeros_like(v))
        return value, gradient

    def jvp(self, v, z):
        images, directions = self._images(v), self._images(z)
        blocks = np.einsum("adi,bdj->abij", directions.conj(), images, optimize=True)
        blocks += np.einsum("adi,bdj->abij", images.conj(), directions, optimize=True)
        return _pack(_tl(blocks)) / (self.count*np.sqrt(v.shape[1]))

    def vjp(self, v, vector):
        images = self._images(v)
        m, d, k = images.shape
        c = _tl(_unpack(vector, (m, m, k, k))) / (self.count*np.sqrt(k))
        cf = c.transpose(0, 2, 1, 3).reshape(m*k, m*k)
        yf = images.transpose(1, 0, 2).reshape(d, m*k)
        gy = (yf @ (cf + cf.conj().T)).reshape(d, m, k).transpose(1, 0, 2)
        return sum((op.adjoint_apply(g) for op, g in zip(self.operators, gy)), np.zeros_like(v))

    def residual_jacobian(self, v):
        d, k = v.shape
        estimate = self.memory_estimate(d, k)["lm_bytes"]
        if estimate > self.memory_bytes:
            raise MemoryError(f"dense Jacobian workspace needs {estimate} bytes")
        complement = _horizontal(v)
        images = self._images(v)
        actions = np.asarray([op.apply(complement) for op in self.operators])
        cross = np.einsum("adp,bdj->abpj", actions.conj(), images, optimize=True)
        factor = self.count*np.sqrt(k)
        r = _pack(self._blocks(images)) / factor
        j = _jacobian_from_cross(cross, k) / factor
        return r, j, complement


def _phase_canonical_array(array):
    """Only exact fourth-root phases; never tolerance-based dependence tests."""
    a = np.asarray(array)
    flat = a.ravel()
    nonzero = np.flatnonzero(flat != 0)
    if not len(nonzero):
        return np.zeros_like(a), 1
    entry = flat[nonzero[0]]
    phases = (1, -1, 1j, -1j)
    phase = min(phases, key=lambda p: (float((p*entry).real), float((p*entry).imag)))
    out = np.asarray(phase*a, dtype=np.complex128)
    # Signed zeros are equal mathematical entries; canonicalize their bytes.
    out.real[out.real == 0] = 0
    out.imag[out.imag == 0] = 0
    return out, phase


def _duplicate_descriptor(op):
    from .unified_operators import (DenseOperator, DiagonalOperator, SparseOperator,
                                    IdentityOperator, PauliOperator)
    if isinstance(op, (PauliOperator, IdentityOperator)):
        x, z = (op.x, op.z) if isinstance(op, PauliOperator) else (0, 0)
        return ("pauli", op.n, x, z), ("pauli", op, 1)
    if isinstance(op, (DenseOperator, DiagonalOperator, SparseOperator)):
        if isinstance(op, DenseOperator):
            kind, array, extra = "dense", op.matrix, b""
        elif isinstance(op, DiagonalOperator):
            kind, array, extra = "diagonal", op.diagonal, b""
        else:
            kind, array = "sparse", op.matrix.data
            extra = op.matrix.indptr.tobytes() + op.matrix.indices.tobytes()
        canonical, phase = _phase_canonical_array(array)
        digest = hashlib.sha256(extra + canonical.tobytes()).digest()
        return (kind, op.dimension, digest), (kind, op, phase)
    # Exact identical expressions are safe for the built-in immutable algebra.
    # Arbitrary supplied custom specifications are not used as equality proofs.
    if type(op).__module__ == "qec_growth.unified_operators":
        specification = op.specification()
        return ("expression", op.fingerprint()), ("expression", specification, 1)
    return ("same_object", id(op)), ("same_object", op, 1)


def _duplicates_equal(left, right):
    kind, a, pa = left
    other_kind, b, pb = right
    if kind != other_kind:
        return False
    if kind == "pauli":
        return True  # Masks already equal; nonzero normalized phase is irrelevant.
    if kind == "expression":
        return a == b
    if kind == "same_object":
        return a is b
    if kind == "dense":
        aa, bb = a.matrix, b.matrix
    elif kind == "diagonal":
        aa, bb = a.diagonal, b.diagonal
    else:
        if not (np.array_equal(a.matrix.indptr, b.matrix.indptr)
                and np.array_equal(a.matrix.indices, b.matrix.indices)):
            return False
        aa, bb = a.matrix.data, b.matrix.data
    return np.array_equal(pa*aa, pb*bb)


class FastCanonicalObjective(CanonicalObjective):
    """Exact duplicate compression and bounded one-encoder computation reuse.

    If normalized original errors in group a differ only by an established
    unit phase, the original pair sum contains w_a*w_b identical squared
    defects. Internally use sqrt(w_a) E_a, and retain the original M in the
    denominator, including all zero errors. Thus r_ab is weighted by
    sqrt(w_a*w_b)/(M*sqrt(K)); L, its gradient and the GN model are unchanged
    in exact arithmetic. The compressed residual has fewer coordinates.

    Only exact equality/phase equality is grouped. No rank threshold, dropped
    small coefficient, split coherent sum or altered physical target is used.
    Final acceptance remains the independent original-pair checker.
    """
    def __init__(self, errors, *, memory_bytes=2**30, scales=None):
        from .unified_operators import as_operator, ScaledOperator, guard_memory
        if scales is not None:
            raise ValueError("normalization is established by operator contracts, not supplied scales")
        self.original = tuple(as_operator(op) for op in getattr(errors, "operators", errors))
        if not self.original:
            raise ValueError("the authoritative error list must be nonempty")
        self.dimension = self.original[0].dimension
        if any(op.dimension != self.dimension for op in self.original):
            raise ValueError("inconsistent error dimensions")
        self.memory_bytes = int(memory_bytes)
        self.count = len(self.original)
        # Shared operator objects are counted once; distinct supplied arrays
        # count separately. These already-resident inputs are included in guards.
        seen = set()
        self.input_storage_bytes = 0
        for op in self.original:
            if id(op) not in seen:
                seen.add(id(op))
                self.input_storage_bytes += op.storage_bytes
        guard_memory(self.input_storage_bytes, self.memory_bytes, "original operator storage")
        largest_input = max((op.storage_bytes for op in self.original), default=0)
        guard_memory(self.input_storage_bytes + 3*largest_input, self.memory_bytes,
                     "operator fingerprint and exact duplicate comparison workspace")
        cache_limit = min(32 << 20, self.memory_bytes // 16)
        norm_cache, norm_cache_bytes = {}, 0
        norm_hits = normalizations = zero_count = 0
        representatives, multiplicities, proofs, buckets, mapping = [], [], [], {}, []
        normalized_storage = 0
        for op in self.original:
            raw_key, raw_proof = _duplicate_descriptor(op)
            # Raw dense/diagonal/sparse phase duplicates have exactly the same
            # norm. Reuse normalization before paying for a redundant SVD.
            # Pauli descriptors intentionally omit magnitude, so retain the
            # original coefficient fingerprint at this pre-normalization step.
            key = (("raw_pauli", op.fingerprint()) if raw_key[0] == "pauli" else raw_key)
            cached = norm_cache.get(key)
            if cached is not None and _duplicates_equal(cached[2], raw_proof):
                normalized, norm, _ = cached
                norm_hits += 1
            else:
                available = self.memory_bytes - self.input_storage_bytes - normalized_storage - norm_cache_bytes
                if available <= 0:
                    raise MemoryError("normalization workspace exceeds declared memory")
                norm = op.norm(memory_bytes=available)
                normalized = op.normalized(memory_bytes=available) if norm != 0 else None
                normalizations += 1
                size = 0 if normalized is None else normalized.storage_bytes
                if len(norm_cache) < 256 and norm_cache_bytes + size <= cache_limit:
                    norm_cache[key] = (normalized, norm, raw_proof)
                    norm_cache_bytes += size
            if norm == 0:
                zero_count += 1
                mapping.append(-1)
                continue
            descriptor, proof = _duplicate_descriptor(normalized)
            group = None
            for candidate in buckets.get(descriptor, ()):
                if _duplicates_equal(proofs[candidate], proof):
                    group = candidate
                    break
            if group is None:
                group = len(representatives)
                representatives.append(normalized)
                multiplicities.append(0)
                proofs.append(proof)
                buckets.setdefault(descriptor, []).append(group)
                normalized_storage += normalized.storage_bytes
            multiplicities[group] += 1
            mapping.append(group)
        self.representatives = tuple(representatives)
        self.multiplicities = np.asarray(multiplicities, dtype=np.int64)
        self.multiplicities.setflags(write=False)
        self.original_to_group = tuple(mapping)
        self.unique_count = len(representatives)
        self.operators = tuple(ScaledOperator(op, np.sqrt(w))
                               for op, w in zip(representatives, multiplicities))
        self.operator_storage_bytes = self.input_storage_bytes + normalized_storage
        self._cache_v = self._cache_images = self._cache_blocks = None
        self.cache_hits = self.image_evaluations = self.block_evaluations = 0
        self.compression_info = dict(
            original_error_count=self.count, unique_nonzero_error_count=self.unique_count,
            zero_error_count=zero_count, multiplicities=multiplicities,
            original_to_group=mapping, normalization_evaluations=normalizations,
            normalization_cache_hits=norm_hits, normalization_cache_cap_bytes=cache_limit,
            normalization_phase_reuse="exact raw +/-1,+/-i phase duplicates reuse one spectral normalization",
            objective_denominator="K * original_error_count**2",
            pair_weights="multiplicity[a] * multiplicity[b]",
            equality="exact built-in expression / exact arrays up to +/-1,+/-i / normalized Pauli phase",
            residual_layout="weighted unique ordered pairs; equivalent L, gradient and Gauss-Newton model",
        )

    def memory_estimate(self, d, k):
        m, p = self.unique_count, max(0, d-k)
        residuals, variables = 2*m*m*k*k, 2*p*k
        # Includes retained V/images/blocks and fresh action/gradient buffers.
        base = self.operator_storage_bytes + 16*(5*m*d*k + 7*m*m*k*k + 14*d*k)
        lm = base + 16*(3*d*d + m*d*p + m*m*p*k + 5*m*m*k*k*p*k)
        lm += 8*(3*residuals*variables + 4*min(residuals, variables)**2)
        return {"objective_bytes": int(base), "lm_bytes": int(lm),
                "residual_coordinates": residuals, "horizontal_variables": variables,
                "cached_state_bytes": int(16*(d*k+m*d*k+m*m*k*k)),
                "operator_storage_bytes": int(self.operator_storage_bytes)}

    def clear_cache(self):
        self._cache_v = self._cache_images = self._cache_blocks = None

    def _images(self, v):
        v = np.asarray(v, complex)
        estimate = self.memory_estimate(*v.shape)["objective_bytes"]
        if estimate > self.memory_bytes:
            raise MemoryError(f"compressed canonical objective workspace needs {estimate} bytes")
        if self._cache_v is not None and self._cache_v.shape == v.shape and np.array_equal(self._cache_v, v):
            self.cache_hits += 1
            return self._cache_images
        # Drop old large buffers before allocating the replacement state.
        self.clear_cache()
        images = (np.asarray([op.apply(v) for op in self.operators]) if self.unique_count
                  else np.empty((0, *v.shape), dtype=complex))
        self._cache_v = v.copy()
        self._cache_images = images
        self.image_evaluations += 1
        return images

    def _blocks(self, images):
        if images is self._cache_images and self._cache_blocks is not None:
            return self._cache_blocks
        blocks = super()._blocks(images)
        self.block_evaluations += 1
        if images is self._cache_images:
            self._cache_blocks = blocks
        return blocks


class HermitianConstraintObjective:
    """Typed exact contractions for implicit encoders, same refinement API.

    ``zero_flags[a]`` means the entire compressed block must vanish because
    its unchanged logical spectator is nonidentity. False means scalar block.
    ``weights`` and ``normalization`` must be supplied from a proved complete
    original-pair reduction; this class never infers that proof from a label.
    """

    version = OBJECTIVE_VERSION

    def __init__(self, operators, zero_flags=None, weights=None, normalization=1.0, *, memory_bytes=2**30):
        self.operators = np.asarray(operators, complex)
        if self.operators.ndim != 3 or self.operators.shape[-1] != self.operators.shape[-2]:
            raise ValueError("operators must have shape (count,D,D)")
        self.count, self.dimension, _ = self.operators.shape
        self.zero_flags = np.zeros(self.count, bool) if zero_flags is None else np.asarray(zero_flags, bool)
        weights = np.ones(self.count) if weights is None else np.asarray(weights, float)
        if self.zero_flags.shape != (self.count,) or weights.shape != (self.count,):
            raise ValueError("constraint mode and weight shape mismatch")
        if np.any(weights < 0) or not np.isfinite(weights).all() or normalization <= 0:
            raise ValueError("invalid constraint weights")
        if not np.allclose(self.operators, self.operators.conj().transpose(0,2,1), atol=1e-12, rtol=1e-12):
            raise ValueError("Hermitian constraints required")
        self.weights = weights/float(normalization)
        self.memory_bytes = int(memory_bytes)

    @property
    def acceptance_scale(self):
        positive = self.weights[self.weights > 0]
        return 1/np.sqrt(float(np.min(positive))) if len(positive) else 1.0

    def memory_estimate(self, d, k):
        m, p = self.count, max(0,d-k)
        residuals, variables = 2*m*k*k, 2*p*k
        base = self.operators.nbytes + 16*(4*m*d*k + 6*m*k*k + 12*d*k)
        lm = base + 16*(3*d*d + m*p*k + 5*m*k*k*p*k)
        lm += 8*(3*residuals*variables + 4*min(residuals,variables)**2)
        return dict(objective_bytes=int(base),lm_bytes=int(lm),residual_coordinates=residuals,horizontal_variables=variables)

    def _modes(self, b):
        out = b.copy()
        out[~self.zero_flags] = _tl(out[~self.zero_flags])
        return out

    def _guard(self,v):
        estimate=self.memory_estimate(*v.shape)["objective_bytes"]
        if estimate>self.memory_bytes:
            raise MemoryError(f"typed objective workspace needs {estimate} bytes")

    def residual(self, v):
        self._guard(v)
        b = self._modes(v.conj().T @ (self.operators @ v))
        return _pack(b*np.sqrt(self.weights/v.shape[1])[:,None,None])

    def loss_gradient(self,v):
        self._guard(v)
        av=self.operators@v
        b=self._modes(v.conj().T@av)
        k=v.shape[1]
        loss=float(np.sum(self.weights*np.sum(np.abs(b)**2,axis=(1,2)))/k)
        gradient=(4/k)*np.einsum("adi,aij,a->dj",av,b,self.weights,optimize=True)
        return loss,gradient

    def loss(self, v):
        self._guard(v)
        b = self._modes(v.conj().T @ (self.operators @ v))
        return float(np.sum(self.weights*np.sum(np.abs(b)**2, axis=(1,2)))/v.shape[1])


    def jvp(self,v,z):
        self._guard(v)
        b=z.conj().T@(self.operators@v)+v.conj().T@(self.operators@z)
        return _pack(self._modes(b)*np.sqrt(self.weights/v.shape[1])[:,None,None])

    def vjp(self,v,vector):
        self._guard(v)
        k=v.shape[1]
        b=self._modes(_unpack(vector,(self.count,k,k)))
        b*=np.sqrt(self.weights/k)[:,None,None]
        return np.einsum("adi,aij->dj",self.operators@v,b+b.conj().transpose(0,2,1),optimize=True)

    def residual_jacobian(self,v):
        d,k=v.shape
        estimate=self.memory_estimate(d,k)["lm_bytes"]
        if estimate>self.memory_bytes:
            raise MemoryError(f"typed dense Jacobian workspace needs {estimate} bytes")
        complement=_horizontal(v)
        cross=complement.conj().T@(self.operators@v)
        j=_jacobian_from_cross(cross,k,self.zero_flags,np.sqrt(self.weights/k))
        return self.residual(v),j,complement
