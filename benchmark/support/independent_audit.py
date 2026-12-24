"""Reconstruct physical operators independently of the solver's numerical routines."""
from __future__ import annotations
import math
from fractions import Fraction
import numpy as np

from qec_growth.unified_operators import (
    DenseOperator, DiagonalOperator, IdentityOperator, PauliOperator, ScaledOperator,
    SumOperator, TensorOperator, CompositionOperator, AdjointOperator, SparseOperator,
)


def _rotation_factors(operator):
    specification = operator.specification()
    if specification.get("type") != "pauli_rotation_product":
        return None
    n = int(specification["n"])
    factors = []
    for row in specification["factors"]:
        if "axis_masks" in row:
            x, z = row["axis_masks"]
            cosine = float(Fraction(row["cosine"]))
            sine = float(Fraction(row["sine"])) * row["sign"]
        else:
            x, z = row["x"], row["z"]
            tangent = row["q_num"] / row["q_den"] * math.sqrt(row["prime"])
            cosine = 1 / math.sqrt(1 + tangent * tangent)
            sine = tangent * cosine
        if abs(cosine*cosine+sine*sine-1) > 1e-12:
            raise ValueError("Independent audit found a nonunitary rotation factor")
        label = "".join("Y" if (x>>j)&1 and (z>>j)&1 else
                        "X" if (x>>j)&1 else "Z" if (z>>j)&1 else "I"
                        for j in reversed(range(n)))
        factors.append((cosine, sine, label))
    return n, factors


def literal_matrix(operator):
    """Do not call the solver's apply(), normalization or product compiler."""
    if isinstance(operator, DenseOperator):
        return np.array(operator.matrix, copy=True)
    if isinstance(operator, DiagonalOperator):
        return np.diag(operator.diagonal)
    if isinstance(operator, IdentityOperator):
        return np.eye(operator.dimension, dtype=complex)
    if isinstance(operator, PauliOperator):
        matrices = {"I": np.eye(2), "X": np.asarray([[0, 1], [1, 0]]),
                    "Y": np.asarray([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}
        result = np.ones((1, 1), complex)
        for axis in operator.label:
            result = np.kron(result, matrices[axis])
        return operator.coefficient * result
    if isinstance(operator, ScaledOperator):
        return operator.coefficient * literal_matrix(operator.operator)
    if isinstance(operator, TensorOperator):
        return np.kron(literal_matrix(operator.left), literal_matrix(operator.right))
    if isinstance(operator, SumOperator):
        # Faithful summation preserves tiny residuals between cancelling terms.
        matrices = [literal_matrix(term) for term in operator.terms]
        real = np.asarray([math.fsum(values) for values in zip(*(a.real.ravel() for a in matrices))])
        imag = np.asarray([math.fsum(values) for values in zip(*(a.imag.ravel() for a in matrices))])
        return (real + 1j * imag).reshape(matrices[0].shape)
    if isinstance(operator, SparseOperator):
        return operator.matrix.toarray()
    if isinstance(operator, AdjointOperator):
        return literal_matrix(operator.operator).conj().T
    if isinstance(operator, CompositionOperator):
        return literal_matrix(operator.left) @ literal_matrix(operator.right)
    rotation = _rotation_factors(operator)
    if rotation is not None:
        n, factors = rotation
        identity = np.eye(1 << n, dtype=complex)
        result = identity.copy()
        for cosine, sine, label in factors:
            result = result @ (cosine*identity + 1j*sine*literal_matrix(PauliOperator(label)))
        return result
    raise TypeError(f"independent matrix reconstruction unavailable for {type(operator).__name__}")


def known_spectral_norm(operator):
    """Independent elementary identities."""
    if isinstance(operator, IdentityOperator):
        return 1.0
    if isinstance(operator, PauliOperator):
        return abs(operator.coefficient)
    if isinstance(operator, DiagonalOperator):
        return float(np.max(np.abs(operator.diagonal)))
    if isinstance(operator, ScaledOperator):
        value = known_spectral_norm(operator.operator)
        return None if value is None else abs(operator.coefficient) * value
    if isinstance(operator, TensorOperator):
        left, right = known_spectral_norm(operator.left), known_spectral_norm(operator.right)
        return None if left is None or right is None else left * right
    if _rotation_factors(operator) is not None:
        return 1.0
    return None
