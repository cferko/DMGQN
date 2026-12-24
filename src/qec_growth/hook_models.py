"""Known stabilizer input frames, including the orbit opening's five-qubit template."""
from __future__ import annotations

from functools import lru_cache
import numpy as np

from .unified_operators import PauliOperator


_SEEDS = {
    "steane": {
        "name": "Steane [[7,1,3]]",
        "generators": ("IIIXXXX", "IXXIIXX", "XIXIXIX",
                       "IIIZZZZ", "IZZIIZZ", "ZIZIZIZ"),
        "logical_x": "XXXXXXX", "logical_z": "ZZZZZZZ",
    },
    "five": {
        "name": "perfect five-qubit [[5,1,3]]",
        "generators": ("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"),
        "logical_x": "XXXXX", "logical_z": "ZZZZZ",
    },
    "shor": {
        "name": "Shor [[9,1,3]]",
        "generators": ("ZZIIIIIII", "IZZIIIIII", "IIIZZIIII",
                       "IIIIZZIII", "IIIIIIZZI", "IIIIIIIZZ",
                       "XXXXXXIII", "IIIXXXXXX"),
        "logical_x": "ZIIZIIZII", "logical_z": "XXXIIIIII",
    },
}


def _apply_pauli(label, frame):
    """Apply a tensor Pauli by permutation, with qubit zero leftmost."""
    return PauliOperator(str(label)).apply(frame)


def _kl_residual(frame, labels):
    """Direct original-pair KL check using error images, without a span basis."""
    images = np.asarray([_apply_pauli(label, frame) for label in labels])
    blocks = np.einsum("aik,bil->abkl", images.conj(), images, optimize=True)
    k = frame.shape[1]
    blocks -= np.trace(blocks, axis1=-2, axis2=-1)[..., None, None] * np.eye(k) / k
    return float(np.max(np.linalg.norm(blocks, ord=2, axis=(-2, -1)), initial=0))


def single_pauli_labels(n):
    return ["I" * n] + ["I" * q + axis + "I" * (n - q - 1)
                          for q in range(n) for axis in "XYZ"]


def _commutes(first, second):
    return sum(a != "I" and b != "I" and a != b
               for a, b in zip(first, second)) % 2 == 0


@lru_cache(maxsize=None)
def _known_seed(family):
    spec = _SEEDS[family]
    generators = spec["generators"]
    n = len(generators[0])
    if len(generators) != n - 1:
        raise ValueError("Expected a one-logical-qubit seed")
    all_labels = generators + (spec["logical_z"],)
    if any(not _commutes(a, b) for a in all_labels for b in all_labels):
        raise ValueError("Seed projectors do not commute")
    # Project onto the +1 eigenspaces of the known input stabilizers and Z_L.
    # Computational basis fallback makes construction independent of whether
    # |0...0> overlaps the specified eigenspace.
    for index in range(1 << n):
        vector = np.zeros(1 << n, dtype=complex)
        vector[index] = 1
        for label in all_labels:
            vector = (vector + _apply_pauli(label, vector)) / 2
        norm = np.linalg.norm(vector)
        if norm > 1e-12:
            vector /= norm
            break
    else:
        raise ValueError("Inconsistent input seed stabilizers")
    frame = np.column_stack((vector, _apply_pauli(spec["logical_x"], vector)))
    if np.linalg.norm(frame.conj().T @ frame - np.eye(2)) > 1e-12:
        raise ValueError("Invalid logical generators")
    for label in generators:
        if np.linalg.norm(_apply_pauli(label, frame) - frame) > 1e-12:
            raise ValueError("Input encoder does not match seed stabilizers")
    residual = _kl_residual(frame, single_pauli_labels(n))
    if residual > 1e-12:
        raise ValueError("Input seed fails arbitrary single-qubit correction")
    frame.setflags(write=False)
    return frame, residual


def known_seed(family):
    """Return a fresh encoder and metadata for a known *input* seed."""
    if family not in _SEEDS:
        raise ValueError(f"Unknown seed family {family!r}")
    frame, residual = _known_seed(family)
    return frame.copy(), {**_SEEDS[family], "generators": list(_SEEDS[family]["generators"]),
                          "single_qubit_kl_residual": residual}
