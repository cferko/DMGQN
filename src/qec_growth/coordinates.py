"""Real optimization coordinates for complex arrays, and SVD retraction."""
import numpy as np


def pack(value):
    flat = np.asarray(value).ravel()
    return np.concatenate((flat.real, flat.imag))


def unpack(vector, shape):
    size = int(np.prod(shape))
    return (vector[:size] + 1j * vector[size:]).reshape(shape)


def polar(value):
    left, _, right = np.linalg.svd(value, full_matrices=False)
    return left @ right
