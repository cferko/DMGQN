"""Public mathematical inputs and auditable outputs for unified code growth."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from collections.abc import Mapping
import numpy as np

from .unified_operators import (as_operator, lift_operator, guard_memory,
                                qubit_count, DEFAULT_MEMORY)


def _frozen_json(value):
    """Detach metadata from its caller; semantics must be JSON serializable."""
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


@dataclass(frozen=True)
class DenseEncoder:
    matrix: np.ndarray
    convention: str = "msb"
    specification: dict = field(default_factory=dict)

    def __post_init__(self):
        a = np.array(self.matrix, dtype=complex, copy=True)
        if a.ndim != 2 or not 1 <= a.shape[1] <= a.shape[0] or not np.isfinite(a).all():
            raise ValueError("encoder must be finite with shape (D,K), 0<K<=D")
        qubit_count(a.shape[0])
        if self.convention not in ("msb", "lsb"):
            raise ValueError("encoder register convention must be msb or lsb")
        a = np.frombuffer(a.tobytes(), dtype=np.complex128).reshape(a.shape)
        object.__setattr__(self, "matrix", a)
        object.__setattr__(self, "specification", _frozen_json(self.specification))

    @property
    def n(self):
        return qubit_count(self.dimension)

    @property
    def K(self):
        return self.matrix.shape[1]

    @property
    def dimension(self):
        return self.matrix.shape[0]

    @property
    def shape(self):
        return self.matrix.shape

    @property
    def storage_bytes(self):
        return self.matrix.nbytes

    def materialize(self, memory_bytes=DEFAULT_MEMORY):
        guard_memory(2 * self.matrix.nbytes, memory_bytes, "encoder copy")
        return self.matrix.copy()

    def fingerprint(self):
        return hashlib.sha256(self.matrix.tobytes() + str(self.matrix.shape).encode()
                              + self.convention.encode()).hexdigest()

    def serialize(self):
        return {"representation": "dense", "n": self.n, "K": self.K,
                "convention": self.convention, "fingerprint": self.fingerprint(),
                "specification": self.specification}


@dataclass(frozen=True)
class ErrorSet:
    operators: tuple
    specification: dict = field(default_factory=dict)
    convention: str = "msb"

    def __post_init__(self):
        ops = tuple(as_operator(o) for o in self.operators)
        if ops and len({o.dimension for o in ops}) != 1:
            raise ValueError("all errors in a list must act on one register")
        if self.convention not in ("msb", "lsb"):
            raise ValueError("error register convention must be msb or lsb")
        object.__setattr__(self, "operators", ops)
        object.__setattr__(self, "specification", _frozen_json(self.specification))

    def __iter__(self):
        return iter(self.operators)

    def __len__(self):
        return len(self.operators)

    def __getitem__(self, index):
        return self.operators[index]

    @property
    def dimension(self):
        return self.operators[0].dimension if self.operators else None

    @property
    def n(self):
        return None if self.dimension is None else qubit_count(self.dimension)

    @property
    def storage_bytes(self):
        return sum(o.storage_bytes for o in self.operators)

    def fingerprint(self):
        # Supplied order/multiplicity are deliberate parts of the objective.
        data = {"operators": [o.specification() for o in self.operators],
                "convention": self.convention, "physical_specification": self.specification}
        return hashlib.sha256(json.dumps(data, sort_keys=True,
                                       separators=(",", ":")).encode()).hexdigest()

    def lifted(self, added):
        return ErrorSet(tuple(lift_operator(o, added, self.convention) for o in self),
                        {"old_error_lift": int(added), "source": self.fingerprint()},
                        self.convention)


@dataclass(frozen=True)
class ErrorModel:
    """Pure declared physical rule, not a candidate or optimizer factory.

    ``generator(n0, added)`` returns an ErrorSet on the complete register.
    ``allowed_added`` bounds the defined domain. A finite mapping constructor
    is provided for already frozen size-dependent physical inputs.
    """
    generator: object
    specification: dict
    allowed_added: tuple | None = None
    convention: str = "msb"

    def __post_init__(self):
        if not callable(self.generator):
            raise ValueError("error generator must be callable")
        if not self.specification:
            raise ValueError("error model requires an explicit physical specification")
        if self.convention not in ("msb", "lsb"):
            raise ValueError("model register convention must be msb or lsb")
        object.__setattr__(self, "specification", _frozen_json(self.specification))
        if self.allowed_added is not None:
            sizes = tuple(self.allowed_added)
            if any(not isinstance(m, (int, np.integer)) or m < 0 for m in sizes):
                raise ValueError("model added counts must be nonnegative integers")
            object.__setattr__(self, "allowed_added", sizes)

    def at_size(self, n0, added):
        if self.allowed_added is not None and added not in self.allowed_added:
            raise ValueError("requested size outside declared physical model")
        result = self.generator(int(n0), int(added))
        result = result if isinstance(result, ErrorSet) else ErrorSet(result, convention=self.convention)
        if result.convention != self.convention:
            raise ValueError("generated error convention disagrees with model")
        if result.dimension is not None and result.dimension != 1 << (int(n0) + int(added)):
            raise ValueError("generated errors act on the wrong register")
        return result

    __call__ = at_size

    @classmethod
    def from_mapping(cls, mapping, *, specification, convention="msb"):
        frozen = {int(m): (es if isinstance(es, ErrorSet) else ErrorSet(es, convention=convention))
                  for m, es in mapping.items()}
        return cls(lambda n0, added: frozen[added], specification,
                   tuple(sorted(frozen)), convention)


@dataclass(frozen=True)
class GrowthSpec:
    added_counts: tuple = (0,)
    appended_noise: str | None = None
    convention: str = "msb"
    nested: bool | None = None

    def __post_init__(self):
        counts = tuple(self.added_counts)
        if not counts or any(not isinstance(m, (int, np.integer)) or m < 0 for m in counts):
            raise ValueError("growth requires a bounded nonempty domain of nonnegative integers")
        if len(set(counts)) != len(counts) or tuple(sorted(counts)) != counts:
            raise ValueError("added counts must be unique and ascending")
        if self.convention not in ("msb", "lsb"):
            raise ValueError("growth register convention must be msb or lsb")
        if any(m > 0 for m in counts) and self.appended_noise not in ("explicit", "noiseless"):
            raise ValueError("growth requires explicit appended-noise declaration: explicit or noiseless")
        if self.appended_noise not in (None, "explicit", "noiseless"):
            raise ValueError("invalid appended-noise declaration")
        object.__setattr__(self, "added_counts", tuple(int(m) for m in counts))

    @property
    def old_lift_rule(self):
        return "E_old tensor I_added" if self.convention == "msb" else "I_added tensor E_old"


@dataclass(frozen=True)
class ResourceBudget:
    wall_seconds: float = 30.0
    memory_bytes: int = DEFAULT_MEMORY
    max_iterations: int = 1000
    max_attempts: int = 6
    # Starts of the dense fallback per register size (warm, Haar and structural proposals),
    # also bounded by the attempts left for that size.
    max_fallback_starts: int = 6

    def __post_init__(self):
        if not np.isfinite(self.wall_seconds) or self.wall_seconds < 0:
            raise ValueError("wall_seconds must be finite and nonnegative")
        if not isinstance(self.memory_bytes, (int, np.integer)) or self.memory_bytes <= 0:
            raise ValueError("memory_bytes must be a positive integer")
        if self.max_iterations < 0 or int(self.max_iterations) != self.max_iterations:
            raise ValueError("max_iterations must be a nonnegative integer")
        if self.max_attempts < 0 or int(self.max_attempts) != self.max_attempts:
            raise ValueError("max_attempts must be a nonnegative integer")
        if self.max_fallback_starts < 0 or int(self.max_fallback_starts) != self.max_fallback_starts:
            raise ValueError("max_fallback_starts must be a nonnegative integer")


@dataclass(frozen=True)
class Tolerances:
    kl: float = 1e-8
    isometry: float = 1e-8

    def __post_init__(self):
        if not all(np.isfinite(v) and v > 0 for v in (self.kl, self.isometry)):
            raise ValueError("tolerances must be finite and positive")


@dataclass
class ExtensionResult:
    status: str
    encoder: object = None
    n: int | None = None
    K: int | None = None
    verification: dict | None = None
    decisions: list = field(default_factory=list)
    size_outcomes: list = field(default_factory=list)
    accounting: dict = field(default_factory=dict)
    target_fingerprints: list = field(default_factory=list)
    policy_version: str = ""
    certification: dict = field(default_factory=lambda: {"status": "not_attempted"})
    minimum_size_claim: dict = field(default_factory=dict)
    message: str = ""

    @property
    def success(self):
        return self.status == "verified_numerical"

    def to_dict(self, include_encoder=False):
        data = dict(self.__dict__)
        data["success"] = self.success
        if not include_encoder:
            if self.encoder is None:
                data["encoder"] = None
            elif hasattr(self.encoder, "serialize"):
                data["encoder"] = self.encoder.serialize()
            elif isinstance(self.encoder, np.ndarray):
                data["encoder"] = DenseEncoder(self.encoder).serialize()
            else:
                data["encoder"] = {"representation": type(self.encoder).__name__}
        return data

    def __getitem__(self, key):
        return self.to_dict(include_encoder=True)[key]

    def get(self, key, default=None):
        return self.to_dict(include_encoder=True).get(key, default)


def pad_encoder(encoder, added, convention="msb", memory_bytes=DEFAULT_MEMORY):
    v = encoder.matrix if isinstance(encoder, DenseEncoder) else np.asarray(encoder, dtype=complex)
    if int(added) != added or added < 0 or convention not in ("msb", "lsb"):
        raise ValueError("invalid encoder growth embedding")
    target_bytes = 16 * v.shape[0] * (1 << int(added)) * v.shape[1]
    guard_memory(target_bytes + v.nbytes, memory_bytes, "grown encoder")
    out = np.zeros((v.shape[0] * (1 << int(added)), v.shape[1]), complex)
    if convention == "msb":
        out[::1 << int(added)] = v
    else:
        out[:len(v)] = v
    return out


def dense_memory_estimate(D, K, error_count, operator_storage=0):
    """Conservative shared-engine estimate; explicit LM has a separate guard."""
    D, K, M = int(D), int(K), int(error_count)
    encoder = 16 * D * K
    images = 16 * M * D * K
    gram = 16 * M * M * K * K
    temporary = 24 * encoder + 4 * images + 4 * gram
    return {"encoder_bytes": encoder, "error_images_bytes": images,
            "pair_gram_bytes": gram, "operator_storage_bytes": int(operator_storage),
            "estimated_peak_bytes": int(operator_storage) + temporary,
            "scope": "conservative ndarray workspace estimate; BLAS/process RSS not bounded"}
