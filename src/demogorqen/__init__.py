"""Public interface for adapting quantum codes to additional errors."""
from qec_growth import (
    __version__, ALGORITHM_NAME, ALGORITHM_DESCRIPTION,
    extend_code, CliffordEncoder, SectorEncoder, DenseEncoder,
    ErrorModel, ErrorSet, ExtensionResult, GrowthSpec, ResourceBudget, Tolerances,
)

__all__ = [
    "__version__", "ALGORITHM_NAME", "ALGORITHM_DESCRIPTION", "extend_code",
    "CliffordEncoder", "SectorEncoder", "DenseEncoder", "ErrorModel", "ErrorSet",
    "ExtensionResult", "GrowthSpec", "ResourceBudget", "Tolerances",
]
