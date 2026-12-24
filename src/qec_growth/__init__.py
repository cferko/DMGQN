"""DEMOGORQEN: verified, fixed-logical-dimension quantum code design."""
from ._version import __version__, ALGORITHM_NAME, ALGORITHM_DESCRIPTION
from .fixed_orbit import extend_code
from .unified_implicit import CliffordEncoder
from .unified_sector import SectorEncoder
from .unified_types import DenseEncoder, ErrorModel, ErrorSet, ExtensionResult, GrowthSpec, ResourceBudget, Tolerances
