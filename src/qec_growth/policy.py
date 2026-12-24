"""Fixed parameters for the unrestricted numerical search."""
from dataclasses import dataclass
from contextlib import contextmanager
from contextvars import ContextVar
from ._version import POLICY_VERSION


@dataclass(frozen=True)
class UnifiedPolicy:
    version: str = POLICY_VERSION
    router_mode: str = "adaptive"
    router_model_path: str | None = None
    diverse_proposals: bool = True
    max_structural_starts: int = 3
    verification_reserve: float = 0.15
    proposal_fraction: float = 0.20
    max_branch_candidates: int = 64
    max_sector_candidates: int = 4
    branch_max_K: int = 8
    sector_max_dimension: int = 512
    perturbations: tuple = (0.02, 0.20, 0.65)
    adaptive_refinement: bool = True
    max_live_sessions: int = 3
    scheduler_chunk_iterations: int = 8
    conditioned_fraction: float = 0.5
    conditioned_backend: str = "adaptive"
    conditioned_memory_fallback: bool = False
    general_reserve_fraction: float = 0.5
    structured_pilot_seconds: float = 5.0
    speculative_sector_seconds: float = 2.0
    def __post_init__(self):
        if self.router_mode not in ("adaptive", "rules", "fixed"):
            raise ValueError("router_mode must be adaptive, rules, or fixed")
        if not isinstance(self.diverse_proposals, bool):
            raise ValueError("diverse_proposals must be bool")
        if not isinstance(self.max_structural_starts, int) or not 1 <= self.max_structural_starts <= 3:
            raise ValueError("max_structural_starts must be between one and three")
        if not 0 < self.general_reserve_fraction < 1:
            raise ValueError("general reserve fraction must be in (0,1)")
        if not 0 < self.structured_pilot_seconds <= 120:
            raise ValueError("structured pilot seconds must be in (0,120]")
        if not 0 < self.speculative_sector_seconds <= self.structured_pilot_seconds:
            raise ValueError("speculative sector allowance must be positive and no larger than the structured pilot")
        if self.conditioned_backend not in ("adaptive", "dense", "matrix_free", "first_order"):
            raise ValueError("conditioned backend must be adaptive, dense, matrix_free, or first_order")
        if not 0 < self.conditioned_fraction <= 1:
            raise ValueError("conditioned fraction must be in (0,1]")
        if not 0 <= self.verification_reserve < 1:
            raise ValueError("verification reserve must be in [0,1)")
        if not 0 <= self.proposal_fraction <= 1:
            raise ValueError("proposal fraction must be in [0,1]")
        for value in (self.max_branch_candidates,self.max_sector_candidates,
                      self.max_live_sessions,self.scheduler_chunk_iterations):
            if not isinstance(value,int) or value < 1:
                raise ValueError("bounded search counts must be positive integers")


DEFAULT_POLICY = UnifiedPolicy()

_ACTIVE_POLICY = ContextVar("qec_active_policy", default=None)


def current_policy(default=DEFAULT_POLICY):
    return _ACTIVE_POLICY.get() or default


@contextmanager
def policy_scope(policy):
    """Isolate options per invocation, including the one smaller-size pass."""
    token = _ACTIVE_POLICY.set(policy)
    try:
        yield policy
    finally:
        _ACTIVE_POLICY.reset(token)
