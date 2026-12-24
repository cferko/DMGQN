"""Native progress/cost allocation for the unrestricted optimizer."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np

KINDS = ("warm", "haar", "branch", "spectral", "sector", "implicit", "intertwiner", "compression", "symmetry", "conditioned")
UNRESTRICTED = frozenset(("warm", "haar"))
@dataclass(frozen=True)
class MathematicalFeatures:
    dimension: int
    logical_dimension: int
    error_count: int

    def __post_init__(self):
        if any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 1
               for x in (self.dimension, self.logical_dimension, self.error_count)):
            raise ValueError("positive integer mathematical dimensions required")
        if self.logical_dimension > self.dimension:
            raise ValueError("logical dimension exceeds physical dimension")


@dataclass(frozen=True)
class ArmState:
    arm_id: str
    kind: str
    eligible: bool = True
    estimated_peak_bytes: int = 0
    resident_bytes: int = 0
    initial_loss: float | None = None
    current_loss: float | None = None
    elapsed_seconds: float = 0.
    step_seconds: float = 0.
    iterations: int = 0
    finished: bool = False
    verified: bool = False
    recent_log_reduction: float | None = None
    recent_seconds: float = 0.
    plateau_chunks: int = 0
    target_loss: float = 1e-16
    stage: str = "uninitialized"
    pilot_complete: bool = True

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError("unknown mathematical candidate kind")
        if not isinstance(self.arm_id, str):
            raise ValueError("arm_id must be an internal string ordinal")
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 0
               for v in (self.estimated_peak_bytes, self.resident_bytes, self.iterations, self.plateau_chunks)):
            raise ValueError("finite nonnegative integer memory and work required")
        if any(not math.isfinite(v) or v < 0 for v in (self.elapsed_seconds, self.step_seconds, self.recent_seconds)):
            raise ValueError("finite nonnegative costs required")
        if any(v is not None and (not math.isfinite(v) or v < 0)
               for v in (self.initial_loss, self.current_loss)):
            raise ValueError("loss measurements must be finite nonnegative or unavailable")
        if self.recent_log_reduction is not None and (not math.isfinite(self.recent_log_reduction) or self.recent_log_reduction < 0):
            raise ValueError("recent progress must be finite nonnegative or unavailable")
        if not math.isfinite(self.target_loss) or self.target_loss <= 0:
            raise ValueError("target loss must be positive and finite")
        if self.stage not in ("uninitialized", "first_order", "gauss_newton"):
            raise ValueError("unknown numerical stage")


def log_progress(arm):
    if arm.initial_loss is None or arm.current_loss is None:
        return 0.
    floor = np.finfo(float).tiny
    return float(np.clip(math.log(max(arm.initial_loss, floor) /
                                  max(arm.current_loss, floor)), -40., 40.))


def recent_progress_rate(arm):
    """Use the bounded recent window when available, never its historical peak."""
    progress = log_progress(arm) if arm.recent_log_reduction is None else arm.recent_log_reduction
    elapsed = arm.elapsed_seconds if arm.recent_log_reduction is None else arm.recent_seconds
    return max(0., progress)/max(elapsed, arm.step_seconds, 1e-3)


def loss_distance(arm):
    """Log distance to the necessary acceptance screen, not a success flag."""
    if arm.current_loss is None:
        return 40.
    return float(np.clip(math.log(max(arm.current_loss, np.finfo(float).tiny))-
                         math.log(arm.target_loss), 0., 80.))


@dataclass(frozen=True)
class Decision:
    arm_id: str
    quantum_seconds: float
    chunk_iterations: int
    rule: str
    scores: dict
    masks: dict
    features: dict

    def to_dict(self):
        return dict(self.__dict__)


class ProgressScheduler:
    """Deterministic equal pilots, then measured progress/cost plus exploration.

    Quanta are bounded by remaining resources and typically cost eight measured
    iterations. At least half all selected chunks go to unrestricted warm/Haar
    arms when those remain eligible. This is a chunk-allocation guarantee, not a
    hard CPU-time promise: indivisible numerical operations can overrun.
    """
    def __init__(self, features, *, seed=0, chunk_iterations=8):
        if not isinstance(features, MathematicalFeatures):
            raise TypeError("typed mathematical features required")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("nonnegative integer random seed required")
        if not isinstance(chunk_iterations, int) or not 1 <= chunk_iterations <= 32:
            raise ValueError("chunk iterations must be bounded in1..32")
        self.features, self.seed = features, int(seed)
        self.chunk_iterations = chunk_iterations
        self.selections = {}
        self.round = 0
        self.unrestricted_rounds = 0

    def choose(self, arms, *, remaining_seconds, memory_bytes,
               remaining_iterations=None, common_resident_bytes=0):
        if (not math.isfinite(remaining_seconds) or remaining_seconds < 0
                or isinstance(memory_bytes, bool) or not isinstance(memory_bytes, (int, np.integer))
                or memory_bytes <= 0):
            raise ValueError("invalid remaining resource budget")
        arms = tuple(arms)
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 0
               for v in (common_resident_bytes, remaining_iterations) if v is not None):
            raise ValueError("finite nonnegative integer work and resident memory required")
        if len({a.arm_id for a in arms}) != len(arms):
            raise ValueError("arm ordinals must be unique")
        masks, eligible = {}, []
        resident_total = sum(a.resident_bytes for a in arms)+common_resident_bytes
        for arm in arms:
            combined_peak = resident_total-arm.resident_bytes+max(arm.resident_bytes, arm.estimated_peak_bytes)
            reason = ("capability_ineligible" if not arm.eligible else
                      "memory_limit" if combined_peak > memory_bytes else
                      "already_finished" if arm.finished or arm.verified else
                      "iteration_budget_exhausted" if remaining_iterations == 0 else
                      "insufficient_time_for_measured_step" if arm.step_seconds > remaining_seconds else
                      "eligible")
            masks[arm.arm_id] = reason
            if reason == "eligible":
                eligible.append(arm)
        if not eligible or remaining_seconds <= 0:
            return None
        unrestricted = [a for a in eligible if a.kind in UNRESTRICTED]
        pilot = [a for a in eligible if self.selections.get(a.arm_id, 0) == 0 or not a.pilot_complete]
        # Pilot both unrestricted origins before expending additional chunks on
        # a structured candidate. Initial loss by itself never decides a pilot.
        unpiloted_unrestricted = [a for a in pilot if a.kind in UNRESTRICTED
                                 and self.selections.get(a.arm_id, 0) == 0]
        if unpiloted_unrestricted:
            pool, rule = unpiloted_unrestricted, "unrestricted_equal_pilot"
        elif unrestricted and self.unrestricted_rounds < math.ceil((self.round+1)/2):
            pool, rule = unrestricted, "unrestricted_half_chunk_reserve"
        elif pilot:
            pool, rule = pilot, "eligible_equal_pilot"
        else:
            pool, rule = eligible, "measured_progress_cost_exploration"
        scores = {}
        for arm in pool:
            visits = self.selections.get(arm.arm_id, 0)
            rate = recent_progress_rate(arm)
            # Bounded scale keeps one noisy very-cheap step from monopolizing
            # the queue; further selections get a diminishing exploration bonus.
            score = math.log1p(rate) + .35*math.sqrt(math.log(self.round+2)/(visits+1))
            score += .15*math.exp(-loss_distance(arm)/8.)
            score -= .1*min(arm.plateau_chunks, 4)
            score -= .1*min(1., arm.step_seconds/max(remaining_seconds, 1e-12))
            scores[arm.arm_id] = float(score)
        # Independent keyed stream; other RNG consumption never changes ties.
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 41803, self.round]))
        tie_order = rng.permutation(len(pool))
        chosen = max((pool[int(i)] for i in tie_order), key=lambda a: scores[a.arm_id])
        measured_quantum = self.chunk_iterations*chosen.step_seconds if chosen.step_seconds else .05
        quantum = min(remaining_seconds, max(chosen.step_seconds,
                      min(max(.01, min(.5, measured_quantum)),
                          max(.01, remaining_seconds/max(2, len(eligible))))))
        self.selections[chosen.arm_id] = self.selections.get(chosen.arm_id, 0)+1
        self.round += 1
        self.unrestricted_rounds += int(chosen.kind in UNRESTRICTED)
        chunk = self.chunk_iterations if remaining_iterations is None else min(self.chunk_iterations, int(remaining_iterations))
        return Decision(chosen.arm_id, float(quantum), chunk, rule,
                        scores, masks, dict(dimension=self.features.dimension,
                        logical_dimension=self.features.logical_dimension,
                        error_count=self.features.error_count,
                        log_progress=log_progress(chosen), recent_progress_rate=recent_progress_rate(chosen),
                        loss_distance=loss_distance(chosen), plateau_chunks=chosen.plateau_chunks,
                        numerical_stage=chosen.stage, measured_step_seconds=chosen.step_seconds,
                        unrestricted_chunks=self.unrestricted_rounds, selected_chunks=self.round))
