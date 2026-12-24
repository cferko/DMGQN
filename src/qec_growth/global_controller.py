"""Measured, resource-bounded allocation shared by eligible search stages.

Stages remain capability ordered. Grants replace fixed stage fractions with
completion-sized slices; unused time is available immediately to the next stage.
A grant does not change the physical target or authorize partial verification.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import math
import time


@dataclass
class BudgetController:
    deadline: float
    verification_seconds: float = 0.0
    clock: object = time.perf_counter
    observations: dict = field(default_factory=dict)
    events: list = field(default_factory=list)

    def __post_init__(self):
        if not math.isfinite(self.deadline):
            raise ValueError("controller requires a finite deadline")
        self.verification_seconds = max(0., float(self.verification_seconds))

    def grant(self, stage, estimated_seconds=.05, competitors=1, terminal=False,
              *, deadline=None, priority=1.):
        """Return an absolute deadline, leaving a measured verification reserve.

        Adaptive allocation uses a
        fair exploration share plus predicted completion cost, updated from
        earlier calls of the same computational stage, and recent progress.
        No target identifiers or physical family labels are accepted.
        """
        now = float(self.clock())
        end = min(self.deadline, self.deadline if deadline is None else float(deadline))
        remaining = max(0., end-now)
        competitors = max(0, int(competitors))
        reserve = min(max(.001, self.verification_seconds), .35*remaining)
        available = max(0., remaining-reserve)
        previous = self.observations.get(str(stage), {})
        estimate = max(0., float(estimated_seconds), float(previous.get("seconds", 0.)))
        fair = available/max(1, competitors+1)
        if terminal or competitors == 0:
            allocation = available
        else:
            # Near-finished stages should not be repeatedly cut into slices too
            # short to complete one useful operation. Keep explicit alternative
            # exploration time; a predictor can never remove the hard deadline.
            progress = max(0., float(previous.get("progress", 0.)))
            bonus = 1. + min(.5, math.log1p(progress)/4.)
            requested = max(fair*max(.25, min(2., priority))*bonus, 1.5*estimate)
            alternative_reserve = min(.05*competitors, .25*available)
            allocation = min(requested, max(0., available-alternative_reserve))
        allocation = max(0., min(available, allocation))
        granted = now+allocation
        self.events.append({"stage": str(stage), "strategy": "adaptive",
                            "remaining_seconds": remaining, "predicted_seconds": estimate,
                            "verification_reserve_seconds": reserve,
                            "competitors": competitors, "grant_seconds": allocation,
                            "previous_progress": previous.get("progress", 0.)})
        return granted

    def observe(self, stage, elapsed, progress=0., complete=False):
        seconds = max(0., float(elapsed))
        progress = max(0., float(progress)) if math.isfinite(float(progress)) else 0.
        old = self.observations.get(str(stage))
        # Incomplete observations are lower bounds on completion time.
        prediction = seconds if old is None else (.5*old["seconds"]+.5*seconds if complete
                                                   else max(old["seconds"], seconds))
        self.observations[str(stage)] = {"seconds": prediction, "progress": progress,
                                         "complete": bool(complete),
                                         "calls": 1 if old is None else old["calls"]+1}

    def note_verification(self, elapsed):
        """Measured costs reserve enough time for the next comparable checker."""
        if math.isfinite(float(elapsed)):
            self.verification_seconds = max(self.verification_seconds, float(elapsed))

    def work_allowance(self, remaining_work, stage_deadline, *, deadline=None):
        now = float(self.clock())
        end = min(self.deadline, self.deadline if deadline is None else float(deadline))
        ratio = min(1., max(0., (float(stage_deadline)-now)/max(1e-12, end-now)))
        return min(int(remaining_work), max(0, int(math.ceil(int(remaining_work)*ratio))))
