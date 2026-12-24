"""Bounded, gauge-invariant diversity for numerical starting proposals.

Selection is a search heuristic only. Neither loss nor subspace distance can
accept a code; every endpoint still needs the original physical checker.
"""
from dataclasses import dataclass, replace
import math

import numpy as np


def subspace_distance(left, right):
    """Squared chordal distance / K for candidate isometries, in [0, 1]."""
    overlap = left.conj().T @ right
    return float(np.clip(1. - np.vdot(overlap, overlap).real / left.shape[1], 0., 1.))


@dataclass(frozen=True)
class Candidate:
    frame: np.ndarray
    loss: float
    kind: str
    provenance: object
    ordinal: int
    sources: tuple


class CandidatePool:
    """Keep the best loss and complementary sources/subspaces within a hard cap.

    Frames must be candidate isometries of one shape. Equivalent logical bases
    are deduplicated by projector overlap. The caller reserves capacity plus
    one incoming frame and overlap scratch before constructing this pool.
    """
    def __init__(self, capacity=3, *, diverse=True, duplicate_tolerance=1e-8):
        if not isinstance(capacity, int) or not 1 <= capacity <= 3:
            raise ValueError("candidate capacity must be in 1..3")
        self.capacity = capacity if diverse else 1
        self.diverse = bool(diverse)
        self.duplicate_tolerance = duplicate_tolerance
        self._items = []
        self._seen = 0
        self._shape = None

    @property
    def candidates(self):
        return tuple(self._items)

    @property
    def best_loss(self):
        return min((item.loss for item in self._items), default=float("inf"))

    @property
    def storage_bytes(self):
        return sum(item.frame.nbytes for item in self._items)

    def add(self, frame, loss, kind, provenance):
        frame = np.asarray(frame)
        if (frame.ndim != 2 or frame.shape[1] < 1 or frame.shape[0] < frame.shape[1]
                or not np.isfinite(frame).all() or not math.isfinite(loss) or loss < 0):
            return False
        if self._shape is not None and frame.shape != self._shape:
            raise ValueError("candidate shapes disagree")
        self._shape = frame.shape
        incoming = Candidate(frame, float(loss), kind, provenance, self._seen, (kind,))
        self._seen += 1
        items = list(self._items)
        if self.diverse:
            for index, item in enumerate(items):
                if subspace_distance(item.frame, frame) <= self.duplicate_tolerance:
                    sources = tuple(dict.fromkeys((*item.sources, kind)))
                    if loss < item.loss:
                        incoming = replace(incoming, sources=sources)
                        items.pop(index)
                    else:
                        self._items[index] = replace(item, sources=sources)
                        return False
                    break
        items.append(incoming)
        selected = [min(items, key=lambda item: (item.loss, item.ordinal))]
        remaining = [item for item in items if item is not selected[0]]
        while remaining and len(selected) < self.capacity:
            represented = {source for item in selected for source in item.sources}
            # Distinct constructor origins get an opportunity before another
            # frame from an already represented family. Projector distance then
            # preserves different basins rather than merely nearby low losses.
            chosen = max(remaining, key=lambda item: (
                bool(set(item.sources) - represented),
                min(subspace_distance(item.frame, other.frame) for other in selected),
                -item.loss, -item.ordinal))
            selected.append(chosen)
            remaining = [item for item in remaining if item is not chosen]
        retained = any(item is incoming for item in selected)
        if retained:
            owned = np.array(frame, dtype=complex, copy=True)
            owned.setflags(write=False)
            selected = [replace(item, frame=owned) if item is incoming else item for item in selected]
        self._items = selected
        return retained

    def snapshot(self):
        return dict(capacity=self.capacity, diverse=self.diverse,
                    storage_bytes=self.storage_bytes,
                    candidates=[dict(kind=item.kind, sources=list(item.sources),
                                     ordinal=item.ordinal, initial_loss=item.loss,
                                     provenance=item.provenance)
                                for item in self._items])


def pilot_complete(*, iterations, chunks, seconds, chunk_iterations):
    """A real short refinement opportunity, bounded even on incomplete kernels."""
    return (iterations >= 2 * chunk_iterations or seconds >= .25 or chunks >= 4)


def start_descriptions(total_slots, candidates, max_slots=6):
    """Preserve both unrestricted origins and use at most max_slots slots."""
    total_slots = min(int(max_slots), max(0, int(total_slots)))
    structural = tuple(candidates)[:max(0, total_slots - 2)]
    descriptions = [("warm", 0), ("haar", 0)][:total_slots]
    descriptions.extend((item.kind, index) for index, item in enumerate(structural))
    ordinal = 1
    while len(descriptions) < total_slots:
        descriptions.append(("warm", ordinal))
        if len(descriptions) < total_slots:
            descriptions.append(("haar", ordinal))
        ordinal += 1
    return descriptions
