"""Bounded per-request cache of completed deterministic preparation only.

No candidate, stochastic outcome, timeout or search failure is cached. The
cache is owned by an explicit context, never by a process-global inventory.
Callers reserve ``capacity_bytes`` from the solver's global workspace budget
so retained preparations can safely coexist with unrelated numerical stages.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import json
import math
import sys
import threading
import time
from types import MappingProxyType
import numpy as np

VERSION = "deterministic-physical-preparation-v1"
_CURRENT = ContextVar("qec_preparation_cache", default=None)


def _freeze(value):
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("Object arrays cannot be cached")
        # Immutable bytes backing prevents re-enabling ndarray write access.
        order = "F" if value.flags.f_contiguous and not value.flags.c_contiguous else "C"
        return np.frombuffer(value.tobytes(order=order), dtype=value.dtype).reshape(value.shape, order=order)
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    if value is None or isinstance(value, (str, bytes, int, float, complex, bool, np.generic)):
        return value
    raise TypeError("Unsupported cache payload: " + type(value).__name__)


def _size(value, seen=None):
    """Owned Python objects plus numerical buffers, counting shared bases once."""
    seen = set() if seen is None else seen
    if id(value) in seen:
        return 0
    seen.add(id(value))
    amount = sys.getsizeof(value)
    if isinstance(value, np.ndarray):
        if value.base is not None:
            amount += _size(value.base, seen)
    elif isinstance(value, (dict, MappingProxyType)):
        amount += sum(_size(k, seen) + _size(v, seen) for k, v in value.items())
        if isinstance(value, MappingProxyType):
            amount += sys.getsizeof(dict(value))
    elif isinstance(value, (tuple, list)):
        amount += sum(_size(v, seen) for v in value)
    return amount


def _frozen_bound(value):
    if isinstance(value, np.ndarray):
        return value.nbytes + 512 + 16 * value.ndim
    if isinstance(value, dict):
        return 512 + sum(_frozen_bound(k) + _frozen_bound(v) for k, v in value.items())
    if isinstance(value, (tuple, list)):
        return 256 + sum(_frozen_bound(v) for v in value)
    return sys.getsizeof(value) + 64


@dataclass(frozen=True)
class _Entry:
    value: object
    charged_bytes: int
    build_seconds: float


class PreparationCache:
    """Thread-safe LRU storage; returned preparations are deeply immutable."""
    def __init__(self, capacity_bytes, *, context=None):
        if int(capacity_bytes) != capacity_bytes or capacity_bytes < 0:
            raise ValueError("Cache capacity must be a nonnegative integer")
        self.capacity_bytes = int(capacity_bytes)
        self.context = json.loads(json.dumps(context or {}, sort_keys=True, allow_nan=False))
        self._entries = OrderedDict()
        self._lock = threading.RLock()
        self._retained = 0
        self._events = []
        self._stats = dict(hits=0, misses=0, stores=0, rejections=0, evictions=0,
                           peak_retained_bytes=0, lookup_seconds=0., copy_seconds=0.,
                           build_seconds=0., reused_build_seconds=0.)

    @property
    def retained_bytes(self):
        with self._lock:
            return self._retained

    def snapshot(self):
        with self._lock:
            return dict(self._stats, version=VERSION, capacity_bytes=self.capacity_bytes,
                retained_bytes=self._retained, entries=len(self._entries),
                events=[dict(e) for e in self._events],
                memory_scope="Owned immutable buffers and Python payloads plus conservative per-entry bookkeeping; capacity reserved separately from solver workspace.")

    def note(self, **event):
        with self._lock:
            self._events.append(event)
            del self._events[:-64]

    def trim(self, limit_bytes):
        with self._lock:
            while self._entries and self._retained > max(0, int(limit_bytes)):
                _, entry = self._entries.popitem(last=False)
                self._retained -= entry.charged_bytes
                self._stats["evictions"] += 1

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._retained = 0

    def lookup(self, key):
        started = time.perf_counter()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._stats["misses"] += 1
            else:
                self._entries.move_to_end(key)
                self._stats["hits"] += 1
                self._stats["reused_build_seconds"] += entry.build_seconds
            self._stats["lookup_seconds"] += time.perf_counter()-started
            return None if entry is None else entry.value

    def store(self, key, value, *, build_seconds, memory_bytes, live_workspace_bytes,
              deadline=float("inf")):
        """Publish a completed value, allowing for its transient immutable copy."""
        started = time.perf_counter()
        bound = _frozen_bound(value) + _size(key) + 512
        with self._lock:
            self._stats["build_seconds"] += float(build_seconds)
            if key in self._entries:
                # Another thread prepared the same deterministic input meanwhile.
                self._entries.move_to_end(key)
                return self._entries[key].value
            allowed = min(self.capacity_bytes, int(memory_bytes)-int(live_workspace_bytes))
            if bound > allowed:
                self._stats["rejections"] += 1
                return value
            self.trim(allowed-bound)
            frozen = _freeze(value)
            if time.perf_counter() >= deadline:
                self._stats["rejections"] += 1
                return value
            charge = _size(frozen) + _size(key) + 512
            assert charge <= bound, "Cache size estimator underestimated immutable payload"
            self._entries[key] = _Entry(frozen, charge, float(build_seconds))
            self._retained += charge
            self._stats["stores"] += 1
            self._stats["peak_retained_bytes"] = max(self._stats["peak_retained_bytes"], self._retained)
            self._stats["copy_seconds"] += time.perf_counter()-started
            assert self._retained <= self.capacity_bytes
            return frozen


def current():
    return _CURRENT.get()


@contextmanager
def scope(*, memory_bytes, enabled=True, context=None, capacity_bytes=None):
    """Create an isolated request cache, restore enclosing context, clear on exit."""
    if int(memory_bytes) != memory_bytes or memory_bytes <= 0:
        raise ValueError("memory_bytes must be a positive integer")
    capacity = min(64 * 2**20, int(memory_bytes)//8) if capacity_bytes is None else int(capacity_bytes)
    if capacity < 0 or capacity > memory_bytes:
        raise ValueError("Cache reservation exceeds request memory budget")
    cache = PreparationCache(capacity if enabled else 0, context=context)
    token = _CURRENT.set(cache)
    try:
        yield cache
    finally:
        cache.clear()
        _CURRENT.reset(token)


def physical_key(errors, K, kind, *, parameters=None, operators=None):
    """Full ordered physical request, including representation and convention."""
    ops = tuple(getattr(errors, "operators", errors) if operators is None else operators)
    payload = dict(version=VERSION, kind=str(kind), K=int(K),
        convention=getattr(errors, "convention", "unspecified"),
        errors=[dict(representation=type(op).__module__+"."+type(op).__qualname__,
                     physical=op.specification()) for op in ops],
        physical_specification=getattr(errors, "specification", None),
        parameters=parameters or {}, context={} if current() is None else current().context)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def prepare(errors, K, kind, builder, *, parameters=None, deadline=float("inf"),
            memory_bytes, workspace_bytes, accounting=None, operators=None):
    """Reuse only completed deterministic work; all calls retain charged timing."""
    cache = current()
    if memory_bytes <= 0 or workspace_bytes < 0 or workspace_bytes > memory_bytes:
        raise MemoryError("Deterministic preparation workspace exceeds available memory")
    def check():
        if time.perf_counter() >= deadline:
            raise TimeoutError("preparation deadline")
    check()
    if cache is None or cache.capacity_bytes == 0:
        value = builder()
        check()
        return value
    key_started = time.perf_counter()
    key = physical_key(errors, K, kind, parameters=parameters, operators=operators)
    check()
    # Workspace estimates include borrowed arrays; evict cache storage if needed.
    cache.trim(max(0, int(memory_bytes)-int(workspace_bytes)))
    value = cache.lookup(key)
    key_seconds = time.perf_counter()-key_started
    hit = value is not None
    build_seconds = 0.
    if not hit:
        started = time.perf_counter()
        value = builder()
        check()  # Never publish work completed after its deadline.
        build_seconds = time.perf_counter()-started
        value = cache.store(key, value, build_seconds=build_seconds,
            memory_bytes=memory_bytes, live_workspace_bytes=workspace_bytes, deadline=deadline)
    check()
    event = dict(kind=str(kind), key=key, hit=hit, key_and_lookup_seconds=key_seconds,
                 build_seconds=build_seconds, retained_bytes=cache.retained_bytes)
    cache.note(**event)
    if accounting is not None:
        accounting.setdefault("preparation_cache", []).append(event)
        accounting["cache_retained_bytes"] = cache.retained_bytes
        accounting["estimated_peak_bytes"] = max(accounting.get("estimated_peak_bytes", 0),
            int(workspace_bytes)+cache.retained_bytes)
    return value


__all__ = ["PreparationCache", "scope", "current", "physical_key", "prepare"]
