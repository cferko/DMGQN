"""Resumable QR-coordinate L-BFGS / Grassmann LM numerical sessions.

The scheduler may pause an arm without discarding its inverse-Hessian pairs,
line-search position, LM damping/radius, or pending linearization. The batch
``unified_refine.refine`` uses the same mathematical objective protocol.
A session returns numerical candidates, never physical acceptance.
"""
from __future__ import annotations

import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from .unified_refine import polar
from .coordinates import pack as _pack, unpack as _unpack


def _array_bytes(value):
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if isinstance(value, dict):
        return sum(_array_bytes(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return sum(_array_bytes(v) for v in value)
    return 0


class RefinementSession:
    """Stateful numerical arm using the same objective protocol as ``refine``.

    Construction performs validation and guarded copying only. Polar reduction
    and the first objective evaluation occur inside the first timed advance.
    ``max_iterations`` in advance counts completed outer steps; deadlines also
    pause incomplete line searches/LM trials without resetting numerical state.
    Wall time is cooperative around indivisible BLAS operations and is reported.
    """

    def __init__(self, objective, initial, *, tolerance=1e-8, adaptive=True,
                 memory_bytes=2**30, first_order_limit=40, history_size=10):
        initial = np.asarray(initial)
        if initial.ndim != 2 or initial.shape[0] < initial.shape[1] or initial.shape[1] < 1:
            raise ValueError("initial encoder must have shape D by K, D>=K>=1")
        if not np.isfinite(initial).all() or not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("finite encoder and positive tolerance required")
        if not isinstance(first_order_limit, (int, np.integer)) or first_order_limit < 1:
            raise ValueError("first_order_limit must be a positive integer")
        if not isinstance(history_size, (int, np.integer)) or history_size < 1:
            raise ValueError("history_size must be a positive integer")
        self.objective = objective
        self.shape = tuple(int(x) for x in initial.shape)
        self.tolerance = float(tolerance)
        self.memory_bytes = int(memory_bytes)
        self.first_order_limit = int(first_order_limit)
        self.history_size = int(history_size)
        self.adaptive = bool(adaptive)
        self.memory_estimate = dict(objective.memory_estimate(*self.shape))
        # Account for explicit real L-BFGS histories, coordinates, trial work,
        # and session encoders in addition to the objective's workspace bound.
        parameter_bytes = 8*2*int(np.prod(self.shape))
        self._persistent_bound = parameter_bytes*(2*self.history_size+14)
        self.memory_estimate["session_first_order_bytes"] = self.memory_estimate["objective_bytes"] + self._persistent_bound
        self.memory_estimate["session_lm_bytes"] = self.memory_estimate["lm_bytes"] + 8*parameter_bytes
        if self.memory_estimate["session_first_order_bytes"] > self.memory_bytes:
            raise MemoryError("resumable first-order state and objective exceed memory budget")
        self.lm_allowed = bool(self.adaptive and self.shape[0] > self.shape[1]
                               and self.memory_estimate["session_lm_bytes"] <= self.memory_bytes)
        self._initial = np.array(initial, dtype=complex, copy=True)
        self._best = self._initial.copy()
        self._loss = None
        self._best_loss = None
        self._v = None
        self._x = None
        self._g = None
        self._pairs = []
        self._values = []
        self._pending = None
        self._damping = None
        self._radius = float(np.sqrt(self.shape[1]))
        self._stage = "uninitialized"
        self._finished = False
        self._reason = "not_started"
        self.iterations = 0
        self.first_order_iterations = 0
        self.evaluations = 0
        self.linear_solves = 0
        self.accepted_steps = 0
        self.rejected_steps = 0
        self.total_seconds = 0.0
        self.history = []
        self.decisions = [dict(feature={"lm_bytes": self.memory_estimate["session_lm_bytes"],
                                        "memory_bytes": self.memory_bytes, "adaptive": self.adaptive},
                               rule="full simultaneous LM workspace fits and horizontal variables exist",
                               action="LM_eligible" if self.lm_allowed else "first_order_only")]
        self.target_loss = (self.tolerance/(10*np.sqrt(self.shape[1])*max(1.,float(objective.acceptance_scale))))**2

    @property
    def encoder(self):
        return self._best.copy()

    @property
    def loss(self):
        return self._best_loss

    @property
    def stage(self):
        return self._stage

    @property
    def finished(self):
        return self._finished

    @property
    def estimated_peak_bytes(self):
        first_order = self.memory_estimate["session_first_order_bytes"]
        return int(max(first_order,self.memory_estimate["session_lm_bytes"])
                   if self.lm_allowed else first_order)

    @property
    def next_peak_bytes(self):
        """Peak for the next numerical stage, including already retained arrays.

        A first-order chunk may reach the LM boundary. ``advance`` rechecks the
        available workspace there before entering its more expensive stage.
        """
        key = "session_lm_bytes" if self._stage == "gauss_newton" else "session_first_order_bytes"
        return int(max(self.memory_estimate[key], self.resident_bytes))

    @property
    def resident_bytes(self):
        return _array_bytes({key: value for key, value in self.__dict__.items() if key != "objective"})

    @property
    def storage_bytes(self):
        """Live arrays owned by this arm, excluding the shared objective."""
        return self.resident_bytes

    def release_cached_workspace(self):
        """Release recomputable LM arrays, preserving its damping/radius/retry.

        The next advance rebuilds the same linearization and charges that work.
        This does not reset the iterate, quasi-Newton history, or solver stage.
        """
        before = self.resident_bytes
        if self._pending is not None and self._pending.get("kind") == "LM":
            self._pending = dict(kind="LM_rebuild", retries=self._pending["retries"])
        return before-self.resident_bytes

    def _initialize(self):
        self._v = polar(self._initial)
        self._x = _pack(self._v)
        self._loss, self._g, q = self._evaluate_qr(self._x)
        self._v = q
        self._best = q.copy()
        self._best_loss = float(self._loss)
        self._values = [float(self._loss)]
        self._initial = None
        self._stage = "first_order"
        self._reason = "ready"

    def _evaluate_qr(self, x):
        q, r = np.linalg.qr(_unpack(x, self.shape), mode="reduced")
        # A singular QR coordinate is inadmissible, not a converged encoder.
        if np.min(np.abs(np.diag(r)), initial=np.inf) < np.finfo(float).eps*max(1.,np.linalg.norm(r)):
            raise np.linalg.LinAlgError("rank-deficient QR chart")
        value, g = self.objective.loss_gradient(q)
        self.evaluations += 1
        g = g-q@(q.conj().T@g)
        g = solve_triangular(r,g.conj().T,lower=False,check_finite=False).conj().T
        return float(value), _pack(g), q

    def _direction(self):
        q = self._g.copy()
        alphas = []
        for s, y, rho in reversed(self._pairs):
            alpha = rho*float(s@q)
            q -= alpha*y
            alphas.append(alpha)
        gamma = 1.0
        if self._pairs:
            s, y, _ = self._pairs[-1]
            gamma = float(s@y)/max(float(y@y), np.finfo(float).tiny)
        q *= np.clip(gamma, 1e-10, 1e10)
        for (s,y,rho), alpha in zip(self._pairs,reversed(alphas)):
            q += s*(alpha-rho*float(y@q))
        direction = -q
        if not np.isfinite(direction).all() or float(direction@self._g) >= -1e-12*np.linalg.norm(direction)*np.linalg.norm(self._g):
            self._pairs = []
            direction = -self._g.copy()
        return direction

    def _switch_lm(self, reason):
        self.decisions.append(dict(feature={"first_order_iterations": self.first_order_iterations,
                                            "loss": self._best_loss,"reason": reason},
                                   rule="small residual, measured stagnation, failed line search or fixed first-order limit",
                                   action="switch_to_LM" if self.lm_allowed else "terminal_first_order_candidate"))
        self._pending = None
        if self.lm_allowed:
            self._v = self._best.copy()
            self._loss = self._best_loss
            self._stage = "gauss_newton"
            # No later stage returns to these coordinates. Clearing them is an
            # explicit stage transition, not loss of resumable active state.
            self._x = self._g = None
            self._pairs = []
            self._reason = "ready"
        else:
            self._finished = True
            self._reason = reason

    def _first_order_step(self, deadline):
        if self._pending is None:
            gnorm = float(np.linalg.norm(self._g))
            if gnorm <= 1e-14*max(1.,np.sqrt(max(self._loss,0.))):
                self._switch_lm("first_order_stationary")
                return False
            direction = self._direction()
            self._pending = dict(kind="line_search",direction=direction,
                                 derivative=float(self._g@direction),alpha=1.0,retries=0)
        pending = self._pending
        while pending["retries"] < 24:
            if time.perf_counter() >= deadline:
                self._reason = "paused_deadline"
                return False
            trial_x = self._x + pending["alpha"]*pending["direction"]
            try:
                value, gradient, q = self._evaluate_qr(trial_x)
            except (np.linalg.LinAlgError, FloatingPointError):
                value = float("inf")
            threshold = self._loss + 1e-4*pending["alpha"]*pending["derivative"]
            if np.isfinite(value) and value <= threshold:
                s, y = trial_x-self._x, gradient-self._g
                curvature = float(s@y)
                if curvature > 1e-10*np.linalg.norm(s)*np.linalg.norm(y) and curvature > np.finfo(float).tiny:
                    self._pairs.append((s,y,1/curvature))
                    self._pairs = self._pairs[-self.history_size:]
                self._x,self._g,self._v,self._loss = trial_x,gradient,q,value
                if value < self._best_loss:
                    self._best,self._best_loss = q.copy(),value
                self._pending = None
                self.iterations += 1
                self.first_order_iterations += 1
                self.accepted_steps += 1
                self._values.append(float(value))
                self._values = self._values[-12:]
                self.history.append(dict(stage="first_order",iteration=self.iterations,loss=value,
                                         gradient_norm=float(np.linalg.norm(gradient)),line_search_step=pending["alpha"],
                                         inverse_hessian_pairs=len(self._pairs)))
                if self.lm_allowed:
                    reason = None
                    if self.first_order_iterations >= self.first_order_limit:
                        reason = "fixed_first_order_limit"
                    elif self.first_order_iterations >= 8 and value < 1e-6:
                        reason = "small_residual"
                    elif len(self._values) >= 12 and self._values[0]-value < 1e-3*max(self._values[0],1e-30):
                        reason = "measured_stagnation"
                    if reason:
                        self._switch_lm(reason)
                return True
            pending["alpha"] *= .5
            pending["retries"] += 1
            self.rejected_steps += 1
        self.iterations += 1
        self.first_order_iterations += 1
        self._switch_lm("line_search_stalled")
        return True

    def _lm_step(self, deadline):
        if self._pending is None or self._pending.get("kind") == "LM_rebuild":
            retained_retries = 0 if self._pending is None else self._pending["retries"]
            if time.perf_counter() >= deadline:
                return False
            r,j,complement = self.objective.residual_jacobian(self._v)
            self.evaluations += 1
            if not j.size:
                self._finished,self._reason = True,"no_horizontal_variables"
                return False
            g = j.T@r
            value = float(r@r)
            scale = max(float(np.sum(j*j)/j.shape[1]),1e-15)
            if np.linalg.norm(g) <= 1e-15*max(1.,np.sqrt(value)):
                self._finished,self._reason = True,"stationary_candidate"
                return False
            if self._damping is None:
                self._damping = max(1e-3*scale,1e-16)
            primal = bool(j.shape[1] <= j.shape[0])
            gram = j.T@j if primal else j@j.T
            self._pending = dict(kind="LM",r=r,j=j,complement=complement,g=g,
                                 gram=gram,value=value,scale=scale,primal=primal,retries=retained_retries)
        p = self._pending
        while p["retries"] < 8:
            if time.perf_counter() >= deadline:
                self._reason = "paused_deadline"
                return False
            p["retries"] += 1
            damped = p["gram"].copy()
            damped.flat[::len(damped)+1] += self._damping
            try:
                factor = cho_factor(damped,lower=True,check_finite=False)
                delta = (-cho_solve(factor,p["g"],check_finite=False) if p["primal"] else
                         -p["j"].T@cho_solve(factor,p["r"],check_finite=False))
                self.linear_solves += 1
            except np.linalg.LinAlgError:
                self._damping *= 10
                self.rejected_steps += 1
                continue
            length = float(np.linalg.norm(delta))
            if not np.isfinite(length):
                self._damping *= 10
                self.rejected_steps += 1
                continue
            if length > self._radius:
                delta *= self._radius/length
            model = p["r"]+p["j"]@delta
            predicted = p["value"]-float(model@model)
            if predicted <= 0:
                self._damping *= 10
                self.rejected_steps += 1
                continue
            size = (self.shape[0]-self.shape[1])*self.shape[1]
            w = (delta[:size]+1j*delta[size:]).reshape(self.shape[0]-self.shape[1],self.shape[1])
            trial = polar(self._v+p["complement"]@w)
            if hasattr(self.objective,"loss"):
                value = float(self.objective.loss(trial))
            else:
                residual = self.objective.residual(trial)
                value = float(residual@residual)
            self.evaluations += 1
            ratio = (p["value"]-value)/predicted
            if np.isfinite(value) and ratio > 1e-4:
                self._v,self._loss = trial,value
                if value < self._best_loss:
                    self._best,self._best_loss = trial.copy(),value
                self.accepted_steps += 1
                self.iterations += 1
                self.history.append(dict(stage="gauss_newton",iteration=self.iterations,loss=value,
                                         damping=self._damping,trust_radius=self._radius,trust_ratio=ratio,
                                         linear_trials=p["retries"]))
                if ratio > .75:
                    self._damping = max(self._damping*.25,1e-16*p["scale"])
                    self._radius = min(self._radius*1.4,3*np.sqrt(self.shape[1]))
                elif ratio < .25:
                    self._damping *= 4
                    self._radius *= .7
                self._pending = None
                return True
            self._damping *= 10
            self._radius = max(self._radius*.7,1e-10)
            self.rejected_steps += 1
        self.iterations += 1
        self._pending = None
        self._finished,self._reason = True,"local_model_stalled"
        return True

    def advance(self, *, max_iterations=8, deadline, memory_bytes=None):
        """Advance at most this many outer steps, retaining all numerical state."""
        if not isinstance(max_iterations,(int,np.integer)) or max_iterations < 0:
            raise ValueError("max_iterations must be a nonnegative integer")
        if not np.isfinite(deadline):
            raise ValueError("deadline must be an absolute finite perf_counter time")
        available = self.memory_bytes if memory_bytes is None else min(self.memory_bytes, int(memory_bytes))
        if available <= 0:
            raise ValueError("positive available numerical workspace required")
        start = time.perf_counter()
        i0,e0,l0 = self.iterations,self.evaluations,self.linear_solves
        before = self._best_loss
        if not self._finished and self.next_peak_bytes > available:
            self._reason = "paused_memory_boundary"
        elif not self._finished and max_iterations and time.perf_counter() < deadline:
            if self._stage == "uninitialized":
                self._initialize()
                before = self._best_loss
            while self.iterations-i0 < max_iterations and not self._finished:
                if self.next_peak_bytes > available:
                    self._reason = "paused_memory_boundary"
                    break
                if self._best_loss <= self.target_loss:
                    self._finished,self._reason = True,"objective_trigger_requires_verification"
                    break
                if time.perf_counter() >= deadline:
                    self._reason = "paused_deadline"
                    break
                self._reason = "running"
                previous_stage = self._stage
                moved = self._first_order_step(deadline) if self._stage == "first_order" else self._lm_step(deadline)
                if not moved and previous_stage == self._stage:
                    break
            if not self._finished and self.iterations-i0 >= max_iterations:
                self._reason = "paused_work_quantum"
        elif not self._finished:
            self._reason = "paused_deadline" if time.perf_counter() >= deadline else "paused_zero_work"
        elapsed = time.perf_counter()-start
        self.total_seconds += elapsed
        decrease = (max(0.,float(np.log(max(before,1e-300))-np.log(max(self._best_loss,1e-300))))
                    if before is not None and self._best_loss is not None else 0.)
        return dict(encoder=self.encoder,loss=self.loss,stage=self.stage,finished=self.finished,
                    paused=not self.finished,termination=self._reason,iterations=self.iterations,
                    evaluations=self.evaluations,linear_solves=self.linear_solves,
                    accepted_steps=self.accepted_steps,rejected_steps=self.rejected_steps,
                    delta_iterations=self.iterations-i0,delta_evaluations=self.evaluations-e0,
                    delta_linear_solves=self.linear_solves-l0,seconds=elapsed,total_seconds=self.total_seconds,
                    deadline_overrun_seconds=max(0.,time.perf_counter()-deadline),
                    memory_estimate=dict(self.memory_estimate),resident_bytes=self.resident_bytes,
                    progress=dict(initial_loss=before,final_loss=self.loss,log_reduction=decrease,
                                  log_reduction_per_second=decrease/max(elapsed,1e-12)),
                    optimizer_state="persistent QR L-BFGS history and LM damping/radius/linearization",
                    acceptance="candidate_only; independent original-pair verification required")
