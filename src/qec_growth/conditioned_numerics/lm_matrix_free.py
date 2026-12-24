"""Experimental matrix-free horizontal Grassmann Levenberg--Marquardt.

The KL residual, damping, trust acceptance, and raw-pair verification agree
with the dense LM implementation. Cached A_mu V products implement J and J*
without a full physical complement, explicit Jacobian, or dense Gram matrix.
This changes the linear algebra, not the protected error span or search space.
"""
from __future__ import annotations

import time
import numpy as np
from scipy.sparse.linalg import LinearOperator, cg
from .lm import logical_basis, polar, residual, independent_report, unpack
from ..coordinates import pack


class ResidualLinearization:
    """Real-Frobenius adjoint pair on horizontal D by K tangent matrices."""

    def __init__(self, v, operators, basis=None):
        self.v = np.asarray(v, complex)
        self.d, self.k = self.v.shape
        self.basis = logical_basis(self.k) if basis is None else basis
        self.av = np.asarray(operators) @ self.v
        self.av_flat = self.av.transpose(1, 0, 2).reshape(self.d, -1)
        compressed = self.v.conj().T @ self.av
        self.r = (np.einsum('lij,aji->al', self.basis, compressed,
                            optimize=False).real / np.sqrt(self.k)).ravel()
        pav = self.av - self.v @ compressed
        # Completeness: sum_l H_l H_l = (K - 1/K) I for an orthonormal
        # traceless Hermitian basis. This equals ||J||_F^2 exactly.
        self.jacobian_frobenius_squared = float(
            4 / self.k * (self.k - 1 / self.k) * np.vdot(pav, pav).real)
        self.horizontal_variables = 2 * self.k * (self.d - self.k)
        self.forward_products = self.adjoint_products = 0

    def horizontal(self, z):
        return z - self.v @ (self.v.conj().T @ z)

    def forward(self, z):
        self.forward_products += 1
        z = self.horizontal(z)
        compressed = self.av.conj().transpose(0, 2, 1) @ z
        return (2 / np.sqrt(self.k) * np.einsum(
            'lij,aji->al', self.basis, compressed, optimize=False).real).ravel()

    def adjoint(self, y):
        self.adjoint_products += 1
        h = np.einsum('al,lij->aij',
                      np.asarray(y).reshape(len(self.av), -1), self.basis,
                      optimize=False)
        z = (2 / np.sqrt(self.k)) * (
            self.av_flat @ h.reshape(len(self.av) * self.k, self.k))
        return self.horizontal(z)

    @property
    def workspace_bytes(self):
        # Cached arrays plus a conservative bound for CG's O(DK) work vectors.
        # Operators and the input V are common to both LM implementations.
        return int(self.av.nbytes + self.av_flat.nbytes + self.r.nbytes +
                   self.basis.nbytes + 12 * self.v.nbytes)

    def damped_step(self, damping, rtol=1e-6, maxiter=200, check_deadline=None):
        """Solve (J*J + damping I) Z = -J*r with bounded matrix-free CG."""
        if damping <= 0 or not np.isfinite(damping):
            raise ValueError('damping must be positive and finite')
        g = self.adjoint(self.r)
        b = -pack(g)
        count = 0

        def action(x):
            if check_deadline is not None:
                check_deadline()
            z = unpack(x, self.v.shape)
            return pack(self.adjoint(self.forward(z))) + damping * x

        def callback(_):
            nonlocal count
            count += 1
            if check_deadline is not None:
                check_deadline()

        matrix = LinearOperator((len(b), len(b)), matvec=action, dtype=float)
        x, info = cg(matrix, b, rtol=rtol, atol=0., maxiter=maxiter,
                     callback=callback)
        z = self.horizontal(unpack(x, self.v.shape))
        # This check measures the solved linear system; it does not establish KL.
        defect = action(pack(z)) - b
        relative = float(np.linalg.norm(defect) / max(np.linalg.norm(b), 1e-300))
        return z, dict(cg_iterations=count, cg_info=int(info),
                       linear_relative_residual=relative)


def optimize(problem, initial, maxiter=100, tol=1e-8, operators=None, seed=0,
             time_limit_seconds=None, initial_damping=1e-3,
             trust_radius=1.0, stationary_kicks=1, record_history=False,
             linear_rtol=1e-6, max_linear_iterations=200):
    """Single-start bounded inexact LM with the dense solver's acceptance rule."""
    from .core import conditioned_operators

    started = time.perf_counter()
    if time_limit_seconds is not None and (not np.isfinite(time_limit_seconds)
                                          or time_limit_seconds < 0):
        raise ValueError('time_limit_seconds must be nonnegative and finite')
    if (int(maxiter) < 0 or not np.isfinite(tol) or tol <= 0 or
            not 0 < linear_rtol < 1 or int(max_linear_iterations) < 1):
        raise ValueError('invalid maxiter/tol/linear solver settings')
    deadline = None if time_limit_seconds is None else started + time_limit_seconds
    v = np.asarray(initial, complex)
    if v.shape != (problem.errors.shape[1], problem.K) or not np.isfinite(v).all():
        raise ValueError('initial must be a finite full-physical-space encoder')
    if np.linalg.matrix_rank(v) != problem.K:
        raise ValueError('initial must have full column rank')
    v = polar(v)
    ops = conditioned_operators(problem.errors) if operators is None else np.asarray(operators, complex)
    if ops.ndim != 3 or ops.shape[1:] != (len(v), len(v)):
        raise ValueError('operators must act on the full physical space')
    basis = logical_basis(problem.K)
    rng = np.random.default_rng(seed)
    r = residual(v, ops, basis)
    value = float(r @ r)
    best, best_value = v.copy(), value
    evaluations, iterations = 1, 0
    mu, radius = None, float(trust_radius) * np.sqrt(problem.K)
    accepted = rejected = kicks = linear_solves = linear_iterations = 0
    forward_products = adjoint_products = peak_workspace = 0
    history = []
    linear_reports = []
    early_report = None
    termination = 'iteration limit'
    setup_seconds = time.perf_counter() - started

    def expired():
        return deadline is not None and time.perf_counter() >= deadline

    class Deadline(Exception):
        pass

    def check_deadline():
        if expired():
            raise Deadline

    for iteration in range(int(maxiter)):
        if expired():
            termination = 'wall time limit'
            break
        if np.sqrt(value) <= tol:
            check = independent_report(v, problem.errors)
            if check['full_residual'] <= tol and check['orthogonality'] <= tol:
                early_report = check
                best, best_value = v.copy(), value
                termination = 'raw-pair tolerance attained'
                break
        linearization = ResidualLinearization(v, ops, basis)
        peak_workspace = max(peak_workspace, linearization.workspace_bytes)
        r = linearization.r
        evaluations += 1
        iterations += 1
        value = float(r @ r)
        if not linearization.horizontal_variables or not len(r):
            termination = 'no horizontal degrees of freedom'
            break
        g = linearization.adjoint(r)
        gradient_norm = float(np.linalg.norm(g))
        scale = max(linearization.jacobian_frobenius_squared /
                    linearization.horizontal_variables, 1e-12)
        if mu is None:
            mu = max(initial_damping * scale, 1e-14)
        if record_history:
            history.append(dict(iteration=iteration, loss=value,
                                gradient_norm=gradient_norm, damping=mu))
        if gradient_norm <= 1e-13 * max(1.0, np.sqrt(value)):
            if kicks >= int(stationary_kicks) or expired():
                termination = 'stationary non-solution or numerical gradient floor'
                break
            choices = []
            for strength in (.1, .35, .7):
                if expired():
                    break
                z = linearization.horizontal(rng.normal(size=v.shape) +
                                             1j*rng.normal(size=v.shape))
                z *= strength * np.sqrt(problem.K) / max(np.linalg.norm(z), 1e-30)
                trial = polar(v + z)
                tr = residual(trial, ops, basis)
                choices.append((float(tr @ tr), trial, tr))
                evaluations += 1
            kicks += 1
            if not choices:
                termination = 'wall time limit'
                break
            value, v, r = min(choices, key=lambda x: x[0])
            if value < best_value:
                best, best_value = v.copy(), value
            mu = None
            continue
        moved = False
        for _ in range(10):
            if expired():
                break
            try:
                z, linear_report = linearization.damped_step(
                    mu, rtol=linear_rtol, maxiter=max_linear_iterations,
                    check_deadline=check_deadline)
            except Deadline:
                break
            linear_solves += 1
            linear_iterations += linear_report['cg_iterations']
            linear_reports.append(linear_report)
            length = float(np.linalg.norm(z))
            if not np.isfinite(length):
                mu *= 10
                rejected += 1
                continue
            if length > radius:
                z *= radius / length
            model_residual = r + linearization.forward(z)
            predicted = value - float(model_residual @ model_residual)
            if predicted <= 0:
                mu = max(mu * 10, 1e-10 * scale)
                rejected += 1
                continue
            candidate = polar(v + z)
            trial_r = residual(candidate, ops, basis)
            trial_value = float(trial_r @ trial_r)
            evaluations += 1
            ratio = (value - trial_value) / predicted
            if np.isfinite(trial_value) and ratio > 1e-4:
                v, r, value = candidate, trial_r, trial_value
                accepted += 1
                moved = True
                if value < best_value:
                    best, best_value = v.copy(), value
                if ratio > .75:
                    mu = max(mu * .25, 1e-16 * scale)
                    radius = min(radius * 1.4, 3 * np.sqrt(problem.K))
                elif ratio < .25:
                    mu *= 4
                    radius *= .7
                break
            rejected += 1
            mu *= 10
            radius = max(radius * .7, 1e-10)
        forward_products += linearization.forward_products
        adjoint_products += linearization.adjoint_products
        if not moved:
            termination = ('wall time limit' if expired() else
                           'damped local model failed to decrease residual')
            break
    verification_started = time.perf_counter()
    check = early_report if early_report is not None else independent_report(best, problem.errors)
    verification_seconds = time.perf_counter() - verification_started
    success = bool(check['full_residual'] <= tol and check['orthogonality'] <= tol)
    elapsed = time.perf_counter() - started
    return dict(encoder=best, success=success, residual=check['full_residual'],
        loss=best_value, iterations=iterations, evaluations=evaluations,
        seconds=elapsed, verification=check,
        metadata=dict(optimizer='matrix-free horizontal Grassmann LM',
            termination=termination, setup_seconds=setup_seconds,
            verification_seconds=verification_seconds, linear_solves=linear_solves,
            accepted_steps=accepted, rejected_steps=rejected, stationary_kicks=kicks,
            horizontal_variables=2 * problem.K * (len(v)-problem.K),
            residual_coordinates=len(r), history=history,
            linear_iterations=linear_iterations, linear_reports=linear_reports,
            forward_products=forward_products, adjoint_products=adjoint_products,
            estimated_peak_workspace_bytes=peak_workspace,
            linear_rtol=linear_rtol, max_linear_iterations=max_linear_iterations,
            deadline_reached=expired(), deadline_overrun_seconds=(0 if deadline is None
                else max(0., time.perf_counter()-deadline)),
            verification_scope='independent_original_ordered_pairs'))
