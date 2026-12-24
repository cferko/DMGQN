"""Full-union Grassmann Levenberg--Marquardt QEC polishing.

``optimize`` is a single-start polish entry point;
All accepted encoders are
polar-retracted isometries. Old errors are ordinary members of the complete
union: there is no hard old-feasibility constraint or stabilizer restriction.

The residual uses an orthonormal Hermitian logical traceless basis, so it has
only r*(K*K-1) real coordinates. Each local chart has 2*K*(D-K) horizontal
coordinates rather than a redundant unconstrained QR matrix. This is ordinary
Riemannian damped Gauss--Newton, not a new QEC criterion or novelty claim.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from ..coordinates import polar, unpack


def logical_basis(k):
    out = []
    for j in range(1, k):
        h = np.zeros((k, k), complex)
        h[np.arange(j), np.arange(j)] = 1 / np.sqrt(j * (j + 1))
        h[j, j] = -j / np.sqrt(j * (j + 1))
        out.append(h)
    for i in range(k):
        for j in range(i + 1, k):
            h = np.zeros((k, k), complex)
            h[i, j] = h[j, i] = 1 / np.sqrt(2)
            out.append(h)
            h = np.zeros((k, k), complex)
            h[i, j], h[j, i] = -1j / np.sqrt(2), 1j / np.sqrt(2)
            out.append(h)
    return np.asarray(out, complex).reshape(-1, k, k)


def residual(v, operators, basis=None):
    basis = logical_basis(v.shape[1]) if basis is None else basis
    c = v.conj().T @ (operators @ v)
    return (np.einsum('lij,aji->al', basis, c, optimize=True).real /
            np.sqrt(v.shape[1])).ravel()


def residual_jacobian(v, operators, basis=None):
    """Analytic real Jacobian in Z=Qperp W, V^dagger Z=0 coordinates."""
    k = v.shape[1]
    basis = logical_basis(k) if basis is None else basis
    # Complete QR supplies any orthonormal basis of V's orthogonal complement.
    complement = np.linalg.qr(v, mode='complete')[0][:, k:]
    av = operators @ v
    c = v.conj().T @ av
    r = (np.einsum('lij,aji->al', basis, c, optimize=True).real /
         np.sqrt(k)).ravel()
    projected = np.einsum('dp,adi->api', complement.conj(), av, optimize=True)
    gradients = (2 / np.sqrt(k)) * np.einsum(
        'api,lij->alpj', projected, basis, optimize=True)
    flat = gradients.reshape(len(r), complement.shape[1] * k)
    jac = np.concatenate((flat.real, flat.imag), axis=1)
    return r, jac, complement


def independent_report(v, errors):
    """Raw ordered-pair verifier: no conditioned basis or solver residual."""
    errors = np.asarray(errors, complex)
    images = []
    for e in errors:
        norm = np.linalg.norm(e, ord=2)
        images.append((e / (norm if norm > 0 else 1)) @ v)
    worst, worst_pair, loss = 0.0, [0, 0], 0.0
    k = v.shape[1]
    eye = np.eye(k)
    for i, first in enumerate(images):
        for j, second in enumerate(images):
            compressed = first.conj().T @ second
            defect = compressed - np.trace(compressed) * eye / k
            size = float(np.linalg.norm(defect, ord=2))
            loss += float(np.vdot(defect, defect).real / k)
            if size > worst:
                worst, worst_pair = size, [i, j]
    return dict(full_residual=worst, loss=loss, worst_pair=worst_pair,
                orthogonality=float(np.linalg.norm(v.conj().T @ v - eye, ord=2)))


def optimize(problem, initial, maxiter=100, tol=1e-8, operators=None, seed=0,
             time_limit_seconds=None, initial_damping=1e-3,
             trust_radius=1.0, stationary_kicks=1, record_history=False):
    """Single-start LM search/polish with raw-pair final acceptance.

    Passing conditioned ``operators`` avoids reconstructing them, but supplied
    operators must act on the full physical space; final acceptance always uses
    problem.errors. Wall time starts before setup. Deadlines are checked between
    kernels; final mandatory verification may overrun and its time is recorded.
    A stationary non-solution can receive finite random horizontal probes (set
    stationary_kicks=0 for a strict end-stage polish). Such probes are explicit
    in the metadata, never interpreted as a nonexistence test.
    """
    from .core import conditioned_operators

    started = time.perf_counter()
    if time_limit_seconds is not None and (not np.isfinite(time_limit_seconds)
                                          or time_limit_seconds < 0):
        raise ValueError('time_limit_seconds must be nonnegative and finite')
    if int(maxiter) < 0 or not np.isfinite(tol) or tol <= 0:
        raise ValueError('invalid maxiter/tol')
    deadline = None if time_limit_seconds is None else started + time_limit_seconds
    v = np.asarray(initial, complex)
    if v.shape != (problem.errors.shape[1], problem.K) or not np.isfinite(v).all():
        raise ValueError('initial must be a finite full-physical-space encoder')
    if np.linalg.matrix_rank(v) != problem.K:
        raise ValueError('initial must have full column rank')
    v = polar(v)
    ops = (conditioned_operators(problem.errors) if operators is None
           else np.asarray(operators, complex))
    if ops.shape[1:] != (v.shape[0], v.shape[0]):
        raise ValueError('operators must act on the full physical space')
    basis = logical_basis(problem.K)
    rng = np.random.default_rng(seed)
    r = residual(v, ops, basis)
    value = float(r @ r)
    best, best_value = v.copy(), value
    setup_seconds = time.perf_counter() - started
    evaluations, iterations, linear_solves, kicks = 1, 0, 0, 0
    rejected, accepted = 0, 0
    mu = None
    radius = float(trust_radius) * np.sqrt(problem.K)
    history = []
    termination = 'iteration budget exhausted'
    early_report = None

    def expired():
        return deadline is not None and time.perf_counter() >= deadline

    for iteration in range(int(maxiter)):
        if expired():
            termination = 'wall time limit'
            break
        # Conditioned residual is only a trigger for an independent check.
        if np.sqrt(value) <= tol:
            check = independent_report(v, problem.errors)
            if check['full_residual'] <= tol and check['orthogonality'] <= tol:
                early_report = check
                best, best_value = v.copy(), value
                termination = 'raw-pair tolerance attained'
                break
        r, jac, complement = residual_jacobian(v, ops, basis)
        evaluations += 1
        iterations += 1
        value = float(r @ r)
        if not jac.size:
            termination = 'no horizontal degrees of freedom'
            break
        g = jac.T @ r
        gradient_norm = float(np.linalg.norm(g))
        scale = max(float(np.sum(jac * jac) / jac.shape[1]), 1e-12)
        if mu is None:
            mu = max(initial_damping * scale, 1e-14)
        if record_history:
            history.append(dict(iteration=iteration, loss=value,
                                gradient_norm=gradient_norm, damping=mu))
        if gradient_norm <= 1e-13 * max(1.0, np.sqrt(value)):
            if kicks >= int(stationary_kicks) or expired():
                termination = 'stationary non-solution or numerical gradient floor'
                break
            # A finite probe is needed because first derivatives can vanish at
            # product-ancilla seeds even when descent directions exist at O(t^2).
            choices = []
            for strength in (.1, .35, .7):
                if expired():
                    break
                w = rng.normal(size=(complement.shape[1], problem.K))
                w = w + 1j * rng.normal(size=w.shape)
                w *= strength * np.sqrt(problem.K) / max(np.linalg.norm(w), 1e-30)
                trial = polar(v + complement @ w)
                tr = residual(trial, ops, basis)
                tv = float(tr @ tr)
                evaluations += 1
                choices.append((tv, trial, tr))
            kicks += 1
            if not choices:
                termination = 'wall time limit'
                break
            value, v, r = min(choices, key=lambda x: x[0])
            # A deliberate escape can temporarily raise loss; keep the best.
            if value < best_value:
                best, best_value = v.copy(), value
            mu = None
            continue
        # Choose the smaller damped Gram system. Damping handles nullspaces;
        # the horizontal chart has already removed logical-basis redundancy.
        primal = jac.shape[1] <= jac.shape[0]
        gram = jac.T @ jac if primal else jac @ jac.T
        identity = np.eye(len(gram))
        moved = False
        for _ in range(10):
            if expired():
                break
            try:
                factor = cho_factor(gram + mu * identity, lower=True,
                                    check_finite=False)
                delta = (-cho_solve(factor, g, check_finite=False) if primal
                         else -jac.T @ cho_solve(factor, r, check_finite=False))
                linear_solves += 1
            except np.linalg.LinAlgError:
                mu = max(mu * 10, 1e-10 * scale)
                continue
            length = float(np.linalg.norm(delta))
            if not np.isfinite(length):
                mu *= 10
                rejected += 1
                continue
            if length > radius:
                delta *= radius / length
            model_residual = r + jac @ delta
            predicted = value - float(model_residual @ model_residual)
            if predicted <= 0:
                mu = max(mu * 10, 1e-10 * scale)
                rejected += 1
                continue
            z = complement @ unpack(delta, (complement.shape[1], problem.K))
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
        if not moved:
            termination = ('wall time limit' if expired()
                           else 'damped local model failed to decrease residual')
            break
    # Final raw-pair verification cannot be bypassed by the conditioned span.
    verification_started = time.perf_counter()
    check = (early_report if early_report is not None
             else independent_report(best, problem.errors))
    verification_seconds = time.perf_counter() - verification_started
    success = bool(check['full_residual'] <= tol and check['orthogonality'] <= tol)
    elapsed = time.perf_counter() - started
    return dict(encoder=best, success=success, residual=check['full_residual'],
                loss=best_value, iterations=iterations, evaluations=evaluations,
                seconds=elapsed, verification=check,
                metadata=dict(optimizer='horizontal Grassmann LM',
                              termination=termination, setup_seconds=setup_seconds,
                              verification_seconds=verification_seconds,
                              linear_solves=linear_solves, accepted_steps=accepted,
                              rejected_steps=rejected, stationary_kicks=kicks,
                              horizontal_variables=2 * problem.K * (len(v) - problem.K),
                              residual_coordinates=len(r), history=history,
                              deadline_reached=expired(),
                              deadline_overrun_seconds=(0 if deadline is None else
                                  max(0.0, time.perf_counter() - deadline)),
                              verification_scope='independent_original_ordered_pairs'))
