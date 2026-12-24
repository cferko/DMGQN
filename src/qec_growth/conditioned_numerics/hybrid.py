"""Verified residual stopping with optional full-union Grassmann LM polish.

The default seeded trajectory uses two
finite perturbations (.20 and .65), best evaluated trial selection, original
ordered-pair stopping, and optional polishing at conditioned loss <= 1e-6.
Old errors are checked as part of the full union, not constrained along the
optimization path. Arbitrary complex encoders and logical dimensions are used.
"""
from __future__ import annotations

import time
import numpy as np
from scipy.optimize import minimize

from .core import (conditioned_operators, qr_loss_gradient,
    compression_loss_gradient, kl_report, perturb_encoder, random_isometry,
    _pack, _unpack)


def _validate_limit(time_limit_seconds):
    if time_limit_seconds is not None and (
            not np.isfinite(time_limit_seconds) or time_limit_seconds < 0):
        raise ValueError('time_limit_seconds must be nonnegative and finite')


def _validate_initial(problem, initial):
    v = np.asarray(initial, complex)
    if v.shape != (problem.errors.shape[1], problem.K) or not np.isfinite(v).all():
        raise ValueError('initial must be a finite full-physical-space encoder')
    if np.linalg.matrix_rank(v) != problem.K:
        raise ValueError('initial must have full column rank')
    return v


def optimize(problem, initial, maxiter=50000, tol=1e-8, operators=None,
             time_limit_seconds=None, polish=False, polish_trigger=1e-6,
             evaluation_kernel=None, polish_backend='dense'):
    """Refine one explicit encoder; always verify original ordered pairs.

    ``operators`` can share a precomputed full-dimensional conditioned basis.
    An optional equivalent kernel supplies ``qr_loss_gradient(X)`` and
    ``loss_gradient(V)``; LM continues to use the dense conditioned operators.
    Preparation of objects supplied by the caller is the caller's timing
    responsibility. No success can be inferred from either conditioned kernel.
    The cooperative deadline covers setup and refinement. Mandatory final
    verification still runs if it has expired and can cause a reported overrun.
    """
    start = time.perf_counter()
    _validate_limit(time_limit_seconds)
    if polish_backend not in ('dense', 'matrix_free'):
        raise ValueError('polish_backend must be dense or matrix_free')
    if (not isinstance(maxiter, (int, np.integer)) or maxiter < 0
            or not np.isfinite(tol) or tol <= 0
            or not np.isfinite(polish_trigger) or polish_trigger < 0):
        raise ValueError('invalid maxiter, tol, or polish_trigger')
    deadline = float('inf') if time_limit_seconds is None else start + time_limit_seconds
    initial = _validate_initial(problem, initial)
    ops = (conditioned_operators(problem.errors) if operators is None
           else np.asarray(operators, complex))
    if ops.ndim != 3 or ops.shape[1:] != (initial.shape[0], initial.shape[0]):
        raise ValueError('operators must act on the full physical space')
    if evaluation_kernel is None:
        qr_evaluate = lambda x: qr_loss_gradient(x, ops)
        evaluate = lambda v: compression_loss_gradient(v, ops)
    else:
        qr_evaluate = evaluation_kernel.qr_loss_gradient
        evaluate = evaluation_kernel.loss_gradient
    shape = initial.shape
    best_v = np.linalg.qr(initial, mode='reduced')[0]
    best_x = _pack(best_v)
    best_f = float('inf')
    evaluations = iterations = 0
    verified = None
    last_check = float('inf')
    reason = 'optimizer stopped'
    setup_seconds = time.perf_counter() - start
    verification_seconds = 0.0

    class Stop(Exception):
        pass

    def fun(x):
        nonlocal best_x, best_f, evaluations, verified, last_check, reason
        nonlocal verification_seconds
        if time.perf_counter() >= deadline:
            reason = 'deadline'
            raise Stop
        f, g = qr_evaluate(_unpack(x, shape))
        evaluations += 1
        if f < best_f:
            best_f = f
            best_x = x.copy()
        # This is only a trigger: acceptance always requires original pairs.
        if f <= tol*tol / problem.K and f < last_check * .5:
            last_check = f
            check_start = time.perf_counter()
            checked = kl_report(np.linalg.qr(_unpack(best_x, shape), mode='reduced')[0], problem.errors)
            verification_seconds += time.perf_counter() - check_start
            if checked['full_residual'] <= tol and checked['orthogonality'] <= tol:
                verified = checked
                reason = 'original KL tolerance reached'
                raise Stop
        if polish and f <= polish_trigger:
            reason = 'switch to full-KL polishing'
            raise Stop
        return f, _pack(g)

    def callback(x):
        nonlocal iterations
        iterations += 1

    try:
        if maxiter == 0:
            reason = 'zero iteration budget'
            raise Stop
        result = minimize(fun, _pack(best_v), method='L-BFGS-B', jac=True,
            callback=callback, options={'maxiter':int(maxiter),
            'gtol':min(1e-11,tol*1e-3), 'ftol':1e-24,'maxls':40,'maxcor':20})
        reason = str(result.message)
    except Stop:
        pass
    best_v = np.linalg.qr(_unpack(best_x, shape), mode='reduced')[0]
    polish_meta = None
    if polish and verified is None and reason == 'switch to full-KL polishing' and time.perf_counter()<deadline:
        if polish_backend == 'matrix_free':
            from .lm_matrix_free import optimize as lm_optimize
        else:
            from .lm import optimize as lm_optimize
        remaining = None if not np.isfinite(deadline) else max(0.,deadline-time.perf_counter())
        result = lm_optimize(problem, best_v, operators=ops, tol=tol,
            time_limit_seconds=remaining, maxiter=max(1,maxiter-iterations),stationary_kicks=0)
        polish_meta = {k:v for k,v in result.items() if k!='encoder'}
        candidate = result['encoder']
        f = evaluate(candidate)[0]
        if f < best_f:
            best_v, best_f = candidate, f
        iterations += result.get('iterations',0)
        evaluations += result.get('evaluations',0)
    if not np.isfinite(best_f):
        best_f = evaluate(best_v)[0]
    check_start = time.perf_counter()
    checked = kl_report(best_v, problem.errors)
    verification_seconds += time.perf_counter() - check_start
    elapsed = time.perf_counter()-start
    return dict(encoder=best_v, success=bool(checked['full_residual']<=tol and checked['orthogonality']<=tol),
        residual=checked['full_residual'], loss=best_f, iterations=iterations,
        evaluations=evaluations,seconds=elapsed, verification=checked,
        metadata=dict(termination=reason, polish=polish_meta,
            setup_seconds=setup_seconds, verification_seconds=verification_seconds,
            verification_scope='original_ordered_pairs',
            evaluation_kernel='dense' if evaluation_kernel is None else type(evaluation_kernel).__name__,
            polish_backend=polish_backend,
            time_limit_seconds=time_limit_seconds,
            deadline_reached=bool(time.perf_counter()>=deadline),
            deadline_overrun_seconds=max(0.,time.perf_counter()-deadline)))


def solve(problem, rng_seed=0, budget=100000, tol=1e-8, time_limit_seconds=2.,
          restarts=2, mode='seed', polish=False, polish_trigger=1e-6,
          initial=None, operators=None, evaluation_kernel=None,
          polish_backend='dense'):
    """Matched multi-start driver with aggregate work accounting.

    Without ``initial``, seeded starts use the original .20/.65 perturbations.
    With ``initial``, the first start is exactly that encoder; later starts use
    .65 perturbations around it. Set restarts=1 for one explicit-start polish.
    ``polish=True`` enables LM; the scanner registers it as ``hybrid`` and the
    corresponding control as ``early_stop``. Iterations/evaluations sum
    every attempted start; selected-attempt details remain in metadata.
    Each start receives floor(budget/restarts), using equal start allocations;
    unused remainder iterations are not redistributed. If that allocation is
    zero, only the supplied/original encoder is checked.
    """
    start = time.perf_counter()
    _validate_limit(time_limit_seconds)
    if polish_backend not in ('dense', 'matrix_free'):
        raise ValueError('polish_backend must be dense or matrix_free')
    if (not isinstance(budget, (int, np.integer)) or budget < 0
            or not isinstance(restarts, (int, np.integer)) or restarts < 1
            or not np.isfinite(tol) or tol <= 0
            or not np.isfinite(polish_trigger) or polish_trigger < 0):
        raise ValueError('invalid budget, restarts, tol, or polish_trigger')
    if mode not in ('seed', 'haar'):
        raise ValueError('mode must be seed or haar')
    if initial is not None and mode != 'seed':
        raise ValueError('explicit initial requires seed mode')
    source = problem.seed if initial is None else _validate_initial(problem, initial)
    deadline = float('inf') if time_limit_seconds is None else start+time_limit_seconds
    rng=np.random.default_rng(rng_seed)
    attempts=[]
    best=None
    selected_attempt=None
    iterations=evaluations=0
    for j in range(restarts):
        if time.perf_counter()>=deadline or budget//restarts < 1:
            break
        if initial is not None and j == 0:
            start_v = source
        else:
            start_v=(random_isometry(*problem.seed.shape,rng) if mode=='haar' else
                     perturb_encoder(source,.20 if j==0 else .65,rng))
        remaining=None if not np.isfinite(deadline) else max(0.,deadline-time.perf_counter())/(restarts-j)
        result=optimize(problem,start_v,maxiter=budget//restarts,tol=tol,
                        operators=operators,evaluation_kernel=evaluation_kernel,
                        time_limit_seconds=remaining,polish=polish,polish_trigger=polish_trigger,
                        polish_backend=polish_backend)
        attempts.append({k:v for k,v in result.items() if k!='encoder'})
        iterations += int(result.get('iterations',0))
        evaluations += int(result.get('evaluations',0))
        if best is None or result['residual']<best['residual']:
            best=result
            selected_attempt=j
        if result['success']:
            break
    if best is None:
        checked=kl_report(source,problem.errors)
        best=dict(encoder=np.asarray(source,complex).copy(),success=bool(checked['full_residual']<=tol and checked['orthogonality']<=tol),residual=checked['full_residual'],loss=checked['loss'],verification=checked)
    best=dict(best)
    selected_metadata=best.get('metadata',{})
    best['iterations']=iterations
    best['evaluations']=evaluations
    best['seconds']=time.perf_counter()-start
    best['metadata']=dict(method='early_stop_polish' if polish else 'early_stop',
        attempts=attempts,selected_attempt=selected_attempt,selected_attempt_metadata=selected_metadata,
        initialization='explicit_encoder' if initial is not None else mode,
        nominal_iteration_budget=budget,maximum_restarts=restarts,
        work_accounting='sum_of_all_attempts',time_limit_seconds=time_limit_seconds,
        deadline_reached=bool(time.perf_counter()>=deadline),
        deadline_overrun_seconds=max(0.,time.perf_counter()-deadline))
    return best
