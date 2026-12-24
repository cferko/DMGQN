"""One numerical engine for physical and exact implicit KL residuals.

QR-coordinate L-BFGS is followed by a damped Grassmann Gauss--Newton step
when measured progress or a small residual warrants refinement and its full
workspace fits. Returned encoders are candidates, never acceptance certificates.
This module imports no benchmark or candidate data.
"""
from __future__ import annotations

import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from .coordinates import polar


def haar(d, k, rng):
    z = rng.normal(size=(d,k)) + 1j*rng.normal(size=(d,k))
    q,r = np.linalg.qr(z,mode="reduced")
    diagonal = np.diag(r)
    return q * np.where(np.abs(diagonal)>0,diagonal/np.abs(diagonal),1)[None,:]


def perturb(v, amplitude, rng):
    z = rng.normal(size=v.shape)+1j*rng.normal(size=v.shape)
    z -= v@(v.conj().T@z)
    z *= float(amplitude)*np.sqrt(v.shape[1])/max(np.linalg.norm(z),np.finfo(float).tiny)
    return polar(v+z)


class _StageStop(Exception):
    pass


def refine(objective, initial, *, deadline, max_iterations=200, tolerance=1e-8,
           adaptive=True, memory_bytes=2**30, verify_callback=None):
    """Refine one candidate under an absolute perf_counter deadline.

    All setup/linearizations are inside the call. Deadlines are cooperative,
    checked around indivisible BLAS operations; overruns are explicit. Optional
    ``verify_callback(V)`` returns a boolean and is only called after a small
    objective trigger. The caller must still own the acceptance record.
    No optimizer ``success`` flag is interpreted as physical correctness.
    An objective's cooperative ``TimeoutError`` returns the best completed
    candidate. Aborted objective calls do not count as evaluations, and an
    interrupted LM step does not count as a completed iteration.
    """
    started=time.perf_counter()
    if not np.isfinite(deadline) or max_iterations<0 or tolerance<=0:
        raise ValueError("finite absolute deadline and valid controls required")
    initial=np.asarray(initial)
    if initial.ndim!=2 or not np.isfinite(initial).all() or initial.shape[0]<initial.shape[1]:
        raise ValueError("finite D by K encoder with D>=K required")
    d,k=initial.shape
    estimate=objective.memory_estimate(d,k)
    if estimate["objective_bytes"]>memory_bytes:
        raise MemoryError("first-order workspace exceeds resource allocation")
    if time.perf_counter()>=deadline:
        return dict(encoder=initial,loss=None,termination="deadline_before_setup",iterations=0,evaluations=0,
                    linear_solves=0,accepted_steps=0,rejected_steps=0,seconds=time.perf_counter()-started,
                    deadline_overrun_seconds=max(0.,time.perf_counter()-deadline),memory_estimate=estimate,
                    history=[],decisions=[],acceptance="candidate_only; independent verification required")
    v=polar(np.asarray(initial,complex))
    try:
        value, gradient=objective.loss_gradient(v)
    except TimeoutError:
        return dict(encoder=v,loss=None,termination="objective_deadline_initial",
                    iterations=0,evaluations=0,linear_solves=0,
                    accepted_steps=0,rejected_steps=0,seconds=time.perf_counter()-started,
                    deadline_overrun_seconds=max(0.,time.perf_counter()-deadline),
                    memory_estimate=estimate,history=[],decisions=[],
                    objective_timeout_stage="initial",
                    optimizer_state="not_serialized; another call restarts from returned encoder",
                    acceptance="candidate_only; independent original-pair verification required")
    best,best_value=v.copy(),value
    evaluations,iterations,linear_solves=1,0,0
    history=[]
    decisions=[]
    termination="iteration_limit"
    objective_timeout_stage=None
    target_loss=(tolerance/(10*np.sqrt(k)*max(1.,objective.acceptance_scale)))**2
    lm_allowed=adaptive and estimate["lm_bytes"]<=memory_bytes and d>k
    decisions.append(dict(feature=dict(lm_bytes=estimate["lm_bytes"],memory_bytes=int(memory_bytes),adaptive=bool(adaptive)),
                          rule="dense LM workspace fits and horizontal variables exist",action="eligible" if lm_allowed else "first_order_only"))
    lbfgs_reason="iteration_cap"
    callback_values=[]
    last_x=None
    # Reserve iterations as well as wall time for the eligible second stage.
    # Otherwise short work budgets would silently become first-order-only.
    first_cap=min(max(1,int(max_iterations)//2),80) if lm_allowed and max_iterations else int(max_iterations)
    first_deadline=started+.50*max(0.,deadline-started) if lm_allowed else deadline

    def unpack(x):
        half=d*k
        return (x[:half]+1j*x[half:]).reshape(d,k)

    def pack(x):
        return np.concatenate((x.real.ravel(),x.imag.ravel()))

    def fn(x):
        nonlocal best,best_value,evaluations,last_x,lbfgs_reason
        if time.perf_counter()>=min(deadline,first_deadline):
            lbfgs_reason="stage_deadline"
            raise _StageStop
        q,r=np.linalg.qr(unpack(x),mode="reduced")
        loss,g=objective.loss_gradient(q)
        evaluations+=1
        last_x=x.copy()
        if loss<best_value:
            best,best_value=q.copy(),loss
        g-=q@(q.conj().T@g)
        g=solve_triangular(r,g.conj().T,lower=False,check_finite=False).conj().T
        return loss,pack(g)

    def callback(x):
        nonlocal iterations,lbfgs_reason
        iterations+=1
        callback_values.append(best_value)
        if len(callback_values)<=3 or iterations%10==0:
            history.append(dict(stage="first_order",iteration=iterations,loss=best_value,elapsed=time.perf_counter()-started))
        if best_value<=target_loss:
            lbfgs_reason="residual_trigger"
            raise _StageStop
        if lm_allowed and iterations>=8 and best_value<1e-6:
            lbfgs_reason="small_residual"
            raise _StageStop
        if lm_allowed and len(callback_values)>=12:
            earlier=callback_values[-12]
            if earlier-best_value<1e-3*max(earlier,1e-30):
                lbfgs_reason="measured_stagnation"
                raise _StageStop

    if best_value>target_loss and time.perf_counter()<deadline and first_cap:
        try:
            outcome=minimize(fn,pack(v),jac=True,method="L-BFGS-B",callback=callback,
                             options=dict(maxiter=first_cap,maxls=30,ftol=1e-15,gtol=1e-12,maxcor=10))
            lbfgs_reason="optimizer_stopped: "+str(outcome.message)
        except _StageStop:
            pass
        except TimeoutError:
            lbfgs_reason="objective_deadline"
            objective_timeout_stage="first_order"
    decisions.append(dict(feature=dict(first_order_stop=lbfgs_reason,loss=best_value,iterations=iterations),
                          rule="small residual, stagnation, or first-order stage allocation; LM eligible by memory",action=("return_on_objective_deadline" if objective_timeout_stage else
                              "gauss_newton" if lm_allowed else "return_first_order_candidate")))
    v,value=best.copy(),best_value
    accepted,rejected=0,0
    damping=None
    radius=np.sqrt(k)
    if objective_timeout_stage:
        termination="objective_deadline_first_order"
    elif best_value<=target_loss:
        termination="objective_trigger_requires_verification"
    elif time.perf_counter()>=deadline:
        termination="deadline"
    elif lm_allowed:
        for _ in range(max(0,int(max_iterations)-iterations)):
            if time.perf_counter()>=deadline:
                termination="deadline"
                break
            if best_value<=target_loss:
                termination="objective_trigger_requires_verification"
                break
            if verify_callback is not None and best_value<1e-16:
                try:
                    callback_passed=verify_callback(best)
                except TimeoutError:
                    objective_timeout_stage="verification_callback"
                    termination="objective_deadline_verification_callback"
                    break
                if callback_passed:
                    termination="independent_callback_passed"
                    break
            try:
                r,j,complement=objective.residual_jacobian(v)
            except TimeoutError:
                objective_timeout_stage="jacobian"
                termination="objective_deadline_jacobian"
                break
            iterations+=1
            evaluations+=1
            value=float(r@r)
            if time.perf_counter()>=deadline:
                termination="deadline_after_linearization"
                break
            if not j.size:
                termination="no_horizontal_variables"
                break
            g=j.T@r
            gnorm=float(np.linalg.norm(g))
            scale=max(float(np.sum(j*j)/j.shape[1]),1e-15)
            if damping is None:
                damping=max(1e-3*scale,1e-16)
            history.append(dict(stage="gauss_newton",iteration=iterations,loss=value,
                                gradient_norm=gnorm,damping=damping,elapsed=time.perf_counter()-started))
            if gnorm<=1e-15*max(1.,np.sqrt(value)):
                termination="stationary_candidate"
                break
            primal=j.shape[1]<=j.shape[0]
            gram=j.T@j if primal else j@j.T
            identity=np.eye(len(gram))
            moved=False
            for _ in range(8):
                if time.perf_counter()>=deadline:
                    break
                try:
                    fact=cho_factor(gram+damping*identity,lower=True,check_finite=False)
                    delta=-cho_solve(fact,g,check_finite=False) if primal else -j.T@cho_solve(fact,r,check_finite=False)
                    linear_solves+=1
                except np.linalg.LinAlgError:
                    damping*=10
                    rejected+=1
                    continue
                norm=float(np.linalg.norm(delta))
                if not np.isfinite(norm):
                    damping*=10
                    rejected+=1
                    continue
                if norm>radius:
                    delta*=radius/norm
                model=r+j@delta
                predicted=value-float(model@model)
                if predicted<=0:
                    damping*=10
                    rejected+=1
                    continue
                size=(d-k)*k
                w=(delta[:size]+1j*delta[size:]).reshape(d-k,k)
                trial=polar(v+complement@w)
                try:
                    residual=objective.residual(trial)
                except TimeoutError:
                    objective_timeout_stage="trial_residual"
                    termination="objective_deadline_trial_residual"
                    # The Jacobian and any completed linear solves remain
                    # charged, but this interrupted outer step was unfinished.
                    iterations-=1
                    break
                trial_value=float(residual@residual)
                evaluations+=1
                ratio=(value-trial_value)/predicted
                if np.isfinite(trial_value) and ratio>1e-4:
                    v,value=trial,trial_value
                    accepted+=1
                    moved=True
                    if value<best_value:
                        best,best_value=v.copy(),value
                    if ratio>.75:
                        damping=max(damping*.25,1e-16*scale)
                        radius=min(radius*1.4,3*np.sqrt(k))
                    elif ratio<.25:
                        damping*=4
                        radius*=.7
                    break
                damping*=10
                radius=max(radius*.7,1e-10)
                rejected+=1
            if objective_timeout_stage:
                break
            if not moved:
                termination="deadline" if time.perf_counter()>=deadline else "local_model_stalled"
                break
    else:
        termination="first_order_stopped_requires_verification"
    elapsed=time.perf_counter()-started
    return dict(encoder=best,loss=float(best_value),termination=termination,
                iterations=iterations,evaluations=evaluations,linear_solves=linear_solves,
                accepted_steps=accepted,rejected_steps=rejected,seconds=elapsed,
                deadline_overrun_seconds=max(0.,time.perf_counter()-deadline),
                memory_estimate=estimate,history=history,decisions=decisions,
                objective_timeout_stage=objective_timeout_stage,
                optimizer_state="not_serialized; another call restarts from returned encoder",
                acceptance="candidate_only; independent original-pair verification required")
