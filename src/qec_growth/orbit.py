"""Small-register site-permutation and product-Clifford proposals."""
from collections import deque
from dataclasses import replace
from functools import lru_cache
from itertools import combinations
from time import perf_counter

import numpy as np
from qec_growth.unified_operators import (AdjointOperator, DiagonalOperator, IdentityOperator,
    PauliOperator, ScaledOperator, TensorOperator, UnsupportedRepresentation)
from qec_growth.unified_types import DenseEncoder, ErrorModel, ErrorSet, ExtensionResult, Tolerances, pad_encoder
from qec_growth.unified_verify import verify_encoder


@lru_cache(maxsize=1)
def _cliffords():
    """The 24 projective single-qubit Clifford gates, with I,H,S first."""
    identity=np.eye(2,dtype=complex)
    h=np.array([[1,1],[1,-1]],complex)/np.sqrt(2)
    s=np.diag([1,1j])
    known,queue,found=set(),deque([identity]),[]
    while queue:
        u=queue.popleft()
        pivot=u.ravel()[np.flatnonzero(np.abs(u.ravel())>.1)[0]]
        aligned=u * (pivot.conjugate()/abs(pivot))
        key=tuple(np.round(aligned.real,9).ravel())+tuple(np.round(aligned.imag,9).ravel())
        if key not in known:
            known.add(key); found.append(u)
            queue.extend((h@u,s@u))
    if len(found)!=24:
        raise ArithmeticError("Incorrect single-qubit group size")
    return tuple(found)


def _variants(base, n, seed, end):
    rng=np.random.default_rng(np.random.SeedSequence([int(seed),n,18474]))
    original=pad_encoder(base,n-base.n,base.convention)
    templates=[("input", original)]
    if base.K==2 and n>=5:
        # These fixed standard generators encode one logical qubit; no target
        # parameters, target witness, or benchmark identifiers are used.
        from qec_growth.hook_models import known_seed
        five=known_seed("five")[0]
        standard=pad_encoder(five,n-5,base.convention)
        if not np.array_equal(standard,original):
            templates.append(("perfect_five",standard))
    identity=tuple(range(n))
    zeros=(0,)*n
    gates=_cliffords()
    def make(entry, perm, local):
        name,v=entry
        a=v.reshape((2,)*n+(base.K,)).transpose(tuple(perm)+(n,))
        for q,g in enumerate(local):
            if g:
                a=np.moveaxis(np.tensordot(gates[g],a,axes=([1],[q])),0,q)
        return np.ascontiguousarray(a.reshape(-1,base.K)), dict(template=name,
            output_axes_from_input=list(perm), product_cliffords=list(local))
    for entry in templates:
        yield make(entry,identity,zeros)
    # Interleave deterministic neighbors and randomized joint changes early.
    swapped=[]
    for i,j in combinations(identity,2):
        p=list(identity); p[i],p[j]=p[j],p[i]
        swapped.append(tuple(p))
    single=[]
    for g in (1,2):
        for i in identity:
            local=list(zeros); local[i]=g; single.append(tuple(local))
    for i in range(512):
        if perf_counter()>=end:
            return
        if i<len(swapped):
            for entry in templates:
                yield make(entry,swapped[i],zeros)
        if i<len(single):
            for entry in templates:
                yield make(entry,identity,single[i])
        for entry in templates:
            p=tuple(int(j) for j in rng.permutation(n))
            local=tuple(int(g) for g in rng.integers(0,24,size=n))
            yield make(entry,p,local)


def _literal(op):
    if isinstance(op,IdentityOperator):
        return 0,0,1.
    if isinstance(op,PauliOperator):
        return op.x,op.z,op.coefficient
    if isinstance(op,TensorOperator):
        a,b=_literal(op.left),_literal(op.right)
        if a is not None and b is not None:
            return (a[0]<<op.right.n)|b[0],(a[1]<<op.right.n)|b[1],a[2]*b[2]
    if isinstance(op,(AdjointOperator,ScaledOperator)):
        a=_literal(op.operator)
        if a is not None:
            c=a[2].conjugate() if isinstance(op,AdjointOperator) else a[2]*op.coefficient
            return a[0],a[1],c
    return None


def _action(op):
    literal=_literal(op)
    if literal is not None:
        x,z,c=literal
        if x==z==0:
            return (lambda v:v) if c==1 else (lambda v:c*v)
        src=np.arange(op.dimension)^x
        signs=np.array([1-2*((int(b)&z).bit_count()%2) for b in src])
        factor=(c*(1j**((x&z).bit_count()))*signs)[:,None]
        return lambda v:factor*v[src]
    if isinstance(op,DiagonalOperator):
        return lambda v:op.diagonal[:,None]*v
    return op.apply


class _Screen:
    """Recent violated original pairs are sufficient rejection witnesses."""
    def __init__(self, ops, k, tolerance, memory, end):
        self.ops=[]
        for op in ops:
            if perf_counter()>=end:
                raise TimeoutError
            self.ops.append(_action(op.normalized(memory_bytes=memory)))
        self.k=k
        self.eye=np.eye(k)
        self.threshold2=k*(1.1*tolerance.kl)**2
        self.witnesses=deque(maxlen=8)

    def plausible(self, v):
        cache={}
        def image(i):
            if i not in cache:
                cache[i]=self.ops[i](v)
            return cache[i]
        for i,j in self.witnesses:
            block=image(i).conj().T@image(j)
            defect=block-np.trace(block)/self.k*self.eye
            if np.vdot(defect,defect).real>self.threshold2:
                return False
        m=len(self.ops)
        all_images=np.concatenate([image(i) for i in range(m)],axis=1)
        grams=(all_images.conj().T@all_images).reshape(m,self.k,m,self.k).swapaxes(1,2)
        defects=grams-np.trace(grams,axis1=-2,axis2=-1)[...,None,None]*self.eye/self.k
        norms2=np.sum(np.abs(defects)**2,axis=(-1,-2))
        i,j=np.unravel_index(np.argmax(norms2),norms2.shape)
        if norms2[i,j]>self.threshold2:
            self.witnesses.appendleft((int(i),int(j)))
            return False
        return True


def orbit(inputs, budget, seed, tolerance=None):
    """Propose at ascending sizes, then delegate unused budget to fast_fallback.

    The search cap is min(2 seconds, 20% of the original wall allowance).
    """
    start=perf_counter(); end=start+budget.wall_seconds
    probe_end=start+min(2.,.20*budget.wall_seconds)
    base,old,new,growth=inputs
    tolerance=Tolerances() if tolerance is None else tolerance
    outcomes=[]
    def delegate():
        remaining=replace(budget,wall_seconds=max(0.,end-perf_counter()))
        from .relocation import relocate
        r=relocate(base,old,new,growth=growth,budget=remaining,rng_seed=seed,tolerance=tolerance)
        elapsed=perf_counter()-start
        r.size_outcomes=outcomes+r.size_outcomes
        r.accounting.update(wall_seconds=elapsed,wall_limit_seconds=budget.wall_seconds,
                            orbit_probes=sum(row["orbit_proposals"] for row in outcomes))
        if r.success and elapsed>budget.wall_seconds:
            r.status,r.encoder,r.verification,r.n="unresolved_budget",None,None,None
            r.minimum_size_claim.update(smallest_verified_n=None, global_minimum_certified=False)
            r.message="Probe and fallback exceeded the shared wall allowance."
        return r
    if (not isinstance(base,DenseEncoder) or not isinstance(old,ErrorSet)
            or not isinstance(new,(ErrorSet,ErrorModel)) or not isinstance(tolerance,Tolerances)
            or not isinstance(seed,(int,np.integer)) or seed<0 or not 2<=base.K<=8
            or not len(old) or base.n+min(growth.added_counts)>9 or old.dimension!=base.dimension
            or any(x.convention!=growth.convention for x in (base,old,new))):
        return delegate()
    domain=growth.added_counts
    if isinstance(new,ErrorModel) and new.allowed_added is not None and not set(domain)<=set(new.allowed_added):
        return delegate()
    if isinstance(new,ErrorSet) and new.dimension is not None and any(new.dimension!=1<<(base.n+m) for m in domain):
        return delegate()
    seen_fingerprints={}
    try:
        old_check=verify_encoder(base,old,old_count=len(old),tolerance=tolerance,
                                 memory_bytes=budget.memory_bytes,deadline=probe_end)
        if not old_check["success"]:
            return delegate()
        eligible=[m for m in domain if base.n+m<=9]
        for i,added in enumerate(eligible):
            now=perf_counter()
            if now>=probe_end:
                break
            cutoff=now+(probe_end-now)/(len(eligible)-i)
            n=base.n+added
            row=dict(n=n,added=added,stage="orbit",status="unresolved_budget",orbit_proposals=0)
            outcomes.append(row)
            additions=new.at_size(base.n,added) if isinstance(new,ErrorModel) else new
            if isinstance(new,ErrorModel):
                key=additions.fingerprint()
                if new.at_size(base.n,added).fingerprint()!=key:
                    return ExtensionResult(status="invalid_input",K=base.K,message="Physical additions changed at same size.")
                seen_fingerprints[added]=key
            union=ErrorSet(tuple(old.lifted(added))+tuple(additions),convention=growth.convention)
            from .portfolio_router import structural_features
            features = structural_features(union)
            if features["explicit_diagonal_union"] and features["explicit_diagonal_or_sparse"]:
                row.update(reason="explicit diagonal constraints routed to coordinate-sector search",
                           routing_features=features)
                continue
            m,k,d=len(union),base.K,1<<n
            reserve=base.storage_bytes+8*union.storage_bytes+16*(12*d*m*k+10*(m*k)**2+8*d*k)
            if m>64 or reserve>=budget.memory_bytes:
                continue
            try:
                screen=_Screen(union,k,tolerance,budget.memory_bytes-reserve,cutoff)
                for v,recipe in _variants(base,n,seed,cutoff):
                    if perf_counter()>=cutoff:
                        break
                    row["orbit_proposals"]+=1
                    if not screen.plausible(v) or perf_counter()>=cutoff:
                        continue
                    check=verify_encoder(v,union,old_count=len(old),tolerance=tolerance,
                        memory_bytes=budget.memory_bytes-base.storage_bytes,deadline=cutoff,reject_early=True)
                    if check["complete"] and check["success"] and perf_counter()<cutoff:
                        row.update(status="verified_numerical",recipe=recipe)
                        return ExtensionResult(status="verified_numerical",encoder=DenseEncoder(v,base.convention),
                            n=n,K=k,verification=check,size_outcomes=outcomes,policy_version="archive-orbit-v1",
                            minimum_size_claim={"smallest_verified_n":n,"global_minimum_certified":False,
                                "unresolved_smaller_sizes":[base.n+a for a in domain if a<added]},
                            accounting={"wall_seconds":perf_counter()-start,"iterations":0,"refinement_attempts":0,
                                "selected_stage":"orbit","old_code_verification":old_check,
                                "orbit_probes":sum(r["orbit_proposals"] for r in outcomes)})
            except (TimeoutError,MemoryError,UnsupportedRepresentation,NotImplementedError):
                continue
    except (ValueError,TypeError,MemoryError,UnsupportedRepresentation,NotImplementedError):
        return delegate()
    if isinstance(new,ErrorModel) and seen_fingerprints:
        original=new
        def consistent(n0,m):
            result=original.at_size(n0,m)
            if m in seen_fingerprints and result.fingerprint()!=seen_fingerprints[m]:
                raise ValueError("Physical error model changed between probe and fallback")
            return result
        new=ErrorModel(consistent,{"physical_errors":"caller supplied"},original.allowed_added,original.convention)
        inputs=(base,old,new,growth)
    return delegate()
