"""Bounded input-derived proposals; none can certify a code by themselves.

These generators see mathematical operators and encoders, never family labels,
catalog IDs, saved successful patches, or final-target encoder fixtures.
"""
from __future__ import annotations

import time
import numpy as np
from .unified_refine import haar, polar


def _logical_pool(k, cap=32):
    yield np.eye(k,dtype=complex), {"logical_kind":"identity","index":0}
    emitted=1
    for j in range(k):
        if emitted>=cap:
            return
        reflection=np.eye(k,dtype=complex)
        reflection[j,j]=-1
        yield reflection,{"logical_kind":"coordinate_reflection","index":j}
        emitted+=1
    shift=np.roll(np.eye(k,dtype=complex),1,axis=0)
    for a in range(k):
        for b in range(k):
            if (a,b)==(0,0):
                continue
            if emitted>=cap:
                return
            logical=np.linalg.matrix_power(shift,a)@np.diag(np.exp(2j*np.pi*b*np.arange(k)/k))
            yield logical,{"logical_kind":"weyl","shift":a,"phase_power":b}
            emitted+=1


def branch_candidates(old_encoder, old_errors, added, *, deadline,
                      max_candidates=128, memory_bytes=2**30):
    """Two orthogonal appended-flag branches, from actual old-error images.

    The caller establishes old-code validity and right-appended placement.
    The last appended qubit is the branch flag; other appended bits are zero.
    Added-register noise is NOT assumed absent: complete union verification is
    mandatory outside this proposal. Finite logical pool is basis dependent.
    """
    from .unified_operators import as_operator
    v=np.asarray(old_encoder,complex)
    if added<1 or max_candidates<1 or time.perf_counter()>=deadline:
        return
    if v.ndim!=2:
        raise ValueError("old encoder must be a matrix")
    d,k=v.shape
    anc=2**int(added)
    if 16*(4*d*anc*k+6*k*k)>memory_bytes:
        return
    source=getattr(old_errors,"operators",old_errors)
    emitted=0
    image_cache=[]
    for image_index,error in enumerate(source):
        if image_index>=8 or time.perf_counter()>=deadline:
            break
        op=as_operator(error)
        if op.dimension!=d:
            raise ValueError("old error action must match old register")
        w=op.normalized(memory_bytes=memory_bytes).apply(v)
        scale=float(np.vdot(w,w).real/k)
        if scale==0:
            continue
        w=w/np.sqrt(scale)
        if np.linalg.norm(w.conj().T@w-np.eye(k),ord=2)>1e-8:
            continue
        # Removing duplicate candidate images changes only proposal workload,
        # never the authoritative list or residual weighting.
        duplicate=False
        for previous in image_cache:
            overlap=np.vdot(previous,w)/k
            if abs(overlap)>1-1e-12 and np.linalg.norm(w-overlap*previous)<1e-10:
                duplicate=True
                break
        if duplicate:
            continue
        image_cache.append(w)
        for logical,description in _logical_pool(k):
            for phase in (1.,1j):
                if emitted>=max_candidates or time.perf_counter()>=deadline:
                    return
                grown=np.zeros((d,anc,k),complex)
                grown[:,0,:]=v/np.sqrt(2)
                grown[:,1,:]=(phase*w@logical)/np.sqrt(2)
                emitted+=1
                yield grown.reshape(d*anc,k),dict(kind="coherent_flag",old_error_index=image_index,
                                                  flag="last_appended_bit",other_appended_bits=0,
                                                  phase="i" if phase==1j else "1",**description)


def spectral_candidates(errors, K, *, rng, deadline, memory_bytes=2**30,
                        max_candidates=4):
    """Generic degenerate spectral-block proposals from normalized errors.

    Affordable normal operators are diagonalized and degeneracies are probed.
    Numerical clusters are only search restrictions, never exact symmetry
    claims. The yielded ambient encoder is refined on complete physical error
    images, retaining leakage. No excitation sector is selected by a label.
    """
    from .unified_operators import as_operator
    source=getattr(errors,"operators",errors)
    emitted=0
    for error_index,error in enumerate(source):
        if emitted>=max_candidates or error_index>=4 or time.perf_counter()>=deadline:
            return
        op=as_operator(error)
        d=op.dimension
        if 16*(10*d*d+6*d*K)>memory_bytes or d>512:
            continue
        # Calling block actions on I works for every supported representation;
        # the affordability test precedes both I and operator materialization.
        matrix=op.normalized(memory_bytes=memory_bytes).apply(np.eye(d,dtype=complex))
        normal_defect=np.linalg.norm(matrix.conj().T@matrix-matrix@matrix.conj().T,ord="fro")
        if normal_defect>1e-10*max(1.,np.linalg.norm(matrix,ord="fro")**2):
            continue
        # A generic Hermitian combination resolves simultaneous real/imaginary
        # eigenblocks of a normal operator without nonorthogonal eigensolvers.
        hermitian=(matrix+matrix.conj().T)/2
        hermitian+=np.sqrt(2)*(matrix-matrix.conj().T)/(2j)
        eigenvalues,basis=np.linalg.eigh(hermitian)
        gaps=np.flatnonzero(np.diff(eigenvalues)>1e-10*max(1.,np.max(np.abs(eigenvalues),initial=0.)))+1
        groups=np.split(np.arange(d),gaps)
        eligible=[indices for indices in groups if K<=len(indices)<d]
        eligible.sort(key=lambda indices:(len(indices),float(eigenvalues[indices[0]])))
        for indices in eligible:
            if emitted>=max_candidates or time.perf_counter()>=deadline:
                return
            embedding=basis[:,indices]
            candidate=embedding@haar(len(indices),K,rng)
            emitted+=1
            yield candidate,dict(kind="spectral_block",error_index=error_index,
                                 block_dimension=len(indices),normality_defect=float(normal_defect),
                                 eigenvalue_probe=float(eigenvalues[indices[0]]),
                                 cluster_tolerance=1e-10,scope="numerical proposal only; full ambient refinement")
