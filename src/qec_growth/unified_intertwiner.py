"""Bounded, hypothesis-checked two-branch intertwiner proposals.

No stabilizer description, syndrome table, target label or saved solution is
used. Physical Pauli images of the supplied old encoder are probed in a fixed
weight order. Every accepted proposal must still pass the common independent
physical-union verifier. Numerical hypothesis checks are not certificates.
"""
from __future__ import annotations

import itertools
import time
import numpy as np

from .unified_operators import (Operator, DenseOperator, DiagonalOperator,
    IdentityOperator, PauliOperator, SumOperator, as_operator, guard_memory,
    ResourceLimit, UnsupportedRepresentation)
from .unified_types import DenseEncoder


def _tl(a):
    return a - np.trace(a) * np.eye(a.shape[0]) / a.shape[0]


def _norm(a):
    return float(np.linalg.norm(a, ord=2))


def _pauli(n, x, z):
    return PauliOperator("".join("IXZY"[((x >> q) & 1) + 2*((z >> q) & 1)]
                                 for q in reversed(range(n))))


def _source(errors):
    return tuple(as_operator(e) for e in getattr(errors, "operators", errors))


def _split_flag(op, n0, convention, memory_bytes):
    """Recognize an exact data operator or one flag Pauli; never truncate.

    In MSB-register convention the appended flag is the least significant
    physical bit; in LSB-register convention it is the highest physical bit.
    Returned data operators have the exact same action on the original data.
    """
    if op.dimension != 2 << n0:
        raise ValueError("additional error has wrong enlarged dimension")
    flag = 1 if convention == "msb" else 1 << n0
    terms = op.to_pauli_terms()
    if terms is not None:
        if all(not ((x | z) & flag) for x, z in terms):
            reduced = []
            for (x, z), coefficient in terms.items():
                if convention == "msb":
                    x, z = x >> 1, z >> 1
                reduced.append((coefficient, _pauli(n0, x, z)))
            if not reduced:
                reduced = [(0.0, IdentityOperator(n0))]
            return "data", SumOperator(reduced)
        if len(terms) == 1:
            (x, z), coefficient = next(iter(terms.items()))
            if not ((x | z) & ~flag) and coefficient != 0:
                return "flag", "IXZY"[bool(x) + 2*bool(z)]
        return "unsupported", "an error acts jointly on data and flag"
    if isinstance(op, DiagonalOperator):
        # Materializing an entire diagonal as a matrix would be unnecessary.
        diagonal = op.diagonal
        a, b = (diagonal[::2], diagonal[1::2]) if convention == "msb" else np.split(diagonal, 2)
        if np.array_equal(a, b):
            return "data", DiagonalOperator(a, symbolic={"exact_flag_factor":op.specification()})
        if np.all(a == a[0]) and np.array_equal(b, -a) and a[0] != 0:
            return "flag", "Z"
        return "unsupported", "diagonal flag dependence is not a single flag Pauli"
    # Dense/reference fallback is guarded before identity/materialization.
    d = 1 << n0
    guard_memory(8 * 16 * (2*d)**2 + op.storage_bytes, memory_bytes,
                 "exact data/flag factor recognition")
    matrix = op.materialize(memory_bytes)
    if convention == "msb":
        blocks = [matrix[a::2,b::2] for a,b in ((0,0),(0,1),(1,0),(1,1))]
    else:
        blocks = [matrix[a*d:(a+1)*d,b*d:(b+1)*d] for a,b in ((0,0),(0,1),(1,0),(1,1))]
    a,b,c,e = blocks
    if not np.any(b) and not np.any(c) and np.array_equal(a,e):
        return "data", DenseOperator(a)
    eye = np.eye(d,dtype=complex)
    values = [block[0,0] for block in blocks]
    if all(np.array_equal(block, value*eye) for block,value in zip(blocks,values)):
        aa,bb,cc,dd = values
        if aa == dd == 0 and bb == cc and bb != 0:
            return "flag", "X"
        if aa == dd == 0 and bb == -cc and bb != 0:
            return "flag", "Y"
        if bb == cc == 0 and aa == -dd and aa != 0:
            return "flag", "Z"
    return "unsupported", "error has no exact data-identity or flag-Pauli factorization"


def _pauli_probes(n, limit):
    """Fixed cost order, generated lazily instead of enumerating 4**n."""
    emitted = 0
    for weight in range(1,n+1):
        for sites in itertools.combinations(range(n),weight):
            for axes in itertools.product((1,2,3),repeat=weight):
                if emitted >= limit:
                    return
                x = sum(1 << q for q,a in zip(sites,axes) if a in (1,3))
                z = sum(1 << q for q,a in zip(sites,axes) if a in (2,3))
                emitted += 1
                yield x,z,weight


def solve_intertwiner(aa, bb, *, rng, deadline, memory_bytes,
                      max_nullspace_draws=16, tolerance=1e-10):
    """Solve B_j S + S A_j=0 AND adjoints, then extract nonsingular polar.

    Both relation sets imply S* S commutes with every A_j; therefore the
    unitary polar factor obeys the same equations. We verify this numerically
    after extraction rather than assuming a nullspace threshold was exact.
    """
    if len(aa) != len(bb) or not aa:
        raise ValueError("nonempty paired logical matrix lists are required")
    k=aa[0].shape[0]
    if any(a.shape != (k,k) or b.shape != (k,k) for a,b in zip(aa,bb)):
        raise ValueError("logical equation dimensions differ")
    effective=[(a,b) for a,b in zip(aa,bb) if max(_norm(a),_norm(b)) > tolerance]
    report={"equations":len(aa),"numerically_nonzero_equations":len(effective),
            "adjoint_equations_included":True,"hypothesis_tolerance":tolerance}
    if not effective:
        report.update(status="solved",nullity=k*k,intertwiner_defect=0.0,
                      adjoint_intertwiner_defect=0.0,smallest_polar_input_singular=1.0)
        return np.eye(k,dtype=complex),report
    count=2*len(effective)*k*k
    estimate=16*(8*count*k*k+12*k**4)
    report["estimated_peak_system_bytes"]=estimate
    if estimate>memory_bytes:
        return None,{**report,"status":"resource_limit"}
    if time.perf_counter()>=deadline:
        return None,{**report,"status":"deadline"}
    eye=np.eye(k)
    blocks=[]
    for a,b in effective:
        # vec_F(B S + S A) = (I tensor B + A.T tensor I) vec_F(S).
        blocks.append(np.kron(eye,b)+np.kron(a.T,eye))
        blocks.append(np.kron(eye,b.conj().T)+np.kron(a.conj(),eye))
    system=np.vstack(blocks)
    del blocks
    _, singular,vh=np.linalg.svd(system,full_matrices=False)
    cutoff=max(tolerance,tolerance*float(singular[0]))
    nullspace=vh.conj().T[:,singular<=cutoff]
    report.update(nullity=nullspace.shape[1],rank_threshold=cutoff,
                  smallest_system_singular=float(singular[-1]),largest_system_singular=float(singular[0]))
    if not nullspace.shape[1]:
        return None,{**report,"status":"no_intertwiner"}
    best=None
    for draw in range(max_nullspace_draws):
        if time.perf_counter()>=deadline:
            break
        if draw==0:
            # Deterministic first probe, followed by an independent random stream.
            coeff=nullspace.conj().T@np.eye(k).reshape(-1,order="F")
        else:
            coeff=rng.normal(size=nullspace.shape[1])+1j*rng.normal(size=nullspace.shape[1])
        s=(nullspace@coeff).reshape(k,k,order="F")
        u,ss,vh_small=np.linalg.svd(s,full_matrices=False)
        if ss[0]==0 or ss[-1] <= max(1e-12,1e-8*ss[0]):
            continue
        r=u@vh_small
        defect=max(_norm(b@r+r@a) for a,b in zip(aa,bb))
        adjoint=max(_norm(b.conj().T@r+r@a.conj().T) for a,b in zip(aa,bb))
        if max(defect,adjoint)>10*tolerance:
            continue
        quality=float(ss[-1]/ss[0])
        record={"status":"solved","nullspace_draw":draw,
                "intertwiner_defect":defect,"adjoint_intertwiner_defect":adjoint,
                "smallest_polar_input_singular":float(ss[-1]),
                "polar_input_condition":1/quality,"unitarity_defect":_norm(r.conj().T@r-eye)}
        if best is None or quality>best[0]:
            best=(quality,r,record)
        # A single checked well-conditioned solution suffices; do not optimize R.
        if quality>=1e-4:
            break
    if best is None:
        return None,{**report,"status":"no_nonsingular_verified_polar"}
    return best[1],{**report,**best[2]}


def propose_intertwiner(old_encoder, old_errors, new_errors, added, *,
                        convention="msb", deadline, memory_bytes=2**30, rng=None,
                        max_pauli_probes=256, max_branches=8, max_candidates=2,
                        max_nullspace_draws=16, hypothesis_tolerance=1e-10):
    """Return a bounded report with ``candidates=[(encoder, provenance), ...]``.

    Eligibility requires exactly one appended qubit, an unrestricted dense old
    encoder, and literal additional errors consisting of data-only operators
    and a complete supplied flag X/Y/Z set. Arbitrary data errors are allowed:
    every F_a*F_b enters the logical equations, so no target-unitarity shortcut
    or presumed stabilizer theorem is needed.
    """
    started=time.perf_counter()
    report={"status":"ineligible","reason":None,"candidates":[],"decisions":[],
            "accounting":{"pauli_probes":0,"unused_branches":0,"systems_solved":0}}
    def finish(reason,status=None):
        report["reason"]=reason
        if status is not None:
            report["status"]=status
        report["accounting"]["seconds"]=time.perf_counter()-started
        report["accounting"]["deadline_overrun_seconds"]=max(0.0,time.perf_counter()-deadline)
        return report
    if added!=1:
        return finish("constructor requires exactly one explicitly appended flag")
    if convention not in ("msb","lsb"):
        return finish("unsupported register convention")
    if isinstance(old_encoder,DenseEncoder):
        if old_encoder.convention!=convention:
            return finish("old encoder and flag embedding conventions disagree")
        v=old_encoder.matrix
    elif isinstance(old_encoder,np.ndarray):
        v=np.asarray(old_encoder,complex)
    else:
        return finish("bounded branch constructor requires a dense old encoder")
    if v.ndim!=2 or not np.isfinite(v).all():
        return finish("old encoder is not a finite matrix")
    d,k=v.shape
    n0=d.bit_length()-1
    if d!=1<<n0 or not 1<=k<=d:
        return finish("old encoder dimensions are invalid")
    tol=float(hypothesis_tolerance)
    if tol<=0 or max_pauli_probes<1 or max_branches<1 or max_candidates<1:
        return finish("nonpositive proposal limits")
    if time.perf_counter()>=deadline:
        return finish("proposal allocation exhausted","unresolved_budget")
    if 16*(4*d*k+8*k*k)>memory_bytes:
        return finish("old encoder/isometry workspace exceeds proposal memory limit","unresolved_resource")
    if _norm(v.conj().T@v-np.eye(k))>tol:
        return finish("old encoder is not an isometry at hypothesis tolerance")
    rng=np.random.default_rng(0) if rng is None else rng
    old=_source(old_errors)
    extra=_source(new_errors)
    if not old or any(e.dimension!=d for e in old):
        return finish("old error list is empty or inconsistent")
    try:
        data=list(old)
        axes=set()
        for e in extra:
            if time.perf_counter()>=deadline:
                return finish("factor recognition consumed proposal allocation","unresolved_budget")
            kind,value=_split_flag(e,n0,convention,memory_bytes)
            if kind=="data":
                data.append(value)
            elif kind=="flag":
                axes.add(value)
            else:
                return finish(value)
        if not {"X","Y","Z"}.issubset(axes):
            return finish("complete explicit flag XYZ noise was not supplied")
        storage=sum(e.storage_bytes for e in data)+sum(e.storage_bytes for e in extra)
        estimate=storage+16*(4*len(data)*d*k+max_branches*d*k+12*d*k+8*len(data)**2*k*k)
        guard_memory(estimate,memory_bytes,"intertwiner branch and error images")
        report["accounting"]["estimated_peak_base_bytes"]=estimate
        data=[e.normalized(memory_bytes=memory_bytes) for e in data]
        images=[e.apply(v) for e in data]
    except (ResourceLimit,MemoryError,UnsupportedRepresentation) as exc:
        return finish(str(exc),"unresolved_resource")
    report["decisions"].append({"feature":"one flag, exact data-only factorization and explicit XYZ",
                                 "action":"probe Pauli-image branches","data_error_count":len(data),
                                 "unitarity_assumption":"none; all data error-pair products are constrained"})
    aa=[_tl(a.conj().T@b) for a in images for b in images]
    old_defect=max((_norm(aa[i*len(data)+j]) for i in range(len(old)) for j in range(len(old))),default=0.)
    if old_defect>tol:
        return finish("supplied old encoder fails old-error correction at hypothesis tolerance")
    if max((_norm(_tl(v.conj().T@y)) for y in images),default=0)>tol:
        return finish("old branch does not scalarly detect every data error")
    previous=[]
    for x,z,weight in _pauli_probes(n0,max_pauli_probes):
        if time.perf_counter()>=deadline:
            break
        report["accounting"]["pauli_probes"]+=1
        w=_pauli(n0,x,z).apply(v)
        # Both orientations are needed when a supplied error is non-Hermitian.
        unused=max([_norm(v.conj().T@w)] + [_norm(y.conj().T@w) for y in images[:len(old)]])
        if unused>tol:
            continue
        old_wi=[e.apply(w) for e in data[:len(old)]]
        unused=max(unused,max((_norm(v.conj().T@y) for y in old_wi),default=0.))
        if unused>tol:
            continue
        if any(_norm(w-u@(u.conj().T@w))<=tol for u in previous):
            continue
        previous.append(w)
        report["accounting"]["unused_branches"]+=1
        branch={"x":x,"z":z,"weight":weight,"unused_overlap":unused}
        wi=old_wi+[e.apply(w) for e in data[len(old):]]
        cross=max(max(_norm(v.conj().T@y),_norm(w.conj().T@a)) for y,a in zip(wi,images))
        detect=max((_norm(_tl(w.conj().T@y)) for y in wi),default=0.)
        branch.update(full_data_cross_overlap=cross,branch_scalar_detection_defect=detect)
        if max(cross,detect)>tol:
            report["decisions"].append({"feature":branch,"action":"skip broken flag-cross hypotheses"})
        else:
            bb=[_tl(a.conj().T@b) for a in wi for b in wi]
            old_w=max((_norm(bb[i*len(data)+j]) for i in range(len(old)) for j in range(len(old))),default=0.)
            if old_w>tol:
                report["decisions"].append({"feature":branch,"action":"skip branch not correcting old errors","old_defect":old_w})
            else:
                r,linear=solve_intertwiner(aa,bb,rng=rng,deadline=deadline,
                    memory_bytes=max(0,memory_bytes-estimate),max_nullspace_draws=max_nullspace_draws,tolerance=tol)
                report["accounting"]["systems_solved"]+=1
                report["decisions"].append({"feature":branch,"action":"full-pair simultaneous intertwiner","linear":linear})
                if r is not None:
                    if convention=="lsb":
                        candidate=np.vstack((v,w@r))/np.sqrt(2)
                    else:
                        candidate=np.stack((v,w@r),axis=1).reshape(2*d,k)/np.sqrt(2)
                    metadata={"kind":"hypothesis_checked_intertwiner","branch":branch,"linear":linear,
                              "flag_placement":convention,"old_error_count":len(old),"data_error_count":len(data),
                              "data_ordered_pairs":len(data)**2,"all_data_pair_equations":True,
                              "acceptance":"proposal only; complete independent physical union verification required",
                              "proof_status":"numerical hypotheses, no exact certificate"}
                    report["candidates"].append((candidate,metadata))
                    if len(report["candidates"])>=max_candidates:
                        return finish("bounded full-pair proposal constructed","proposed")
        if len(previous)>=max_branches:
            break
    if report["candidates"]:
        return finish("bounded full-pair proposals constructed","proposed")
    return finish("no verified nonsingular intertwiner in bounded branch pool",
                  "unresolved_budget" if time.perf_counter()>=deadline else "no_proposal")
