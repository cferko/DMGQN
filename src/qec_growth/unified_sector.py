"""Generic coordinate sectors with exact leakage-preserving error actions.

A sector is a proposal/restriction, never a new physical error model. The
rectangular actions are E_a J, not J* E_a J. Their full output support is kept,
so (E_a J)* (E_b J) is the exact physical product compression, including
excitation-changing errors. Numerical refinement uses the common canonical
objective and engine. This module reads no family labels or endpoint fixtures.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import time
import numpy as np
from scipy import sparse

from .unified_operators import (
    Operator, DiagonalOperator, DenseOperator, SparseOperator, IdentityOperator,
    ScaledOperator, NormalizedOperator, TensorOperator, SumOperator,
    as_operator, guard_memory, UnsupportedRepresentation,
)
from .unified_types import Tolerances
from .unified_objective import CanonicalObjective, _phase_canonical_array
from .unified_verify import _raw_defect


@dataclass
class SectorEncoder:
    n: int
    indices: np.ndarray
    active_isometry: np.ndarray
    convention: str = "msb"

    def __post_init__(self):
        self.n = int(self.n)
        if self.n < 0 or self.n > 62 or self.convention not in ("msb", "lsb"):
            raise ValueError("invalid physical register or convention")
        idx = np.asarray(self.indices)
        if idx.ndim != 1 or not np.issubdtype(idx.dtype,np.integer):
            raise ValueError("sector indices must be an integer vector")
        if len(idx) == 0 or len(np.unique(idx)) != len(idx) or np.any(idx<0) or np.any(idx>=2**self.n):
            raise ValueError("sector indices must be distinct physical basis states")
        q = np.asarray(self.active_isometry,complex)
        if q.ndim != 2 or q.shape[0] != len(idx) or not 1<=q.shape[1]<=len(idx) or not np.isfinite(q).all():
            raise ValueError("sector isometry must have shape (sector_dimension,K)")
        self.indices = np.frombuffer(np.asarray(idx,np.int64).tobytes(),np.int64)
        self.active_isometry = np.frombuffer(q.tobytes(),complex).reshape(q.shape)

    @property
    def K(self): return self.active_isometry.shape[1]

    @property
    def dimension(self): return 1 << self.n

    @property
    def shape(self): return (self.dimension,self.K)

    @property
    def storage_bytes(self): return self.indices.nbytes+self.active_isometry.nbytes

    def materialize(self,memory_bytes=512*1024**2):
        guard_memory(self.storage_bytes+64*self.dimension*self.K,memory_bytes,
                     "sector encoder materialization")
        out=np.zeros(self.shape,complex);out[self.indices]=self.active_isometry
        return out

    def grown(self,added,convention=None):
        convention=self.convention if convention is None else convention
        if int(added)!=added or added<0 or convention not in ("msb","lsb"):
            raise ValueError("invalid growth embedding")
        indices=self.indices*(1<<int(added)) if convention=="msb" else self.indices
        return SectorEncoder(self.n+int(added),indices,self.active_isometry,convention)

    def serialize(self):
        return {"representation":"coordinate_sector_v1","n":self.n,"K":self.K,
                "convention":self.convention,"indices":self.indices.tolist(),
                "active_real":self.active_isometry.real.tolist(),
                "active_imag":self.active_isometry.imag.tolist(),
                "sector_dimension":len(self.indices),
                "full_dense_encoder_bytes_avoided":16*self.dimension*self.K}

    specification=serialize


def _ops(errors):
    return tuple(as_operator(e) for e in getattr(errors,"operators",errors))


def _check_deadline(deadline):
    if time.perf_counter()>=deadline:
        raise TimeoutError("sector operation deadline")


def _sector_preflight(sector_dimension,logical_dimension,errors,memory_bytes,count=None):
    """Reject impossible K-dependent work before sparse actions or Haar exist.

    The output support is not known yet. These are lower bounds on both
    implemented objective layouts, plus a conservative Haar/QR workspace.
    A second, complete guard uses the discovered physical output support.
    """
    s,k=int(sector_dimension),int(logical_dimension)
    if not 1<=k<=s:raise ValueError("invalid sector/logical dimensions")
    # count is the compressed number of restricted actions when the objective already exists.
    ops=_ops(errors);m=len(ops) if count is None else int(count);inputs=sum(op.storage_bytes for op in ops)
    cached_floor=inputs+16*(5*m*m*k*k+12*s*k)
    streaming_floor=inputs+16*(16*s*k+8*k*k+4*m*m*k*k)
    qr_workspace=16*(12*s*k+8*k*k)
    lower_bound=max(3*inputs+32*s,inputs+qr_workspace,
                    min(cached_floor,streaming_floor))
    guard_memory(lower_bound,memory_bytes,"sector K-aware preflight before actions/Haar")
    return {"lower_bound_bytes":int(lower_bound),"haar_qr_workspace_bytes":int(qr_workspace)}


def _diagonal(op, memory_bytes, deadline):
    """Return an exact diagonal if structural inspection establishes it."""
    _check_deadline(deadline)
    d=op.dimension
    guard_memory(64*d+op.storage_bytes,memory_bytes,"diagonal feature inspection")
    if isinstance(op,DiagonalOperator): return op.diagonal
    if isinstance(op,IdentityOperator): return np.ones(d,complex)
    if isinstance(op,ScaledOperator):
        value=_diagonal(op.operator,memory_bytes,deadline)
        return None if value is None else op.coefficient*value
    if isinstance(op,NormalizedOperator):
        value=_diagonal(op.operator,memory_bytes,deadline)
        return None if value is None else value/op.scale
    if isinstance(op,TensorOperator):
        a=_diagonal(op.left,memory_bytes,deadline)
        b=_diagonal(op.right,memory_bytes,deadline)
        return None if a is None or b is None else np.kron(a,b)
    if isinstance(op,SumOperator):
        out=np.zeros(d,complex)
        for term in op.terms:
            value=_diagonal(term,memory_bytes,deadline)
            if value is None:return None
            out+=value
        return out
    if isinstance(op,SparseOperator):
        guard_memory(3*op.storage_bytes+64*d,memory_bytes,"sparse diagonality inspection")
        a=op.matrix
        diagonal=a.diagonal()
        off=a-sparse.diags(diagonal,format="csr")
        return diagonal if not np.any(off.data!=0) else None
    if isinstance(op,DenseOperator):
        guard_memory(3*op.storage_bytes+32*d,memory_bytes,"dense diagonality inspection")
        a=op.matrix
        if np.count_nonzero(a)!=np.count_nonzero(np.diag(a)):
            return None
        return np.diag(a)
    terms=op.to_pauli_terms()
    if terms is None or any(x for x,z in terms):return None
    ids=np.arange(d,dtype=np.int64)
    out=np.zeros(d,complex)
    for (_,z),c in terms.items():
        _check_deadline(deadline)
        out+=c*np.fromiter(((-1)**((int(j)&int(z)).bit_count()) for j in ids),float,d)
    return out


def sector_capability(errors, *, memory_bytes=512*1024**2, deadline=None):
    """Cheap capability check; exact supported structure, never family labels."""
    ops=_ops(errors)
    if not ops:return {"eligible":False,"reason":"empty error list"}
    deadline=time.perf_counter()+.05 if deadline is None else deadline
    d=ops[0].dimension
    if any(op.dimension!=d for op in ops):raise ValueError("inconsistent dimensions")
    if 64*d>memory_bytes:
        return {"eligible":False,"reason":"diagonal feature array exceeds budget"}
    # Concrete diagonal and sparse storage are sufficient eligibility evidence;
    # actual nontrivial scalar blocks are checked during bounded discovery.
    if any(isinstance(e,(DiagonalOperator,SparseOperator)) for e in ops):
        return {"eligible":True,"reason":"explicit diagonal or sparse operator structure","dimension":d}
    for op in ops:
        if time.perf_counter()>=deadline:break
        terms=op.to_pauli_terms()
        if terms and all(x==0 for x,z in terms) and any(z for x,z in terms):
            return {"eligible":True,"reason":"exact diagonal Pauli expansion","dimension":d}
    return {"eligible":False,"reason":"no affordable explicit diagonal structure detected"}


def discover_sectors(errors,K,*,deadline,memory_bytes=512*1024**2,
                     max_candidates=4,charges=(),old_count=0,max_probes=None):
    """Discover scalar-action coordinate blocks, ranked by actual constraints.

    All physical error coefficients remain authoritative. Exact equal diagonal
    values define proposed blocks; scalarity scores use numerical diagnostics
    only and are never acceptance certificates. Large blocks scalar for many
    errors are prioritized. In projector lists this discovers charge sectors
    without an externally chosen excitation number or a half-filling rule.
    """
    started=time.perf_counter();ops=_ops(errors);charges=_ops(charges)
    if not ops:raise ValueError("nonempty physical error list required")
    d=ops[0].dimension
    if any(e.dimension!=d for e in ops+charges):raise ValueError("charge/error register mismatch")
    if K<1 or K>d:raise ValueError("invalid logical dimension")
    if max_candidates<=0:return [],{"seconds":0.,"reason":"sector proposals disabled"}
    guard_memory(96*d,memory_bytes,"sector discovery workspace")
    diagonals=[];candidates={};probed=0;notes=[];resident=0
    # New physical constraints first is a semantic old/new distinction, never
    # a family identifier. Every prospective block faces the entire union.
    order=list(range(old_count,len(ops)))+list(range(min(old_count,len(ops))))
    sources=[("error",i,ops[i]) for i in order]+[("charge",i,c) for i,c in enumerate(charges)]
    for kind,index,op in sources:
        # Probe every error by default. The deadline and the memory guard below bound the work,
        # so no fixed count can skip the one block that holds the code.
        if (max_probes is not None and probed>=max_probes) or time.perf_counter()>=deadline:break
        probed+=1
        try:
            diagonal=_diagonal(op,memory_bytes-resident,deadline)
        except (MemoryError,TimeoutError):
            notes.append({"source":kind,"index":index,"skipped":"probe resources"});continue
        if diagonal is None:continue
        scale=float(np.max(np.abs(diagonal),initial=0.))
        if scale==0:continue
        values=np.asarray(diagonal/scale)
        unique,inverse,counts=np.unique(values,return_inverse=True,return_counts=True)
        if len(unique)<=1:continue
        # Retain a bounded array inventory; this storage is included in probes.
        if resident+values.nbytes+96*d>memory_bytes:break
        diagonals.append(values);resident+=values.nbytes
        groups=np.flatnonzero((counts>=K)&(counts<d))
        # At most 32 groups per physical operator by broad search dimension.
        groups=sorted(groups,key=lambda a:(-int(counts[a]),float(unique[a].real),float(unique[a].imag)))[:32]
        for group in groups:
            indices=np.flatnonzero(inverse==group).astype(np.int64)
            key=hashlib.sha256(indices.tobytes()).hexdigest()
            if key not in candidates:
                if resident+indices.nbytes+96*d>memory_bytes:break
                candidates[key]={"indices":indices,"sources":[],"fingerprint":key}
                resident+=indices.nbytes
            candidates[key]["sources"].append({"kind":kind,"index":index,
                "normalized_eigenvalue":[float(unique[group].real),float(unique[group].imag)]})
    ranked=[]
    # Score small blocks first. They are cheap, and a deadline then cuts the costly large blocks
    # instead of whichever blocks were found last. The final ranking rule is unchanged.
    for row in sorted(candidates.values(),key=lambda r:(len(r["indices"]),r["fingerprint"])):
        if time.perf_counter()>=deadline:break
        indices=row["indices"]
        score=0
        for diagonal in diagonals:
            values=diagonal[indices]
            score+=int(np.max(np.abs(values-values[0]),initial=0.)<=1e-12)
        row["scalar_feature_count"]=score
        row["sector_dimension"]=len(indices)
        row["scope"]="restricted coordinate proposal; scalarity score is not a physical exclusion"
        ranked.append(row)
    ranked.sort(key=lambda row:(-row["scalar_feature_count"],-row["sector_dimension"],row["fingerprint"]))
    return ranked[:max_candidates],{"seconds":time.perf_counter()-started,
        "operators_probed":probed,"diagonal_features":len(diagonals),
        "candidate_blocks":len(candidates),"estimated_peak_bytes":resident+96*d,
        "notes":notes,"rule":"scalar-feature count descending, dimension descending, structural fingerprint tie-break",
        "requested_K":int(K),"rankings_use_target_labels":False}


def _columns(op,indices,*,deadline,memory_bytes):
    """Exact sparse E J with full physical output rows, normalized beforehand."""
    _check_deadline(deadline)
    d,s=op.dimension,len(indices)
    terms=op.to_pauli_terms()
    if terms is not None:
        guard_memory(96*max(1,len(terms))*s+32*(s+1),memory_bytes,"sparse Pauli sector action")
        rows=[];cols=[];data=[]
        columns=np.arange(s,dtype=np.int64)
        for (x,z),c in terms.items():
            _check_deadline(deadline)
            phase=(1j)**((int(x)&int(z)).bit_count())*np.fromiter(
                ((-1)**((int(j)&int(z)).bit_count()) for j in indices),float,s)
            rows.append(indices^int(x));cols.append(columns);data.append(c*phase)
        if not rows:return sparse.csc_matrix((d,s),dtype=complex)
        out=sparse.csc_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),shape=(d,s))
        out.sum_duplicates();out.eliminate_zeros();return out
    if isinstance(op,DiagonalOperator):
        return sparse.csc_matrix((op.diagonal[indices],(indices,np.arange(s))),shape=(d,s))
    if isinstance(op,SparseOperator):
        selected=op.matrix[:,indices].tocsc();selected.eliminate_zeros();return selected
    if isinstance(op,ScaledOperator):
        result=_columns(op.operator,indices,deadline=deadline,memory_bytes=memory_bytes)
        result.data*=op.coefficient;result.eliminate_zeros();return result
    if isinstance(op,NormalizedOperator):
        result=_columns(op.operator,indices,deadline=deadline,memory_bytes=memory_bytes)
        result.data/=op.scale;return result
    if isinstance(op,SumOperator):
        result=sparse.csc_matrix((d,s),dtype=complex)
        for term in op.terms:
            result+=_columns(term,indices,deadline=deadline,memory_bytes=memory_bytes)
            guard_memory(4*(result.data.nbytes+result.indices.nbytes+result.indptr.nbytes),memory_bytes,"coherent sector action")
        result.eliminate_zeros();return result
    # Generic actions are sampled on complete coordinate columns, never on
    # projected errors. A bounded batch avoids a D by D or D by sector array.
    batch=max(1,min(16,memory_bytes//max(1,96*d)))
    guard_memory(96*d*batch,memory_bytes,"generic sector action batch")
    chunks=[];stored=0
    for offset in range(0,s,batch):
        _check_deadline(deadline)
        take=min(batch,s-offset)
        basis=np.zeros((d,take),complex)
        basis[indices[offset:offset+take],np.arange(take)]=1
        acted=op.apply(basis)
        if acted.shape!=(d,take) or not np.isfinite(acted).all():
            raise ValueError("invalid physical block action")
        chunk=sparse.csc_matrix(acted)
        stored+=chunk.data.nbytes+chunk.indices.nbytes+chunk.indptr.nbytes
        guard_memory(3*stored+96*d*batch,memory_bytes,"generic sparse column inventory")
        chunks.append(chunk)
    return sparse.hstack(chunks,format="csc")


class _RectangularAction:
    def __init__(self,matrix):
        self.matrix=matrix
        self.adjoint_matrix=matrix.conj().T
    def apply(self,v):return self.matrix@v
    def adjoint_apply(self,v):return self.adjoint_matrix@v
    @property
    def storage_bytes(self):
        return sum(a.data.nbytes+a.indices.nbytes+a.indptr.nbytes
                   for a in (self.matrix,self.adjoint_matrix))


class SectorObjective(CanonicalObjective):
    """The canonical objective with exact rectangular physical error images."""
    def __init__(self,embedding,errors,*,memory_bytes=512*1024**2,deadline=float("inf"),compress=False):
        self.indices=np.asarray(getattr(embedding,"indices",embedding),dtype=np.int64)
        self.original=_ops(errors)
        if not self.original:raise ValueError("nonempty original error list required")
        self.physical_dimension=self.original[0].dimension
        if any(op.dimension!=self.physical_dimension for op in self.original):raise ValueError("operator dimensions disagree")
        if self.indices.ndim!=1 or len(np.unique(self.indices))!=len(self.indices) or np.any(self.indices<0) or np.any(self.indices>=self.physical_dimension):
            raise ValueError("invalid embedding indices")
        self.dimension=len(self.indices);self.count=len(self.original)
        self.memory_bytes=int(memory_bytes)
        self.evaluation_deadline=float(deadline)
        self.scales=[];columns=[];storage=0
        self.input_storage=sum(op.storage_bytes for op in self.original)
        guard_memory(3*self.input_storage+32*self.dimension,memory_bytes,"sector input representations")
        for op in self.original:
            _check_deadline(deadline)
            scale=op.norm(memory_bytes=memory_bytes-2*self.input_storage-storage)
            if not np.isfinite(scale) or scale<0:raise ValueError("invalid exact spectral norm")
            self.scales.append(scale)
            normalized=op.normalized(memory_bytes=memory_bytes-2*self.input_storage-storage)
            col=_columns(normalized,self.indices,deadline=deadline,
                         memory_bytes=memory_bytes-2*self.input_storage-3*storage)
            storage+=col.data.nbytes+col.indices.nbytes+col.indptr.nbytes
            guard_memory(3*self.input_storage+4*storage,memory_bytes,"all full-output sector actions")
            columns.append(col)
        _check_deadline(deadline)
        rows=np.unique(np.concatenate([col.indices for col in columns]))
        # A wholly zero list still needs a well-shaped (1,S) output space.
        if not len(rows):rows=np.array([0],np.int64)
        self.output_rows=rows;self.output_dimension=len(rows)
        actions=[]
        for col in columns:
            _check_deadline(deadline)
            mapped=np.searchsorted(rows,col.indices)
            compressed=sparse.csc_matrix((col.data.copy(),mapped,col.indptr.copy()),shape=(len(rows),self.dimension))
            actions.append(_RectangularAction(compressed))
        self.original_count=self.count;self.compression_info=None
        if compress:actions=self._compress(actions,deadline)
        self.operators=tuple(actions)
        self.nonzero_actions=tuple(i for i,a in enumerate(actions) if a.matrix.nnz)
        self.storage_bytes=self.input_storage+sum(a.storage_bytes for a in actions)+rows.nbytes
        self.preparation_peak_bytes=3*self.input_storage+4*storage+3*rows.nbytes
        _check_deadline(deadline)


    def _compress(self,actions,deadline):
        """Group restricted actions E_a J that vanish or are exactly equal up to +/-1, +/-i.

        Distinct physical errors can act identically on a sector. On a block where every error
        is scalar, each E_a J is 0 or a multiple of J. As in FastCanonicalObjective, only exact
        equality up to a fourth-root phase is grouped, with no rank threshold. A group of w
        copies becomes one action scaled by sqrt(w*m/M), with M the original and m the compressed
        count. The loss, gradient and Gauss-Newton model then equal those of the full list in
        exact arithmetic, and acceptance_scale keeps M. verify_sector never compresses.
        """
        reps=[];weights=[];buckets={};mapping=[];zero=0
        for a in actions:
            _check_deadline(deadline)
            matrix=a.matrix.tocsc(copy=True);matrix.sum_duplicates();matrix.eliminate_zeros();matrix.sort_indices()
            if not matrix.nnz:
                zero+=1;mapping.append(-1);continue
            canonical,_=_phase_canonical_array(matrix.data)
            key=hashlib.sha256(matrix.indptr.tobytes()+matrix.indices.tobytes()+canonical.tobytes()).digest()
            group=None
            for g in buckets.get(key,()):
                rep,rep_canonical=reps[g]
                if (np.array_equal(rep.indptr,matrix.indptr) and np.array_equal(rep.indices,matrix.indices)
                        and np.array_equal(rep_canonical,canonical)):
                    group=g;break
            if group is None:
                group=len(reps);reps.append((matrix,canonical));weights.append(0)
                buckets.setdefault(key,[]).append(group)
            weights[group]+=1;mapping.append(group)
        M=self.count
        if not reps:
            # Every restricted action vanishes, so every KL block is zero. Keep one zero action.
            reps=[(actions[0].matrix,None)];weights=[0]
        m=len(reps)
        out=[_RectangularAction(matrix*np.sqrt(w*m/M) if w else matrix) for (matrix,_),w in zip(reps,weights)]
        self.count=m
        self.compression_info=dict(original_error_count=M,compressed_error_count=m,zero_action_count=zero,
            multiplicities=[int(w) for w in weights],original_to_group=mapping,
            equality="restricted actions E_a J exactly equal up to +/-1,+/-i; zero actions dropped",
            pair_weights="multiplicity[a]*multiplicity[b]; loss denominator keeps K*M**2")
        return out

    @property
    def acceptance_scale(self):
        return self.original_count

    def memory_estimate(self,d,k):
        m,r,p=self.count,self.output_dimension,max(0,d-k)
        residuals,variables=2*m*m*k*k,2*p*k
        base=self.storage_bytes+16*(4*m*r*k+5*m*m*k*k+12*d*k)
        lm=base+16*(3*d*d+m*r*p+m*m*p*k+5*m*m*k*k*p*k)
        lm+=8*(3*residuals*variables+4*min(residuals,variables)**2)
        # When a complete error-image cache is too large, apply each exact
        # J* E_a* E_b J product through TWO rectangular sparse actions. Only
        # one full-output image and a few sector blocks coexist. Four complete
        # residual arrays are conservatively reserved for residual/JVP/VJP
        # packing; loss-only and gradients use less than this bound.
        streaming=self.storage_bytes+16*(4*r*k+16*d*k+8*k*k+4*m*m*k*k)
        use_streaming=base>self.memory_bytes
        return {"objective_bytes":int(streaming if use_streaming else base),"lm_bytes":int(lm),
                "full_image_objective_bytes":int(base),
                "streaming_objective_bytes":int(streaming),
                "streaming_pairs":use_streaming,
                "residual_coordinates":residuals,"horizontal_variables":variables,
                "physical_dimension":self.physical_dimension,"input_sector_dimension":d,
                "full_output_support_dimension":r,"physical_dense_matrices_allocated":False}

    def _streaming(self,v):
        _check_deadline(self.evaluation_deadline)
        estimate=self.memory_estimate(*v.shape)
        guard_memory(estimate["objective_bytes"],self.memory_bytes,"sector objective workspace")
        return estimate["streaming_pairs"]

    def _pair_action(self,i,j,v):
        # Keeping the full output between these two actions is essential:
        # replacing this by compressed individual errors would lose leakage.
        _check_deadline(self.evaluation_deadline)
        acted=self.operators[i].adjoint_apply(self.operators[j].apply(v))
        _check_deadline(self.evaluation_deadline)
        return acted

    def _images(self,v):
        _check_deadline(self.evaluation_deadline)
        guard_memory(self.memory_estimate(*v.shape)["objective_bytes"],
                     self.memory_bytes,"sector cached image workspace")
        images=np.empty((self.count,self.output_dimension,v.shape[1]),complex)
        for i,op in enumerate(self.operators):
            _check_deadline(self.evaluation_deadline)
            images[i]=op.apply(v)
        _check_deadline(self.evaluation_deadline)
        return images

    def _blocks(self,images):
        _check_deadline(self.evaluation_deadline)
        blocks=super()._blocks(images)
        _check_deadline(self.evaluation_deadline)
        return blocks

    @staticmethod
    def _tl(block):
        k=block.shape[-1]
        return block-np.trace(block)/k*np.eye(k)

    @staticmethod
    def _pack(blocks):
        flat=blocks.ravel()
        return np.concatenate((flat.real,flat.imag))

    def loss(self,v):
        if not self._streaming(v):return super().loss(v)
        value=0.
        for i in self.nonzero_actions:
            for j in self.nonzero_actions:
                block=self._tl(v.conj().T@self._pair_action(i,j,v))
                value+=float(np.vdot(block,block).real)
        return value/(v.shape[1]*self.count**2)

    def loss_gradient(self,v):
        if not self._streaming(v):return super().loss_gradient(v)
        value=0.;gradient=np.zeros_like(v,dtype=complex)
        for i in self.nonzero_actions:
            for j in self.nonzero_actions:
                acted=self._pair_action(i,j,v)
                block=self._tl(v.conj().T@acted)
                value+=float(np.vdot(block,block).real)
                gradient+=acted@block.conj().T
        factor=v.shape[1]*self.count**2
        return value/factor,4*gradient/factor

    def residual(self,v):
        if not self._streaming(v):return super().residual(v)
        k=v.shape[1];blocks=np.zeros((self.count,self.count,k,k),complex)
        for i in self.nonzero_actions:
            for j in self.nonzero_actions:
                blocks[i,j]=self._tl(v.conj().T@self._pair_action(i,j,v))
        return self._pack(blocks)/(self.count*np.sqrt(k))

    def jvp(self,v,z):
        if not self._streaming(v):return super().jvp(v,z)
        if z.shape!=v.shape:raise ValueError("direction shape does not match sector isometry")
        k=v.shape[1];blocks=np.zeros((self.count,self.count,k,k),complex)
        for i in self.nonzero_actions:
            for j in self.nonzero_actions:
                blocks[i,j]=self._tl(z.conj().T@self._pair_action(i,j,v)
                    +v.conj().T@self._pair_action(i,j,z))
        return self._pack(blocks)/(self.count*np.sqrt(k))

    def vjp(self,v,vector):
        if not self._streaming(v):return super().vjp(v,vector)
        k=v.shape[1];size=self.count**2*k*k
        if np.asarray(vector).shape!=(2*size,):raise ValueError("invalid sector residual dual")
        blocks=(vector[:size]+1j*vector[size:]).reshape(self.count,self.count,k,k)
        traces=np.trace(blocks,axis1=-2,axis2=-1)
        blocks-=traces[:,:,None,None]/k*np.eye(k)
        blocks/=self.count*np.sqrt(k)
        gradient=np.zeros_like(v,dtype=complex)
        for i in self.nonzero_actions:
            for j in self.nonzero_actions:
                gradient+=self._pair_action(i,j,v)@(blocks[i,j].conj().T+blocks[j,i])
        return gradient


def verify_sector(encoder,errors,*,old_count=None,tolerance=Tolerances(),
                  memory_bytes=512*1024**2,deadline=float("inf"),reject_early=False):
    """Rebuild complete physical actions and directly check every image pair."""
    if not isinstance(encoder,SectorEncoder):raise TypeError("SectorEncoder required")
    started=time.perf_counter()
    context=SectorObjective(encoder,errors,memory_bytes=memory_bytes,deadline=deadline)
    if context.physical_dimension!=encoder.dimension:raise ValueError("physical encoder dimension mismatch")
    if old_count is not None and not 0<=old_count<=context.count:raise ValueError("invalid old/new split")
    q=encoder.active_isometry;k=encoder.K;m=context.count;r=context.output_dimension
    base=context.storage_bytes+8*q.nbytes+16*(8*k*k+4*r*k)
    guard_memory(base,memory_bytes,"sector final streaming checker")
    cached=base+16*m*r*k<=memory_bytes
    images=None
    if cached:
        images=[]
        for a in context.operators:
            _check_deadline(deadline)
            images.append(a.apply(q))
    _check_deadline(deadline)
    eye=np.eye(k);orth=float(np.linalg.norm(q.conj().T@q-eye,2))
    largest=raw_max=loss=0.;worst=raw_worst=[0,0];log_max=None
    groups={"old":0.,"new":0.,"mixed":0.};raw_groups=dict(groups)
    checked_pairs=0;early_rejected=False
    # An action with no nonzero entry has an exactly zero image, so each of its pairs has zero
    # defect and cannot change any maximum. Count those pairs as checked without forming them.
    zero=[action.matrix.count_nonzero()==0 for action in context.operators]
    for i,a in enumerate(context.operators):
        _check_deadline(deadline)
        if zero[i]:
            checked_pairs+=m;continue
        yi=images[i] if cached else a.apply(q)
        for j,b in enumerate(context.operators):
            if zero[j]:
                checked_pairs+=1;continue
            _check_deadline(deadline)
            yj=images[j] if cached else b.apply(q)
            block=yi.conj().T@yj;block-=np.trace(block)/k*eye
            if not np.isfinite(block).all():raise ValueError("nonfinite original physical pair compression")
            value=float(np.linalg.norm(block,2));loss+=float(np.vdot(block,block).real)
            _check_deadline(deadline)
            raw,lograw=_raw_defect(value,context.scales[i],context.scales[j])
            if value>largest:largest,worst=value,[i,j]
            if raw>raw_max:raw_max,raw_worst=raw,[i,j]
            if lograw is not None:log_max=lograw if log_max is None else max(log_max,lograw)
            if old_count is not None:
                group="old" if i<old_count and j<old_count else "new" if i>=old_count and j>=old_count else "mixed"
                groups[group]=max(groups[group],value);raw_groups[group]=max(raw_groups[group],raw)
            checked_pairs+=1
            if reject_early and (largest>tolerance.kl or orth>tolerance.isometry):
                early_rejected=True
                break
        if early_rejected:break
    complete=checked_pairs==m*m
    return {"success":bool(complete and largest<=tolerance.kl and orth<=tolerance.isometry),
            "complete":complete,"status":"rejected" if early_rejected else "complete",
            "normalized_max":largest,"raw_max":raw_max,"orthogonality":orth,
            "normalized_group_maxima":groups,"raw_group_maxima":raw_groups,
            "old_residual":groups["old"],"new_residual":groups["new"],"mixed_residual":groups["mixed"],
            "cross_residual":groups["mixed"],"worst_pair":worst,"worst_raw_pair":raw_worst,
            "raw_log_max":log_max,"ordered_pairs_checked":checked_pairs,"error_count":m,
            "loss":loss/(k*m*m),"n":encoder.n,"K":k,"sector_dimension":len(encoder.indices),
            "full_output_support_dimension":r,"residual_kind":"computed_spectral_norm",
            "estimated_peak_bytes":max(context.preparation_peak_bytes,base+(16*m*r*k if cached else 0)),
            "scope":"all original physical error-image pairs, including sector leakage",
            "physical_dense_matrices_allocated":False,"certification":"numerical_only",
            "elapsed_seconds":time.perf_counter()-started}


def search_sectors(old_code,errors,*,old_count,n_total,deadline,memory_bytes,
                   rng_seed=0,max_iterations=200,max_attempts=6,tolerance=1e-8,
                   isometry_tolerance=1e-8,convention="msb",adaptive=True,
                   max_candidates=4,charges=(),controller=None):
    """Bounded sector route, exposing candidates to the same refinement engine."""
    from .unified_refine import refine,haar
    started=time.perf_counter();K=old_code.K
    if controller is None:
        from .global_controller import BudgetController
        controller=BudgetController(deadline)
    decisions=[];attempts=[];iterations=0;peak=0;best=None;best_check=None;refinement_attempts=0
    remaining=max(0.,deadline-time.perf_counter())
    sectors,probe=discover_sectors(errors,K,deadline=time.perf_counter()+.20*remaining,
        memory_bytes=memory_bytes,max_candidates=max_candidates,charges=charges,old_count=old_count)
    peak=max(peak,probe.get("estimated_peak_bytes",0))
    decisions.append({"feature":probe,"rule":"actual diagonal scalar blocks; full physical output retained",
                      "action":"coordinate_sector_proposals","sector_dimensions":[len(s["indices"]) for s in sectors]})
    proposal_bytes=sum(s["indices"].nbytes for s in sectors)
    for ordinal,sector in enumerate(sectors):
        if time.perf_counter()>=deadline or iterations>=max_iterations or len(attempts)>=max_attempts:break
        indices=sector["indices"]
        local_deadline=controller.grant("sector_candidate",estimated_seconds=.05,
            competitors=min(max_attempts-len(attempts),len(sectors)-ordinal)-1,deadline=deadline)
        candidate_started=time.perf_counter()
        record={"sector_dimension":len(indices),"sector_fingerprint":sector["fingerprint"],
                "proposal_sources":sector["sources"],"start":"sector_haar",
                "rng_stream":[rng_seed,n_total,811,ordinal]}
        objective=initial=result=enc=None
        try:
            _check_deadline(local_deadline)
            resident=proposal_bytes+(0 if best is None else best.storage_bytes)
            available=memory_bytes-resident
            # Build the restricted actions first, so the K-aware preflight counts the compressed
            # error list. The action constructor keeps its own storage guards.
            objective=SectorObjective(indices,errors,memory_bytes=available,deadline=local_deadline,compress=True)
            record["objective_compression"]={key:value for key,value in objective.compression_info.items()
                                             if key not in ("multiplicities","original_to_group")}
            preflight=_sector_preflight(len(indices),K,errors,available,count=objective.count)
            record["preflight"]=preflight
            estimates=objective.memory_estimate(len(indices),K)
            setup_peak=max(objective.preparation_peak_bytes,estimates["objective_bytes"],
                           objective.storage_bytes+preflight["haar_qr_workspace_bytes"])
            guard_memory(setup_peak,available,"sector complete workspace and Haar/QR before initialization")
            peak=max(peak,resident+setup_peak)
            _check_deadline(local_deadline)
            rng=np.random.default_rng(np.random.SeedSequence([rng_seed,n_total,811,ordinal]))
            initial=haar(len(indices),K,rng)
            _check_deadline(local_deadline)
            share=controller.work_allowance(max_iterations-iterations,local_deadline,deadline=deadline)
            refinement_attempts+=1
            result=refine(objective,initial,deadline=local_deadline,
                max_iterations=share,tolerance=tolerance,adaptive=adaptive,memory_bytes=available)
            iterations+=result.get("iterations",0)
            history=result.get("history",[])
            progress=max(0.,float(history[0].get("loss",0.)-result.get("loss",0.))) if history and result.get("loss") is not None else 0.
            controller.observe("sector_candidate",time.perf_counter()-candidate_started,progress=progress,
                complete=result.get("termination") not in ("deadline","iteration_limit"))
            estimates=result.get("memory_estimate",{})
            peak=max(peak,resident+estimates.get("lm_bytes" if result.get("linear_solves",0) else "objective_bytes",0))
            record["refinement"]={k:v for k,v in result.items() if k!="encoder"}
            # Every pair with spectral defect <= tolerance necessarily gives
            # canonical mean squared Frobenius loss <= tolerance**2. Thus a
            # larger completed loss proves this candidate cannot pass. None
            # means no objective completed, not evidence warranting a check.
            loss=result.get("loss")
            if loss is None or not np.isfinite(loss) or loss>tolerance**2:
                record.update(status="unresolved_objective",verification=None,
                    verification_skipped="no completed finite loss below necessary tolerance squared bound")
                attempts.append(record)
                continue
            # A completed necessary-loss screen justifies spending unused
            # sector-pilot time on the authoritative physical check. The
            # optimizer's candidate slice remains unchanged; accepting a code
            # still requires every original pair before the parent deadline.
            _check_deadline(deadline)
            enc=SectorEncoder(n_total,indices,result.pop("encoder"),convention)
            # The fresh physical checker recompiles actions independently;
            # release optimizer actions and the initial Q before rebuilding.
            objective=initial=None
            verification_started=time.perf_counter()
            record["verification_budget"] = dict(
                rule="completed necessary-loss screen may use remaining parent sector pilot",
                candidate_slice_remaining_seconds=max(0.,local_deadline-verification_started),
                parent_pilot_remaining_seconds=max(0.,deadline-verification_started))
            check=None
            try:
                check=verify_sector(enc,errors,old_count=old_count,
                    tolerance=Tolerances(tolerance,isometry_tolerance),memory_bytes=available,
                    deadline=deadline,reject_early=True)
            finally:
                verification_seconds=time.perf_counter()-verification_started
                controller.note_verification(verification_seconds)
                controller.observe("sector_verification",verification_seconds,
                    complete=bool(check and check.get("complete")))
                record["verification_budget"]["elapsed_seconds"]=verification_seconds
                record["verification_budget"]["parent_deadline_met"]=time.perf_counter()<=deadline
            if not (check.get("complete") and time.perf_counter()<=deadline):
                check=dict(check,success=False,
                    acceptance_rejected="incomplete physical check or parent sector-pilot deadline exceeded")
            peak=max(peak,resident+check["estimated_peak_bytes"])
            record["verification"]=check
            record["status"]="verified_numerical" if check["success"] else "unresolved_verified_candidate"
            # Attempt records contain bounded metadata, never Q.tolist().
            record["encoder_shape"]=[enc.dimension,enc.K]
            attempts.append(record)
            if best_check is None or check["normalized_max"]<best_check["normalized_max"]:
                best,best_check=enc,check
            if check["success"]:
                return dict(status="verified_numerical",encoder=enc,verification=check,
                    decisions=decisions,attempts=attempts,iterations=iterations,
                    refinement_attempts=refinement_attempts,estimated_peak_bytes=peak,
                    elapsed_seconds=time.perf_counter()-started,
                    deadline_overrun_seconds=max(0.,time.perf_counter()-deadline))
        except (MemoryError,TimeoutError,UnsupportedRepresentation) as exc:
            record.update(status="unresolved_resource" if isinstance(exc,MemoryError) else "unresolved_budget",
                          reason=str(exc))
            attempts.append(record)
        finally:
            objective=initial=result=enc=None
    return dict(status="unresolved_budget" if sectors else "unsupported_representation",
        encoder=best,verification=best_check,decisions=decisions,attempts=attempts,
        iterations=iterations,refinement_attempts=refinement_attempts,
        estimated_peak_bytes=peak,elapsed_seconds=time.perf_counter()-started,
        deadline_overrun_seconds=max(0.,time.perf_counter()-deadline),
        restriction="bounded coordinate sectors; no global exclusion")
