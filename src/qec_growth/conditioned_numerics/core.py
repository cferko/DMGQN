"""General-isometry Knill--Laflamme optimization.

The physical error matrices, not a Pauli decomposition, define the problem.
Conditioning removes redundant Hermitian products only; final verification always
uses every ordered pair of individually spectral-normalized original errors.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
import numpy as np
from scipy.linalg import solve_triangular
from ..coordinates import pack as _pack, unpack as _unpack

@dataclass
class Problem:
    name: str
    n: int
    K: int
    errors: np.ndarray
    old_count: int
    seed: np.ndarray
    metadata: dict = field(default_factory=dict)


def random_isometry(D, K, rng):
    if not (1 <= K <= D):
        raise ValueError('Require 1 <= K <= D')
    X = rng.normal(size=(D,K)) + 1j*rng.normal(size=(D,K))
    return np.linalg.qr(X, mode='reduced')[0]


def pad_encoder(V, count=1):
    if count < 0:
        raise ValueError('count must be nonnegative')
    ket = np.zeros((2**count,1), complex); ket[0,0] = 1
    return np.kron(np.asarray(V,complex),ket)


def perturb_encoder(V, scale, rng):
    Z = rng.normal(size=V.shape) + 1j*rng.normal(size=V.shape)
    Z -= V @ (V.conj().T @ Z)
    Z /= max(np.linalg.norm(Z), 1e-30)
    return np.linalg.qr(V + scale*np.sqrt(V.shape[1])*Z, mode='reduced')[0]


def normalize_errors(errors):
    errors = np.asarray(errors,complex)
    if errors.ndim != 3 or errors.shape[1] != errors.shape[2]:
        raise ValueError('errors must have shape (q,D,D)')
    norms = np.linalg.norm(errors,ord=2,axis=(-2,-1))
    # Zero operators are harmless and retained for unambiguous ordered-pair tests.
    return errors / np.where(norms > 0,norms,1)[:,None,None]


def kl_report(V, errors):
    V = np.asarray(V,complex)
    E = normalize_errors(errors)
    if V.shape[0] != E.shape[1]:
        raise ValueError('Encoder and error dimensions disagree')
    K = V.shape[1]
    Y = np.einsum('aij,jk->aik',E,V,optimize=True)
    C = np.einsum('aik,bil->abkl',Y.conj(),Y,optimize=True)
    alpha = np.trace(C,axis1=-2,axis2=-1)/K
    B = C - alpha[:,:,None,None]*np.eye(K)
    spectral = np.linalg.norm(B,ord=2,axis=(-2,-1))
    ortho = float(np.linalg.norm(V.conj().T@V-np.eye(K),ord=2))
    return {'full_residual':float(np.max(spectral,initial=0)),
            'orthogonality':ortho,'loss':float(np.sum(abs(B)**2)/K),
            'worst_pair':list(map(int,np.unravel_index(np.argmax(spectral),spectral.shape))),
            'error_count':len(E)}


_OPERATOR_CACHE = {}

def conditioned_operators(errors):
    """Orthogonal Hermitian basis of traceless E_i^dag E_j products.

    All returned matrices have Frobenius norm sqrt(D). The real/imaginary
    Hermitian product span is computed by SVD with a relative 1e-12 numerical
    rank tolerance. This is numerical conditioning, not a relaxation; raw error
    products are independently verified. In particular tiny relevant residuals
    cannot become an unverified success due to this threshold.
    """
    E = normalize_errors(errors); D=E.shape[1]
    key = hashlib.sha256(E.tobytes()).digest()
    if key in _OPERATOR_CACHE:
        return _OPERATOR_CACHE[key]
    upper=np.triu_indices(D,1)
    def coords(A):
        return np.concatenate([np.diag(A).real,
            np.sqrt(2)*A[upper].real,np.sqrt(2)*A[upper].imag])
    rows=[]
    for i in range(len(E)):
        for j in range(i,len(E)):
            C=E[i].conj().T@E[j]
            for A in ((C+C.conj().T)/2, (C-C.conj().T)/(2j)):
                A=A-np.trace(A)/D*np.eye(D)
                if np.linalg.norm(A)>1e-14:
                    rows.append(coords(A))
    if not rows:
        result=np.empty((0,D,D),complex)
    else:
        _,s,vh=np.linalg.svd(np.asarray(rows),full_matrices=False)
        rank=int(np.sum(s>max(s[0]*1e-12,1e-14)))
        vh=vh[:rank]
        result=np.zeros((rank,D,D),complex)
        result[:,np.arange(D),np.arange(D)]=vh[:,:D]
        h=len(upper[0])
        result[:,upper[0],upper[1]]=(vh[:,D:D+h]+1j*vh[:,D+h:])/np.sqrt(2)
        result[:,upper[1],upper[0]]=result[:,upper[0],upper[1]].conj()
        result*=np.sqrt(D)
    result.setflags(write=False)
    if len(_OPERATOR_CACHE)>=24:
        _OPERATOR_CACHE.clear()
    _OPERATOR_CACHE[key]=result
    return result


def compression_loss_gradient(V, operators):
    """Euclidean real gradient G, with d loss=Re tr(G^dag dV)."""
    K=V.shape[1]
    AV=operators@V
    B=V.conj().T@AV
    B=B-np.trace(B,axis1=-2,axis2=-1)[:,None,None]/K*np.eye(K)
    # Hermiticity is explicit to suppress accumulated floating-point asymmetry.
    B=(B+B.conj().transpose(0,2,1))/2
    loss=float(np.sum(abs(B)**2)/K)
    grad=4/K*np.einsum('aik,akl->il',AV,B,optimize=True)
    return loss,grad


def qr_loss_gradient(X,operators):
    Q,R=np.linalg.qr(X,mode='reduced')
    loss,G=compression_loss_gradient(Q,operators)
    G-=Q@(Q.conj().T@G)
    # QR's vertical derivative drops out because the objective is invariant
    # under changing the logical basis Q -> Q U.
    G=solve_triangular(R,G.conj().T,lower=False).conj().T
    return loss,G
