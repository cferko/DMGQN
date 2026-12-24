"""Reflected old-error images used to initialize conditioned unrestricted search."""
import itertools
import time
import numpy as np
from .conditioned_numerics.core import normalize_errors


def logical_unitaries(k):
    """Tensor Paulis for qubit logical spaces; Weyl operators otherwise."""
    if k < 1:
        raise ValueError('logical dimension must be positive')
    if k & (k-1) == 0:
        paulis = (np.eye(2), np.array([[0,1],[1,0]]),
                  np.array([[0,-1j],[1j,0]]), np.diag([1,-1]))
        answer=[]
        for factors in itertools.product(paulis, repeat=(k.bit_length()-1)):
            result=np.ones((1,1),complex)
            for factor in factors: result=np.kron(result,factor)
            answer.append(result)
        return answer
    shift=np.roll(np.eye(k,dtype=complex),1,axis=0)
    return [np.linalg.matrix_power(shift,a) @ np.diag(np.exp(2j*np.pi*b*np.arange(k)/k))
            for a in range(k) for b in range(k)]


def coherent_lift(seed, image, logical, phase=1j):
    """Fill the empty last ancilla with a logically rotated syndrome image."""
    v=np.asarray(seed,complex); w=np.asarray(image,complex); d,k=v.shape
    if w.shape != v.shape or d%2 or np.asarray(logical).shape != (k,k):
        raise ValueError('incompatible coherent lift dimensions')
    if (np.linalg.norm(v.reshape(d//2,2,k)[:,1,:]) > 1e-10 or
        np.linalg.norm(w.reshape(d//2,2,k)[:,1,:]) > 1e-10):
        raise ValueError('the last ancilla must initially be zero')
    result=v.copy().reshape(d//2,2,k)/np.sqrt(2)
    result[:,1,:]=phase*w.reshape(d//2,2,k)[:,0,:] @ logical/np.sqrt(2)
    return result.reshape(d,k)


def _score_gram(blocks):
    k=blocks.shape[-1]
    traceless=blocks-np.trace(blocks,axis1=-2,axis2=-1)[...,None,None]*np.eye(k)/k
    return (float(np.max(np.linalg.norm(traceless,ord=2,axis=(-2,-1)),initial=0)),
            float(np.vdot(traceless,traceless).real/k))


def canonical_logical_gauge(v):
    """Choose a basis from the physical seed projector, independent of V -> VU.

    Greedy row selection depends only on row inner products. Near-equal pivot
    scores use physical row order, so a logical basis rotation cannot reorder
    exact ties through roundoff. The selected block's polar factor fixes gauge.
    This is a numerical convention, not invariance under physical-basis changes.
    """
    work = np.asarray(v).conj().T.copy()
    pivots = []
    for _ in range(v.shape[1]):
        norms = np.sum(abs(work)**2, axis=0)
        maximum = float(np.max(norms))
        choices = np.flatnonzero(norms >= maximum-1e-12*max(1.,maximum))
        index = int(next(x for x in choices if x not in pivots))
        pivots.append(index)
        direction = work[:,index]/np.sqrt(norms[index])
        work -= direction[:,None]*(direction.conj()@work)[None,:]
    block = np.asarray(v)[pivots, :]
    left, singular, right = np.linalg.svd(block, full_matrices=False)
    if singular[-1] <= 1e-12 * singular[0]:
        raise ValueError('unstable canonical seed gauge')
    return np.asarray(v) @ (left @ right).conj().T


def polar_isometry(image):
    """Return the right polar factor, rejecting rank-deficient images."""
    gram = image.conj().T @ image
    values, vectors = np.linalg.eigh((gram + gram.conj().T) / 2)
    if values[-1] <= 1e-14 or values[0] <= 1e-10 * values[-1]:
        return None
    return image @ ((vectors / np.sqrt(values)[None, :]) @ vectors.conj().T)


def reflection_logicals(k):
    # Existing Weyl/Pauli operators plus K sign reflections. Duplicate scalar
    # phases are thinned as a finite-pool heuristic. Relative branch phase can
    # change the physical code subspace; this is not exact equivalence pruning.
    answer = list(logical_unitaries(k))
    for index in range(k):
        candidate = np.eye(k, dtype=complex)
        candidate[index, index] = -1
        if all(abs(np.vdot(old, candidate)) < k - 1e-12 for old in answer):
            answer.append(candidate)
    return answer



def select_branch(problem, *, rng_seed=0, tol=1e-8,
                  time_limit_seconds=.3, max_images=24):
    """Screen phase-rotated old-error images under the conditioned-stage time grant."""
    started = time.perf_counter()
    deadline = np.inf if time_limit_seconds is None else started + time_limit_seconds
    v = np.asarray(problem.seed, complex)
    d, k = v.shape
    meta = dict(control="reflections", images=0, candidates=0, exact=False,
                improved=False, selected=None, canonical_gauge=True, intertwiner_proposals=0)
    if (int(problem.metadata.get('added', 0)) < 1 or k > 4 or d % 2 or
            np.linalg.norm(v.reshape(d // 2, 2, k)[:, 1]) > 1e-10):
        meta.update(reason='unsupported lift dimensions or unpadded seed',
                    seconds=time.perf_counter() - started)
        return None, meta
    v = canonical_logical_gauge(v)
    errors = normalize_errors(problem.errors)
    y0 = errors @ v
    a00 = np.einsum('aik,bil->abkl', y0.conj(), y0, optimize=True)
    seed_score = _score_gram(a00)
    best_score, best = seed_score, None
    logicals = reflection_logicals(k)
    old_count = problem.old_count
    seen = []

    for i in range(min(old_count, max_images)):
        label, image = f'old:{i}', errors[i] @ v
        if time.perf_counter() >= deadline or meta['images'] >= max_images:
            break
        # Only the empty-ancilla physical slice supplies the second branch.
        # A nonzero discarded slice would change the proposed direction, not
        # the input physics; reject it instead of silently projecting.
        sliced = image.reshape(d // 2, 2, k)
        if np.linalg.norm(sliced[:, 1]) > 1e-10:
            continue
        w = polar_isometry(image)
        if w is None or any(abs(np.vdot(other, w)) > k - 1e-10 for other in seen):
            continue
        seen.append(w)
        branch = np.zeros_like(w).reshape(d // 2, 2, k)
        branch[:, 1] = w.reshape(d // 2, 2, k)[:, 0]
        y1 = errors @ branch.reshape(d, k)
        a11 = np.einsum('aik,bil->abkl', y1.conj(), y1, optimize=True)
        a01 = np.einsum('aik,bil->abkl', y0.conj(), y1, optimize=True)
        a10 = a01.conj().transpose(1, 0, 3, 2)
        meta['images'] += 1
        for logical_index, logical in enumerate(logicals):
            for phase in (1, 1j):
                if time.perf_counter() >= deadline:
                    break
                blocks = (a00 + phase*(a01 @ logical)
                          + np.conj(phase)*(logical.conj().T @ a10)
                          + logical.conj().T @ a11 @ logical) / 2
                score = _score_gram(blocks)
                meta['candidates'] += 1
                if score < best_score:
                    best_score = score
                    best = coherent_lift(v, w, logical, phase)
                    meta['selected'] = dict(image=label, logical_index=logical_index,
                                            phase='i' if phase == 1j else '1',
                                            physical_family='old',
                                            logical_family=('existing' if logical_index < len(logical_unitaries(k)) else 'reflection'))
                if score[0] <= tol:
                    meta['exact'] = True
                    break
            if meta['exact'] or time.perf_counter() >= deadline:
                break
        if meta['exact']:
            break
    improved = best is not None and best_score[0] < seed_score[0] - 1e-10*max(1., seed_score[0])
    meta.update(improved=bool(improved), seed_residual=seed_score[0],
                best_residual=best_score[0], seed_loss=seed_score[1],
                best_loss=best_score[1], seconds=time.perf_counter()-started,
                deadline_reached=bool(time.perf_counter() >= deadline))
    return (best if improved else None), meta
