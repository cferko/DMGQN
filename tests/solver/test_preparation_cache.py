"""Meaningful request-cache equivalence, isolation, timeout and memory checks."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import unittest
import time
from unittest.mock import patch

import numpy as np
from qec_growth import ErrorSet
from qec_growth.unified_operators import DenseOperator,PauliOperator,IdentityOperator
from qec_growth.unified_verify import verify_encoder
from qec_growth.preparation_cache import scope,current,physical_key,prepare
from qec_growth import symmetry_constructor as symmetry
from qec_growth.compression_constructor import propose_compression

MEMORY=256*2**20


def inputs():
    rng=np.random.default_rng(77192)
    u=np.linalg.qr(rng.normal(size=(8,8))+1j*rng.normal(size=(8,8)))[0]
    ops=[IdentityOperator(3)]
    for label in ("IIX","IIZ","IXI","IZI"):
        p=PauliOperator(label).apply(np.eye(8,dtype=complex))
        ops.append(DenseOperator(u@p@u.conj().T))
    return ErrorSet(tuple(ops))


def equivalent(a,b):
    assert a["status"]==b["status"] and len(a["candidates"])==len(b["candidates"])>0
    for (v,p),(w,q) in zip(a["candidates"],b["candidates"]):
        assert np.array_equal(v,w)
        assert p==q


def run():
    errors=inputs()
    baseline=symmetry.propose_symmetry(errors,2,rng=np.random.default_rng(93),memory_bytes=MEMORY)
    with scope(memory_bytes=MEMORY,context={"kl":1e-8,"isometry":1e-8,"policy":"test"}) as cache:
        with patch.object(symmetry,"eigh",wraps=symmetry.eigh) as eigh:
            cold=symmetry.propose_symmetry(errors,2,rng=np.random.default_rng(93),memory_bytes=MEMORY)
            first=eigh.call_count
            warm=symmetry.propose_symmetry(errors,2,rng=np.random.default_rng(93),memory_bytes=MEMORY)
            assert first==eigh.call_count==1
        equivalent(baseline,cold)
        equivalent(cold,warm)
        for frame,_ in warm["candidates"]:
            assert verify_encoder(frame,errors,memory_bytes=MEMORY)["success"]
        stats=cache.snapshot()
        assert stats["stores"]==2 and stats["hits"]==2
        assert stats["retained_bytes"]<=cache.capacity_bytes
        before=stats["hits"]
        propose_compression(errors,2,rng=np.random.default_rng(11),memory_bytes=MEMORY)
        assert cache.snapshot()["hits"]==before+1
        # A different random stream still runs a fresh proposal search.
        changed=symmetry.propose_symmetry(errors,2,rng=np.random.default_rng(94),memory_bytes=MEMORY)
        assert changed["candidates"] and not np.array_equal(changed["candidates"][0][0],warm["candidates"][0][0])
    assert cache.retained_bytes==0 and current() is None

    # Full physical fingerprints: order, multiplicity, matrix data, convention,
    # K, preparation parameters, representation and request context all matter.
    p=ErrorSet((PauliOperator("ZI"),PauliOperator("IX")))
    variants=[p,ErrorSet(tuple(reversed(p.operators))),ErrorSet((*p.operators,p[0])),
        ErrorSet((PauliOperator("ZI",1j),p[1])),ErrorSet(p.operators,convention="lsb"),
        ErrorSet((DenseOperator(p[0].apply(np.eye(4))),p[1])),
        ErrorSet((PauliOperator("ZZ"),p[1]))]
    keys=[physical_key(e,2,"prep",parameters={"tol":1e-9}) for e in variants]
    keys.extend((physical_key(p,3,"prep",parameters={"tol":1e-9}),
                 physical_key(p,2,"prep",parameters={"tol":2e-9}),
                 physical_key(p,2,"other",parameters={"tol":1e-9})))
    with scope(memory_bytes=MEMORY,context={"kl":2e-8}):
        keys.append(physical_key(p,2,"prep",parameters={"tol":1e-9}))
    assert len(keys)==len(set(keys))

    # _source accepts generators and raw arrays. Its consumed generator must
    # never become an empty physical cache key, and converted arrays remain valid.
    with scope(memory_bytes=MEMORY) as cache:
        first=symmetry.propose_symmetry((e for e in errors),2,rng=np.random.default_rng(93),memory_bytes=MEMORY)
        other=ErrorSet((IdentityOperator(3),PauliOperator("III")))
        symmetry.propose_symmetry((e for e in other),2,rng=np.random.default_rng(93),memory_bytes=MEMORY)
        assert cache.snapshot()["misses"]==4 and cache.snapshot()["hits"]==0
        equivalent(baseline,first)
        raw=[e.apply(np.eye(8,dtype=complex)) for e in errors]
        raw_result=symmetry.propose_symmetry(raw,2,rng=np.random.default_rng(93),memory_bytes=MEMORY)
        for candidate,_ in raw_result["candidates"]:
            assert verify_encoder(candidate,errors,memory_bytes=MEMORY)["success"]

    with scope(memory_bytes=65536,capacity_bytes=8192) as cache:
        value=np.arange(64,dtype=float)
        frozen=prepare(p,2,"immutability",lambda:value,memory_bytes=65536,workspace_bytes=1024)
        value[:]=-10
        assert frozen[0]==0
        try:
            frozen.setflags(write=True)
        except ValueError:
            pass
        else:
            raise AssertionError("Cache arrays can be made writable")
        for j in range(20):
            prepare(p,2,"bounded",lambda:np.arange(64),parameters={"j":j},memory_bytes=65536,workspace_bytes=1024)
            assert cache.retained_bytes<=8192
        assert cache.snapshot()["evictions"]>0
        prior=cache.snapshot()["stores"]
        prepare(p,2,"oversize",lambda:np.arange(20000),memory_bytes=65536,workspace_bytes=1024)
        assert cache.snapshot()["stores"]==prior
        nested_parent=cache
        with scope(memory_bytes=65536) as child:
            assert child is not nested_parent and child.retained_bytes==0
        assert current() is nested_parent
    assert cache.retained_bytes==0

    with scope(memory_bytes=65536) as cache:
        calls=[]
        def late():
            calls.append("late")
            time.sleep(.02)
            return np.ones(8)
        try:
            prepare(p,2,"late",late,deadline=time.perf_counter()+.002,
                    memory_bytes=65536,workspace_bytes=1024)
        except TimeoutError:
            pass
        else:
            raise AssertionError("Late preparation accepted")
        assert cache.snapshot()["stores"]==0 and cache.retained_bytes==0
        def failed():
            raise TimeoutError("Interrupted partial preparation")
        try:
            prepare(p,2,"failed",failed,memory_bytes=65536,workspace_bytes=1024)
        except TimeoutError:
            pass
        assert cache.snapshot()["stores"]==0
        try:
            prepare(p,2,"memory",lambda:(_ for _ in ()).throw(AssertionError("builder ran")),
                    memory_bytes=1024,workspace_bytes=2048)
        except MemoryError:
            pass
        else:
            raise AssertionError("Insufficient preparation workspace accepted")
        assert cache.snapshot()["stores"]==0
    with scope(memory_bytes=65536) as fresh:
        assert fresh.snapshot()["hits"]==fresh.snapshot()["stores"]==0

    with scope(memory_bytes=1024*1024,capacity_bytes=16384) as cache:
        def concurrent(j):
            return prepare(p,2,"threaded",lambda:np.arange(128,dtype=float),
                parameters={"group":j%3},memory_bytes=1024*1024,workspace_bytes=4096)
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures=[pool.submit(copy_context().run,concurrent,j) for j in range(24)]
            for f in futures:
                assert np.array_equal(f.result(),np.arange(128))
                assert not f.result().flags.writeable
        assert cache.snapshot()["entries"]==3 and cache.retained_bytes<=16384
        threaded=cache.snapshot()
    return dict(success=True,exact_candidate_equivalence=True,independent_physical_verification=True,
        deterministic_eigensystem_computed_once=True,normalized_matrices_shared_across_constructors=True,
        randomized_proposals_still_fresh=True,distinct_key_variants=len(keys),
        consumed_iterable_and_raw_array_inputs_safe=True,
        immutable_payloads=True,bounded_eviction_and_oversize_rejection=True,
        deadlines_and_failures_not_cached=True,nested_and_independent_scope_isolation=True,
        concurrent_metadata_and_payload_safety=True,cold_warm_cache=stats,threaded_cache=threaded)


class PreparationCacheTests(unittest.TestCase):
    def test_preparations_remain_isolated_and_equivalent(self):
        self.assertTrue(run()["success"])


if __name__ == "__main__":
    unittest.main()
