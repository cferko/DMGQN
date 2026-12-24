"""Compact Clifford-coordinate encoders and input-driven repair patches.

The Clifford circuit is a representation of the supplied old code, not the
search ansatz: each active isometry is unrestricted and complex. Wire zero is
the least significant physical/input bit. All original products are formed
BEFORE freezing syndrome inputs. Nonidentity logical spectators impose zero,
not scalar, active compression. No full logical Gram matrix is allocated.

Exact Clifford contraction and active-space compilation are mathematical kernels;
no benchmark label or stored solution is an input to this module.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
import time
import numpy as np

from ._clifford import SeedCode
from ._decoded_constraints import (
    compile_constraints, initial_active_encoder, dense_full_encoder,
    build_decoded_products, compress_bits,
)


@dataclass
class CliffordEncoder:
    """An exact decoder plus a bounded active isometry and identity spectators."""
    n: int
    k: int
    gates: tuple
    active_wires: tuple = ()
    active_isometry: np.ndarray | None = None
    convention: str = "lsb"

    def __post_init__(self):
        self.n, self.k = int(self.n), int(self.k)
        if not 0 <= self.k <= self.n or self.n < 1:
            raise ValueError("require 0 <= k <= n and n >= 1")
        if self.convention != "lsb":
            raise ValueError("CliffordEncoder requires explicit lsb convention")
        self.gates = tuple(tuple(g) for g in self.gates)
        for g in self.gates:
            arity = {"H": 1, "S": 1, "SDG": 1, "CX": 2,
                     "CNOT": 2, "SWAP": 2}.get(g[0] if g else "")
            if arity is None or len(g) != arity + 1:
                raise ValueError("unsupported or malformed Clifford gate")
            if any(not isinstance(q, (int, np.integer)) or q < 0 or q >= self.n
                   for q in g[1:]) or len(set(g[1:])) != arity:
                raise ValueError("invalid Clifford gate wire")
        self.active_wires = tuple(int(q) for q in self.active_wires)
        if len(set(self.active_wires)) != len(self.active_wires) or any(
                q < 0 or q >= self.n for q in self.active_wires):
            raise ValueError("invalid active wires")
        # This is an allocation guard, not a physical size restriction.
        p = len(self.active_wires)
        l = sum(q < self.k for q in self.active_wires)
        if 16 * (1 << (p + l)) > 512 * 1024**2:
            raise MemoryError("active encoder exceeds constructor allocation guard")
        if self.active_isometry is None:
            self.active_isometry = initial_active_encoder(self.seed(), self.active_wires)
        else:
            self.active_isometry = np.array(self.active_isometry, dtype=complex, copy=True)
        if self.active_isometry.shape != (1 << p, 1 << l):
            raise ValueError("active isometry dimensions do not match logical wires")
        if not np.isfinite(self.active_isometry).all():
            raise ValueError("active isometry must be finite")

    @property
    def K(self):
        return 1 << self.k

    @property
    def dimension(self):
        return 1 << self.n

    @property
    def shape(self):
        return self.dimension, self.K

    @property
    def storage_bytes(self):
        """Explicit resident numerical storage; the huge encoder is implicit."""
        return self.active_isometry.nbytes

    def seed(self):
        return SeedCode("verified_clifford_coordinates", self.n, self.k, list(self.gates))

    def specification(self):
        return {"representation": "clifford_active_identity_spectators_v1",
                "n": self.n, "K": self.K, "k": self.k, "convention": "lsb",
                "gates": [list(g) for g in self.gates],
                "active_wires": list(self.active_wires),
                "active_real": self.active_isometry.real.tolist(),
                "active_imag": self.active_isometry.imag.tolist(),
                "full_dense_encoder_bytes_avoided": 16 * self.dimension * self.K,
                "full_logical_block_bytes_avoided": 16 * self.K**2}

    def serialize(self):
        return self.specification()

    def materialize(self, max_bytes=256 * 1024**2, *, memory_bytes=None):
        if memory_bytes is not None:
            max_bytes = int(memory_bytes)
        if 32 * self.dimension * self.K > max_bytes:
            raise MemoryError("full implicit encoder materialization is unaffordable")
        return dense_full_encoder(self.seed(), self.active_wires,
                                  self.active_isometry, self.n, max_n=self.n)

    def lifted(self, n_total):
        if n_total < self.n:
            raise ValueError("cannot shrink an old encoder")
        return CliffordEncoder(n_total, self.k, self.gates,
                               self.active_wires, self.active_isometry)

    def grown(self, added, convention="lsb"):
        if convention != "lsb":
            raise ValueError("implicit decoder supports explicit lsb growth only")
        return self.lifted(self.n + int(added))


def _operators(errors):
    return tuple(getattr(errors, "operators", errors))


def _terms_and_scales(errors, n, memory_bytes=512*1024**2, deadline=None):
    terms, scales = [], []
    for e in _operators(errors):
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError("implicit normalization deadline")
        if getattr(e, "dimension", None) != 1 << n:
            raise ValueError("implicit operator dimension mismatch")
        method = getattr(e, "to_pauli_terms", None)
        t = method() if method is not None else None
        if t is None:
            raise NotImplementedError("implicit contraction needs exact sparse Pauli terms")
        t = {(int(x), int(z)): complex(c) for (x, z), c in t.items() if c != 0}
        if any(x < 0 or z < 0 or x >= 1 << n or z >= 1 << n
               or not np.isfinite(c) for (x, z), c in t.items()):
            raise ValueError("invalid sparse Pauli coefficients or masks")
        norm = float(e.norm(memory_bytes=memory_bytes))
        if not np.isfinite(norm) or norm < 0 or (t and norm == 0):
            raise ValueError("invalid exact normalization scale")
        terms.append(t)
        scales.append(norm if norm else 1.)
    return terms, np.asarray(scales)


class ImplicitPairVerifier:
    """Independent direct all-pair symbolic contraction and spectral bounds.

    This checker does not use the proposal compiler's reduced operators. It
    retains each original ordered pair and coherently sums terms with the same
    spectator Pauli, then bounds the complete traceless block by triangle
    inequality across spectators. A failed bound can be inconclusive.
    """
    def __init__(self, encoder, errors, *, old_count=0, memory_bytes=512*1024**2, deadline=None):
        self.encoder = encoder
        self.old_count = int(old_count)
        self.errors = _operators(errors)
        self.terms, self.scales = _terms_and_scales(self.errors, encoder.n, memory_bytes, deadline)
        self.pair_count = len(self.errors)**2
        # Charge Python symbolic records conservatively before building them.
        pair_terms = sum(len(t) for t in self.terms)**2
        self.symbolic_estimated_bytes = (512 * (self.pair_count + pair_terms)
            + 512 * sum(len(t) for t in self.terms)
            + sum(getattr(e,"storage_bytes",0) for e in self.errors))
        if self.symbolic_estimated_bytes > memory_bytes:
            raise MemoryError("symbolic original-pair contraction exceeds memory budget")
        # Normalize BEFORE multiplying; tiny nonzero operators must not vanish
        # through floating underflow in their raw self/cross products.
        normalized = [{p: c/self.scales[i] for p,c in terms.items()}
                      for i,terms in enumerate(self.terms)]
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError("implicit product preparation deadline")
        self.products = build_decoded_products(encoder.seed(), normalized)
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError("implicit product preparation deadline")
        self.memory_bytes = int(memory_bytes)

    def check(self, encoder=None, *, kl_tolerance=1e-8, isometry_tolerance=1e-8,
              deadline=None, reject_early=False):
        started=time.perf_counter()
        if deadline is not None and started >= deadline:
            return {"success":False,"complete":False,"status":"incomplete",
                    "max_normalized":float("inf"),"normalized_max":float("inf"),
                    "ordered_pairs_checked":0,"ordered_pair_count":self.pair_count,
                    "reason":"implicit verification deadline"}
        enc = self.encoder if encoder is None else encoder
        if (enc.n, enc.k, enc.gates) != (self.encoder.n, self.encoder.k, self.encoder.gates):
            raise ValueError("checker decoder does not represent this encoder")
        active = enc.active_wires
        spectator = [q for q in range(enc.k) if q not in active]
        frozen_mask = sum(1 << q for q in range(enc.k, enc.n) if q not in active)
        t = enc.active_isometry
        d, k = t.shape
        if self.symbolic_estimated_bytes + 64 * d * k + 64 * k*k > self.memory_bytes:
            raise MemoryError("implicit checker active workspaces exceed budget")
        eye = np.eye(k)
        orth = float(np.linalg.norm(t.conj().T @ t - eye, 2))
        ids = np.arange(d, dtype=np.int64)
        compression = {}

        def compressed(p):
            if p not in compression:
                if self.symbolic_estimated_bytes + 16 * (len(compression)+1)*k*k + 64*d*k > self.memory_bytes:
                    raise MemoryError("implicit checker Pauli cache exceeds budget")
                x, z = p
                phase = (1j)**((x & z).bit_count()) * np.fromiter(
                    ((-1)**((int(j) & z).bit_count()) for j in ids), float, d)
                acted = np.empty_like(t)
                acted[ids ^ x] = phase[:, None] * t
                compression[p] = t.conj().T @ acted
            return compression[p]

        raw_max = norm_max = 0.
        raw_worst = norm_worst = None
        category_raw = {"old_old": 0., "new_new": 0., "mixed": 0.}
        category_norm = dict(category_raw)
        checked_pairs=0
        timed_out=False
        early_rejected=False
        for item in self.products:
            if deadline is not None and time.perf_counter() >= deadline:
                timed_out=True
                break
            i, j = item["pair"]
            from .unified_operators import _faithful_complex_sum
            groups = defaultdict(lambda: defaultdict(list))
            for (x, z), c in item["terms"].items():
                if x & frozen_mask:
                    continue
                beta = (compress_bits(x, spectator), compress_bits(z, spectator))
                p = (compress_bits(x, active), compress_bits(z, active))
                groups[beta][p].append(c)
            bound = 0.
            for beta, vals in groups.items():
                block = np.zeros((k, k), dtype=complex)
                for p, coefficients in vals.items():
                    c = _faithful_complex_sum(coefficients)
                    if c != 0:
                        block += c * compressed(p)
                if beta == (0, 0):
                    block -= np.trace(block) / k * eye
                if not np.isfinite(block).all():
                    raise ValueError("nonfinite implicit physical compression")
                bound += float(np.linalg.norm(block, 2))
            if not np.isfinite(bound):
                raise ValueError("nonfinite implicit physical bound")
            normalized = bound
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                raw_bound = float(np.longdouble(bound)*np.longdouble(self.scales[i])*np.longdouble(self.scales[j]))
            category = ("old_old" if i < self.old_count and j < self.old_count else
                        "new_new" if i >= self.old_count and j >= self.old_count else "mixed")
            category_raw[category] = max(category_raw[category], raw_bound)
            category_norm[category] = max(category_norm[category], normalized)
            if raw_bound > raw_max:
                raw_max, raw_worst = raw_bound, [i, j]
            if normalized > norm_max:
                norm_max, norm_worst = normalized, [i, j]
            checked_pairs += 1
            if reject_early and (norm_max > kl_tolerance or orth > isometry_tolerance):
                early_rejected=True
                break
        complete=checked_pairs == self.pair_count
        if deadline is not None and time.perf_counter() >= deadline:
            timed_out=True
        return {"success": bool(complete and not timed_out and norm_max <= kl_tolerance and orth <= isometry_tolerance),
                "complete":complete,"status":"incomplete" if timed_out else "rejected" if early_rejected else "complete",
                "elapsed_seconds":time.perf_counter()-started,"ordered_pairs_checked":checked_pairs,
                "max_normalized": norm_max, "max_raw": raw_max,
                "normalized_max": norm_max, "raw_max": raw_max,
                "orthogonality": orth, "worst_pair": norm_worst,
                "worst_raw_pair": raw_worst, "old_new_maxima": category_norm,
                "raw_old_new_maxima": category_raw,
                "old_old": category_norm["old_old"], "new_new": category_norm["new_new"],
                "mixed": category_norm["mixed"], "ordered_pair_count": self.pair_count,
                "physical_qubits": enc.n, "K": enc.K,
                "metric_kind": "conservative_spectral_upper_bound",
                "normalization": "individual_exact_operator_spectral_norm",
                "verification": "all original products before contraction; scalar/zero spectator modes",
                "certification": "not_attempted", "active_shape": list(t.shape),
                "full_dense_encoder_allocated": False,
                "full_logical_block_allocated": False}


def verify_implicit(encoder, errors, *, old_count=0, kl_tolerance=1e-8,
                    isometry_tolerance=1e-8, memory_bytes=512*1024**2,
                    deadline=None, reject_early=False):
    try:
        return ImplicitPairVerifier(encoder, errors, old_count=old_count,
                                   memory_bytes=memory_bytes,deadline=deadline).check(
            kl_tolerance=kl_tolerance, isometry_tolerance=isometry_tolerance,
            deadline=deadline,reject_early=reject_early)
    except TimeoutError:
        return {"success":False,"complete":False,"status":"incomplete",
                "max_normalized":float("inf"),"normalized_max":float("inf"),
                "ordered_pairs_checked":0,"ordered_pair_count":len(_operators(errors))**2,
                "reason":"implicit preparation deadline"}


def automatic_patches(seed, products, n_total, *, deadline=float("inf"),
                      max_active=7, max_logical=3, width=32, limit=12,
                      max_expansion_candidates=2048):
    """Deterministic support/obstruction beam, then bounded same-size expansion.

    Only monomial product identity obstructions are used as exclusions. Coherent
    products are not split into separate constraints for this screen. Their
    support contributes ranking only; the complete compiler/checker remains
    authoritative. Every exclusion is a fixed-patch exclusion, never global.
    """
    if n_total > 63:
        raise NotImplementedError("bounded mask beam currently supports at most 63 wires")
    append = tuple(range(seed.n, n_total))
    lm = (1 << seed.k) - 1
    sm = ((1 << seed.n) - 1) ^ lm
    rows = [(next(iter(item["terms"])), item["pair"])
            for item in products if len(item["terms"]) == 1]
    xs = np.asarray([p[0] for p, _ in rows], dtype=np.uint64)
    support = np.asarray([p[0] | p[1] for p, _ in rows], dtype=np.uint64)
    scores = defaultdict(float)
    for item in products:
        for (x, z), c in item["terms"].items():
            if not x & (((1 << n_total)-1)^lm) and (x|z)&lm:
                for q in range(seed.k, seed.n):
                    if (z >> q) & 1:
                        scores[q] += abs(c)
    cache = {}
    def evaluate(active):
        if active not in cache:
            am = sum(1 << q for q in active)
            bad = np.flatnonzero(((xs & np.uint64(sm & ~am)) == 0)
                & ((support & np.uint64(am)) == 0)
                & ((support & np.uint64(lm & ~am)) != 0))
            cache[active] = bad
        return cache[active]
    def rank(active):
        return len(evaluate(active)), sum(q < seed.k for q in active), -sum(scores[q] for q in active), active
    beam = [append]
    bases, trace = [], []
    for p in range(len(append), max_active+1):
        if time.perf_counter() >= deadline:
            break
        beam = sorted(beam, key=rank)[:width]
        trace.append({"active_count": p, "states": len(beam),
                      "minimum_identity_obstructions": len(evaluate(beam[0])) if beam else None})
        feasible = [a for a in beam if len(evaluate(a)) == 0]
        if feasible:
            bases = feasible[:4]
            break
        children = set()
        for active in beam:
            mask = 0
            for j in evaluate(active):
                mask |= int(support[j])
            for q in range(seed.n):
                if q in active or not (mask >> q)&1:
                    continue
                if q < seed.k and sum(v < seed.k for v in active) >= max_logical:
                    continue
                children.add(tuple(sorted(active + (q,))))
        beam = sorted(children, key=rank)[:width]
        if not beam:
            break
    out, seen = [], set()
    def add(a, reason):
        a = tuple(sorted(a))
        if a not in seen and len(a) <= max_active:
            out.append({"active_wires": list(a), "reason": reason,
                        "identity_obstructions": len(evaluate(a))})
            seen.add(a)
    for a in bases[:2]:
        add(a, "zero exact monomial identity obstructions")
    # Breadth among the cheapest sectors, then enlarge them. Ranking is only
    # from surviving decoded products and independent of archived successes.
    expansion_count = 0
    expansion_stopped = None
    for extra in range(1, max_active+1):
        if time.perf_counter() >= deadline:
            expansion_stopped = "probe_deadline"
            break
        candidates = []
        for a in bases[:2]:
            if len(a)+extra > max_active:
                continue
            available = [q for q in range(seed.k, seed.n) if q not in a]
            for ss in combinations(available, extra):
                if expansion_count >= max_expansion_candidates or time.perf_counter() >= deadline:
                    expansion_stopped = ("fixed_candidate_cap" if expansion_count >= max_expansion_candidates
                                         else "probe_deadline")
                    break
                candidates.append(tuple(sorted(a+ss)))
                expansion_count += 1
            if expansion_stopped:
                break
        for a in sorted(set(candidates), key=rank)[:3]:
            add(a, "same-size syndrome expansion ranked by decoded defect support")
        if len(out) >= limit or expansion_stopped:
            break
    return out[:limit], {"beam_trace": trace, "states_scored": len(cache),
                        "expansion_candidates_considered": expansion_count,
                        "max_expansion_candidates": max_expansion_candidates,
                        "expansion_stop": expansion_stopped,
                        "scope": "bounded patch proposals; no global exclusion",
                        "coherent_products_screened_as_monomials": False}


def search_implicit(old_code, full_errors, *, old_count, n_total, deadline,
                    memory_bytes, rng_seed=0, max_iterations=200,
                    tolerance=1e-8, isometry_tolerance=1e-8,
                    max_attempts=24, adaptive=True, controller=None):
    """Internal capability-selected route using the SAME common refinement."""
    from .unified_objective import HermitianConstraintObjective
    from .unified_refine import refine
    started = time.perf_counter()
    if controller is None:
        from .global_controller import BudgetController
        controller=BudgetController(deadline)
    seed = old_code.seed()
    errors = _operators(full_errors)
    terms, scales = _terms_and_scales(errors, n_total, memory_bytes, deadline)
    normalized = [{p: c/scales[i] for p, c in e.items()} for i, e in enumerate(terms)]
    padded = old_code.lifted(n_total)
    checker = ImplicitPairVerifier(padded, errors, old_count=old_count, memory_bytes=memory_bytes,deadline=deadline)
    seed_check = checker.check(kl_tolerance=tolerance, isometry_tolerance=isometry_tolerance,
                               deadline=deadline,reject_early=True)
    decisions = [{"feature": "verified Clifford coordinates and exact sparse Pauli terms",
                  "rule": "verified decoder enables bounded active-isometry proposals",
                  "action": "decoded all-original-pair constraints",
                  "full_dense_encoder_bytes": 16*(1 << n_total)*old_code.K,
                  "full_logical_block_bytes": 16*old_code.K**2}]
    if seed_check["success"]:
        return dict(status="verified_numerical", encoder=padded, verification=seed_check,
                    decisions=decisions, attempts=[], elapsed_seconds=time.perf_counter()-started)
    if max_attempts <= 0 or max_iterations <= 0 or time.perf_counter() >= deadline:
        return dict(status="unresolved_budget",encoder=None,verification=seed_check,
            decisions=decisions,attempts=[],iterations=0,refinement_attempts=0,
            estimated_peak_bytes=checker.symbolic_estimated_bytes,
            elapsed_seconds=time.perf_counter()-started,
            reason="structural refinement disabled or resource cap exhausted")
    # The checker owns complete normalized original products in the same
    # Clifford coordinates. Reuse exact symbolic products, not its compressed
    # residuals, to avoid two simultaneous Python product inventories.
    products = checker.products
    probe_deadline = min(deadline, time.perf_counter()+max(0., deadline-time.perf_counter())*.10)
    patches, features = automatic_patches(seed, products, n_total, deadline=probe_deadline)
    decisions.append({"feature": features, "rule": "bounded obstruction beam and syndrome expansion",
                      "action": "propose active patches", "patches": patches})
    attempts, best, best_check = [], padded, seed_check
    used_iterations, refinement_attempts = 0, 0
    peak_estimated_bytes = checker.symbolic_estimated_bytes
    for index, row in enumerate(patches):
        now = time.perf_counter()
        if now >= deadline or len(attempts) >= max_attempts or used_iterations >= max_iterations:
            break
        patch_deadline = controller.grant("implicit_patch",estimated_seconds=.05,
            competitors=min(max_attempts-len(attempts),len(patches)-index)-1,
            deadline=deadline)
        patch_started=now
        active = row["active_wires"]
        try:
            # Reserve symbolic checker products and temporary compiler groups
            # together. The compiler separately guards simultaneous ndarray
            # copies while stacking and constructing exact active operators.
            compile_budget = memory_bytes - 2*checker.symbolic_estimated_bytes
            if compile_budget <= 0:
                raise MemoryError("symbolic products leave no constraint compilation workspace")
            compiled = compile_constraints(seed, normalized, active, n_total,
                                           decoded_products=products, max_dense_bytes=compile_budget)
            # Raw compiler groups are not the independent acceptance checker;
            # release them before refinement instead of charging two checkers.
            compiled.raw_group_operators = np.empty((0,0,0),complex)
            compiled.raw_group_zero_flags = np.empty(0,bool)
            compiled.raw_pairs = []
            compiled.pair_group_indices = []
            objective_budget = memory_bytes-checker.symbolic_estimated_bytes
            objective = HermitianConstraintObjective(compiled.operators,
                zero_flags=compiled.zero_flags, weights=compiled.weights/max(1,len(errors)**2),
                memory_bytes=objective_budget)
        except MemoryError as exc:
            attempts.append({"patch": active, "status": "unresolved_resource", "reason": str(exc)})
            continue
        # Two fixed independent streams per patch: near-old and active-Haar.
        for ordinal, amplitude in enumerate((.20, None)):
            if (time.perf_counter() >= patch_deadline or len(attempts) >= max_attempts
                    or used_iterations >= max_iterations):
                break
            rng = np.random.default_rng(np.random.SeedSequence([rng_seed, n_total, 701, index, ordinal]))
            shape = compiled.initial_encoder.shape
            random = rng.normal(size=shape)+1j*rng.normal(size=shape)
            initial = random if amplitude is None else compiled.initial_encoder + amplitude*random/np.sqrt(shape[0])
            initial = np.linalg.qr(initial, mode="reduced")[0]
            local_deadline=controller.grant("implicit_start",estimated_seconds=.025,
                competitors=1-ordinal,deadline=patch_deadline)
            refine_started=time.perf_counter()
            result = refine(objective, initial, deadline=local_deadline,
                            max_iterations=max_iterations-used_iterations, tolerance=tolerance,
                            memory_bytes=objective_budget, adaptive=adaptive)
            controller.observe("implicit_start",time.perf_counter()-refine_started,
                progress=max(0.,float(result.get("history",[{}])[0].get("loss",0.)-result.get("loss",0.)))
                    if result.get("history") and result.get("loss") is not None else 0.,
                complete=result.get("termination") not in ("deadline","iteration_limit"))
            refinement_attempts += 1
            used_iterations += int(result.get("iterations",0))
            estimates = result.get("memory_estimate",{})
            stage_bytes = estimates.get("lm_bytes" if result.get("linear_solves",0) else "objective_bytes",0)
            peak_estimated_bytes = max(peak_estimated_bytes,
                checker.symbolic_estimated_bytes + stage_bytes)
            record = {"patch":active,"ordinal":ordinal,
                      "start":"active_haar" if amplitude is None else "decoder_reference_perturbation",
                      "rng_stream":[rng_seed,n_total,701,index,ordinal],
                      "status":"unresolved_budget",
                      "refinement":{key:value for key,value in result.items() if key not in ("encoder","candidate")}}
            loss=result.get("loss")
            if loss is None or not np.isfinite(loss) or loss > tolerance**2:
                record["verification_skipped"]="no finite completed loss below necessary tolerance squared"
                attempts.append(record)
                continue
            candidate_array=result.get("encoder",result.get("candidate"))
            enc=CliffordEncoder(n_total,old_code.k,old_code.gates,tuple(active),candidate_array)
            check=checker.check(enc,kl_tolerance=tolerance,isometry_tolerance=isometry_tolerance,
                                deadline=deadline,reject_early=True)
            record["verification"]=check
            record["status"]="verified_numerical" if check["success"] else "unresolved_budget"
            if check["success"]:
                record["implicit_encoder"]=enc.serialize()
            attempts.append(record)
            if check.get("max_normalized",float("inf")) < best_check.get("max_normalized",float("inf")):
                best,best_check=enc,check
            if check["success"]:
                return dict(status="verified_numerical", encoder=enc, verification=check,
                            decisions=decisions, attempts=attempts,
                            elapsed_seconds=time.perf_counter()-started,
                            iterations=used_iterations, estimated_memory_bytes=peak_estimated_bytes,
                            estimated_peak_bytes=peak_estimated_bytes,
                            refinement_attempts=refinement_attempts,
                            deadline_overrun_seconds=max(0.,time.perf_counter()-deadline))
    return dict(status="unresolved_budget", encoder=None, verification=best_check,
                decisions=decisions, attempts=attempts, elapsed_seconds=time.perf_counter()-started,
                iterations=used_iterations, estimated_memory_bytes=peak_estimated_bytes,
                estimated_peak_bytes=peak_estimated_bytes,
                refinement_attempts=refinement_attempts,
                deadline_overrun_seconds=max(0.,time.perf_counter()-deadline),
                restriction="bounded active patches; unrestricted physical encoder unavailable",
                dense_fallback_available=False)
