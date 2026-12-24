"""Cheap representation features and protected, measured stage pilots.

This module consumes operators, dimensions and budgets only. It never reads
problem names, benchmark labels, expected sizes or externally supplied codes.
Native constructors still establish their own hypotheses, and only the full
physical checker may accept a candidate.
"""
from dataclasses import dataclass
import math

from .routing_features import structural_features, extract_routing_features
from .router_model import load_model, predict_stage


def _compression_obstruction(features):
    """Negative numerical evidence affects priority, never eligibility."""
    value = features.get("product_obstruction_defect", 0.)
    return (bool(features.get("product_obstruction_available"))
            and isinstance(value, (int, float)) and math.isfinite(value)
            and value > 1e-8)


def _prior(stage, features):
    """Explainable engineering priors; probabilities are not measured claims."""
    d = max(1., float(features.get("dimension", 1.)))
    k = max(1., float(features.get("logical_dimension", 1.)))
    m = max(1., float(features.get("operator_count", 1.)))
    diagonal = bool(features.get("explicit_diagonal_union"))
    sparse = float(features.get("sparse_fraction", 0.))
    block = float(features.get("largest_diagonal_block_fraction", 0.))
    locality = 1.-min(1., max(0., float(features.get("mean_support_fraction", 1.))))
    product_probe = bool(features.get("product_probe_available"))
    commutes = product_probe and float(features.get("product_commutation_defect", 1.)) <= 1e-10
    if stage == "sector":
        chance = .85 if diagonal else .22+.25*sparse
        chance += .1*bool(block)
        cost = .025+d*k*m/2e6
        if not diagonal and d <= 512:
            # Sparse storage/one scalar block does not make the complete union
            # scalar on a sector: its restricted numerical solve can consume
            # the whole pilot. Avoid treating that solve as near-free setup.
            cost = max(2., cost)
        reason = ("exact diagonal/repeated-value evidence" if diagonal else
                  "speculative coordinate opportunity including restricted solve cost")
    elif stage == "implicit":
        chance = .85 if features.get("compact_clifford") else .05
        cost = .08+m*m/2e4
        reason = "supplied compact Clifford coordinates"
    elif stage == "intertwiner":
        chance = .28 if features.get("one_flag", features.get("added_qubits") == 1) else .01
        cost = .025+m*m*k*k*max(1., d/32)/2e5
        reason = "one-flag alignment opportunity; constructor still checks exact factorization"
    elif stage == "compression":
        obstruction = _compression_obstruction(features)
        chance = .015 if obstruction else .72 if diagonal or commutes else (.015 if product_probe else .12)
        cost = .03+m*m*d*d*d/2e8
        reason = ("sampled products violate joint-normal/commuting hypothesis" if obstruction else
                  "diagonal/product-commutation evidence" if diagonal or commutes else
                  "unconfirmed joint-product hypothesis")
    elif stage == "symmetry":
        chance = .10+.20*locality
        cost = .04+d**4/2e6
        reason = "small commutant workspace and tensor-support evidence"
    elif stage == "conditioned":
        chance = .38
        cost = .04+m*m*d*d/2e6+d*k/2e4
        reason = "general conditioned numerical opportunity; preparation included"
    elif stage == "canonical":
        chance = .38
        cost = .02+m*m*d*k/2e6
        reason = "unrestricted numerical fallback"
    else:
        chance, cost, reason = .10, .10, "unknown eligible stage retains a bounded opportunity"
    return min(.95, max(.001, chance)), min(3600., max(.005, cost)), reason


def rank_stages(stages, features, remaining_seconds, observations=None, model=None):
    """Order eligible actions; never remove an action or change a hard budget.

The caller owns eligibility, deadlines, verification and the protected numerical
reserve. Per-call controller progress is used only for a small priority bonus;
candidate counts are never promoted to learned success labels. Learned survival
estimates are blended conservatively with transparent representation priors.
    """
    stages = list(stages)
    if len(set(stages)) != len(stages):
        raise ValueError("eligible stages must be unique")
    remaining = float(remaining_seconds)
    if not math.isfinite(remaining) or remaining < 0:
        raise ValueError("remaining routing time must be finite and nonnegative")
    observations = observations or {}
    decisions = []
    for index, stage in enumerate(stages):
        chance, cost, reason = _prior(stage, features)
        previous = observations.get(stage, {})
        measured = previous.get("seconds", 0.) if isinstance(previous, dict) else 0.
        if isinstance(measured, (int, float)) and math.isfinite(measured) and measured >= 0:
            # An unfinished call gives a lower bound on its completion cost.
            cost = max(cost, measured) if not previous.get("complete") else max(.005, .5*cost+.5*measured)
        grant = min(remaining, 5.)
        prior_probability = chance*(-math.expm1(-min(700., grant/cost)))
        learned = predict_stage(model, stage, features, grant)
        if stage == "compression" and _compression_obstruction(features):
            # v1 training did not observe this broader diagnostic. Do not let
            # its partial positive probe outweigh directly measured negative
            # evidence. This leaves the stage in the eligible portfolio.
            learned = dict(learned, available=False,
                           reason="broader sampled products contradict the constructor hypothesis")
        weight = learned.get("blend_weight", 0.) if learned.get("available") else 0.
        probability = (1.-weight)*prior_probability+weight*learned.get("probability", 0.)
        predicted_cost = ((1.-weight)*cost + weight*learned.get("expected_seconds", cost))
        predicted_cost = max(.005, min(3600., predicted_cost))
        progress = previous.get("progress", 0.) if isinstance(previous, dict) else 0.
        progress = float(progress) if isinstance(progress, (int, float)) and math.isfinite(progress) else 0.
        bonus = 1.+min(.15, math.log1p(max(0., progress))/20.)
        score = probability/max(.005, min(max(.005, grant), predicted_cost))*bonus if grant else 0.
        decisions.append(dict(stage=stage, score=score, probability=probability,
            prior_probability=prior_probability, predicted_cost=predicted_cost,
            evaluated_grant_seconds=grant, source="survival_blend" if weight else "rules",
            rule=reason, learned=learned, original_position=index,
            estimated_probability_scope="routing estimate only; no feasibility or acceptance claim"))
    # Preserve compact coordinates as a safe preference when dense materializing
    # them would be wasteful; the caller still supplies only eligible actions.
    decisions.sort(key=lambda row: (-(float(features.get("compact_clifford", 0.)) > 0 and row["stage"] == "implicit"),
                                   -row["score"], row["original_position"]))
    largest = max((row["score"] for row in decisions), default=0.)
    for position, row in enumerate(decisions):
        row["position"] = position
        # This only influences fair allocation within the existing hard prefix.
        row["priority"] = .75+.5*row["score"]/largest if largest > 0 else 1.
    return dict(order=[row["stage"] for row in decisions], decisions=decisions,
                model="right_censored_survival" if model else "untrained_rule_priors",
                remaining_seconds=remaining, eligible_stages_preserved=True)


def physical_progress(before, after):
    """Log reduction of the SAME complete normalized physical maximum only."""
    if not before or not after or not before.get("complete") or not after.get("complete"):
        return 0.
    a, b = before.get("normalized_max"), after.get("normalized_max")
    if (a is None or b is None or not math.isfinite(a) or not math.isfinite(b)
            or a <= 0 or b < 0):
        return 0.
    return max(0., min(40., math.log(a/max(b, 1e-300))))


@dataclass(frozen=True)
class PortfolioPlan:
    """A shared ceiling across all structured stages before general refinement."""
    started: float
    deadline: float
    structured_deadline: float
    structured_iteration_limit: int
    structured_attempt_limit: int
    reserved_iterations: int
    reserved_attempts: int
    pilot_seconds: float
    dense_available: bool
    features: dict

    def grant(self, controller, stage, *, final_structured=False, **kwargs):
        """Apply a pilot cap AFTER allocation inside the structured prefix.

        General refinement already owns the protected suffix. The last
        structured stage has no remaining structured competitor and may use
        its whole prefix remainder; splitting that remainder again would
        reserve time twice and can strand an indivisible preparation kernel.
        """
        now = float(controller.clock())
        hard_end = self.structured_deadline
        if final_structured:
            kwargs.update(competitors=0, terminal=True)
        uncapped = min(hard_end, controller.grant(stage, deadline=hard_end, **kwargs))
        granted = min(uncapped, now+self.pilot_seconds) if self.dense_available and not final_structured else uncapped
        # Preserve the distinction between the controller's prediction and the
        # actual cap delivered to the stage in public allocation accounting.
        event = controller.events[-1]
        event.update(uncapped_grant_seconds=max(0., uncapped-now),
                     grant_seconds=max(0., granted-now),
                     final_structured_stage=bool(final_structured),
                     pilot_cap_seconds=self.pilot_seconds if self.dense_available and not final_structured else None)
        return granted

    def snapshot(self):
        return dict(features=self.features, dense_available=self.dense_available,
                    structured_seconds=max(0., self.structured_deadline-self.started),
                    general_reserved_seconds=max(0., self.deadline-self.structured_deadline),
                    general_reserved_iterations=self.reserved_iterations,
                    general_reserved_attempts=self.reserved_attempts,
                    structured_iteration_limit=self.structured_iteration_limit,
                    structured_attempt_limit=self.structured_attempt_limit,
                    per_stage_pilot_seconds=self.pilot_seconds,
                    allocation="measured grants inside one protected prefix; final structured stage uses remainder")


def make_plan(*, now, deadline, dense_available, iterations_used, attempts_used,
              iteration_limit, attempt_limit, errors, policy):
    remaining_i = max(0, iteration_limit-iterations_used)
    remaining_a = max(0, attempt_limit-attempts_used)
    # Tiny budgets must still leave one unrestricted start. Larger budgets
    # retain the native six-slot warm/Haar bandit opportunity.
    reserve_i = min(remaining_i, math.ceil(policy.general_reserve_fraction*remaining_i)) if dense_available else 0
    reserve_a = min(remaining_a, max(1, min(6, math.ceil(remaining_a/2)))) if dense_available else 0
    end = now+(1-policy.general_reserve_fraction)*max(0., deadline-now) if dense_available else deadline
    return PortfolioPlan(now, deadline, end, iteration_limit-reserve_i,
                         attempt_limit-reserve_a, reserve_i, reserve_a,
                         policy.structured_pilot_seconds, dense_available,
                         structural_features(errors))
