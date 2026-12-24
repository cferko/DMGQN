"""Small inspectable survival models for the outer algorithm portfolio.

Each attempted action contributes its observed time and an event only when a
complete physical check succeeded. Unsuccessful bounded runs are right-censored:
they say T>elapsed, never that the method cannot solve the instance. Untried
actions contribute nothing. The exponential proportional-hazard model is a
deliberately simple runtime model, not a QEC feasibility predictor/certificate.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

from .routing_features import FEATURE_VERSION


MODEL_VERSION = "qec-router-survival-1"
STAGES = ("intertwiner", "sector", "implicit", "compression", "symmetry", "conditioned", "canonical")
MODEL_FEATURES = ("log_dimension", "log_logical_dimension", "log_operator_count",
    "logical_fraction", "added_qubits", "diagonal_fraction", "pauli_fraction",
    "sparse_fraction", "support_known_fraction", "mean_support_fraction",
    "max_support_fraction", "compact_clifford", "one_flag", "product_probe_available",
    "product_commutation_defect", "normal_probe_available", "normal_fraction",
    "diagonal_block_available", "largest_diagonal_block_fraction")
DEFAULT_MODEL_PATH = Path(__file__).with_name("data") / "router_model.json"


def _vector(features):
    result = []
    for name in MODEL_FEATURES:
        value = features.get(name, 0.)
        if not isinstance(value, (int, float, np.number)) or not math.isfinite(float(value)):
            value = 0.
        result.append(float(value))
    return np.array(result, dtype=float)


def train_router_model(records, *, regularization=2., min_observations=8, min_events=2):
    """Fit a JSON-compatible model from independently collected timed actions.

Required record keys: features, stage, attempted, elapsed_seconds, verified.
An explicit complete=False prevents a claimed verification from becoming an
event. ``censored`` is diagnostic only: all non-events are censored regardless
of a caller's failure label. This avoids silently turning timeouts into global
negative examples. Input names/families/witnesses are never model features.
    """
    if not math.isfinite(float(regularization)) or regularization <= 0:
        raise ValueError("regularization must be positive and finite")
    if min_observations < 2 or min_events < 1:
        raise ValueError("training requires at least two observations and one event")
    groups = {stage: [] for stage in STAGES}
    ignored = dict(untried=0, malformed=0, unsupported_stage=0)
    for row in records:
        if not isinstance(row, dict):
            ignored["malformed"] += 1
            continue
        if row.get("attempted") is not True:
            ignored["untried"] += 1
            continue
        stage = row.get("stage")
        if stage not in groups:
            ignored["unsupported_stage"] += 1
            continue
        features = row.get("features")
        elapsed = row.get("elapsed_seconds")
        if (not isinstance(features, dict) or not isinstance(elapsed, (int, float))
                or not math.isfinite(float(elapsed)) or elapsed <= 0
                or features.get("feature_version", FEATURE_VERSION) != FEATURE_VERSION):
            ignored["malformed"] += 1
            continue
        event = row.get("verified") is True and row.get("complete", True) is not False
        groups[stage].append((_vector(features), float(elapsed), float(event)))
    output = dict(schema=MODEL_VERSION, feature_version=FEATURE_VERSION,
        features=list(MODEL_FEATURES), stages={}, ignored_records=ignored,
        training=dict(regularization=float(regularization), min_observations=int(min_observations),
                      min_events=int(min_events), outcome="time to complete physical verification",
                      censored="all attempted runs without verified success; no eventual-failure inference"))
    for stage, rows in groups.items():
        count, events = len(rows), sum(int(r[2]) for r in rows)
        info = dict(observations=count, events=events, censored=count-events)
        if count < min_observations or events < min_events:
            info.update(status="prior_only", reason="insufficient independent timed events")
            output["stages"][stage] = info
            continue
        raw = np.array([r[0] for r in rows])
        elapsed = np.array([r[1] for r in rows])
        delta = np.array([r[2] for r in rows])
        center, scale = raw.mean(axis=0), raw.std(axis=0)
        scale = np.maximum(scale, .25)
        x = np.column_stack((np.ones(count), (raw-center)/scale))
        prior_intercept = math.log((events+.5)/(elapsed.sum()+.5))
        start = np.r_[prior_intercept, np.zeros(len(MODEL_FEATURES))]

        def objective(beta):
            eta = x@beta
            # Bounds and bounded standardized features keep exponentiation sane.
            safe = np.clip(eta, -60., 40.)
            exposure = elapsed*np.exp(safe)
            shifted = beta.copy()
            shifted[0] -= prior_intercept
            weight = np.r_[.1, np.ones(len(MODEL_FEATURES))]
            loss = np.sum(exposure-delta*safe) + .5*regularization*np.sum(weight*shifted*shifted)
            active = (eta > -60.) & (eta < 40.)
            gradient = x.T@((exposure-delta)*active) + regularization*weight*shifted
            return float(loss), gradient

        fit = minimize(objective, start, jac=True, method="L-BFGS-B",
                       bounds=[(-20., 20.)]+[(-6., 6.)]*len(MODEL_FEATURES),
                       options={"maxiter":200, "ftol":1e-10})
        if not fit.success or not np.isfinite(fit.x).all():
            info.update(status="prior_only", reason="bounded survival fit did not converge")
        else:
            info.update(status="fitted", coefficients=fit.x.tolist(), center=center.tolist(),
                scale=scale.tolist(), minimum=raw.min(axis=0).tolist(), maximum=raw.max(axis=0).tolist(),
                exposure_seconds=float(elapsed.sum()), objective=float(fit.fun), iterations=int(fit.nit))
        output["stages"][stage] = info
    return output


def _validate(model):
    if not isinstance(model, dict) or model.get("schema") != MODEL_VERSION:
        raise ValueError("unsupported router model schema")
    if model.get("feature_version") != FEATURE_VERSION or model.get("features") != list(MODEL_FEATURES):
        raise ValueError("router feature schema mismatch")
    if not isinstance(model.get("stages"), dict):
        raise ValueError("router model has no stage table")
    for stage, row in model["stages"].items():
        if stage not in STAGES or not isinstance(row, dict):
            raise ValueError("unknown router stage")
        for count in ("observations", "events", "censored"):
            value = row.get(count)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError("invalid router observation counts")
        if row["events"]+row["censored"] != row["observations"]:
            raise ValueError("inconsistent router observation counts")
        if row.get("status") not in ("prior_only", "fitted"):
            raise ValueError("unsupported router fit status")
        if row["status"] == "fitted":
            for key in ("coefficients", "center", "scale", "minimum", "maximum"):
                values = row.get(key)
                length = len(MODEL_FEATURES)+int(key == "coefficients")
                if not isinstance(values, list) or len(values) != length or not all(
                        isinstance(v, (int,float)) and math.isfinite(v) for v in values):
                    raise ValueError("invalid router coefficient array")
            if min(row["scale"]) <= 0:
                raise ValueError("invalid router feature scale")
    return model


def save_router_model(model, path):
    _validate(model)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(model, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def load_router_model(path=None):
    """Read an optional bounded local JSON artifact; absence means rule priors.

An explicitly selected malformed artifact raises. The default artifact is also
validated; callers may record a load error and use priors without losing search.
    """
    source = DEFAULT_MODEL_PATH if path is None else Path(path)
    if not source.exists():
        if path is None:
            return None
        raise FileNotFoundError(source)
    if source.stat().st_size > 2*1024**2:
        raise ValueError("router model exceeds 2 MiB limit")
    return _validate(json.loads(source.read_text(encoding="utf-8")))


load_model = load_router_model


def predict_stage(model, stage, features, seconds):
    """Return a learned solve-time estimate or an explicit conservative fallback."""
    row = model.get("stages", {}).get(stage, {}) if isinstance(model, dict) else {}
    count, events = row.get("observations", 0), row.get("events", 0)
    diagnostic = dict(observations=count, events=events, censored=row.get("censored", 0))
    if row.get("status") != "fitted":
        return dict(diagnostic, available=False, reason="no sufficiently trained stage model")
    raw = _vector(features)
    center, scale = np.array(row["center"]), np.array(row["scale"])
    lower, upper = np.array(row["minimum"]), np.array(row["maximum"])
    # Novel representations and substantially different sizes use the rules.
    outside = np.maximum(np.maximum(lower-raw, raw-upper), 0.)/scale
    distance = float(np.max(outside, initial=0.))
    if distance > 3.:
        return dict(diagnostic, available=False, reason="feature range outside training support", distance=distance)
    x = np.r_[1., np.clip((raw-center)/scale, -6., 6.)]
    rate = math.exp(float(np.clip(x@np.array(row["coefficients"]), -20., 20.)))
    available = max(0., float(seconds))
    probability = -math.expm1(-min(700., rate*available))
    # Small data never fully overrides an inspectable prior. This is confidence
    # shrinkage, not a statistical uncertainty interval.
    weight = min(.75, count/(count+24.))*math.exp(-distance)
    return dict(diagnostic, available=True, rate=rate, probability=probability,
                expected_seconds=1./rate, blend_weight=weight, distance=distance,
                reason="regularized right-censored survival estimate")
