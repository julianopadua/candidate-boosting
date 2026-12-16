"""Selection uses empirical risk, never a sum of native split gains."""
import numpy as np
from scipy.special import expit


def loss(y, margin, classification):
    y, margin = np.asarray(y, dtype=float), np.asarray(margin, dtype=float)
    value = np.mean(np.logaddexp(0., margin) - y * margin) if classification else np.mean((margin-y)**2)/2
    if not np.isfinite(value):
        raise FloatingPointError("Nonfinite empirical loss")
    return float(value)


def derivatives(y, margin, classification):
    if classification:
        p = expit(np.asarray(margin, dtype=float))
        return p-y, p*(1-p)
    return np.asarray(margin, dtype=float)-y, np.ones(len(y))


def redundancy(update, history, hessian, metric):
    if not history:
        return 0.
    u = np.asarray(update, dtype=float)
    old = np.asarray(history, dtype=float)
    if metric == "pearson":
        u = u-u.mean()
        old = old-old.mean(axis=1, keepdims=True)
        weight = np.ones(len(u))
    elif metric == "cosine":
        weight = np.ones(len(u))
    elif metric == "hessian":
        weight = np.asarray(hessian, dtype=float)
    else:
        raise ValueError("Unknown redundancy metric")
    norm = np.sqrt(np.dot(u * weight, u))
    old_norms = np.sqrt(np.sum(old * old * weight, axis=1))
    if norm <= 1e-15:
        return 1.
    valid = old_norms > 1e-15
    if not valid.any():
        return 0.
    similarities = np.abs(old[valid] @ (weight*u))/(old_norms[valid]*norm)
    return float(np.clip(np.max(similarities), 0., 1.))


def select(gains, scores, fraction=1., diversity=False, tolerance=0.):
    gains, scores = np.asarray(gains, dtype=float), np.asarray(scores, dtype=float)
    if not np.isfinite(gains).all() or not np.isfinite(scores).all():
        raise FloatingPointError("Nonfinite candidate criterion")
    best = float(gains.max())
    admissible = np.flatnonzero((gains > tolerance) & (gains >= fraction*best))
    if not len(admissible):
        return None
    return int(min(admissible, key=lambda i: (scores[i] if diversity else 0., -gains[i], i)))
