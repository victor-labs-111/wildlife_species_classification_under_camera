"""Selective classification: accept confident predictions, send the rest to
a person.

coverage       = accepted / total
selective risk = wrong among accepted / accepted   (undefined if nothing is accepted)
"""
import math

import numpy as np


def coverage_risk(correct, accepted):
    correct = np.asarray(correct, dtype=bool)
    accepted = np.asarray(accepted, dtype=bool)
    if correct.shape != accepted.shape:
        raise ValueError("correct and accepted must have the same shape")
    n = len(correct)
    k = int(accepted.sum())
    wrong = int((~correct & accepted).sum())
    return {
        "n": n,
        "accepted": k,
        "wrong_accepted": wrong,
        "coverage": k / n if n else math.nan,
        # None, not 0: with nothing accepted the risk is undefined
        "selective_risk": wrong / k if k else None,
        # error left over if every reviewed item ends up correct
        "residual_error": wrong / n if n else math.nan,
    }


def threshold_for_coverage(conf, target):
    """Smallest threshold t such that accepting conf >= t keeps about
    `target` of the items (ties can push it a little above)."""
    conf = np.asarray(conf, dtype=float)
    if not 0.0 <= target <= 1.0:
        raise ValueError("target coverage must be in [0, 1]")
    k = int(math.floor(target * len(conf)))
    if k == 0:
        return math.inf
    return float(np.sort(conf)[::-1][k - 1])


def accept(conf, t):
    return np.asarray(conf, dtype=float) >= t


def risk_coverage_curve(conf, correct):
    """Risk at every coverage level when accepting the k most confident."""
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    order = np.argsort(-conf, kind="stable")
    wrong = np.cumsum(~correct[order])
    k = np.arange(1, len(conf) + 1)
    return k / len(conf), wrong / k


def aurc(conf, correct):
    """Area under the risk-coverage curve (lower is better)."""
    _, risk = risk_coverage_curve(conf, correct)
    return float(risk.mean())
