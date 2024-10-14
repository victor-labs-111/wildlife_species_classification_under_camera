"""Selective classification: accept confident predictions, send the rest to
a person.

coverage       = accepted / total
selective risk = wrong among accepted / accepted
"""
import numpy as np


def coverage_risk(correct, accepted):
    correct = np.asarray(correct, dtype=bool)
    accepted = np.asarray(accepted, dtype=bool)
    n = len(correct)
    k = int(accepted.sum())
    wrong = int((~correct & accepted).sum())
    return {
        "n": n,
        "accepted": k,
        "wrong_accepted": wrong,
        "coverage": k / n,
        "selective_risk": wrong / n,
        # error left over if every reviewed item ends up correct
        "residual_error": wrong / n,
    }


def threshold_for_coverage(conf, target):
    """threshold t so that accepting conf >= t keeps about `target` of the items"""
    conf = np.asarray(conf, dtype=float)
    k = int(np.floor(target * len(conf)))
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
