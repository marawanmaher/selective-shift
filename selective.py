"""Evaluate a fixed acceptance rule on paired, ordered examples."""
from fractions import Fraction
from math import ceil

import numpy as np


def _scores(values):
    scores = np.asarray(values, dtype=float)
    if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("expected a nonempty vector of finite scores")
    return scores


def cutoff(calibration, target):
    """Smallest accepted score for a target fraction, retaining all ties."""
    scores = _scores(calibration)
    if not 0 < target <= 1:
        raise ValueError("target must be in (0, 1]")
    if target == 1:
        return -np.inf  # Forced-answer baseline, also for out-of-range scores.
    k = ceil(Fraction(str(target)) * scores.size)
    return np.partition(scores, -k)[-k]


def outcomes(labels, predictions, confidence, threshold):
    """Return one of 'correct', 'wrong', 'defer' per input, in input order."""
    y, pred = np.asarray(labels), np.asarray(predictions)
    score = _scores(confidence)
    if y.shape != score.shape or pred.shape != score.shape:
        raise ValueError("labels, predictions and scores must have the same shape")
    if np.isnan(threshold):
        raise ValueError("undefined threshold")
    return np.where(score >= threshold, np.where(y == pred, "correct", "wrong"), "defer")


STATES = ("correct", "wrong", "defer")


def paired(reference, current):
    """Cross-tabulate matched outcomes. The caller is responsible for alignment."""
    a, b = np.asarray(reference), np.asarray(current)
    if a.ndim != 1 or not a.size or a.shape != b.shape:
        raise ValueError("provide nonempty aligned vectors")
    if not (np.isin(a, STATES).all() and np.isin(b, STATES).all()):
        raise ValueError("unrecognised decision")
    return {f"{x}_to_{y}": int(((a == x) & (b == y)).sum())
            for x in STATES for y in STATES}


def summary(decisions):
    """Return exact counts. The selective error is undefined at zero coverage."""
    values = np.asarray(decisions)
    if values.ndim != 1 or not values.size or not np.isin(values, STATES).all():
        raise ValueError("expected a nonempty decision vector")
    accepted = int((values != "defer").sum())
    errors = int((values == "wrong").sum())
    return dict(n=values.size, accepted=accepted, errors=errors,
                coverage=accepted / values.size,
                selective_error=errors / accepted if accepted else None)
