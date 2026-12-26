"""Calibration metrics, a logistic recalibrator, and an answer/defer threshold with a statistical guarantee."""

from __future__ import annotations

import math

import numpy as np


def bins(conf, right, n: int = 10) -> list[dict]:
    """Equal-count bins. Tied confidences stay in one bin, so the result does not depend on row order."""
    conf, right = np.asarray(conf, float), np.asarray(right, float)
    edges = np.unique(np.quantile(conf, np.linspace(0, 1, n + 1)[1:-1]))
    which = np.searchsorted(edges, conf, side="left")
    return [{"n": int((which == b).sum()), "confidence": float(conf[which == b].mean()), "accuracy": float(right[which == b].mean())}
            for b in np.unique(which)]


def ece(conf, right, n: int = 10) -> float:
    """Average gap between confidence and accuracy, weighted by bin size."""
    return sum(b["n"] * abs(b["confidence"] - b["accuracy"]) for b in bins(conf, right, n)) / len(conf)


def brier(conf, right) -> float:
    return float(np.mean((np.asarray(conf, float) - np.asarray(right, float)) ** 2))


def auroc(conf, right) -> float:
    """Chance that a correct answer has higher confidence than a wrong one. Ties count half."""
    conf, right = np.asarray(conf, float), np.asarray(right, bool)
    good, bad = conf[right], conf[~right]
    if not len(good) or not len(bad):
        return float("nan")
    return float(np.mean((good[:, None] > bad[None]) + 0.5 * (good[:, None] == bad[None])))


def interval(fn, conf, right, reps: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval over questions."""
    conf, right, rng = np.asarray(conf, float), np.asarray(right), np.random.default_rng(seed)
    vals = [fn(conf[i], right[i]) for i in rng.integers(0, len(conf), (reps, len(conf)))]
    return tuple(float(v) for v in np.nanquantile(vals, [0.025, 0.975]))


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 0.01, 0.99)
    return np.log(p / (1 - p))


class Logistic:
    """Logistic regression with a small ridge penalty, fitted by Newton's method.

    Steps that make the fit worse are halved. Without that, Newton's method can overshoot and never come back when
    nearly every answer is right and a feature takes only a few values.
    """

    def __init__(self, ridge: float = 1.0):
        self.ridge = ridge

    def fit(self, x, y) -> "Logistic":
        x = np.asarray(x, float).reshape(len(y), -1)
        self.mean, self.std = x.mean(0), np.where(x.std(0) > 0, x.std(0), 1.0)
        z, y = np.c_[np.ones(len(y)), (x - self.mean) / self.std], np.asarray(y, float)
        penalty = np.diag([0.0] + [self.ridge] * x.shape[1])
        self.w = np.zeros(z.shape[1])
        self.w[0] = math.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5))

        def loss(w):
            return np.logaddexp(0, -np.where(y > 0, 1, -1) * (z @ w)).sum() + 0.5 * w @ penalty @ w

        for _ in range(100):
            p = 1 / (1 + np.exp(-z @ self.w))
            step = np.linalg.solve(z.T @ (z * (p * (1 - p))[:, None]) + penalty + 1e-9 * np.eye(len(self.w)), z.T @ (y - p) - penalty @ self.w)
            while np.abs(step).max() > 1e-9 and loss(self.w + step) > loss(self.w):
                step = step / 2
            self.w += step
            if np.abs(step).max() < 1e-8:
                break
        return self

    def predict(self, x) -> np.ndarray:
        x = np.asarray(x, float)
        x = x.reshape(-1, len(self.mean))
        return 1 / (1 + np.exp(-np.c_[np.ones(len(x)), (x - self.mean) / self.std] @ self.w))


def upper_bound(wrong: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided upper limit on an error rate."""
    if n == 0 or wrong >= n:
        return 1.0

    def cdf(p: float) -> float:
        return sum(math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * math.log(p) + (n - k) * math.log1p(-p))
                   for k in range(wrong + 1))

    lo, hi = wrong / n, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if 0 < mid and cdf(mid) > alpha else (lo, mid)
    return hi


def choose_threshold(conf, right, max_error: float, alpha: float = 0.05, start: int = 60) -> float | None:
    """Lowest confidence at which answering keeps the error rate under max_error, with 1 - alpha certainty.

    Thresholds are tested from strict to loose and testing stops at the first failure. Because the order is fixed in
    advance, testing many thresholds does not weaken the guarantee. It holds for new questions like the calibration ones.
    None means no threshold passed, so the system should not answer on its own. Testing starts once a threshold accepts
    `start` questions, because with fewer than that a mistake or two ends the search. That choice uses only how many
    were accepted, never which were wrong, so it does not affect the guarantee.
    """
    conf, right = np.asarray(conf, float), np.asarray(right, bool)
    best = None
    for t in np.arange(0.99, 0.0, -0.01):
        keep = conf >= t - 1e-9
        if keep.sum() < start:
            continue
        if upper_bound(int((~right[keep]).sum()), int(keep.sum()), alpha) > max_error:
            break
        best = float(t)
    return best
