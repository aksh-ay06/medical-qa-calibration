"""Turns recorded replies into confidence scores and measures them."""

from __future__ import annotations

from collections import Counter

import numpy as np

from .llm import NONE_FIT
from .metrics import Logistic, auroc, bins, brier, choose_threshold, ece, interval, logit, upper_bound

SAMPLES = 5
MAX_ERROR = 0.10
SIGNALS = {
    "stated": "Haiku's own confidence",
    "recalibrated": "Haiku's confidence, recalibrated",
    "agreement": "Agreement across 5 Haiku answers",
    "cross_check": "Whether Sonnet gives the same answer",
    "combined": "All three combined",
    "sonnet": "Sonnet alone, its own confidence",
}


def features(questions: list[dict], asker) -> dict[str, np.ndarray]:
    """Haiku's first reply is always the answer being judged. The other replies only inform its confidence.

    A model that picks no listed option has declined, so its confidence and every agreement score are set to 0.
    """
    rows = []
    for q in questions:
        replies = [asker.ask(q, "haiku", s) for s in range(SAMPLES)]
        sonnet, first = asker.ask(q, "sonnet"), replies[0]
        gave, sonnet_gave = first["answer"] != NONE_FIT, sonnet["answer"] != NONE_FIT
        rows.append({"right": first["answer"] == q["answer"], "stated": first["confidence"] * gave,
                     "agreement": Counter(r["answer"] for r in replies)[first["answer"]] / SAMPLES * gave,
                     "same": float(gave and sonnet["answer"] == first["answer"]), "sonnet_stated": sonnet["confidence"] * sonnet_gave,
                     "sonnet_right": sonnet["answer"] == q["answer"], "gave": gave, "sonnet_gave": sonnet_gave})
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def matrix(f: dict, signal: str) -> np.ndarray:
    cols = {"recalibrated": [logit(f["stated"])], "agreement": [f["agreement"]], "cross_check": [f["same"]],
            "combined": [logit(f["stated"]), f["agreement"], f["same"]]}
    return np.column_stack(cols[signal])


def confidences(f: dict, cal: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """(confidence, correct) for each signal. Everything fitted is fitted on the calibration set only."""
    out = {"stated": (f["stated"], f["right"]), "sonnet": (f["sonnet_stated"], f["sonnet_right"])}
    for s in ("recalibrated", "agreement", "cross_check", "combined"):
        out[s] = (Logistic().fit(matrix(cal, s), cal["right"]).predict(matrix(f, s)), f["right"])
    return {s: out[s] for s in SIGNALS}


def crossfit(cal: dict, folds: int = 5) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Out-of-fold confidences, so thresholds are not chosen on questions the recalibrator was fitted to."""
    n = len(cal["right"])
    fold, out = np.arange(n) % folds, {}
    for k in range(folds):
        rest, held = ({name: v[pick] for name, v in cal.items()} for pick in (fold != k, fold == k))
        for s, (c, r) in confidences(held, rest).items():
            conf, right = out.setdefault(s, (np.zeros(n), np.zeros(n, bool)))
            conf[fold == k], right[fold == k] = c, r
    return out


def report(feats: dict[str, dict], reps: int = 1000) -> dict:
    cal = feats["calibration"]
    thresholds = {s: choose_threshold(c, r, MAX_ERROR) for s, (c, r) in crossfit(cal).items()}
    sets = {}
    for name in ("test", "harder", "no_answer"):
        sets[name] = {}
        for s, (c, r) in confidences(feats[name], cal).items():
            t = thresholds[s]
            gave = feats[name]["sonnet_gave" if s == "sonnet" else "gave"]
            keep = (c >= t - 1e-9) & gave if t is not None else np.zeros(len(c), bool)
            wrong = int((~r[keep]).sum())
            row = {"n": len(r), "accuracy": float(r.mean()), "mean_confidence": float(c.mean()), "ece": ece(c, r), "ece_ci": interval(ece, c, r, reps),
                   "brier": brier(c, r), "none_fit": int((~gave).sum()), "answered": int(keep.sum()), "wrong_answered": wrong, "wrong_upper_95": upper_bound(wrong, int(keep.sum())), "bins": bins(c, r)}
            if name != "no_answer":
                row |= {"auroc": auroc(c, r), "auroc_ci": interval(auroc, c, r, reps)}
            sets[name][s] = row
    return {"max_error": MAX_ERROR, "calibration_n": len(cal["right"]), "calibration_accuracy": float(cal["right"].mean()), "thresholds": thresholds, "sets": sets}


def tables(rep: dict) -> str:
    out = []
    for name, rows in rep["sets"].items():
        out += ["", f"{name} ({next(iter(rows.values()))['n']} questions)", "",
                "| Confidence from | Accuracy | Mean confidence | Calibration error (95% CI) | AUROC | Answered | Wrong when answered |", "|---|---|---|---|---|---|---|"]
        for s, r in rows.items():
            lo, hi = r["ece_ci"]
            wrong = f"{r['wrong_answered']} ({r['wrong_answered'] / r['answered']:.0%})" if r["answered"] else "n/a"
            out.append(f"| {SIGNALS[s]} | {r['accuracy']:.0%} | {r['mean_confidence']:.0%} | {r['ece']:.3f} ({lo:.3f} to {hi:.3f}) | "
                       f"{format(r['auroc'], '.2f') if 'auroc' in r else 'n/a'} | {r['answered']}/{r['n']} | {wrong} |")
    return "\n".join(out)
