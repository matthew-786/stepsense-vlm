"""Evaluation metrics, including the safety metrics that matter for StepSense."""

import numpy as np

from .cues import CUES, INVALID, SAFETY_CRITICAL

LABELS_WITH_INVALID = CUES + [INVALID]


def confusion(y_true, y_pred):
    idx = {c: i for i, c in enumerate(LABELS_WITH_INVALID)}
    m = np.zeros((len(CUES), len(LABELS_WITH_INVALID)), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[idx[t], idx.get(p, idx[INVALID])] += 1
    return m


def per_class(y_true, y_pred):
    out = {}
    for c in CUES:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if tp and (prec + rec) else 0.0
        out[c] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
    return out


def bootstrap_ci(y_true, y_pred, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    t, p = np.array(y_true), np.array(y_pred)
    if len(t) == 0:
        return (float("nan"), float("nan"))
    accs = [(t[s] == p[s]).mean() for s in (rng.integers(0, len(t), len(t)) for _ in range(n))]
    return float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


def summarize(y_true, y_pred, latencies=None):
    y_true, y_pred = list(y_true), list(y_pred)
    n = len(y_true)
    pc = per_class(y_true, y_pred)
    present = [c for c in CUES if pc[c]["support"] > 0]
    crit = [i for i, t in enumerate(y_true) if t in SAFETY_CRITICAL]
    clear = [i for i, t in enumerate(y_true) if t == "CLEAR"]
    veer = [i for i, t in enumerate(y_true) if t in ("VEER_LEFT", "VEER_RIGHT")]
    lo, hi = bootstrap_ci(y_true, y_pred)
    s = {
        "n": n,
        "accuracy": sum(t == p for t, p in zip(y_true, y_pred)) / n if n else float("nan"),
        "acc_ci_low": lo,
        "acc_ci_high": hi,
        "macro_f1": float(np.mean([pc[c]["f1"] for c in present])) if present else float("nan"),
        # Dangerous: truth is STOP/HAZARD but the system says CLEAR (user keeps walking).
        "critical_miss_rate": (sum(y_pred[i] == "CLEAR" for i in crit) / len(crit)) if crit else float("nan"),
        # Annoying: truth is CLEAR but the band vibrates anyway.
        "false_alert_rate": (sum(y_pred[i] != "CLEAR" for i in clear) / len(clear)) if clear else float("nan"),
        # Dangerous: steering the user toward the obstacle side.
        "wrong_direction_rate": (sum({y_true[i], y_pred[i]} == {"VEER_LEFT", "VEER_RIGHT"} for i in veer) / len(veer)) if veer else float("nan"),
        # "Any alert" detection: does the system vibrate when it should (binary alert vs clear)?
        "alert_recall": (sum(y_pred[i] not in ("CLEAR",) for i in range(n) if y_true[i] != "CLEAR") /
                         max(1, sum(t != "CLEAR" for t in y_true))),
        "invalid_rate": sum(p == INVALID for p in y_pred) / n if n else float("nan"),
    }
    for c in CUES:
        s[f"recall_{c}"] = pc[c]["recall"]
    if latencies is not None and len(latencies):
        lat = np.array(latencies, dtype=float)
        s["latency_median_ms"] = float(np.median(lat))
        s["latency_p95_ms"] = float(np.percentile(lat, 95))
    return s
