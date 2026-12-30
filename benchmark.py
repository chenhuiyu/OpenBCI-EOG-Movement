"""Cue-aligned EOG decoding with nested leave-one-recording-out model selection."""

import argparse
from math import gcd
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from benchmark_metrics import measure, report
from getDataFromCSV import csv_process, standardization
from replay import DIRECTIONS


def cues(path, adaptive=False):
    a = np.asarray(csv_process([], path))
    if not a.size or not np.isfinite(a).all() or not np.isin(a[:, -1], range(5)).all():
        raise ValueError("Expected finite, labeled EOG")
    edges = np.r_[0, np.flatnonzero(np.diff(a[:, -1])) + 1, len(a)]
    starts = edges[:-1][np.diff(edges) >= 250]
    if not adaptive:
        return a[starts[:, None] + 10 + np.arange(240), :2].transpose(0, 2, 1), a[
            starts, -1
        ].astype(int)
    # Allow additional time for delayed movement, without touching the next cue.
    windows = []
    for left, right in zip(edges, edges[1:]):
        if right - left < 250:
            continue
        run = a[left + 10 : min(right, left + 460), :2].T
        factor = gcd(run.shape[-1], 240)
        windows.append(
            resample_poly(
                run, 240 // factor, run.shape[-1] // factor, axis=-1, padtype="line"
            )
        )
    return np.array(windows), a[starts, -1].astype(int)


def design(x):
    """Remove slow DC offsets. Keep direction as well as movement magnitude."""
    if x.shape[1:] != (2, 240):
        raise ValueError("Expected two EOG channels with 240 samples")
    z = standardization(x)
    smooth = gaussian_filter1d(x, 4, axis=-1)
    delta = np.diff(smooth, axis=-1)
    bins = smooth.reshape(len(x), 2, 12, 20).mean(-1)
    rel = bins - bins[:, :, :1]
    span = np.ptp(bins, axis=-1)
    shape = standardization(bins)
    peak = np.max(delta, axis=-1)
    trough = np.min(delta, axis=-1)
    stats = np.hstack(
        [
            span,
            peak,
            trough,
            delta.std(-1),
            rel[:, :, -1],
            rel.min(-1),
            rel.max(-1),
            np.argmax(bins, -1),
            np.argmin(bins, -1),
            np.sum((bins - bins.mean(-1, keepdims=True)) ** 2, axis=-1) ** 0.5,
        ]
    )
    return {
        "waveform": z.reshape(len(x), -1),
        "shape": shape.reshape(len(x), -1),
        "motion": np.hstack([stats, rel.reshape(len(x), -1)]),
        "combined": np.hstack([stats, shape.reshape(len(x), -1)]),
    }


def candidates():
    linear = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"),
    )
    rbf = make_pipeline(StandardScaler(), SVC(C=5, class_weight="balanced"))
    trees = ExtraTreesClassifier(
        n_estimators=150, random_state=42, class_weight="balanced"
    )
    return {
        "waveform": ("waveform", linear),
        "shape": ("shape", rbf),
        "motion": ("motion", trees),
        "combined": ("combined", rbf),
    }


def predict(cand, features, y, tr, te):
    key, model = cand
    return clone(model).fit(features[key][tr], y[tr]).predict(features[key][te])


def select(choices, features, y, groups, tr):
    def cv_score(name):
        guesses = np.empty_like(y)
        for group in np.unique(groups[tr]):
            hold = (groups == group) & tr
            guesses[hold] = predict(choices[name], features, y, tr & ~hold, hold)
        return measure(y[tr], guesses[tr], 5)["macro_f1"]

    return max(choices, key=cv_score)


def benchmark(root, output, adaptive=False):
    paths = sorted(root.glob("*.csv"))
    if len(paths) < 3:
        raise ValueError("Need at least three recordings")
    records = [cues(p, adaptive) for p in paths]
    x = np.concatenate([r[0] for r in records])
    y = np.concatenate([r[1] for r in records])
    groups = np.repeat(np.arange(len(paths)), [len(r[1]) for r in records])
    features = design(x)
    choices = candidates()
    folds = []
    for i, p in enumerate(paths):
        te = groups == i
        tr = ~te
        if set(y[tr]) != set(range(5)):
            raise ValueError("Every training fold must contain five directions")
        best = select(choices, features, y, groups, tr)
        models = {
            name: measure(y[te], predict(cand, features, y, tr, te), 5)
            for name, cand in choices.items()
        }
        models["selected"] = models[best]
        models["majority"] = measure(
            y[te], np.full(te.sum(), np.bincount(y[tr]).argmax()), 5
        )
        folds.append({"recording": p.name, "selected": best, "models": models})
        print(p.name, best, len(y[te]), flush=True)
    return report(
        "OpenBCI / adaptive" if adaptive else "OpenBCI / fixed",
        list(DIRECTIONS),
        folds,
        output,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("data"))
    cli.add_argument("--output", type=Path, default=Path("results/benchmark.json"))
    cli.add_argument("--adaptive", action="store_true")
    benchmark(**vars(cli.parse_args()))
