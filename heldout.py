"""Bind a checkpoint to its acquisition filter and independent test recording."""

import hashlib
import json
from pathlib import Path
import numpy as np
from getDataFromCSV import recording_windows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(paths, validation, test, mode):
    fingerprints = {p: digest(p) for p in paths}
    if len(set(fingerprints.values())) != len(paths):
        raise ValueError("Duplicate recording contents across files")
    return {
        "filter": mode,
        "test": fingerprints[test],
        "validation": fingerprints[validation],
        "train": [v for p, v in fingerprints.items() if p not in (validation, test)],
    }


def filter_mode(model, requested):
    path = model.with_suffix(".json")
    if path.exists():
        mode = json.loads(path.read_text())["filter"]
        if mode not in ("legacy", "stateful") or requested not in (None, mode):
            raise ValueError("Acquisition filter mismatch")
        return mode
    if requested is None and model.name != "best_model.h5":
        raise ValueError("Specify --filter for an external checkpoint without metadata")
    return requested or "legacy"


def confusion(model, recording):
    meta = json.loads(model.with_suffix(".json").read_text())
    key = digest(recording)
    if key != meta["test"] or key in [meta["validation"], *meta["train"]]:
        raise ValueError("Expected the held-out recording for this checkpoint")
    if digest(model) != meta["checkpoint"]:
        raise ValueError("Checkpoint differs from training manifest")
    x, y, *_ = recording_windows(recording)
    if not len(y):
        raise ValueError("Empty test recording")
    from tensorflow import keras

    probs = keras.models.load_model(model, compile=False)(x, training=False).numpy()
    if probs.shape != (len(y), 5) or not np.isfinite(probs).all():
        raise ValueError("Expected five finite scores")
    cm = np.zeros((5, 5), dtype=int)
    np.add.at(cm, (y, probs.argmax(axis=1)), 1)
    return cm
