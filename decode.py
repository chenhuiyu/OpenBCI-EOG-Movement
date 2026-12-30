"""Fit on other files and export cue-level predictions for one recording."""

import argparse
import csv
from pathlib import Path

import numpy as np

from benchmark import candidates, cues, design
from replay import DIRECTIONS


def decode(recording, root, output):
    paths = [
        p
        for p in sorted(root.glob("*.csv"))
        if p.resolve() != recording.resolve()
        and p.read_bytes() != recording.read_bytes()
    ]
    if not paths:
        raise ValueError("No independent training files")
    records = [cues(p, adaptive=True) for p in paths]
    train_x = np.concatenate([x for x, _ in records if len(x)])
    train_y = np.concatenate([y for _, y in records])
    if set(train_y) != set(range(5)):
        raise ValueError("Need training examples from all five directions")
    x, y = cues(recording, adaptive=True)
    if not len(x):
        raise ValueError("No cue contains at least 250 samples")
    key, model = candidates()["motion"]
    model.fit(design(train_x)[key], train_y)
    scores = model.predict_proba(design(x)[key])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["cue_index", "target", "prediction", *DIRECTIONS])
        for i, (target, p) in enumerate(zip(y, scores)):
            writer.writerow([i, DIRECTIONS[target], DIRECTIONS[p.argmax()], *p])
    print(
        f"Scored {len(y)} cue runs from {recording.name} using {len(paths)} other files"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("recording", type=Path)
    cli.add_argument("--root", type=Path, default=Path("data"))
    cli.add_argument("--output", type=Path, default=Path("outputs/cues.csv"))
    decode(**vars(cli.parse_args()))
