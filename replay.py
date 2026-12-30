"""Replay labeled EOG recordings offline with the bundled classifier."""

import argparse
import csv
from pathlib import Path

import numpy as np

from getDataFromCSV import recording_windows

DIRECTIONS = ("forward", "right", "left", "up", "down")


def replay(data, model, output):
    from tensorflow import keras

    paths = sorted(data.glob("*.csv")) if data.is_dir() else [data]
    if not paths:
        raise FileNotFoundError(f"No CSV files under {data}")
    classifier = keras.models.load_model(model, compile=False)
    rows = []
    for path in paths:
        x, y, starts, skipped = recording_windows(path)
        print(f"{path.name}: {len(x)} windows, {skipped} short runs skipped")
        if not len(x):
            continue
        scores = classifier(x, training=False).numpy()
        if scores.shape != (len(x), 5) or not np.isfinite(scores).all():
            raise ValueError("Expected five finite class probabilities per window")
        for start, label, score in zip(starts, y, scores):
            rows.append(
                [
                    path.name,
                    start,
                    DIRECTIONS[label],
                    DIRECTIONS[score.argmax()],
                    *score,
                ]
            )
    if not rows:
        raise ValueError("No run had the required 460 samples")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "recording",
                "start_sample",
                "cue",
                "prediction",
                *[f"p_{d}" for d in DIRECTIONS],
            ]
        )
        w.writerows(rows)
    print(f"Wrote {len(rows)} predictions to {output}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--model", type=Path, default=Path("best_model.h5"))
    cli.add_argument("--output", type=Path, default=Path("outputs/replay.csv"))
    replay(**vars(cli.parse_args()))
