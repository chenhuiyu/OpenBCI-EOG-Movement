"""Repeat the adaptive motion model across fixed leave-recording-out splits."""

from pathlib import Path
import numpy as np
from benchmark import candidates, cues, design
from benchmark_metrics import measure, report
from replay import DIRECTIONS


def main():
    paths = sorted(Path("data").glob("*.csv"))
    records = [cues(path, adaptive=True) for path in paths]
    x = design(np.concatenate([r[0] for r in records]))["motion"]
    y = np.concatenate([r[1] for r in records])
    group = np.repeat(np.arange(len(paths)), [len(r[1]) for r in records])
    folds = []
    for i, path in enumerate(paths):
        test = group == i
        models = {}
        for seed in (7, 42, 123):
            clf = candidates()["motion"][1].set_params(random_state=seed)
            pred = clf.fit(x[~test], y[~test]).predict(x[test])
            models[f"seed_{seed}"] = measure(y[test], pred, 5)
        folds.append({"recording": path.name, "models": models})
    report(
        "OpenBCI / adaptive motion seeds",
        list(DIRECTIONS),
        folds,
        "results/stability.json",
    )


if __name__ == "__main__":
    main()
