import json
from pathlib import Path

import numpy as np

from benchmark_metrics import scores


def test_recording_reports():
    for path in Path("results").glob("*.json"):
        data = json.loads(path.read_text())
        assert len({f["recording"] for f in data["folds"]}) == 4
        for name, pooled in data["pooled"].items():
            m = sum(np.array(f["models"][name]["confusion"]) for f in data["folds"])
            assert m.sum() == 97
            assert np.isclose(scores(m)["accuracy"], pooled["accuracy"])
