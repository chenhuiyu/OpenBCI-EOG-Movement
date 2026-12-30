import csv
from pathlib import Path

import numpy as np


def csv_process(data, filepath):
    with open(filepath, mode="r", encoding="utf-8", newline="") as f:
        # 此处读取到的数据是将每行数据当做列表返回的
        reader = csv.reader(f)
        for row in reader:
            data.append([float(row[0]), float(row[1]), int(row[-1])])
    return data


def standardization(data):
    """Normalize each channel independently and keep flat channels finite."""
    x = np.asarray(data, dtype=np.float64)
    scale = x.std(axis=-1, keepdims=True)
    return (x - x.mean(axis=-1, keepdims=True)) / np.where(scale > 0, scale, 1)


def recording_windows(path):
    """Return one complete 450-sample window per eligible constant-label run."""
    raw = np.asarray(csv_process([], path), dtype=np.float64)
    if (
        not raw.size
        or not np.isfinite(raw).all()
        or not np.isin(raw[:, -1], range(5)).all()
    ):
        raise ValueError(f"{path}: expected finite samples and direction IDs 0..4")
    cuts = np.r_[0, np.flatnonzero(np.diff(raw[:, -1])) + 1, len(raw)]
    starts = cuts[:-1][np.diff(cuts) >= 460] + 10
    indices = starts[:, None] + np.arange(450)
    windows = raw[indices, :2].transpose(0, 2, 1)
    return (
        standardization(windows),
        raw[starts, -1].astype(int),
        starts,
        len(cuts) - 1 - len(starts),
    )


def process_data(data_path="data"):
    records = [recording_windows(p) for p in sorted(Path(data_path).glob("*.csv"))]
    if not any(len(record[0]) for record in records):
        raise ValueError(f"{data_path}: no complete labeled windows")
    return np.concatenate([r[0] for r in records]), np.concatenate(
        [r[1] for r in records]
    )


def split_train_test():
    data, label = process_data()
    shuffled_indices = np.random.permutation(len(data))
    test_set_size = int(len(data) * 0.2)
    test_indices = shuffled_indices[:test_set_size]
    train_indices = shuffled_indices[test_set_size:]
    x_train = data[train_indices]
    y_train = label[train_indices]
    x_test = data[test_indices]
    y_test = label[test_indices]

    return x_train, y_train, x_test, y_test
