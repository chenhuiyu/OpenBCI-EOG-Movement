import numpy as np
import pytest

from getDataFromCSV import process_data, recording_windows


def write(path, labels):
    np.savetxt(
        path,
        np.column_stack((np.arange(len(labels)), np.ones(len(labels)), labels)),
        delimiter=",",
        fmt="%d",
    )


def test_skips_short_runs_and_retains_final_window(tmp_path):
    path = tmp_path / "a.csv"
    write(path, [0] * 459 + [1] * 460 + [2] * 1000)
    x, y, starts, skipped = recording_windows(path)
    assert skipped == 1 and x.shape == (2, 2, 450)
    assert starts.tolist() == [469, 929]
    assert y.tolist() == [1, 2]
    assert np.all(x[:, 1, :] == 0)
    np.testing.assert_allclose(x[:, 0].std(axis=1), 1, atol=1e-6)


def test_never_join_identical_cues_between_files(tmp_path):
    write(tmp_path / "a.csv", [1] * 300)
    write(tmp_path / "b.csv", [1] * 300)
    with pytest.raises(ValueError, match="no complete"):
        process_data(tmp_path)


def test_invalid_direction(tmp_path):
    path = tmp_path / "bad.csv"
    write(path, [5] * 500)
    with pytest.raises(ValueError):
        recording_windows(path)
