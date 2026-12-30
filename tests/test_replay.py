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


def test_stream_stride_and_buffer():
    import runpy

    cls = runpy.run_path("10-OnlinePredict.py")["SlidingPredictor"]
    calls = []

    def net(x, training):
        calls.append(x.shape)
        return np.array([[1, 0, 0, 0, 0]])

    stream = cls(net)
    predicted = [i for i in range(1, 551) if stream.update([i, -i]) is not None]
    assert predicted == [450, 500, 550]
    assert calls == [(1, 2, 450)] * 3


def test_adaptive_window_never_sees_next_cue(tmp_path):
    from benchmark import cues

    path = tmp_path / "cues.csv"
    write(path, [0] * 250 + [1] * 460 + [2] * 249)
    x, y = cues(path, adaptive=True)
    assert y.tolist() == [0, 1] and x.shape == (2, 2, 240)
    np.testing.assert_allclose(x[0, 0], np.arange(10, 250))
    assert x[1, 0].min() > 250
