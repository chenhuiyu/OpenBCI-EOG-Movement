import sys
import threading
from unittest.mock import Mock
import pytest
from heldout import filter_mode, manifest, confusion
import json


def test_disconnect_cancels_reconnect(monkeypatch):
    monkeypatch.setitem(sys.modules, "serial", Mock())
    import cyton

    timer = Mock()
    monkeypatch.setattr(cyton, "Timer", timer)
    b = cyton.OpenBCICyton.__new__(cyton.OpenBCICyton)
    b._guard = threading.RLock()
    b._timer = None
    b.ser = Mock()
    b.packets_dropped = 0
    b.streaming = True
    b.check_connection(3, 5)
    b.disconnect()
    b.check_connection()
    assert not b.streaming and timer.call_count == 1
    timer.return_value.cancel.assert_called_once()
    b.ser.close.assert_called_once()


def test_wrong_recording_and_filter(tmp_path):
    paths = [tmp_path / f"{i}.csv" for i in range(3)]
    for i, p in enumerate(paths):
        p.write_text(str(i))
    meta = manifest(paths, paths[1], paths[2], "stateful")
    model = tmp_path / "best.keras"
    model.with_suffix(".json").write_text(json.dumps(meta))
    assert filter_mode(model, None) == "stateful"
    with pytest.raises(ValueError, match="mismatch"):
        filter_mode(model, "legacy")
    with pytest.raises(ValueError, match="held-out"):
        confusion(model, paths[0])
    paths[2].write_text("0")
    with pytest.raises(ValueError, match="Duplicate"):
        manifest(paths, paths[1], paths[2], "legacy")
