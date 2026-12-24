"""The Ultralytics library must not send usage statistics while the app runs."""
import sys
import types

import numpy as np
import pytest

from core.pose_detector import PoseDetector
from core.usage_statistics import disable_usage_statistics

MODEL = "models/yolo11n-pose.pt"


@pytest.fixture
def library_events(monkeypatch):
    """The library's own sender, switched on as in a normal start. Nothing really leaves the computer."""
    module = pytest.importorskip("ultralytics.utils.events")
    sent = []
    monkeypatch.setattr(module, "_post", lambda *args, **kwargs: sent.append(args))
    monkeypatch.setattr(module.events, "enabled", True)  # the library switches it off by itself in tests
    monkeypatch.setattr(module.events, "events", [])
    monkeypatch.setattr(module.events, "t", 0.0)
    return module.events, sent


def test_detection_sends_no_statistics(library_events):
    events, sent = library_events
    detector = PoseDetector(MODEL, device="cpu", imgsz=320, allow_download=False)
    detector.load()
    detector.detect(np.zeros((240, 320, 3), np.uint8))
    assert events.enabled is False
    assert events.events == []
    assert sent == []


def test_saved_library_settings_stay_unchanged(library_events):
    from ultralytics import SETTINGS
    before = dict(SETTINGS)
    assert disable_usage_statistics() is True
    assert dict(SETTINGS) == before


def test_older_library_versions(monkeypatch):
    sender = types.SimpleNamespace(enabled=True)
    monkeypatch.setitem(sys.modules, "ultralytics.utils.events", None)  # import fails
    monkeypatch.setitem(sys.modules, "ultralytics.hub.utils", types.SimpleNamespace(events=sender))
    assert disable_usage_statistics() is True
    assert sender.enabled is False


def test_warns_if_the_sender_is_not_found(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "ultralytics.utils.events", None)
    monkeypatch.setitem(sys.modules, "ultralytics.hub.utils", None)
    assert disable_usage_statistics() is False
    assert "yolo settings sync=False" in capsys.readouterr().out
