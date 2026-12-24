"""Settings dialog and export dialog of the main window."""
import os
from dataclasses import asdict, replace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from core.config import AppConfig


@pytest.fixture()
def window(tmp_path):
    from PySide6.QtWidgets import QApplication

    from ui.main_window import MainWindow
    from ui.worker import VisionWorker
    app = QApplication.instance() or QApplication([])
    cfg = AppConfig(log_dir=str(tmp_path))
    win = MainWindow(cfg, tmp_path / "config.json", VisionWorker(cfg))
    yield win
    win.close()
    app.processEvents()


@pytest.mark.parametrize("values", [
    {"tracking_sensitivity": 0.29},
    {"tracking_sensitivity": 0.58},
    {"target_fps": 1, "pose_confidence": 0.05, "keypoint_confidence": 0.05, "gesture_hold_seconds": 0.2},
    {"target_fps": 240, "pose_confidence": 0.95, "keypoint_confidence": 0.95, "min_event_duration": 10.0},
])
def test_saving_without_edits_keeps_every_valid_value(window, values):
    from ui.settings_window import SettingsDialog
    cfg = replace(AppConfig(), **values)
    assert cfg.validate() == []
    assert asdict(SettingsDialog(cfg, window).result_config()) == asdict(cfg)


def test_only_one_settings_dialog_at_a_time(window, monkeypatch):
    """The open dialog still lets gesture commands through; they must not stack a second one."""
    from ui.settings_window import SettingsDialog
    opened = []

    def show(dialog):
        opened.append(dialog)
        if len(opened) < 3:
            window.on_command("open_settings")
        return 0

    monkeypatch.setattr(SettingsDialog, "exec", show)
    window.open_settings()
    assert len(opened) == 1
    window.open_settings()                  # closed again -> can be opened again
    assert len(opened) == 2
