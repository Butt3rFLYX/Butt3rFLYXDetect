"""Settings dialog and export dialog of the main window."""
import json
import os
from dataclasses import asdict, replace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from core.action_engine import EventRecord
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


def test_skeleton_gesture_does_not_change_the_setting_behind_the_open_dialog(window, monkeypatch):
    """Save would silently undo it, because the dialog holds its own copy of the setting."""
    from ui.settings_window import SettingsDialog
    seen = []

    def show(_dialog):
        window.on_command("toggle_skeleton")
        seen.append(window.cfg.show_skeleton)
        return 1                            # Save

    monkeypatch.setattr(SettingsDialog, "exec", show)
    window.open_settings()
    assert seen == [True] and window.cfg.show_skeleton is True
    window.on_command("toggle_skeleton")    # works again after closing
    assert window.cfg.show_skeleton is False


def test_lost_camera_clears_the_live_values(window):
    from ui.view_model import PersonView
    window.persons.update_views([PersonView(1, "PERSON 001", 0.9, "active", 3.0)], "en")
    assert list(window.persons.cards) == [1]
    window.top.persons, window.top.fps = 1, 30.0
    window.on_camera(False, "Camera signal lost - reconnecting...")
    assert window.persons.cards == {}
    assert (window.top.persons, window.top.fps) == (0, 0.0)


@pytest.fixture()
def export_as(window, monkeypatch):
    """Run the export as if the user had chosen this path and file type; returns the shown warnings."""
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    window.history = [EventRecord("2026-12-24T10:00:00.000", 1, "entered", "entered", "PERSON 001 ENTERED FRAME")]
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _parent, _title, text: warnings.append(text))

    def run(path, file_type):
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: (str(path), file_type))
        window.export()
        return warnings

    return run


@pytest.mark.parametrize("name", ["events", "events.v2"])
def test_export_name_without_a_known_ending_uses_the_chosen_type(export_as, tmp_path, name):
    assert export_as(tmp_path / name, "CSV (*.csv)") == []
    assert (tmp_path / f"{name}.csv").read_text(encoding="utf-8").startswith("timestamp,")


def test_export_ending_wins_over_the_chosen_type(export_as, tmp_path):
    assert export_as(tmp_path / "events.json", "CSV (*.csv)") == []
    assert json.loads((tmp_path / "events.json").read_text(encoding="utf-8"))[0]["person_id"] == 1


def test_export_never_replaces_a_file_the_user_did_not_confirm(export_as, tmp_path):
    """The dialog only asked about "events", not about "events.csv"."""
    (tmp_path / "events.csv").write_text("old")
    assert "events.csv" in export_as(tmp_path / "events", "CSV (*.csv)")[0]
    assert (tmp_path / "events.csv").read_text() == "old"


def test_export_dialog_starts_with_the_configured_format(window, export_as, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    asked = []
    window.cfg.export_format = "sqlite"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: asked.append(args) or ("", ""))
    window.export()
    default, filters, selected = asked[0][2:5]
    assert default.endswith(".db")
    assert selected == "SQLite (*.db)"
    assert selected in filters.split(";;")
