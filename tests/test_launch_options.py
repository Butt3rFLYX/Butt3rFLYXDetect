"""Launch options (--camera, --source, --mode, --lang) apply to one run and are not saved."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from core.config import AppConfig, load_config, save_config
from main import apply_overrides, parse_args


@pytest.fixture()
def start(tmp_path):
    """Start the main window like main() does, without a running worker."""
    from PySide6.QtWidgets import QApplication

    from ui.main_window import MainWindow
    from ui.worker import VisionWorker
    app = QApplication.instance() or QApplication([])
    path = tmp_path / "config.json"
    save_config(AppConfig(camera_index=2, performance_mode="ultra"), path)

    def _start(*argv):
        cfg, _ = load_config(path)
        overrides = apply_overrides(cfg, parse_args(argv)[0])
        return MainWindow(cfg, path, VisionWorker(cfg), overrides), path

    yield _start
    app.processEvents()


def test_options_are_used_but_not_saved(start):
    window, path = start("--camera", "0", "--source", "clip.mp4", "--mode", "eco", "--lang", "de")
    used = window.worker.cfg
    assert (used.camera_index, used.camera_source, used.performance_mode, used.language) == (0, "clip.mp4", "eco", "de")
    window._toggle("show_skeleton")         # any change in the app saves the config
    saved, _ = load_config(path)
    assert not saved.show_skeleton
    assert (saved.camera_index, saved.camera_source, saved.performance_mode, saved.language) == (2, "", "ultra", "en")
    window.close()                          # closing saves too
    saved, _ = load_config(path)
    assert (saved.camera_index, saved.camera_source, saved.performance_mode, saved.language) == (2, "", "ultra", "en")


def test_value_changed_in_the_app_is_saved(start):
    window, path = start("--source", "clip.mp4", "--mode", "eco")
    window.cfg.performance_mode = "balanced"        # what the settings dialog does
    window._push_cfg()
    saved, _ = load_config(path)
    assert saved.performance_mode == "balanced"
    assert saved.camera_source == ""
    assert window.cfg.camera_source == "clip.mp4"   # still in use for this run
    window.cfg.performance_mode = "eco"             # changed back on purpose -> saved as well
    window._push_cfg()
    assert load_config(path)[0].performance_mode == "eco"
    window.close()


def test_without_options_everything_is_saved(start):
    window, path = start()
    window.cfg.camera_source = "clip.mp4"
    window.close()
    assert load_config(path)[0].camera_source == "clip.mp4"


def test_saving_the_settings_dialog_keeps_launch_options_out(start, monkeypatch):
    from ui.settings_window import SettingsDialog

    def press_save(dialog):
        dialog.mirror.setChecked(not dialog.mirror.isChecked())
        return 1

    monkeypatch.setattr(SettingsDialog, "exec", press_save)
    window, path = start("--camera", "20", "--source", " clip.mp4 ", "--mode", "eco", "--lang", "de")
    window.open_settings()
    saved, _ = load_config(path)
    assert saved.mirror != AppConfig().mirror
    assert (saved.camera_index, saved.camera_source, saved.performance_mode, saved.language) == (2, "", "ultra", "en")
    window.close()


@pytest.mark.parametrize("index", ["-1", "21"])
def test_camera_index_outside_the_supported_range_is_refused(index):
    with pytest.raises(SystemExit):
        parse_args(["--camera", index])
