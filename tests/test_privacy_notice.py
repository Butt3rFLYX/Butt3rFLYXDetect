"""The privacy notice appears before the camera and the models start, and the choice is respected."""
import json
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import main
from core.config import AppConfig, load_config, save_config


@pytest.fixture()
def launch(tmp_path, monkeypatch):
    """Run main() up to the point where the worker is created. Returns (exit code, worker configs, config path)."""
    from PySide6.QtWidgets import QApplication

    import ui.privacy_notice as pn
    import ui.worker
    app = QApplication.instance() or QApplication([])
    path = tmp_path / "config.json"
    shown, started = [], []

    class Started(Exception):
        pass

    def fake_worker(cfg):
        started.append((cfg.enable_hands, cfg.enable_head))
        raise Started

    monkeypatch.setattr(ui.worker, "VisionWorker", fake_worker)
    monkeypatch.setattr("PySide6.QtWidgets.QApplication", lambda *args: app)   # only one may exist

    def _launch(button, *argv, cfg=None):
        if cfg is not None:
            save_config(cfg, path)

        def fake_exec(dialog):
            shown.append(dialog)
            assert started == []            # nothing may run before the answer
            if button:
                getattr(dialog, button).click()
            else:
                dialog.reject()             # Escape or closing the window
        monkeypatch.setattr(pn.PrivacyNotice, "exec", fake_exec)
        code = None
        try:
            code = main.main(["--config", str(path), "--source", "clip.mp4", "--no-intro", *argv])
        except Started:
            pass
        return code, started, shown, path

    yield _launch
    app.processEvents()


@pytest.mark.parametrize("button, modules", [("b_body", (False, False)), ("b_all", (True, True))])
def test_choice_is_used_and_saved(launch, button, modules):
    _, started, shown, path = launch(button)
    assert len(shown) == 1
    assert started == [modules]
    saved = load_config(path)[0]
    assert saved.privacy_notice_answered
    assert (saved.enable_hands, saved.enable_head) == modules
    assert saved.camera_source == ""        # launch options are still not saved


@pytest.mark.parametrize("button", ["b_quit", None])
def test_without_a_choice_nothing_starts(launch, button):
    code, started, _, path = launch(button)
    assert code == 0
    assert started == []
    assert not load_config(path)[0].privacy_notice_answered     # asks again next time


def test_shown_only_once(launch):
    _, started, shown, _ = launch(None, cfg=AppConfig(privacy_notice_answered=True, enable_hands=False))
    assert shown == []
    assert started == [(False, True)]


def test_existing_config_without_the_field_is_asked(launch, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"mirror": False}), encoding="utf-8")
    _, _, shown, path = launch("b_body")
    assert len(shown) == 1
    assert load_config(path)[0].mirror is False


def test_language_option_applies_to_the_notice(launch):
    _, _, shown, path = launch("b_body", "--lang", "de")
    assert shown[0].b_body.text() == "Nur Körper"
    assert load_config(path)[0].language == "en"


def test_notice_is_freed_after_the_answer():
    """A leftover reference from its own buttons made Python crash when the app or the tests ended."""
    import weakref

    from PySide6.QtWidgets import QApplication

    from ui.privacy_notice import PrivacyNotice
    app = QApplication.instance() or QApplication([])
    notice = PrivacyNotice()
    notice.b_body.click()
    assert notice.choice == "body"
    freed = weakref.ref(notice)
    del notice
    assert freed() is None
    app.processEvents()
