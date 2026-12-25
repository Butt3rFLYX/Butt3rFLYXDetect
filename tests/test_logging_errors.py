"""Event logging must fail visibly and cleanly, never crash the analysis worker."""
import errno
import sqlite3

import pytest

from core.action_engine import EventRecord
from core.config import AppConfig
from logging_system import event_logger
from logging_system.event_logger import DB_NAME, EventLogger


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _event(t=1.0):
    return EventRecord(timestamp="2026-12-20T13:00:00", person_id=1, event_type="state",
                       label="standing", text="P1 standing", t=t)


def _corrupt_db(log_dir):
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / DB_NAME).write_bytes(b"this is not a sqlite database" * 100)


def test_corrupt_database_raises_oserror_and_closes_opened_files(tmp_path, monkeypatch):
    opened = []
    real_open = open

    def tracking_open(*a, **k):
        f = real_open(*a, **k)
        opened.append(f)
        return f

    monkeypatch.setattr(event_logger, "open", tracking_open, raising=False)
    _corrupt_db(tmp_path)
    with pytest.raises(OSError, match="could not be opened"):
        EventLogger(tmp_path, ["csv", "json", "sqlite"])
    assert len(opened) == 2 and all(f.closed for f in opened)


def test_sqlite_write_error_is_reported_as_oserror(tmp_path):
    lg = EventLogger(tmp_path, ["sqlite"])
    try:
        con = sqlite3.connect(tmp_path / DB_NAME)
        con.execute("DROP TABLE events")       # next INSERT fails inside the logger
        con.commit()
        con.close()
        with pytest.raises(OSError, match="SQLite log write failed"):
            lg.log([_event()])
    finally:
        lg.close()


def test_file_write_error_propagates_as_oserror(tmp_path):
    class _FullDisk:
        def write(self, _):
            raise OSError(errno.ENOSPC, "No space left on device")

        def flush(self):
            pass

        def close(self):
            pass

    lg = EventLogger(tmp_path, ["json"])
    real = lg._files["json"]
    lg._files["json"] = _FullDisk()
    try:
        with pytest.raises(OSError):
            lg.log([_event()])
    finally:
        real.close()
        lg.close()


def test_close_is_idempotent(tmp_path):
    lg = EventLogger(tmp_path, ["csv", "sqlite"])
    lg.close()
    lg.close()


def _worker(cfg):
    from ui.worker import VisionWorker
    w = VisionWorker(cfg)
    msgs = []
    w.error.connect(msgs.append)
    return w, msgs


def test_worker_stops_logging_on_write_error(qapp, tmp_path):
    cfg = AppConfig(logging_enabled=True, log_formats=["csv"], log_dir=str(tmp_path))
    w, msgs = _worker(cfg)
    w._set_logging(cfg)
    lg = w.logger
    assert lg is not None

    def broken_log(_events):
        raise OSError(errno.ENOSPC, "No space left on device")

    lg.log = broken_log
    w._log_events([_event()])                  # used to raise and kill the worker thread
    assert w.logger is None and lg._files == {}
    assert len(msgs) == 1 and msgs[0].startswith("Logging stopped")


def test_worker_reports_unopenable_log_database(qapp, tmp_path):
    _corrupt_db(tmp_path)
    cfg = AppConfig(logging_enabled=True, log_formats=["sqlite"], log_dir=str(tmp_path))
    w, msgs = _worker(cfg)
    w._set_logging(cfg)                        # sqlite3.DatabaseError used to escape here
    assert w.logger is None
    assert len(msgs) == 1 and "could not be started" in msgs[0]


def test_window_shows_logging_off_after_it_stopped(qapp, tmp_path):
    from core.config import load_config
    from ui.main_window import MainWindow
    _corrupt_db(tmp_path)
    cfg = AppConfig(logging_enabled=True, log_formats=["sqlite"], log_dir=str(tmp_path))
    w, msgs = _worker(cfg)
    path = tmp_path / "config.json"
    win = MainWindow(cfg, path, w)
    assert win.top.logging and win.b_log.isChecked()
    w._set_logging(cfg)
    assert len(msgs) == 1
    assert not win.top.logging and not win.b_log.isChecked()
    assert load_config(path)[0].logging_enabled         # the saved setting is untouched
    win.b_log.setChecked(True)                          # one click tries again
    assert win.top.logging and w._pending_cfg.logging_enabled
    win.b_log.setChecked(False)                         # switched off by the user -> saved
    assert not load_config(path)[0].logging_enabled
    win.close()


def test_logging_without_a_file_format_is_not_shown_as_on(qapp, tmp_path):
    from ui.main_window import MainWindow
    cfg = AppConfig(logging_enabled=True, log_formats=[], log_dir=str(tmp_path / "logs"))
    w, msgs = _worker(cfg)
    win = MainWindow(cfg, tmp_path / "config.json", w)
    w._set_logging(cfg)
    assert w.logger is None and not (tmp_path / "logs").exists()
    assert len(msgs) == 1 and "no file format" in msgs[0]
    assert not win.top.logging and not win.b_log.isChecked()
    win.close()


def test_logging_can_be_restarted_before_the_worker_saw_it_off(qapp, tmp_path):
    cfg = AppConfig(logging_enabled=True, log_formats=["csv"], log_dir=str(tmp_path))
    w, _ = _worker(cfg)
    assert w.logger is None                    # stopped after an error; old and new config are equal
    w._update_logging(cfg, cfg)
    running = w.logger
    assert running is not None
    w._update_logging(cfg, cfg)
    assert w.logger is running                 # a running logger is left alone
    running.close()


def test_opt_out_in_the_dialog_is_saved_even_if_logging_failed_meanwhile(qapp, tmp_path, monkeypatch):
    from core.config import load_config
    from ui.main_window import MainWindow
    from ui.settings_window import SettingsDialog
    cfg = AppConfig(logging_enabled=True, log_dir=str(tmp_path))
    w, _ = _worker(cfg)
    win = MainWindow(cfg, tmp_path / "config.json", w)

    def fail_then_opt_out(dialog):
        w.logging_stopped.emit()
        dialog.log_on.setChecked(False)
        return 1

    monkeypatch.setattr(SettingsDialog, "exec", fail_then_opt_out)
    win.open_settings()
    assert not load_config(tmp_path / "config.json")[0].logging_enabled
    win.close()
