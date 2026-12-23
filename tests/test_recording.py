"""Video recording must fail visibly, never crash the worker or pretend to record."""
import numpy as np
import pytest

from core.config import AppConfig


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _worker(cfg):
    from ui.worker import VisionWorker
    w = VisionWorker(cfg)
    msgs = []
    w.recording_failed.connect(msgs.append)
    return w, msgs


def test_unwritable_recording_dir_is_reported_not_raised(qapp, tmp_path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")                     # mkdir below this path must fail
    cfg = AppConfig(recording_dir=str(blocker / "rec"))
    w, msgs = _worker(cfg)
    w._toggle_recording(True, cfg)              # used to raise and kill the worker thread
    assert w.recording is False and w.rec_path is None
    assert len(msgs) == 1 and "could not be started" in msgs[0]


def test_video_writer_that_cannot_open_stops_recording(qapp, tmp_path, monkeypatch):
    import cv2

    class _ClosedWriter:
        def __init__(self, *a, **k):
            pass

        def isOpened(self):
            return False

        def write(self, frame):
            raise AssertionError("must not write to a writer that is not open")

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoWriter", _ClosedWriter)
    cfg = AppConfig(recording_dir=str(tmp_path / "rec"))
    w, msgs = _worker(cfg)
    w._toggle_recording(True, cfg)
    assert w.recording is True and w._writer is not None
    assert w._writer.write(np.zeros((8, 8, 3), np.uint8)) is False
    w._recording_failed("Recording failed: test")
    assert w.recording is False and w._writer is None and w.rec_path is None
    assert msgs == ["Recording failed: test"]


def test_working_writer_reports_success(qapp, tmp_path):
    cfg = AppConfig(recording_dir=str(tmp_path / "rec"), target_fps=10)
    w, msgs = _worker(cfg)
    w._toggle_recording(True, cfg)
    assert w._writer.write(np.zeros((64, 64, 3), np.uint8)) is True
    w._toggle_recording(False, cfg)
    assert w.recording is False and msgs == []
    assert w.rec_path is not None and w.rec_path.exists()


def test_main_window_untoggles_rec_button_on_failure(qapp, tmp_path):
    from ui.main_window import MainWindow
    from ui.worker import VisionWorker
    cfg = AppConfig()
    worker = VisionWorker(cfg)
    win = MainWindow(cfg, tmp_path / "cfg.json", worker)
    requests = []
    worker.set_recording = requests.append      # observe what the button asks the worker
    win.b_rec.setChecked(True)
    assert requests == [True]
    worker.recording_failed.emit("Recording could not be started: test")
    assert win.b_rec.isChecked() is False
    assert requests == [True]                   # no second stop request from the untoggle
    win.close()


@pytest.mark.parametrize("real_fps", [8, 30, 60])
def test_video_plays_at_real_speed(tmp_path, real_fps):
    import cv2

    from ui.worker import _VideoFile
    path = tmp_path / "v.mp4"
    video = _VideoFile(path, 30)
    for i in range(2 * real_fps + 1):           # two seconds
        assert video.write(np.zeros((64, 64, 3), np.uint8), 100.0 + i / real_fps)
    video.release()
    cap = cv2.VideoCapture(str(path))
    seconds = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    assert seconds == pytest.approx(2.0, abs=0.1)


def test_long_interruption_is_cut_out(tmp_path):
    from ui.worker import _VideoFile
    video = _VideoFile(tmp_path / "v.mp4", 30)
    frame = np.zeros((64, 64, 3), np.uint8)
    for t in (0.0, 0.1, 60.1, 60.2):            # camera gone for a minute
        video.write(frame, t)
    video.release()
    assert video.written == 8                   # 0.1 s + one frame + 0.1 s, not 1800 still frames
