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


def test_start_and_stop_are_reported_when_they_really_happen(qapp, tmp_path):
    from ui.main_window import MainWindow
    cfg = AppConfig(recording_dir=str(tmp_path / "rec"))
    worker, failed = _worker(cfg)
    win = MainWindow(cfg, tmp_path / "cfg.json", worker)

    def entries():
        return [win.timeline.item(i).text() for i in range(win.timeline.count()) if "RECORDING" in win.timeline.item(i).text()]

    win.b_rec.setChecked(True)
    worker._toggle_recording(True, cfg)
    assert entries() == []                      # nothing recorded yet
    for t in (1.0, 1.1):
        worker._record(np.zeros((64, 64, 3), np.uint8), t)
    assert len(entries()) == 1 and "RECORDING STARTED" in entries()[0]
    worker._toggle_recording(False, cfg)
    assert len(entries()) == 2 and str(worker.rec_path) in entries()[0]
    assert worker.rec_path.exists() and failed == []
    win.close()


def test_stop_without_frames_names_no_file(qapp, tmp_path):
    cfg = AppConfig(recording_dir=str(tmp_path / "rec"))
    w, failed = _worker(cfg)
    stopped = []
    w.recording_stopped.connect(stopped.append)
    w._toggle_recording(True, cfg)
    w._toggle_recording(False, cfg)
    assert stopped == [""] and failed == [] and w.recording is False


def test_failed_writer_is_reported_once_and_never_as_started(qapp, tmp_path, monkeypatch):
    from ui.worker import _VideoFile
    monkeypatch.setattr(_VideoFile, "write", lambda *_: False)
    cfg = AppConfig(recording_dir=str(tmp_path / "rec"))
    w, failed = _worker(cfg)
    other = []
    w.recording_started.connect(other.append)
    w.recording_stopped.connect(other.append)
    w._toggle_recording(True, cfg)
    w._record(np.zeros((8, 8, 3), np.uint8), 1.0)
    assert len(failed) == 1 and other == [] and w.recording is False


@pytest.mark.parametrize("size", [(120, 160), (64, 64), (240, 120)])
def test_frames_of_another_size_stay_in_the_video(tmp_path, size):
    import cv2

    from ui.worker import _VideoFile
    path = tmp_path / "v.mp4"
    video = _VideoFile(path, 30)
    for i in range(20):                         # the resolution changes after 10 frames
        h, w = (48, 64) if i < 10 else size
        video.write(np.full((h, w, 3), 255, np.uint8), i / 30)
    video.release()
    cap = cv2.VideoCapture(str(path))
    frames = []
    while (got := cap.read())[0]:
        frames.append(got[1])
    cap.release()
    assert len(frames) == video.written == 20
    assert frames[-1].shape == (48, 64, 3) and frames[-1][24, 32].min() > 200


def test_rec_indicator_goes_off_without_another_frame(qapp, tmp_path):
    from ui.main_window import MainWindow
    cfg = AppConfig()
    worker, _ = _worker(cfg)
    win = MainWindow(cfg, tmp_path / "cfg.json", worker)
    win.top.recording = True
    worker.recording_stopped.emit("")           # camera gone: no frame packet follows
    assert win.top.recording is False
    win.b_rec.setChecked(True)
    win.top.recording = True
    worker.finished.emit()                      # worker crashed
    assert win.top.recording is False and win.b_rec.isChecked() is False
    win.close()
