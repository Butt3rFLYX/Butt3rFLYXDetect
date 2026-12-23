"""The pose module status follows the last frame, so one failed frame is not shown as an error forever."""
import numpy as np

from core.config import AppConfig
from core.pipeline import VisionPipeline


class FlakyPose:
    def __init__(self):
        self.fail = False

    def detect(self, _frame):
        if self.fail:
            raise RuntimeError("out of memory")
        return []


def test_pose_status_recovers_after_a_failed_frame():
    pipe = VisionPipeline(AppConfig())
    pipe.pose, pipe.status["pose"] = FlakyPose(), "online"
    frame = np.zeros((48, 64, 3), np.uint8)
    try:
        pipe.pose.fail = True
        pipe.process(frame, 1.0)
        assert pipe.status["pose"] == "error: out of memory"
        pipe.pose.fail = False
        pipe.process(frame, 1.1)
        assert pipe.status["pose"] == "online"
    finally:
        pipe.close()


def test_top_bar_follows_the_pose_status(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication

    from ui.main_window import MainWindow
    from ui.worker import FramePacket, VisionWorker
    _app = QApplication.instance() or QApplication([])
    cfg = AppConfig()
    window = MainWindow(cfg, tmp_path / "config.json", VisionWorker(cfg))
    image = QImage(64, 48, QImage.Format.Format_RGB888)
    window.on_models({"pose": "error: out of memory"})
    assert not window.top.ready
    window.on_frame(FramePacket(image, status={"pose": "online"}))
    assert window.top.ready
    window.close()
