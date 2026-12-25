"""Privacy notice, shown once before the camera and the models are started."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from core.config import AppConfig

from .i18n import tr

GOOGLE_POLICY = "https://policies.google.com/privacy"


class PrivacyNotice(QDialog):
    """Afterwards `choice` is "all", "body" (without MediaPipe) or None (closed without a choice)."""

    def __init__(self, language: str = "en") -> None:
        super().__init__()
        self.choice: str | None = None
        self.setWindowTitle("Butt3rFLYX")
        self.setMinimumWidth(620)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 24, 28, 24)
        lay.setSpacing(14)
        title = QLabel(tr("privacy_title", language))
        title.setStyleSheet("font-size: 20px; font-weight: bold;")
        lay.addWidget(title)
        for key in ("privacy_local", "privacy_mediapipe", "privacy_people", "privacy_later"):
            text = QLabel(tr(key, language).replace("{policy}", GOOGLE_POLICY))
            text.setWordWrap(True)
            text.setStyleSheet("font-size: 14px;")
            text.setTextFormat(Qt.TextFormat.RichText)
            text.setOpenExternalLinks(True)
            lay.addWidget(text)
        lay.addSpacing(8)
        row = QHBoxLayout()
        self.b_quit = QPushButton(tr("privacy_quit", language))
        self.b_body = QPushButton(tr("privacy_body", language))
        self.b_all = QPushButton(tr("privacy_all", language))
        self.b_quit.clicked.connect(self.reject)
        # Methods instead of lambdas: a lambda would keep a reference to this dialog inside its own
        # button, and Python then crashes when both are cleaned up.
        self.b_body.clicked.connect(self._choose_body)
        self.b_all.clicked.connect(self._choose_all)
        for b in (self.b_quit, self.b_body, self.b_all):
            b.setAutoDefault(False)         # Enter must not choose by accident
            b.setMinimumHeight(38)
        row.addWidget(self.b_quit)
        row.addStretch(1)
        row.addWidget(self.b_body)
        row.addWidget(self.b_all)
        lay.addLayout(row)

    def _choose_body(self) -> None:
        self.choice = "body"
        self.accept()

    def _choose_all(self) -> None:
        self.choice = "all"
        self.accept()


def ask_privacy_choice(cfg: AppConfig, language: str | None = None) -> bool:
    """Show the notice if it was not answered yet and store the choice in cfg.

    Returns False if the user closed it without a choice. Then the app must not start."""
    if cfg.privacy_notice_answered:
        return True
    app = QApplication.instance()
    quit_before = app.quitOnLastWindowClosed()
    app.setQuitOnLastWindowClosed(False)    # closing the notice must not end the app before it starts
    try:
        notice = PrivacyNotice(language or cfg.language)
        notice.exec()
    finally:
        app.setQuitOnLastWindowClosed(quit_before)
    if notice.choice is None:
        return False
    if notice.choice == "body":
        cfg.enable_hands = cfg.enable_head = False
    else:
        cfg.enable_hands = cfg.enable_head = True
    cfg.privacy_notice_answered = True
    return True
