"""Pure floating pill HUD pinned at top-center of the screen while running.

Uses Qt WA_TranslucentBackground + soft drop shadow ONLY (no rectangular DWM
backdrop), so the area outside the rounded capsule is 100% transparent.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

_HUD_STYLE = """
QFrame#HudPill {
    background-color: rgba(255, 255, 255, 245);
    border: 1px solid rgba(148, 163, 184, 155);
    border-radius: 20px;
}
QFrame#HudDot {
    background-color: #10b981;
    border: none;
    border-radius: 4px;
}
QLabel#HudStatus {
    color: #0f172a;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 12px;
    font-weight: 700;
}
QLabel#HudProgress {
    background-color: #eff6ff;
    color: #1d4ed8;
    border: 1px solid #bfdbfe;
    border-radius: 11px;
    padding: 2px 10px;
    font-family: Consolas, "Microsoft YaHei UI", monospace;
    font-size: 12px;
    font-weight: 700;
}
QPushButton#HudStopBtn {
    background-color: #ef4444;
    color: #ffffff;
    border: 1px solid #dc2626;
    border-radius: 13px;
    padding: 0px 14px;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 12px;
    font-weight: 700;
}
QPushButton#HudStopBtn:hover {
    background-color: #dc2626;
}
QPushButton#HudExpandBtn {
    background-color: #f8fafc;
    color: #334155;
    border: 1px solid #cbd5e1;
    border-radius: 13px;
    padding: 0px 12px;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#HudExpandBtn:hover {
    border-color: #2563eb;
    color: #1d4ed8;
    background-color: #eff6ff;
}
"""


class FloatingHudWindow(QWidget):
    """Draggable, non-focus-stealing pure-capsule HUD pinned at top-center."""

    stop_requested = Signal()
    expand_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(
            parent,
            Qt.WindowType.Window
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setStyleSheet(_HUD_STYLE)
        self._drag_pos: QPoint | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 10, 14, 16)

        pill = QFrame()
        pill.setObjectName("HudPill")
        pill.setFixedHeight(40)
        shadow = QGraphicsDropShadowEffect(pill)
        shadow.setBlurRadius(22)
        shadow.setOffset(0, 5)
        shadow.setColor(QColor(15, 23, 42, 55))
        pill.setGraphicsEffect(shadow)

        lay = QHBoxLayout(pill)
        lay.setContentsMargins(14, 6, 8, 6)
        lay.setSpacing(10)

        # Pure CSS circle dot (never relies on Unicode font glyph)
        self.dot_indicator = QFrame()
        self.dot_indicator.setObjectName("HudDot")
        self.dot_indicator.setFixedSize(8, 8)
        lay.addWidget(self.dot_indicator)

        self.status_label = QLabel("运行中")
        self.status_label.setObjectName("HudStatus")
        lay.addWidget(self.status_label)

        self.progress_label = QLabel("0 / 1 局")
        self.progress_label.setObjectName("HudProgress")
        self.progress_label.setFixedHeight(24)
        lay.addWidget(self.progress_label)

        self.stop_btn = QPushButton("停止 (F10)")
        self.stop_btn.setObjectName("HudStopBtn")
        self.stop_btn.setFixedHeight(26)
        self.stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop_btn.setToolTip("点击或随时按键盘 F10 安全停止")
        self.stop_btn.clicked.connect(self.stop_requested.emit)
        lay.addWidget(self.stop_btn)

        self.expand_btn = QPushButton("展开")
        self.expand_btn.setObjectName("HudExpandBtn")
        self.expand_btn.setFixedHeight(26)
        self.expand_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.expand_btn.clicked.connect(self.expand_requested.emit)
        lay.addWidget(self.expand_btn)

        outer.addWidget(pill)
        self.adjustSize()

    def position_top_center(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            self.adjustSize()
            x = geo.x() + (geo.width() - self.width()) // 2
            y = geo.y() + 6
            self.move(x, y)

    def update_state(self, status_text: str, *, completed: int | None = None, total: int | None = None) -> None:
        self.status_label.setText(status_text)
        if completed is not None and total is not None:
            self.progress_label.setText(f"{completed} / {total} 局")
        self.adjustSize()

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event: Any) -> None:
        if self._drag_pos is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()

    def mouseReleaseEvent(self, event: Any) -> None:
        self._drag_pos = None
        super().mouseReleaseEvent(event)
