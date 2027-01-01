"""Flagship Windows 11 Fluent GUI (PySide6-Fluent-Widgets) for StellaSora-Vita.

Features:
- Frameless Windows 11 Mica glass window with integrated title bar.
- Step 1 -> Step 2 -> Step 3 clear card layout, zero emoji clutter, vector FluentIcons.
- Single source of truth: paste game preset code, pick party 1..6 (persists only last state).
- Modern SwitchButtons, clean 2-row Step 3 (zero button overflow), morphing Green/Red button.
- Pure-capsule floating HUD + optional Windows bottom-right toast notification on run completion.
- Official 5-tier record color badges (彩/金/紫/藍/綠) matching data/v2_3_0/build_rank.json.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import webbrowser
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QStyle,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CardWidget,
    FluentIcon,
    IconWidget,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    MessageBox,
    PlainTextEdit,
    PrimaryPushButton,
    PushButton,
    SegmentedWidget,
    SmoothScrollArea,
    StrongBodyLabel,
    SwitchButton,
    TogglePushButton,
    ToolButton,
    TransparentPushButton,
)
from qframelesswindow import FramelessWindow, StandardTitleBar

from opencc import OpenCC

from stellasora_vita.gui.backdrop import relaunch_gui_as_admin
from stellasora_vita.gui.hud import FloatingHudWindow
from stellasora_vita.gui.updater import check_latest_version
from stellasora_vita.gui.win32_tools import GameAudioMuter, resize_window_to_16_9
from stellasora_vita.maa_bridge import resolve_user_data_root
from stellasora_vita.service import (
    TowerJobManager,
    TowerRunRequest,
    check_environment,
    decode_preset_info,
    default_log_dir,
    inspect_checkpoint,
    parse_recent_reports,
)

# Brand configuration
# Convert display strings only. Internal node IDs, report markers and OCR input
# must stay unchanged for the Maa engine and checkpoint parser.
_display_tw = OpenCC("s2twp").convert

APP_BRAND_NAME = "維維塔 / Vitty 台服版"

_EXTRA_QSS = """
QLabel#BrandLogo {
    background-color: #2563eb;
    color: #ffffff;
    font-weight: 800;
    font-size: 11px;
    border-radius: 6px;
    padding: 3px 7px;
}
QLabel#BrandName {
    font-size: 14px;
    font-weight: 700;
    color: #0f172a;
}
QLabel#StepBadge1 {
    background-color: rgba(16, 185, 129, 28);
    color: #047857;
    border: 1px solid rgba(16, 185, 129, 100);
    border-radius: 6px;
    padding: 3px 10px;
    min-height: 20px;
    font-size: 12px;
    font-weight: 700;
}
QLabel#StepBadge2 {
    background-color: rgba(37, 99, 235, 24);
    color: #1d4ed8;
    border: 1px solid rgba(37, 99, 235, 95);
    border-radius: 6px;
    padding: 3px 10px;
    min-height: 20px;
    font-size: 12px;
    font-weight: 700;
}
QLabel#StepBadge3 {
    background-color: rgba(217, 119, 6, 26);
    color: #b45309;
    border: 1px solid rgba(217, 119, 6, 100);
    border-radius: 6px;
    padding: 3px 10px;
    min-height: 20px;
    font-size: 12px;
    font-weight: 700;
}
QLabel#MainRoleTag {
    background-color: #eff6ff;
    color: #1d4ed8;
    border: 1px solid #bfdbfe;
    border-radius: 5px;
    padding: 2px 8px;
    min-height: 18px;
    font-size: 11px;
    font-weight: 700;
}
QFrame#PreviewStrip {
    background-color: rgba(248, 250, 252, 220);
    border: 1px solid rgba(203, 213, 225, 180);
    border-radius: 8px;
}
QFrame#ReportRow {
    background-color: rgba(248, 250, 252, 230);
    border: 1px solid rgba(226, 232, 240, 220);
    border-radius: 8px;
}
QFrame#CheckpointBanner {
    background-color: #fffbeb;
    border: 1px solid #f59e0b;
    border-radius: 8px;
}
QSpinBox#RunsSpin {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 3px 4px;
    font-size: 13px;
    font-weight: 700;
}
QPushButton#ActionStart {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #059669, stop:1 #10b981);
    color: #ffffff;
    border: none;
    border-radius: 9px;
    padding: 10px 20px;
    font-size: 14px;
    font-weight: 700;
}
QPushButton#ActionStart:hover {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #047857, stop:1 #059669);
}
QPushButton#ActionStart:disabled {
    background: #cbd5e1;
    color: #64748b;
}
QPushButton#ActionStop {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #dc2626, stop:1 #ef4444);
    color: #ffffff;
    border: none;
    border-radius: 9px;
    padding: 10px 20px;
    font-size: 14px;
    font-weight: 700;
}
QPushButton#ActionStop:hover {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #b91c1c, stop:1 #dc2626);
}
QPushButton#ToHudBtn {
    background-color: #eff6ff;
    color: #1d4ed8;
    border: 1.5px solid #3b82f6;
    border-radius: 7px;
    padding: 4px 12px;
    font-size: 12px;
    font-weight: 700;
}
QPushButton#ToHudBtn:hover {
    background-color: #dbeafe;
    border-color: #2563eb;
    color: #1e40af;
}
QPushButton#UpdateBtn {
    background-color: #ecfdf5;
    color: #047857;
    border: 1px solid #34d399;
    border-radius: 7px;
    padding: 3px 10px;
    font-size: 12px;
    font-weight: 700;
}
QPushButton#UpdateBtn:hover {
    background-color: #d1fae5;
    border-color: #10b981;
}
"""


def _record_tier_style(score: int, level: int) -> tuple[str, str]:
    """Return ``(badge_prefix, stylesheet)`` matching official ``build_rank.json`` tiers.

    Pure gradient styling with no emojis:
    - Rarity 1 (Lv.31+ / >=9000): 彩錄 (Rainbow multi-stop gradient)
    - Rarity 2 (Lv.21..30 / 5800..8999): 金錄 (Gold)
    - Rarity 3 (Lv.11..20 / 4000..5799): 紫錄 (Purple)
    - Rarity 4 (Lv.6..10 / 2300..3999): 藍錄 (Blue)
    - Rarity 5 (Lv.1..5 / <2300): 綠錄 (Green)
    """
    if score >= 9000 or level >= 31:
        return (
            "",
            "background: qlineargradient(x1:0,y1:0,x2:1,y2:0, "
            "stop:0 #fecdd3, stop:0.25 #fef08a, stop:0.5 #bbf7d0, stop:0.75 #bae6fd, stop:1 #e9d5ff);"
            "color: #4c1d95; border: 1px solid #db2777; border-radius: 6px;"
            "padding: 2px 11px; font-family: Consolas; font-size: 12px; font-weight: 800;",
        )
    if score >= 5800 or level >= 21:
        return (
            "",
            "background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #fef3c7, stop:1 #fcd34d);"
            "color: #92400e; border: 1.5px solid #f59e0b; border-radius: 6px;"
            "padding: 2px 11px; font-family: Consolas; font-size: 12px; font-weight: 800;",
        )
    if score >= 4000 or level >= 11:
        return (
            "",
            "background-color: #f3e8ff; color: #7e22ce; border: 1.5px solid #a855f7; border-radius: 6px;"
            "padding: 2px 11px; font-family: Consolas; font-size: 12px; font-weight: 800;",
        )
    if score >= 2300 or level >= 6:
        return (
            "",
            "background-color: #e0f2fe; color: #0369a1; border: 1.5px solid #38bdf8; border-radius: 6px;"
            "padding: 2px 11px; font-family: Consolas; font-size: 12px; font-weight: 800;",
        )
    return (
        "",
        "background-color: #dcfce7; color: #15803d; border: 1.5px solid #4ade80; border-radius: 6px;"
        "padding: 2px 11px; font-family: Consolas; font-size: 12px; font-weight: 800;",
    )


class MainWindow(FramelessWindow):
    """Frameless Win11 Fluent Mica window with Step 1->2->3 workflow."""

    _event_received = Signal(str, dict)
    _update_checked = Signal(dict)

    def __init__(
        self,
        *,
        job_manager: TowerJobManager | None = None,
        env_checker: Callable[[], dict[str, Any]] | None = None,
        window_resizer: Callable[[int], dict[str, Any]] | None = None,
        audio_muter: Any | None = None,
        update_checker: Callable[[], dict[str, Any] | None] | None = None,
        log_dir: Path | None = None,
        state_path: Path | None = None,
    ) -> None:
        super().__init__()
        self._log_dir = Path(log_dir) if log_dir is not None else default_log_dir()
        self._state_path = (
            Path(state_path)
            if state_path is not None
            else (resolve_user_data_root() / "config" / "gui_last_state.json")
        )
        self._manager = job_manager or TowerJobManager(log_dir=self._log_dir)
        self._env_checker = env_checker or check_environment
        self._window_resizer = window_resizer or resize_window_to_16_9
        self._audio_muter = audio_muter or GameAudioMuter()
        self._update_checker = update_checker
        self._latest_update_info: dict[str, Any] | None = None
        self._last_xtlr_hwnd: int = 0
        self._active_run_hwnd: int = 0
        self._preset_valid = False
        self._checkpoint_resumable = False
        self._is_running = False
        self._selected_party = 1
        self._drawer_expanded = True
        self._expanded_height = 670
        self._loading_state = False
        self._run_completed_count = 0
        self._run_total_count = 1
        self._last_notified_report_ts = ""

        self.setTitleBar(StandardTitleBar(self))
        self.titleBar.titleLabel.hide()
        self.setWindowTitle(APP_BRAND_NAME)
        self.resize(700, 670)
        self.setMinimumWidth(660)
        self.setStyleSheet(_EXTRA_QSS)

        # Enable native Win11 Mica backdrop on live Windows desktop (skip offscreen tests)
        if sys.platform == "win32" and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            try:
                self.windowEffect.setMicaEffect(self.winId(), isDarkMode=False)
            except Exception:
                pass

        self.hud = FloatingHudWindow()
        self.hud.stop_requested.connect(self._on_stop_clicked)
        self.hud.expand_requested.connect(self._restore_from_hud)

        self._tray_icon: QSystemTrayIcon | None = None
        if QSystemTrayIcon.isSystemTrayAvailable():
            tray = QSystemTrayIcon(self)
            tray.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_ComputerIcon))
            tray.setToolTip(APP_BRAND_NAME)
            tray.show()
            self._tray_icon = tray

        self._build_ui()
        self._event_received.connect(self._handle_job_event)
        self._update_checked.connect(self._handle_update_info)
        self._manager.add_listener(self._on_manager_event)

        self._load_last_state()
        self.refresh_environment()
        self.refresh_reports()
        self._refresh_controls()
        self._start_silent_update_check()

    # ------------------------------------------------------------------
    # UI layout
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 6, 18, 16)
        root.setSpacing(12)
        self._body_layout = root

        # Top brand bar vertically centered with StandardTitleBar controls
        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 140, 2)
        top_row.setSpacing(8)
        top_row.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        self.brand_name_label = QLabel(APP_BRAND_NAME)
        self.brand_name_label.setObjectName("BrandName")
        top_row.addWidget(self.brand_name_label)
        top_row.addStretch(1)

        self.to_hud_btn = QPushButton(" 切到浮動視窗")
        self.to_hud_btn.setObjectName("ToHudBtn")
        self.to_hud_btn.setIcon(FluentIcon.MINIMIZE.icon(color="#1d4ed8"))
        self.to_hud_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.to_hud_btn.setToolTip("在螢幕上方顯示進度與停止按鈕")
        self.to_hud_btn.setVisible(False)
        self.to_hud_btn.clicked.connect(self._minimize_to_hud)
        top_row.addWidget(self.to_hud_btn)

        self.update_btn = QPushButton(" 發現新版本")
        self.update_btn.setObjectName("UpdateBtn")
        self.update_btn.setIcon(FluentIcon.UPDATE.icon(color="#047857"))
        self.update_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.update_btn.setVisible(False)
        self.update_btn.clicked.connect(self._show_update_dialog)
        top_row.addWidget(self.update_btn)

        self.tutorial_btn = TransparentPushButton(FluentIcon.HELP, "使用說明")
        self.tutorial_btn.clicked.connect(self._show_tutorial_dialog)
        top_row.addWidget(self.tutorial_btn)
        root.addLayout(top_row)

        # Step 1: Environment Card
        step1 = CardWidget(self)
        s1_lay = QHBoxLayout(step1)
        s1_lay.setContentsMargins(16, 12, 14, 12)
        s1_lay.setSpacing(10)

        b1 = QLabel("第1步")
        b1.setObjectName("StepBadge1")
        self.env_icon = IconWidget(FluentIcon.INFO, step1)
        self.env_icon.setFixedSize(16, 16)
        self.env_status_label = BodyLabel("檢測中...", step1)
        self.env_status_label.setWordWrap(True)

        self.admin_relaunch_btn = PrimaryPushButton(FluentIcon.CERTIFICATE, "以系統管理員重啟", step1)
        self.admin_relaunch_btn.setVisible(False)
        self.admin_relaunch_btn.clicked.connect(self._on_relaunch_admin)

        self.resize_16_9_btn = PrimaryPushButton(FluentIcon.FIT_PAGE, "一鍵調為 16:9", step1)
        self.resize_16_9_btn.setVisible(False)
        self.resize_16_9_btn.clicked.connect(self._on_resize_16_9_clicked)

        self.env_refresh_btn = ToolButton(FluentIcon.SYNC, step1)
        self.env_refresh_btn.setToolTip("重新檢測")
        self.env_refresh_btn.clicked.connect(self.refresh_environment)

        s1_lay.addWidget(b1)
        s1_lay.addWidget(self.env_icon)
        s1_lay.addWidget(self.env_status_label, 1)
        s1_lay.addWidget(self.admin_relaunch_btn)
        s1_lay.addWidget(self.resize_16_9_btn)
        s1_lay.addWidget(self.env_refresh_btn)
        root.addWidget(step1)

        # Step 2: Preset & Party Slot Card
        step2 = CardWidget(self)
        s2_lay = QVBoxLayout(step2)
        s2_lay.setContentsMargins(16, 14, 16, 14)
        s2_lay.setSpacing(10)

        s2_hdr = QHBoxLayout()
        b2 = QLabel("第2步")
        b2.setObjectName("StepBadge2")
        t2 = StrongBodyLabel("匯入預設與選擇編隊", step2)
        s2_hdr.addWidget(b2)
        s2_hdr.addWidget(t2)
        s2_hdr.addStretch(1)
        s2_lay.addLayout(s2_hdr)

        inp_row = QHBoxLayout()
        inp_row.setSpacing(8)
        self.preset_input = LineEdit(step2)
        self.preset_input.setPlaceholderText("貼上遊戲內匯出的潛能預設碼")
        self.preset_input.setClearButtonEnabled(True)
        self.preset_input.textChanged.connect(self._on_preset_changed)

        self.paste_btn = PushButton(FluentIcon.PASTE, "貼上", step2)
        self.paste_btn.clicked.connect(self._on_paste_clicked)
        inp_row.addWidget(self.preset_input, 1)
        inp_row.addWidget(self.paste_btn)
        s2_lay.addLayout(inp_row)

        preview_box = QFrame(step2)
        preview_box.setObjectName("PreviewStrip")
        pv_lay = QHBoxLayout(preview_box)
        pv_lay.setContentsMargins(12, 8, 12, 8)
        pv_lay.setSpacing(8)
        self.main_role_tag = QLabel("主控")
        self.main_role_tag.setObjectName("MainRoleTag")
        self.main_role_tag.setVisible(False)
        self.preview_label = QLabel("等待貼上預設碼")
        self.preview_label.setStyleSheet("color: #64748b; font-size: 12px;")
        pv_lay.addWidget(self.main_role_tag)
        pv_lay.addWidget(self.preview_label, 1)
        s2_lay.addWidget(preview_box)

        slot_row = QHBoxLayout()
        slot_row.setSpacing(8)
        self.party_group = QButtonGroup(self)
        self.party_group.setExclusive(True)
        self.party_buttons: dict[int, TogglePushButton] = {}
        for slot in range(1, 7):
            btn = TogglePushButton(f"編隊 {slot}", step2)
            if slot == 1:
                btn.setChecked(True)
            self.party_group.addButton(btn, slot)
            self.party_buttons[slot] = btn
            slot_row.addWidget(btn, 1)
        self.party_group.idClicked.connect(self._on_party_selected)
        s2_lay.addLayout(slot_row)
        root.addWidget(step2)

        # Step 3: Clean 3-row Settings Card (header + evenly spaced toggles + action button)
        step3 = CardWidget(self)
        s3_lay = QVBoxLayout(step3)
        s3_lay.setContentsMargins(16, 14, 16, 14)
        s3_lay.setSpacing(12)

        # Row 1: Step badge + title on left, Runs stepper on right
        s3_hdr = QHBoxLayout()
        s3_hdr.setSpacing(10)
        b3 = QLabel("第3步")
        b3.setObjectName("StepBadge3")
        t3 = StrongBodyLabel("啟動設定", step3)
        s3_hdr.addWidget(b3)
        s3_hdr.addWidget(t3)
        s3_hdr.addStretch(1)

        s3_hdr.addWidget(BodyLabel("執行局數", step3))
        self.runs_dec_btn = ToolButton(FluentIcon.REMOVE, step3)
        self.runs_dec_btn.setFixedSize(28, 28)
        self.runs_spin = QSpinBox(step3)
        self.runs_spin.setObjectName("RunsSpin")
        self.runs_spin.setRange(1, 99)
        self.runs_spin.setValue(1)
        self.runs_spin.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        self.runs_spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.runs_spin.setFixedSize(46, 28)
        self.runs_inc_btn = ToolButton(FluentIcon.ADD, step3)
        self.runs_inc_btn.setFixedSize(28, 28)
        self.runs_dec_btn.clicked.connect(lambda: self.runs_spin.setValue(max(1, self.runs_spin.value() - 1)))
        self.runs_inc_btn.clicked.connect(lambda: self.runs_spin.setValue(min(99, self.runs_spin.value() + 1)))
        self.runs_spin.valueChanged.connect(lambda _: self._save_last_state())

        stepper_lay = QHBoxLayout()
        stepper_lay.setSpacing(4)
        stepper_lay.addWidget(self.runs_dec_btn)
        stepper_lay.addWidget(self.runs_spin)
        stepper_lay.addWidget(self.runs_inc_btn)
        s3_hdr.addLayout(stepper_lay)
        s3_lay.addLayout(s3_hdr)

        # Row 2: 3 spacious toggle switches (clean & zero clutter)
        s3_toggles = QHBoxLayout()
        s3_toggles.setSpacing(24)
        self.abort_650_switch = self._make_switch("650 未中重開", False, step3)
        self.mute_game_switch = self._make_switch("執行時靜音", False, step3)
        self.mute_game_switch.checkedChanged.connect(self._on_mute_switch_changed)
        self.notify_switch = self._make_switch("完成通知", True, step3)
        for lbl, sw in (
            ("650 未中重開", self.abort_650_switch),
            ("執行時靜音", self.mute_game_switch),
            ("完成通知", self.notify_switch),
        ):
            grp = QHBoxLayout()
            grp.setSpacing(8)
            lbl_w = BodyLabel(lbl, step3)
            lbl_w.setMinimumWidth(lbl_w.sizeHint().width() + 4)
            grp.addWidget(lbl_w)
            grp.addWidget(sw)
            s3_toggles.addLayout(grp)
        s3_toggles.addStretch(1)
        s3_lay.addLayout(s3_toggles)

        # Row 3: Clean green/red morphing primary button + smart hidden Resume button
        action_row = QHBoxLayout()
        action_row.setSpacing(10)
        self.action_btn = QPushButton(" 開始爬塔", step3)
        self.action_btn.setObjectName("ActionStart")
        self.action_btn.setIcon(FluentIcon.PLAY.icon(color="#ffffff"))
        self.action_btn.setMinimumHeight(42)
        self.action_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.action_btn.clicked.connect(self._on_action_clicked)

        self.resume_btn = PushButton(FluentIcon.HISTORY, "繼續上次進度", step3)
        self.resume_btn.setMinimumHeight(42)
        self.resume_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.resume_btn.setVisible(False)
        self.resume_btn.clicked.connect(self._on_resume_clicked)

        action_row.addWidget(self.action_btn, 2)
        action_row.addWidget(self.resume_btn, 1)
        s3_lay.addLayout(action_row)

        self.run_tip_label = QLabel("執行時請勿將遊戲最小化、切換視窗或頻繁移動滑鼠。按 F10 可隨時停止。")
        self.run_tip_label.setWordWrap(True)
        self.run_tip_label.setStyleSheet("color: #64748b; font-size: 11px;")
        s3_lay.addWidget(self.run_tip_label)
        root.addWidget(step3)

        # Bottom Collapsible Drawer: SegmentedWidget (最近戰報 | 即時日誌)
        self.drawer_card = CardWidget(self)
        d_lay = QVBoxLayout(self.drawer_card)
        d_lay.setContentsMargins(14, 10, 14, 10)
        d_lay.setSpacing(8)
        d_lay.setAlignment(Qt.AlignmentFlag.AlignTop)

        d_hdr = QHBoxLayout()
        self.drawer_pivot = SegmentedWidget(self.drawer_card)
        self.drawer_pivot.addItem("reports", "最近戰報", onClick=lambda: self._select_drawer_tab(0))
        self.drawer_pivot.addItem("logs", "即時日誌", onClick=lambda: self._select_drawer_tab(1))
        self.drawer_pivot.setCurrentItem("reports")

        self.collapse_drawer_btn = TransparentPushButton(FluentIcon.UP, "收起", self.drawer_card)
        self.collapse_drawer_btn.clicked.connect(self._toggle_drawer)

        d_hdr.addWidget(self.drawer_pivot)
        d_hdr.addStretch(1)
        d_hdr.addWidget(self.collapse_drawer_btn)
        d_lay.addLayout(d_hdr)

        self.drawer_stack = QStackedWidget(self.drawer_card)

        self.reports_scroll = SmoothScrollArea(self.drawer_card)
        self.reports_scroll.setWidgetResizable(True)
        self.reports_scroll.setMinimumHeight(140)
        self.reports_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self.reports_container = QWidget()
        self.reports_container.setStyleSheet("background: transparent;")
        self.reports_layout = QVBoxLayout(self.reports_container)
        self.reports_layout.setContentsMargins(0, 0, 6, 0)
        self.reports_layout.setSpacing(6)
        self.reports_scroll.setWidget(self.reports_container)
        self.drawer_stack.addWidget(self.reports_scroll)

        self.log_view = PlainTextEdit(self.drawer_card)
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(400)
        self.log_view.setMinimumHeight(140)
        self.drawer_stack.addWidget(self.log_view)

        d_lay.addWidget(self.drawer_stack, 1)
        root.addWidget(self.drawer_card, 1)

        self._bottom_spacer = QWidget(self)
        self._bottom_spacer.setStyleSheet("background: transparent;")
        self._bottom_spacer.setVisible(False)
        root.addWidget(self._bottom_spacer, 0)

    def _make_switch(self, _label: str, default: bool, parent: QWidget) -> SwitchButton:
        sw = SwitchButton(parent)
        sw.setOnText("")
        sw.setOffText("")
        sw.setFixedWidth(44)
        sw.setChecked(default)
        sw.checkedChanged.connect(lambda _: self._save_last_state())
        return sw

    # ------------------------------------------------------------------
    # State persistence (last-used only) & Preset decoding
    # ------------------------------------------------------------------
    def _load_last_state(self) -> None:
        if not self._state_path.is_file():
            return
        self._loading_state = True
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return
            slot = int(data.get("party_index", 1))
            if slot in self.party_buttons:
                self._selected_party = slot
                self.party_buttons[slot].setChecked(True)
            self.runs_spin.setValue(max(1, min(99, int(data.get("runs", 1)))))
            self.abort_650_switch.setChecked(bool(data.get("enable_650_abort", False)))
            self.mute_game_switch.setChecked(bool(data.get("mute_game_during_run", False)))
            self.notify_switch.setChecked(bool(data.get("notify_on_complete", True)))
            code = str(data.get("preset_code") or "").strip()
            if code:
                self.preset_input.setText(code)
        except Exception:
            pass
        finally:
            self._loading_state = False

    def _save_last_state(self) -> None:
        if self._loading_state:
            return
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "preset_code": self.preset_input.text().strip(),
                "party_index": int(self._selected_party),
                "runs": int(self.runs_spin.value()),
                "enable_650_abort": bool(self.abort_650_switch.isChecked()),
                "mute_game_during_run": bool(self.mute_game_switch.isChecked()),
                "notify_on_complete": bool(self.notify_switch.isChecked()),
            }
            self._state_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _on_party_selected(self, slot: int) -> None:
        self._selected_party = int(slot)
        self._save_last_state()

    def _on_paste_clicked(self) -> None:
        cb = QApplication.clipboard()
        if cb is not None:
            txt = cb.text().strip()
            if txt:
                self.preset_input.setText(txt)

    def _on_preset_changed(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            self._preset_valid = False
            self._checkpoint_resumable = False
            self.main_role_tag.setVisible(False)
            self.preview_label.setText("等待貼上預設碼")
            self.preview_label.setStyleSheet("color: #64748b; font-size: 12px;")
            self._refresh_controls()
            return

        try:
            info = decode_preset_info(cleaned)
        except ValueError as exc:
            self._preset_valid = False
            self._checkpoint_resumable = False
            self.main_role_tag.setVisible(False)
            self.preview_label.setText(_display_tw(str(exc)))
            self.preview_label.setStyleSheet("color: #dc2626; font-size: 12px; font-weight: 600;")
            self._refresh_controls()
            return

        self._preset_valid = True
        names = [tk["name"] for tk in info["trekkers"]]
        self.main_role_tag.setVisible(True)
        self.preview_label.setText("  ·  ".join(names))
        self.preview_label.setStyleSheet("color: #0f172a; font-size: 13px; font-weight: 700;")
        self._save_last_state()
        cp = inspect_checkpoint(self._log_dir, preset_code=cleaned)
        self._checkpoint_resumable = bool(cp.get("available") and cp.get("has_progress"))
        self._refresh_controls()

    # ------------------------------------------------------------------
    # Environment, Tutorial, Reports & Drawer
    # ------------------------------------------------------------------
    def refresh_environment(self) -> None:
        try:
            env = self._env_checker()
        except Exception as exc:
            self.env_icon.setIcon(FluentIcon.CANCEL)
            self.env_status_label.setText(f"檢查失敗：{_display_tw(str(exc))}")
            self.admin_relaunch_btn.setVisible(False)
            self.resize_16_9_btn.setVisible(False)
            return

        win_info = env.get("xtlr_window") or {}
        self._last_xtlr_hwnd = int(win_info.get("hwnd") or 0)
        admin_mismatch = bool(env.get("admin_mismatch"))
        self.admin_relaunch_btn.setVisible(admin_mismatch)
        can_resize_16_9 = (
            not admin_mismatch
            and env.get("resolution_status") == "invalid_aspect"
            and self._last_xtlr_hwnd > 0
        )
        self.resize_16_9_btn.setVisible(can_resize_16_9)
        issues = env.get("issues") or []
        if env.get("ready_to_run") and not issues:
            win = env.get("xtlr_window") or {}
            w, h = win.get("client_width", 0), win.get("client_height", 0)
            self.env_icon.setIcon(FluentIcon.ACCEPT)
            self.env_status_label.setText(f"已連接 StellaSora.exe · {w}×{h} · 權限正常")
        elif env.get("ready_to_run"):
            win = env.get("xtlr_window") or {}
            w, h = win.get("client_width", 0), win.get("client_height", 0)
            self.env_icon.setIcon(FluentIcon.INFO)
            if env.get("resolution_status") == "non_1080p_warning" and w and h:
                self.env_status_label.setText(f"已連接 StellaSora.exe · {w}×{h}（16:9 相容，推薦 1920×1080）")
            else:
                warn = issues[0]
                self.env_status_label.setText(_display_tw(warn["message"]))
        else:
            err = next((i for i in issues if i["level"] == "error"), issues[0])
            self.env_icon.setIcon(FluentIcon.CANCEL)
            self.env_status_label.setText(_display_tw(err["message"]))

    def _on_relaunch_admin(self) -> None:
        if relaunch_gui_as_admin():
            QApplication.quit()
        else:
            self._show_error_infobar("無法取得管理員權限", "請按右鍵選擇「以系統管理員身分執行」。")

    def _on_resize_16_9_clicked(self) -> None:
        res = self._window_resizer(self._last_xtlr_hwnd)
        if res.get("ok"):
            InfoBar.success(
                title="已調整視窗",
                content=_display_tw(res.get("message") or "已調整為 16:9 視窗。"),
                orient=Qt.Orientation.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP,
                duration=4000,
                parent=self,
            )
            self.refresh_environment()
        else:
            self._show_error_infobar("調整視窗失敗", str(res.get("error") or "請先在遊戲設定裡切換為視窗化。"))

    def _start_silent_update_check(self) -> None:
        checker = self._update_checker
        if checker is None:
            if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
                return
            checker = check_latest_version

        def _worker() -> None:
            try:
                info = checker()
                if info and info.get("has_update"):
                    self._update_checked.emit(info)
            except Exception:
                pass

        threading.Thread(target=_worker, name="vitty-update-check", daemon=True).start()

    def _handle_update_info(self, info: dict[str, Any]) -> None:
        if not info.get("has_update"):
            return
        self._latest_update_info = info
        latest = str(info.get("latest") or "").strip()
        self.update_btn.setText(f" 新版本 v{latest}" if latest else " 發現新版本")
        self.update_btn.setVisible(True)

    def _show_update_dialog(self) -> None:
        info = self._latest_update_info
        if not info:
            return
        cur = info.get("current", "")
        lat = info.get("latest", "")
        notes = info.get("notes") or "最佳化了體驗與穩定性，推薦更新。"
        mirror_url = str(info.get("mirror_url") or "").strip()
        mirror_label = str(info.get("mirror_label") or "備用下載").strip()
        release_url = str(info.get("release_url") or "").strip()

        body = f"目前版本：v{cur}  →  最新版本：v{lat}\n\n{notes}"
        box = MessageBox("發現新版本", body, self)
        if mirror_url:
            box.yesButton.setText(mirror_label)
            box.cancelButton.setText("GitHub 官方下載")
            if box.exec():
                webbrowser.open(mirror_url)
            elif release_url:
                webbrowser.open(release_url)
        else:
            box.yesButton.setText("開啟 GitHub 下載")
            box.cancelButton.setText("稍後再說")
            if box.exec() and release_url:
                webbrowser.open(release_url)

    def _show_tutorial_dialog(self) -> None:
        content = (
            "【使用條件】\n"
            "• 必須已解鎖難度 8（D8）星塔，且「研究計畫」全部點滿。\n\n"
            "【4 步上手】\n"
            "1. 在遊戲內複製要使用的潛能預設碼，貼到本程式「第2步」；\n"
            "2. 在遊戲內對應編隊選好同一套預設，並按需調整祕紋；\n"
            "3. 在本程式點選對應的編隊編號（編隊 1~6）與執行局數；\n"
            "4. 確認「第1步」狀態正常後點選「開始爬塔」（按 F10 隨時停止）。\n\n"
            "【可在哪些遊戲介面點開始？】\n"
            "• 推薦停在「遊戲主介面」（可見「出發」按鈕），或任意帶左上角「返回主頁」圖示的常規介面（先關閉公告/活動彈窗，不要在劇情或抽卡頁開始）。\n\n"
            "【斷點續行（繼續上次進度）注意事項】\n"
            "• 僅在 6 小時內、同一預設碼、且已進入塔內拿到潛能或逛過商店後意外中斷時出現；\n"
            "• 需確保遊戲目前仍在塔內，且暫停期間未手動選牌/買商店/強化；若已退回主介面或手動操作過，請直接點「開始爬塔」重開。"
        )
        box = MessageBox("使用說明", content, self)
        box.cancelButton.hide()
        box.yesButton.setText("知道了")
        box.exec()

    def _show_error_infobar(self, title: str, content: str) -> None:
        InfoBar.error(
            title=title,
            content=_display_tw(content),
            orient=Qt.Orientation.Horizontal,
            isClosable=True,
            position=InfoBarPosition.TOP,
            duration=6000,
            parent=self,
        )

    def _send_completion_toast(self, report: dict[str, Any] | None = None) -> None:
        if not self.notify_switch.isChecked() or self._tray_icon is None:
            return
        title = f"爬塔完成（{self._run_completed_count}/{self._run_total_count} 局）"
        if report:
            body = f"Lv.{report.get('est_level', 0)} · {report.get('est_score', 0)}分 | {report.get('total_grabs', 0)} 潛能"
        else:
            body = "本輪爬塔任務已結束。"
        self._tray_icon.showMessage(title, body, QSystemTrayIcon.MessageIcon.Information, 4500)

    def refresh_reports(self) -> None:
        while self.reports_layout.count():
            item = self.reports_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        reports = parse_recent_reports(self._log_dir, limit=30)
        if not reports:
            empty = QLabel("暫無戰報")
            empty.setStyleSheet("color: #64748b; font-size: 12px; padding: 6px;")
            self.reports_layout.addWidget(empty)
            self.reports_layout.addStretch(1)
            return

        for rep in reports:
            row = QFrame()
            row.setObjectName("ReportRow")
            r_lay = QHBoxLayout(row)
            r_lay.setContentsMargins(12, 7, 12, 7)
            r_lay.setSpacing(16)

            ts = str(rep.get("timestamp") or "")
            hhmm = ts[11:16] if len(ts) >= 16 else ts
            time_lbl = QLabel(hhmm)
            time_lbl.setFixedWidth(48)
            time_lbl.setStyleSheet("color: #64748b; font-family: Consolas; font-size: 12px;")

            est_lv = int(rep.get("est_level", 0) or 0)
            est_sc = int(rep.get("est_score", 0) or 0)
            prefix, tier_qss = _record_tier_style(est_sc, est_lv)
            score_lbl = QLabel(f"{prefix}Lv.{est_lv} · {est_sc}")
            score_lbl.setStyleSheet(tier_qss)

            pot_lbl = QLabel(f"{rep.get('total_grabs', 0)} 潛能")
            pot_lbl.setStyleSheet(
                "background-color: #f1f5f9; color: #0f766e;"
                "border: 1px solid #99f6e4; border-radius: 6px;"
                "padding: 2px 10px; font-family: Consolas; font-size: 12px; font-weight: 700;"
            )

            r_lay.addWidget(time_lbl)
            r_lay.addWidget(score_lbl)
            r_lay.addWidget(pot_lbl)
            r_lay.addStretch(1)
            self.reports_layout.addWidget(row)

        self.reports_layout.addStretch(1)

    def _select_drawer_tab(self, idx: int) -> None:
        self.drawer_stack.setCurrentIndex(idx)
        if not self._drawer_expanded:
            self._toggle_drawer()

    def _toggle_drawer(self) -> None:
        if self._drawer_expanded:
            self._expanded_height = max(self.height(), 640)
        self._drawer_expanded = not self._drawer_expanded
        self.drawer_stack.setVisible(self._drawer_expanded)
        if self._drawer_expanded:
            self.collapse_drawer_btn.setText("收起")
            self.collapse_drawer_btn.setIcon(FluentIcon.UP)
            self.drawer_card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            self._body_layout.setStretchFactor(self.drawer_card, 1)
            self._bottom_spacer.setVisible(False)
            self._body_layout.setStretchFactor(self._bottom_spacer, 0)
            self.resize(self.width(), max(self._expanded_height, 670))
        else:
            self.collapse_drawer_btn.setText("展開")
            self.collapse_drawer_btn.setIcon(FluentIcon.DOWN)
            self.drawer_card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self._body_layout.setStretchFactor(self.drawer_card, 0)
            self._bottom_spacer.setVisible(False)
            self._body_layout.setStretchFactor(self._bottom_spacer, 0)
            self.layout().activate()
            self.resize(self.width(), self.sizeHint().height())

    # ------------------------------------------------------------------
    # Start / Stop & Floating HUD
    # ------------------------------------------------------------------
    def _refresh_controls(self) -> None:
        if self._is_running:
            self.action_btn.setObjectName("ActionStop")
            self.action_btn.setText(" 停止 (F10)")
            self.action_btn.setIcon(FluentIcon.PAUSE.icon(color="#ffffff"))
            self.action_btn.setEnabled(True)
            self.run_tip_label.setStyleSheet("color: #b45309; font-size: 11px; font-weight: 600;")
        else:
            self.action_btn.setObjectName("ActionStart")
            self.action_btn.setText(" 開始爬塔")
            self.action_btn.setIcon(FluentIcon.PLAY.icon(color="#ffffff"))
            self.action_btn.setEnabled(self._preset_valid)
            self.run_tip_label.setStyleSheet("color: #64748b; font-size: 11px;")
        self.action_btn.style().unpolish(self.action_btn)
        self.action_btn.style().polish(self.action_btn)

        editable = not self._is_running
        self.to_hud_btn.setVisible(self._is_running)
        self.resume_btn.setVisible(editable and self._preset_valid and self._checkpoint_resumable)
        self.preset_input.setEnabled(editable)
        self.paste_btn.setEnabled(editable)
        for btn in self.party_buttons.values():
            btn.setEnabled(editable)
        self.runs_spin.setEnabled(editable)
        self.runs_dec_btn.setEnabled(editable)
        self.runs_inc_btn.setEnabled(editable)
        self.abort_650_switch.setEnabled(editable)
        # Keep mute_game_switch & notify_switch interactive even while running!

    def _confirm_resume_dialog(self) -> bool:
        box = MessageBox(
            "確認斷點續行",
            "請確認遊戲目前仍在塔內，且暫停期間未手動選牌、買商店或強化。\n若已退回主介面，請點取消並直接點「開始爬塔」重開。",
            self,
        )
        box.yesButton.setText("繼續上次進度")
        box.cancelButton.setText("取消")
        return bool(box.exec())

    def _on_resume_clicked(self) -> None:
        if not (self._preset_valid and self._checkpoint_resumable):
            return
        if not self._confirm_resume_dialog():
            return
        self._on_start_clicked(resume_checkpoint=True)

    def _on_action_clicked(self) -> None:
        if self._is_running:
            self._on_stop_clicked()
        else:
            self._on_start_clicked(resume_checkpoint=False)

    def _on_mute_switch_changed(self, checked: bool) -> None:
        if self._loading_state or not self._is_running:
            return
        if checked:
            hwnd = self._active_run_hwnd or self._last_xtlr_hwnd
            if hwnd > 0:
                self._audio_muter.mute_hwnd(hwnd)
        else:
            self._audio_muter.restore()

    def _on_start_clicked(self, *, resume_checkpoint: bool = False) -> None:
        if not self._preset_valid:
            return
        env = self._env_checker()
        if not env.get("ready_to_run"):
            self.refresh_environment()
            issues = env.get("issues") or []
            err = next((i for i in issues if i["level"] == "error"), None)
            msg = f"{err['message']} {err.get('hint', '')}".strip() if err else "請先解決第1步環境檢測中的問題。"
            self._show_error_infobar("無法啟動", msg)
            return
        self._save_last_state()
        req = TowerRunRequest(
            preset_code=self.preset_input.text().strip(),
            runs=int(self.runs_spin.value()),
            party_index=int(self._selected_party),
            enable_650_abort=bool(self.abort_650_switch.isChecked()),
            resume_checkpoint=bool(resume_checkpoint),
            policy="valuenet",
            log_dir=self._log_dir,
            quiet_stdout=True,
        )
        try:
            self._manager.start_job(req)
        except Exception as exc:
            self._show_error_infobar("啟動失敗", str(exc))
            return

        self._is_running = True
        self._run_completed_count = 0
        self._run_total_count = int(req.runs)
        win_info = env.get("xtlr_window") or {}
        run_hwnd = int(win_info.get("hwnd") or self._last_xtlr_hwnd or 0)
        self._active_run_hwnd = run_hwnd
        if self.mute_game_switch.isChecked() and run_hwnd > 0:
            self._audio_muter.mute_hwnd(run_hwnd)
        existing = parse_recent_reports(self._log_dir, limit=1)
        self._last_notified_report_ts = str(existing[0]["timestamp"]) if existing else ""
        self._refresh_controls()
        self.hud.update_state(
            f"執行中 · 編隊 {self._selected_party}",
            completed=0,
            total=self._run_total_count,
        )
        InfoBar.info(
            title="已開始爬塔",
            content="執行期間請勿切換視窗、最小化遊戲或移動滑鼠，隨時按 F10 停止。",
            orient=Qt.Orientation.Horizontal,
            isClosable=True,
            position=InfoBarPosition.TOP,
            duration=3500,
            parent=self,
        )

    def _minimize_to_hud(self) -> None:
        if not self._is_running:
            return
        self.hud.position_top_center()
        self.hud.show()
        self.hide()

    def _on_stop_clicked(self) -> None:
        self._manager.stop_job()
        self.action_btn.setText("正在停止...")
        self.action_btn.setEnabled(False)
        self.hud.update_state("正在停止...")

    def _restore_from_hud(self) -> None:
        self.hud.hide()
        self.show()
        self.raise_()
        self.activateWindow()

    def _on_manager_event(self, kind: str, payload: dict[str, Any]) -> None:
        self._event_received.emit(kind, payload)

    def _handle_job_event(self, kind: str, payload: dict[str, Any]) -> None:
        if kind == "log":
            ts = payload.get("ts", "")
            lvl = str(payload.get("level", "info")).upper()
            msg = str(payload.get("message", ""))
            self.log_view.appendPlainText(f"[{ts}][{lvl}] {_display_tw(msg)}")
            if "完整文字纪录" in msg or "完整纪录" in msg:
                self._run_completed_count = min(self._run_total_count, self._run_completed_count + 1)
                self.hud.update_state(
                    "執行中",
                    completed=self._run_completed_count,
                    total=self._run_total_count,
                )
                self.refresh_reports()
                latest = parse_recent_reports(self._log_dir, limit=1)
                if latest and latest[0]["timestamp"] != self._last_notified_report_ts:
                    self._last_notified_report_ts = str(latest[0]["timestamp"])
                    self._send_completion_toast(latest[0])
        elif kind == "node" and payload.get("status") == "starting":
            node = str(payload.get("node", ""))
            short = node.replace("星塔_", "").replace("_agent", "")
            self.hud.update_state(_display_tw(short))
        elif kind == "job_state":
            state = str(payload.get("state", "idle"))
            if state in ("succeeded", "stopped", "failed"):
                self._is_running = False
                self._active_run_hwnd = 0
                self._audio_muter.restore()
                self._refresh_controls()
                self.refresh_reports()
                self._on_preset_changed(self.preset_input.text())
                if self.hud.isVisible():
                    self._restore_from_hud()
                if state == "succeeded":
                    latest = parse_recent_reports(self._log_dir, limit=1)
                    if latest and latest[0]["timestamp"] != self._last_notified_report_ts:
                        self._last_notified_report_ts = str(latest[0]["timestamp"])
                        self._run_completed_count = max(self._run_completed_count, self._run_total_count)
                        self._send_completion_toast(latest[0])
                err = str(payload.get("error") or "").strip()
                if state == "failed":
                    self._show_error_infobar("已停止", err or "任務異常結束，請檢視即時日誌。")
                    self.drawer_pivot.setCurrentItem("logs")
                    self._select_drawer_tab(1)

    def closeEvent(self, event: Any) -> None:
        self._save_last_state()
        self._audio_muter.restore()
        self._manager.remove_listener(self._on_manager_event)
        if self._tray_icon is not None:
            self._tray_icon.hide()
        self.hud.close()
        if self._is_running:
            self._manager.stop_job()
            self._manager.wait_for_idle(timeout=3.0)
        super().closeEvent(event)
