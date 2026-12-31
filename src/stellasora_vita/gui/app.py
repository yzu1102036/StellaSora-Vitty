"""Desktop GUI entrypoint for StellaSora-Vita (PySide6-Fluent-Widgets).

Enables Windows Per-Monitor V2 DPI awareness before initializing Qt to avoid
125%/150% DPI scaling coordinate drift during Win32 game capture/input.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from stellasora_vita.service import default_log_dir, enable_per_monitor_dpi_awareness


def main(argv: list[str] | None = None) -> int:
    # Must be called before QApplication is created on Windows.
    enable_per_monitor_dpi_awareness()

    # Guard None stdio streams under PyInstaller --windowed (SUBSYSTEM:WINDOWS).
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    parser = argparse.ArgumentParser(
        prog="stellasora-vita-gui",
        description="StellaSora-Vita 极简桌面端 (v8.1 ValueNet)",
    )
    parser.add_argument("--log-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    from PySide6.QtCore import QLibraryInfo, QLocale, QTranslator
    from PySide6.QtWidgets import QApplication
    from qfluentwidgets import FluentTranslator, Theme, setTheme, setThemeColor

    from stellasora_vita.gui.main_window import MainWindow

    app = QApplication(sys.argv[:1])
    app.setApplicationName("维维塔 / Vitty")

    # Apply Fluent theme & system-locale translations (both Fluent and Qt base menus)
    locale = QLocale.system()
    fluent_translator = FluentTranslator(locale)
    app.installTranslator(fluent_translator)

    qt_translator = QTranslator(app)
    trans_dir = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    if qt_translator.load(locale, "qtbase", "_", trans_dir):
        app.installTranslator(qt_translator)

    setTheme(Theme.LIGHT)
    setThemeColor("#2563eb")

    win = MainWindow(log_dir=args.log_dir or default_log_dir())
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
