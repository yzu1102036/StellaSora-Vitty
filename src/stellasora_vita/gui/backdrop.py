"""Windows 11/10 DWM full-window frosted-glass backdrop and UAC admin relaunch helpers."""

from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path


class _MARGINS(ctypes.Structure):
    _fields_ = [
        ("cxLeftWidth", ctypes.c_int),
        ("cxRightWidth", ctypes.c_int),
        ("cyTopHeight", ctypes.c_int),
        ("cyBottomHeight", ctypes.c_int),
    ]


def apply_windows_frosted_backdrop(hwnd: int, *, dark: bool = False) -> bool:
    """Enable full-window Windows 11 native Acrylic/Mica backdrop on ``hwnd``.

    Extends the DWM frame across the entire client area (MARGINS = -1) so the
    frosted glass covers the whole window rather than only the title bar.
    Gracefully returns False on non-Windows, headless/offscreen Qt, or older OS builds.
    """
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        dwmapi = ctypes.windll.dwmapi
        DWMWA_USE_IMMERSIVE_DARK_MODE = 20
        DWMWA_SYSTEMBACKDROP_TYPE = 38
        DWMSBT_TRANSIENTWINDOW = 3  # Acrylic frosted glass
        DWMSBT_MAINWINDOW = 2       # Mica fallback

        # Extend glass sheet into the entire client area
        margins = _MARGINS(-1, -1, -1, -1)
        dwmapi.DwmExtendFrameIntoClientArea(ctypes.c_void_p(hwnd), ctypes.byref(margins))

        dark_val = ctypes.c_int(1 if dark else 0)
        dwmapi.DwmSetWindowAttribute(
            ctypes.c_void_p(hwnd),
            ctypes.c_uint(DWMWA_USE_IMMERSIVE_DARK_MODE),
            ctypes.byref(dark_val),
            ctypes.sizeof(dark_val),
        )

        for backdrop in (DWMSBT_TRANSIENTWINDOW, DWMSBT_MAINWINDOW):
            val = ctypes.c_int(backdrop)
            hr = dwmapi.DwmSetWindowAttribute(
                ctypes.c_void_p(hwnd),
                ctypes.c_uint(DWMWA_SYSTEMBACKDROP_TYPE),
                ctypes.byref(val),
                ctypes.sizeof(val),
            )
            if hr == 0:
                return True
    except Exception:
        return False
    return False


def relaunch_gui_as_admin() -> bool:
    """Relaunch the current GUI process with Windows UAC elevation (runas)."""
    if sys.platform != "win32":
        return False
    try:
        if getattr(sys, "frozen", False):
            exe = str(Path(sys.executable).resolve())
            params = subprocess.list2cmdline(sys.argv[1:])
            cwd = str(Path(sys.executable).resolve().parent)
        else:
            exe = str(Path(sys.executable).resolve())
            forwarded = [a for a in sys.argv[1:] if a != "--gui"]
            params = subprocess.list2cmdline(["-m", "stellasora_vita.gui.app", *forwarded])
            cwd = str(Path(__file__).resolve().parents[3])

        ret = ctypes.windll.shell32.ShellExecuteW(None, "runas", exe, params, cwd, 1)
        return int(ret) > 32
    except Exception:
        return False
