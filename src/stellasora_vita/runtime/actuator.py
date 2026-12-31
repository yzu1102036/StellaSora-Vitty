"""Action actuators: DryRunActuator (--dry-run) and Win32ForegroundActuator with F10 e-stop."""

from __future__ import annotations

import ctypes
import time

from stellasora_vita.contracts import UIExecutionPlan
from stellasora_vita.perception.capture import get_exe_name

_user32 = ctypes.windll.user32
_VK_F10 = 0x79
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004


class EmergencyStopTriggered(RuntimeError):
    """Raised immediately when the user presses the global emergency stop hotkey (F10)."""


class WindowNotFocusedError(RuntimeError):
    """Raised when xtlr.exe is not the active foreground window (caller should wait, not crash)."""


def is_f10_pressed() -> bool:
    return bool(_user32.GetAsyncKeyState(_VK_F10) & 0x8000)


class DryRunActuator:
    """Zero-input actuator for ``--dry-run``: prints planned clicks without moving the cursor."""

    def execute(self, plan: UIExecutionPlan) -> None:
        coords = ", ".join(f"({x},{y})" for x, y in plan.click_sequence)
        print(f"[DRY-RUN] {plan.domain_action.type.value} | {plan.description} | clicks=[{coords}]")


class Win32ForegroundActuator:
    """Foreground Win32 mouse clicker strictly guarded by xtlr.exe foreground check + F10 e-stop."""

    def __init__(self, *, allowed_exe: str = "xtlr.exe", step_delay_sec: float = 0.38) -> None:
        self.allowed_exe = allowed_exe.lower()
        self.step_delay_sec = step_delay_sec

    def _assert_safe_foreground(self) -> None:
        if is_f10_pressed():
            raise EmergencyStopTriggered("Global F10 emergency stop pressed")
        fg = int(_user32.GetForegroundWindow())
        exe = get_exe_name(fg)
        if exe not in (self.allowed_exe, "stellasora.exe"):
            raise WindowNotFocusedError(
                f"Foreground window is '{exe or 'unknown'}', expected '{self.allowed_exe}'."
            )

    def execute(self, plan: UIExecutionPlan) -> None:
        for idx, (x, y) in enumerate(plan.click_sequence):
            self._assert_safe_foreground()
            _user32.SetCursorPos(int(x), int(y))
            time.sleep(0.05)
            _user32.mouse_event(_MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
            time.sleep(0.04)
            _user32.mouse_event(_MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
            if idx + 1 < len(plan.click_sequence):
                time.sleep(self.step_delay_sec)
