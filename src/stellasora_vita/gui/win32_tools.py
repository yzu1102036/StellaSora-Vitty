"""Zero-dependency Win32 helpers: 16:9 game window resizer and per-process Core Audio muter."""

from __future__ import annotations

import ctypes
import sys
import uuid
from collections.abc import Callable
from ctypes import wintypes
from typing import Any

# Standard 16:9 client sizes preferred in descending order
_STANDARD_16_9_SIZES: tuple[tuple[int, int], ...] = (
    (1920, 1080),
    (1600, 900),
    (1280, 720),
)


def choose_target_16_9_client_size(
    work_w: int,
    work_h: int,
    *,
    frame_dw: int = 0,
    frame_dh: int = 0,
    current_h: int | None = None,
) -> tuple[int, int]:
    """Pick a standard 16:9 client size that fits inside the monitor work area.

    When ``current_h`` matches one of the game's 3 window tiers (1080 / 900 / 720,
    e.g. 16:10's 1728x1080, 1440x900, 1152x720), prefer keeping that same tier
    (1920x1080 / 1600x900 / 1280x720) if it fits; otherwise fall back to the
    largest standard 16:9 tier that fits.
    """
    avail_w = max(320, int(work_w) - max(0, int(frame_dw)))
    avail_h = max(180, int(work_h) - max(0, int(frame_dh)))

    if current_h is not None and current_h > 0:
        for cw, ch in _STANDARD_16_9_SIZES:
            if abs(int(current_h) - ch) <= 24 and cw <= avail_w and ch <= avail_h:
                return (cw, ch)

    for cw, ch in _STANDARD_16_9_SIZES:
        if cw <= avail_w and ch <= avail_h:
            return (cw, ch)

    # Fallback for unusually small screens: largest even 16:9 box inside avail_w x avail_h
    if avail_w * 9 <= avail_h * 16:
        w = (avail_w // 16) * 16
        h = (w * 9) // 16
    else:
        h = (avail_h // 9) * 9
        w = (h * 16) // 9
    return (max(320, w), max(180, h))


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


def _win32_resize_window_to_16_9(hwnd: int) -> dict[str, Any]:
    if sys.platform != "win32":
        return {"ok": False, "error": "仅支持 Windows 平台。"}

    user32 = ctypes.windll.user32
    hwnd_p = wintypes.HWND(int(hwnd))
    if not user32.IsWindow(hwnd_p):
        return {"ok": False, "error": "游戏窗口已关闭或无效，请刷新环境检测。"}

    SW_RESTORE = 9
    GWL_STYLE = -16
    GWL_EXSTYLE = -20
    WS_MAXIMIZE = 0x01000000
    WS_MINIMIZE = 0x20000000
    MONITOR_DEFAULTTONEAREST = 2
    SWP_NOZORDER = 0x0004
    SWP_NOACTIVATE = 0x0010

    style = int(user32.GetWindowLongW(hwnd_p, GWL_STYLE))
    ex_style = int(user32.GetWindowLongW(hwnd_p, GWL_EXSTYLE))
    if style & (WS_MAXIMIZE | WS_MINIMIZE):
        user32.ShowWindow(hwnd_p, SW_RESTORE)
        style = int(user32.GetWindowLongW(hwnd_p, GWL_STYLE))

    # Measure monitor work area where the window currently lives
    hmon = user32.MonitorFromWindow(hwnd_p, MONITOR_DEFAULTTONEAREST)
    mi = _MONITORINFO()
    mi.cbSize = ctypes.sizeof(_MONITORINFO)
    if hmon and user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
        work_left, work_top = mi.rcWork.left, mi.rcWork.top
        work_w = mi.rcWork.right - mi.rcWork.left
        work_h = mi.rcWork.bottom - mi.rcWork.top
    else:
        work_left, work_top = 0, 0
        work_w = int(user32.GetSystemMetrics(0) or 1920)
        work_h = int(user32.GetSystemMetrics(1) or 1080)

    # Measure exact current non-client frame overhead (DPI-accurate: outer - client)
    wrect = wintypes.RECT()
    crect_before = wintypes.RECT()
    cur_cli_h_for_tier = 0
    if user32.GetWindowRect(hwnd_p, ctypes.byref(wrect)) and user32.GetClientRect(hwnd_p, ctypes.byref(crect_before)):
        cur_outer_w = wrect.right - wrect.left
        cur_outer_h = wrect.bottom - wrect.top
        cur_cli_w = crect_before.right - crect_before.left
        cur_cli_h = crect_before.bottom - crect_before.top
        cur_cli_h_for_tier = max(0, int(cur_cli_h))
        if cur_cli_w > 0 and cur_cli_h > 0 and cur_outer_w >= cur_cli_w and cur_outer_h >= cur_cli_h:
            frame_dw = cur_outer_w - cur_cli_w
            frame_dh = cur_outer_h - cur_cli_h
        else:
            frame_dw, frame_dh = 0, 0
    else:
        sample = wintypes.RECT(0, 0, 1280, 720)
        if user32.AdjustWindowRectEx(ctypes.byref(sample), style, False, ex_style):
            frame_dw = (sample.right - sample.left) - 1280
            frame_dh = (sample.bottom - sample.top) - 720
        else:
            frame_dw, frame_dh = 16, 39

    target_cw, target_ch = choose_target_16_9_client_size(
        work_w,
        work_h,
        frame_dw=frame_dw,
        frame_dh=frame_dh,
        current_h=cur_cli_h_for_tier or None,
    )
    outer_w = target_cw + max(0, frame_dw)
    outer_h = target_ch + max(0, frame_dh)
    pos_x = work_left + max(0, (work_w - outer_w) // 2)
    pos_y = work_top + max(0, (work_h - outer_h) // 2)

    ok = bool(
        user32.SetWindowPos(
            hwnd_p,
            wintypes.HWND(0),
            int(pos_x),
            int(pos_y),
            int(outer_w),
            int(outer_h),
            SWP_NOZORDER | SWP_NOACTIVATE,
        )
    )
    if not ok:
        return {
            "ok": False,
            "error": "调整窗口失败（若游戏以管理员运行，请先点「以管理员重启」后再试）。",
        }

    # One closed-loop correction pass in case DWM/DPI adjusted border metrics after resize
    crect = wintypes.RECT()
    user32.GetClientRect(hwnd_p, ctypes.byref(crect))
    actual_w = max(0, int(crect.right - crect.left))
    actual_h = max(0, int(crect.bottom - crect.top))
    if actual_w > 0 and actual_h > 0 and (actual_w != target_cw or actual_h != target_ch):
        corr_w = outer_w + (target_cw - actual_w)
        corr_h = outer_h + (target_ch - actual_h)
        if corr_w > 0 and corr_h > 0:
            user32.SetWindowPos(
                hwnd_p,
                wintypes.HWND(0),
                int(work_left + max(0, (work_w - corr_w) // 2)),
                int(work_top + max(0, (work_h - corr_h) // 2)),
                int(corr_w),
                int(corr_h),
                SWP_NOZORDER | SWP_NOACTIVATE,
            )
            user32.GetClientRect(hwnd_p, ctypes.byref(crect))
            actual_w = max(0, int(crect.right - crect.left))
            actual_h = max(0, int(crect.bottom - crect.top))
    if actual_w <= 0 or actual_h <= 0:
        return {"ok": False, "error": "无法读取调整后的窗口尺寸，请在游戏内切换为「窗口化」后重试。"}

    ratio_err = abs((actual_w / actual_h) - (16.0 / 9.0))
    if ratio_err > 0.03:
        return {
            "ok": False,
            "target": (target_cw, target_ch),
            "actual": (actual_w, actual_h),
            "error": (
                f"游戏当前锁定了窗口尺寸（仍为 {actual_w}×{actual_h}）。"
                "请先在游戏设置里把显示模式改为「窗口化」，再点「一键调为 16:9」。"
            ),
        }

    return {
        "ok": True,
        "target": (target_cw, target_ch),
        "actual": (actual_w, actual_h),
        "message": f"已将游戏窗口调整为 {actual_w}×{actual_h}（16:9）",
    }


def resize_window_to_16_9(
    hwnd: int,
    *,
    _backend: Callable[[int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Resize a game window so its client area is 16:9 and fits inside the current monitor."""
    if not hwnd:
        return {"ok": False, "error": "未检测到有效的游戏窗口。"}
    fn = _backend or _win32_resize_window_to_16_9
    return fn(int(hwnd))


# ----------------------------------------------------------------------
# Zero-dependency Windows Core Audio per-process session muter (COM)
# ----------------------------------------------------------------------

class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_str(cls, text: str) -> _GUID:
        u = uuid.UUID(text)
        b = u.bytes_le
        return cls.from_buffer_copy(b)


_CLSID_MMDeviceEnumerator = _GUID.from_str("{BCDE0395-E52F-467C-8E3D-C4579291692E}")
_IID_IMMDeviceEnumerator = _GUID.from_str("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
_IID_IAudioSessionManager2 = _GUID.from_str("{77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F}")
_IID_IAudioSessionControl2 = _GUID.from_str("{BFB7FF88-7239-4FC9-8FA2-07C950BE9C6D}")
_IID_ISimpleAudioVolume = _GUID.from_str("{87CE5498-68D6-44E5-9215-6DA47EF883D8}")


def _com_vtable_fn(obj_ptr: ctypes.c_void_p, index: int, restype: Any, *argtypes: Any) -> Any:
    vtbl = ctypes.cast(obj_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    proto = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    return proto(vtbl[index])


def _com_release(obj_ptr: ctypes.c_void_p | None) -> None:
    if obj_ptr and obj_ptr.value:
        try:
            _com_vtable_fn(obj_ptr, 2, wintypes.ULONG)(obj_ptr)
        except Exception:
            pass


def _com_query_interface(obj_ptr: ctypes.c_void_p, iid: _GUID) -> ctypes.c_void_p | None:
    out = ctypes.c_void_p()
    qi = _com_vtable_fn(obj_ptr, 0, ctypes.HRESULT, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))
    hr = qi(obj_ptr, ctypes.byref(iid), ctypes.byref(out))
    return out if hr == 0 and out.value else None


class Win32CoreAudioBackend:
    """Direct Windows Core Audio (WASAPI) per-PID volume session controller via ctypes."""

    def get_pid_for_hwnd(self, hwnd: int) -> int:
        if sys.platform != "win32" or not hwnd:
            return 0
        pid = wintypes.DWORD(0)
        ctypes.windll.user32.GetWindowThreadProcessId(wintypes.HWND(int(hwnd)), ctypes.byref(pid))
        return int(pid.value)

    def _visit_pid_sessions(self, target_pid: int, visitor: Callable[[ctypes.c_void_p], None]) -> bool:
        if sys.platform != "win32" or target_pid <= 0:
            return False
        ole32 = ctypes.windll.ole32
        COINIT_APARTMENTTHREADED = 0x2
        CLSCTX_ALL = 0x17
        eRender = 0
        eMultimedia = 1

        hr_init = ole32.CoInitializeEx(None, COINIT_APARTMENTTHREADED)
        need_uninit = hr_init in (0, 1)  # S_OK or S_FALSE

        enumerator = ctypes.c_void_p()
        device = ctypes.c_void_p()
        mgr2 = ctypes.c_void_p()
        session_enum = ctypes.c_void_p()
        found = False
        try:
            hr = ole32.CoCreateInstance(
                ctypes.byref(_CLSID_MMDeviceEnumerator),
                None,
                CLSCTX_ALL,
                ctypes.byref(_IID_IMMDeviceEnumerator),
                ctypes.byref(enumerator),
            )
            if hr != 0 or not enumerator.value:
                return False

            # IMMDeviceEnumerator::GetDefaultAudioEndpoint (vtable index 4)
            get_default = _com_vtable_fn(
                enumerator, 4, ctypes.HRESULT, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)
            )
            if get_default(enumerator, eRender, eMultimedia, ctypes.byref(device)) != 0 or not device.value:
                return False

            # IMMDevice::Activate (vtable index 3)
            activate = _com_vtable_fn(
                device,
                3,
                ctypes.HRESULT,
                ctypes.POINTER(_GUID),
                wintypes.DWORD,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            )
            if activate(device, ctypes.byref(_IID_IAudioSessionManager2), CLSCTX_ALL, None, ctypes.byref(mgr2)) != 0 or not mgr2.value:
                return False

            # IAudioSessionManager2::GetSessionEnumerator (vtable index 5)
            get_enum = _com_vtable_fn(mgr2, 5, ctypes.HRESULT, ctypes.POINTER(ctypes.c_void_p))
            if get_enum(mgr2, ctypes.byref(session_enum)) != 0 or not session_enum.value:
                return False

            # IAudioSessionEnumerator::GetCount (vtable index 3)
            count = ctypes.c_int(0)
            get_count = _com_vtable_fn(session_enum, 3, ctypes.HRESULT, ctypes.POINTER(ctypes.c_int))
            if get_count(session_enum, ctypes.byref(count)) != 0:
                return False

            # IAudioSessionEnumerator::GetSession (vtable index 4)
            get_session = _com_vtable_fn(
                session_enum, 4, ctypes.HRESULT, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)
            )
            for idx in range(count.value):
                ctrl = ctypes.c_void_p()
                if get_session(session_enum, idx, ctypes.byref(ctrl)) != 0 or not ctrl.value:
                    continue
                ctrl2 = None
                vol = None
                try:
                    ctrl2 = _com_query_interface(ctrl, _IID_IAudioSessionControl2)
                    if not ctrl2:
                        continue
                    # IAudioSessionControl2::GetProcessId (vtable index 14)
                    spid = wintypes.DWORD(0)
                    get_pid = _com_vtable_fn(ctrl2, 14, ctypes.HRESULT, ctypes.POINTER(wintypes.DWORD))
                    if get_pid(ctrl2, ctypes.byref(spid)) != 0 or int(spid.value) != target_pid:
                        continue
                    vol = _com_query_interface(ctrl, _IID_ISimpleAudioVolume)
                    if vol:
                        visitor(vol)
                        found = True
                finally:
                    _com_release(vol)
                    _com_release(ctrl2)
                    _com_release(ctrl)
            return found
        except Exception:
            return False
        finally:
            _com_release(session_enum)
            _com_release(mgr2)
            _com_release(device)
            _com_release(enumerator)
            if need_uninit:
                try:
                    ole32.CoUninitialize()
                except Exception:
                    pass

    def get_pid_mute(self, pid: int) -> bool | None:
        states: list[bool] = []

        def _read(vol: ctypes.c_void_p) -> None:
            val = wintypes.BOOL(0)
            # ISimpleAudioVolume::GetMute (vtable index 6)
            get_mute = _com_vtable_fn(vol, 6, ctypes.HRESULT, ctypes.POINTER(wintypes.BOOL))
            if get_mute(vol, ctypes.byref(val)) == 0:
                states.append(bool(val.value))

        self._visit_pid_sessions(pid, _read)
        if not states:
            return None
        return all(states)

    def set_pid_mute(self, pid: int, mute: bool) -> bool:
        updated = False

        def _write(vol: ctypes.c_void_p) -> None:
            nonlocal updated
            # ISimpleAudioVolume::SetMute (vtable index 5)
            set_mute = _com_vtable_fn(vol, 5, ctypes.HRESULT, wintypes.BOOL, ctypes.c_void_p)
            if set_mute(vol, wintypes.BOOL(1 if mute else 0), None) == 0:
                updated = True

        self._visit_pid_sessions(pid, _write)
        return updated


class GameAudioMuter:
    """Safely mutes a target game process during runs and restores its original mute state."""

    def __init__(self, *, backend: Any | None = None) -> None:
        self._backend = backend or Win32CoreAudioBackend()
        self._muted_pid: int | None = None
        self._we_muted: bool = False

    def mute_hwnd(self, hwnd: int) -> bool:
        pid = int(self._backend.get_pid_for_hwnd(int(hwnd)) or 0)
        if pid <= 0:
            return False
        prior = self._backend.get_pid_mute(pid)
        if prior is True:
            # Respect user's existing manual mute; do not unmute on restore.
            self._muted_pid = pid
            self._we_muted = False
            return True
        if self._backend.set_pid_mute(pid, True):
            self._muted_pid = pid
            self._we_muted = True
            return True
        return False

    def restore(self) -> bool:
        pid = self._muted_pid
        we_muted = self._we_muted
        self._muted_pid = None
        self._we_muted = False
        if pid and we_muted:
            return bool(self._backend.set_pid_mute(pid, False))
        return False
