"""TDD tests for Win32 16:9 window resizer and per-process Core Audio muter."""

from __future__ import annotations

import pytest

from stellasora_vita.gui.win32_tools import (
    GameAudioMuter,
    choose_target_16_9_client_size,
    resize_window_to_16_9,
)


class TestChooseTarget169ClientSize:
    def test_2560x1560_16_10_picks_1920x1080(self) -> None:
        assert choose_target_16_9_client_size(2560, 1560, frame_dw=16, frame_dh=39) == (1920, 1080)

    def test_1920x1152_16_10_with_borders_drops_to_1600x900(self) -> None:
        # 1920 + 16 > 1920 work_w, so must pick 1600x900 instead of overflowing horizontally
        assert choose_target_16_9_client_size(1920, 1152, frame_dw=16, frame_dh=39) == (1600, 900)

    def test_1680x1002_16_10_picks_1600x900(self) -> None:
        assert choose_target_16_9_client_size(1680, 1002, frame_dw=16, frame_dh=39) == (1600, 900)

    def test_1440x860_16_10_picks_1280x720(self) -> None:
        assert choose_target_16_9_client_size(1440, 860, frame_dw=16, frame_dh=39) == (1280, 720)

    def test_16_10_tiers_preserve_matching_16_9_tier_on_large_screen(self) -> None:
        # On 2560x1560 work area, 1728x1080 -> 1920x1080, 1440x900 -> 1600x900, 1152x720 -> 1280x720
        assert choose_target_16_9_client_size(2560, 1560, frame_dw=16, frame_dh=39, current_h=1080) == (1920, 1080)
        assert choose_target_16_9_client_size(2560, 1560, frame_dw=16, frame_dh=39, current_h=900) == (1600, 900)
        assert choose_target_16_9_client_size(2560, 1560, frame_dw=16, frame_dh=39, current_h=720) == (1280, 720)

    def test_16_10_1080_tier_safely_downgrades_when_screen_too_narrow(self) -> None:
        # On 1920x1152 work area with 16px border, 1920x1080 overflows -> safely drops to 1600x900
        assert choose_target_16_9_client_size(1920, 1152, frame_dw=16, frame_dh=39, current_h=1080) == (1600, 900)

    def test_small_screen_scales_to_valid_16_9(self) -> None:
        w, h = choose_target_16_9_client_size(1200, 700, frame_dw=16, frame_dh=39)
        assert w + 16 <= 1200
        assert h + 39 <= 700
        assert abs((w / h) - (16.0 / 9.0)) < 0.02


class TestResizeWindowTo169:
    def test_invalid_hwnd_returns_error(self) -> None:
        res = resize_window_to_16_9(0)
        assert res["ok"] is False
        assert "窗口" in res["error"]

    def test_resizes_and_centers_with_mock_backend(self) -> None:
        calls: dict[str, object] = {}

        def fake_apply(hwnd: int) -> dict[str, object]:
            calls["hwnd"] = hwnd
            return {
                "ok": True,
                "target": (1600, 900),
                "actual": (1600, 900),
                "message": "已调整为 1600×900（16:9）",
            }

        res = resize_window_to_16_9(12345, _backend=fake_apply)
        assert calls["hwnd"] == 12345
        assert res["ok"] is True
        assert res["actual"] == (1600, 900)


class TestGameAudioMuter:
    def test_mutes_unmuted_process_and_restores_on_stop(self) -> None:
        state = {"muted": False, "set_calls": []}

        class FakeBackend:
            def get_pid_for_hwnd(self, hwnd: int) -> int:
                return 4242 if hwnd == 99 else 0

            def get_pid_mute(self, pid: int) -> bool | None:
                return state["muted"] if pid == 4242 else None

            def set_pid_mute(self, pid: int, mute: bool) -> bool:
                assert pid == 4242
                state["muted"] = mute
                state["set_calls"].append(mute)
                return True

        muter = GameAudioMuter(backend=FakeBackend())
        assert muter.mute_hwnd(99) is True
        assert state["muted"] is True
        assert state["set_calls"] == [True]

        assert muter.restore() is True
        assert state["muted"] is False
        assert state["set_calls"] == [True, False]

        # Idempotent second restore does nothing
        assert muter.restore() is False
        assert state["set_calls"] == [True, False]

    def test_does_not_unmute_if_user_already_muted_game(self) -> None:
        state = {"muted": True, "set_calls": []}

        class FakeBackend:
            def get_pid_for_hwnd(self, hwnd: int) -> int:
                return 4242

            def get_pid_mute(self, pid: int) -> bool | None:
                return state["muted"]

            def set_pid_mute(self, pid: int, mute: bool) -> bool:
                state["muted"] = mute
                state["set_calls"].append(mute)
                return True

        muter = GameAudioMuter(backend=FakeBackend())
        assert muter.mute_hwnd(99) is True
        assert state["set_calls"] == []  # Already muted; no redundant write needed

        assert muter.restore() is False
        assert state["muted"] is True  # User's manual mute is preserved!
        assert state["set_calls"] == []
