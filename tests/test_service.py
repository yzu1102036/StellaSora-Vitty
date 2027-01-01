"""TDD unit tests for stellasora_vita.service (M1 unified service layer)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from stellasora_vita.service import (
    TowerJobManager,
    TowerRunRequest,
    check_environment,
    decode_preset_info,
    inspect_checkpoint,
    parse_recent_reports,
)

VALID_LIGHT_PRESET = "AAAAogAAAHMAAABrzbADbYbBgAAMAGwAAAAA"


SAMPLE_REPORT_TEXT = """\
========================================================================
[2026-12-30 14:35:46] 第 2 条完整纪录 (早退 0 次) | 队伍: 小禾（圣夜）+埃莉诺+杏子 (风) | Lv.32 | 9420分 | 总抓 71 (27/17/27)
【主秘纹】鹿鸣 / 白日花园 / 掌间星芒
【音符改档估算】按已读库存，协奏总级数 9→11，搬运13/15枚 | 暴发之音+10 / 强攻之音+3
【冲顶评估】战力指数 83.32 | 改档后核心缺 12 级 | 保留次选 0 级 | 预估改档后 Lv.33 (9660分) | 结算处理：已留存（本轮前5保底留存(第2/5张)）
========================================================================
========================================================================
[2026-12-30 16:55:48] 第 1 条完整纪录 (早退 0 次) | 队伍: 小禾（圣夜）+杏子+埃莉诺 (风) | Lv.30 | 8760分 | 总抓 82 (33/27/22)
【主秘纹】掌间星芒 / 一二三，跳！ / 冬夜后的黎明
【音符改档估算】按已读库存，协奏总级数 6→8，搬运10/15枚 | 幸运之音+4 / 强攻之音+6
【冲顶评估】战力指数 98.20 | 改档后核心缺 1 级 | 保留次选 0 级 | 预估改档后 Lv.31 (9000分) | 结算处理：已留存（本轮首张基准档(#1)）
========================================================================
"""


def test_decode_preset_info_returns_structured_summary() -> None:
    info = decode_preset_info(VALID_LIGHT_PRESET)
    assert info["ok"] is True
    assert info["element"] == "光"
    assert info["tower_name"] == "光土塔"
    assert len(info["trekkers"]) == 3
    assert info["trekkers"][0]["role"] == "主控"
    assert info["trekkers"][0]["name"] == "破曉塵沙"
    assert decode_preset_info(VALID_LIGHT_PRESET, lang="cn")["trekkers"][0]["name"] == "尘沙（源初）"
    assert len(info["trekkers"][0]["pink_cores"]) == 2
    assert len(info["trekkers"][0]["lv6_targets"]) == 8
    assert len(info["trekkers"][1]["lv6_targets"]) == 2
    assert len(info["trekkers"][2]["lv6_targets"]) == 1
    assert info["has_embedded_discs"] is False
    assert "秘纹" in info["note"]


def test_decode_preset_info_rejects_empty_or_invalid_code() -> None:
    with pytest.raises(ValueError, match="预设码"):
        decode_preset_info("")
    with pytest.raises(ValueError, match="预设码"):
        decode_preset_info("not-a-valid-share-code!!!")


def test_inspect_checkpoint_valid_expired_and_mismatch(tmp_path: Path) -> None:
    cp_path = tmp_path / "u650_checkpoint.json"
    # Missing
    res_missing = inspect_checkpoint(tmp_path)
    assert res_missing["available"] is False

    # Valid recent checkpoint
    now = time.time()
    cp_path.write_text(
        json.dumps(
            {
                "saved_at": now - 600,
                "share_code": VALID_LIGHT_PRESET,
                "shop_visits": 2,
                "owned_potentials": {"a": 3, "b": 2},
                "gamble_650_triggered": True,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    res_ok = inspect_checkpoint(tmp_path, preset_code=VALID_LIGHT_PRESET)
    assert res_ok["available"] is True
    assert res_ok["shop_visits"] == 2
    assert res_ok["owned_count"] == 2
    assert res_ok["gamble_650_triggered"] is True
    assert 9.0 <= res_ok["age_minutes"] <= 11.0

    # Preset mismatch
    res_mis = inspect_checkpoint(tmp_path, preset_code="OTHER_PRESET")
    assert res_mis["available"] is False
    assert "预设码" in res_mis["reason"]

    # Expired (> 6h)
    cp_path.write_text(
        json.dumps({"saved_at": now - 7 * 3600, "share_code": VALID_LIGHT_PRESET}),
        encoding="utf-8",
    )
    res_exp = inspect_checkpoint(tmp_path, preset_code=VALID_LIGHT_PRESET)
    assert res_exp["available"] is False
    assert "过期" in res_exp["reason"]

    # Non-dict JSON & completed snapshot must not crash
    cp_path.write_text("[]", encoding="utf-8")
    assert inspect_checkpoint(tmp_path)["available"] is False

    cp_path.write_text(
        json.dumps({"saved_at": now - 60, "share_code": VALID_LIGHT_PRESET, "in_progress": False}),
        encoding="utf-8",
    )
    assert inspect_checkpoint(tmp_path, preset_code=VALID_LIGHT_PRESET)["available"] is False


def test_parse_recent_reports_returns_newest_first(tmp_path: Path) -> None:
    (tmp_path / "爬塔纪录日志.txt").write_text(SAMPLE_REPORT_TEXT, encoding="utf-8")
    reports = parse_recent_reports(tmp_path, limit=5)
    assert len(reports) == 2
    latest = reports[0]
    assert latest["timestamp"] == "2026-12-30 16:55:48"
    assert latest["element"] == "风"
    assert latest["raw_score"] == 8760
    assert latest["est_score"] == 9000
    assert latest["est_level"] == 31
    assert latest["is_rainbow"] is True
    assert latest["core_missing"] == 1
    assert latest["total_grabs"] == 82
    assert latest["combat_index"] == pytest.approx(98.20)
    assert reports[1]["est_score"] == 9660


def test_check_environment_flags_admin_mismatch_and_non_1080p(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_raw = {
        "ok": True,
        "resource_loaded": True,
        "isolated": True,
        "pipeline_node_count": 140,
        "registered_total_custom_nodes": 25,
        "xtlr_window": {
            "hwnd": 12345,
            "title": "星塔旅人",
            "exe": "xtlr.exe",
            "client_width": 1280,
            "client_height": 720,
            "aspect": {"ok": True, "ratio_label": "16:9"},
        },
    }
    monkeypatch.setattr("stellasora_vita.service.run_maa_self_check", lambda **kw: fake_raw)
    monkeypatch.setattr("stellasora_vita.service.is_current_process_admin", lambda: False)
    monkeypatch.setattr("stellasora_vita.service.is_window_process_admin", lambda hwnd: True)

    env = check_environment()
    assert env["admin_mismatch"] is True
    assert env["ready_to_run"] is False
    assert env["resolution_status"] == "non_1080p_warning"
    codes = {i["code"] for i in env["issues"]}
    assert "admin_mismatch" in codes
    assert "non_1080p_resolution" in codes


def test_check_environment_ready_when_1080p_and_same_privilege(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_raw = {
        "ok": True,
        "resource_loaded": True,
        "isolated": True,
        "pipeline_node_count": 140,
        "registered_total_custom_nodes": 25,
        "xtlr_window": {
            "hwnd": 12345,
            "title": "星塔旅人",
            "exe": "xtlr.exe",
            "client_width": 1920,
            "client_height": 1080,
            "aspect": {"ok": True, "ratio_label": "16:9"},
        },
    }
    monkeypatch.setattr("stellasora_vita.service.run_maa_self_check", lambda **kw: fake_raw)
    monkeypatch.setattr("stellasora_vita.service.is_current_process_admin", lambda: False)
    monkeypatch.setattr("stellasora_vita.service.is_window_process_admin", lambda hwnd: False)

    env = check_environment()
    assert env["admin_mismatch"] is False
    assert env["resolution_status"] == "ok"
    assert env["ready_to_run"] is True
    assert env["issues"] == []


def test_job_manager_single_flight_and_clean_stop(tmp_path: Path) -> None:
    started = threading.Event()
    release = threading.Event()

    def fake_runner(
        req: TowerRunRequest,
        stop_event: threading.Event,
        on_event: Any,
    ) -> int:
        on_event("node", {"node": "星塔_入口_agent", "status": "starting"})
        on_event("log", {"level": "info", "message": "测试启动成功"})
        started.set()
        while not stop_event.is_set() and not release.is_set():
            time.sleep(0.02)
        return 0 if not stop_event.is_set() else 2

    mgr = TowerJobManager(runner_fn=fake_runner)
    req = TowerRunRequest(preset_code=VALID_LIGHT_PRESET, runs=1, log_dir=tmp_path)

    snap = mgr.start_job(req)
    assert snap["state"] == "running"
    assert started.wait(timeout=2.0)

    # Single-flight lock rejects concurrent start
    with pytest.raises(RuntimeError, match="正在运行"):
        mgr.start_job(req)

    st_running = mgr.get_status(snap["job_id"])
    assert st_running["current_node"] == "星塔_入口_agent"
    assert any("测试启动成功" in line for line in st_running["recent_logs"])

    # Stop cleanly
    stop_res = mgr.stop_job(snap["job_id"])
    assert stop_res["state"] in ("stopping", "stopped")
    mgr.wait_for_idle(timeout=2.0)

    st_done = mgr.get_status(snap["job_id"])
    assert st_done["state"] == "stopped"
