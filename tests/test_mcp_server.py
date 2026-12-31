"""TDD tests for stellasora_vita.mcp_server (M2 MCP module)."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from stellasora_vita.mcp_server import create_mcp_server
from stellasora_vita.service import TowerJobManager, TowerRunRequest

VALID_LIGHT_PRESET = "AAAAogAAAHMAAABrzbADbYbBgAAMAGwAAAAA"


def _extract_json_payload(result: Any) -> dict[str, Any]:
    """Normalize mcp 1.x/2.x call_tool return values into a dict."""
    if isinstance(result, dict):
        return result
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        return structured
    content = getattr(result, "content", None)
    if isinstance(content, list) and content:
        text = getattr(content[0], "text", None)
        if isinstance(text, str):
            return json.loads(text)
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
        return result[1]
    blocks = result[0] if isinstance(result, tuple) else result
    if isinstance(blocks, list) and blocks:
        text = getattr(blocks[0], "text", None)
        if isinstance(text, str):
            return json.loads(text)
    raise AssertionError(f"Unexpected call_tool result shape: {result!r}")


def test_mcp_server_registers_expected_tools() -> None:
    server = create_mcp_server()
    tools = asyncio.run(server.list_tools())
    names = {t.name for t in tools}
    assert {
        "check_environment",
        "decode_preset",
        "start_tower_run",
        "get_tower_status",
        "stop_tower_run",
    }.issubset(names)
    # Verify rich self-documenting instructions & parameter descriptions
    assert "难度 8" in (server.instructions or "")
    start_tool = next(t for t in tools if t.name == "start_tower_run")
    schema = getattr(start_tool, "input_schema", None) or getattr(start_tool, "inputSchema", {})
    props = schema.get("properties", {})
    assert "description" in props["preset_code"]
    assert "description" in props["party_index"]
    assert "description" in props["resume_checkpoint"]
    resources = asyncio.run(server.list_resources())
    assert any(str(r.uri) == "vitty://guide" for r in resources)


def test_mcp_decode_preset_tool() -> None:
    server = create_mcp_server()
    raw_ok = asyncio.run(server.call_tool("decode_preset", {"preset_code": VALID_LIGHT_PRESET}))
    payload = _extract_json_payload(raw_ok)
    assert payload["ok"] is True
    assert payload["element"] == "光"
    assert payload["tower_name"] == "光土塔"
    assert len(payload["trekkers"]) == 3

    raw_bad = asyncio.run(server.call_tool("decode_preset", {"preset_code": "invalid!!!"}))
    bad_payload = _extract_json_payload(raw_bad)
    assert bad_payload["ok"] is False
    assert "预设码" in bad_payload["error"]


def test_mcp_async_job_lifecycle_and_single_flight(tmp_path: Path) -> None:
    started = threading.Event()

    def fake_runner(
        req: TowerRunRequest,
        stop_event: threading.Event,
        on_event: Any,
    ) -> int:
        assert req.quiet_stdout is True
        on_event("node", {"node": "星塔_入口_agent", "status": "starting"})
        on_event("log", {"level": "info", "message": "MCP mock run started"})
        started.set()
        while not stop_event.is_set():
            time.sleep(0.02)
        return 2

    mgr = TowerJobManager(runner_fn=fake_runner)
    server = create_mcp_server(
        job_manager=mgr,
        default_log_dir=tmp_path,
        env_checker=lambda: {"ready_to_run": True, "admin_mismatch": False, "issues": []},
    )

    # Start job
    start_res = _extract_json_payload(
        asyncio.run(
            server.call_tool(
                "start_tower_run",
                {
                    "preset_code": VALID_LIGHT_PRESET,
                    "runs": 2,
                    "party_index": -1,
                    "enable_650_abort": True,
                },
            )
        )
    )
    assert start_res["ok"] is True
    job_id = start_res["job_id"]
    assert start_res["state"] == "running"
    assert started.wait(timeout=2.0)

    # Second concurrent start must be cleanly rejected (not crash)
    conflict_res = _extract_json_payload(
        asyncio.run(server.call_tool("start_tower_run", {"preset_code": VALID_LIGHT_PRESET}))
    )
    assert conflict_res["ok"] is False
    assert "正在运行" in conflict_res["error"]

    # Query status
    status_res = _extract_json_payload(
        asyncio.run(server.call_tool("get_tower_status", {"job_id": job_id}))
    )
    assert status_res["state"] == "running"
    assert status_res["current_node"] == "星塔_入口_agent"

    # Stop job
    stop_res = _extract_json_payload(
        asyncio.run(server.call_tool("stop_tower_run", {"job_id": job_id}))
    )
    assert stop_res["state"] in ("stopping", "stopped")
    mgr.wait_for_idle(timeout=2.0)

    final_res = _extract_json_payload(
        asyncio.run(server.call_tool("get_tower_status", {"job_id": job_id}))
    )
    assert final_res["state"] == "stopped"


def test_mcp_start_tower_run_blocks_on_admin_mismatch(tmp_path: Path) -> None:
    called = []
    mgr = TowerJobManager(runner_fn=lambda req, stop, cb: (called.append(1) or 0), log_dir=tmp_path)
    bad_env = lambda: {
        "ready_to_run": False,
        "admin_mismatch": True,
        "issues": [
            {
                "level": "error",
                "code": "admin_mismatch",
                "message": "权限不匹配：游戏正以管理员身份运行，但本软件为普通权限。",
                "hint": "请以管理员身份运行 MCP 宿主进程。",
            }
        ],
    }
    server = create_mcp_server(job_manager=mgr, default_log_dir=tmp_path, env_checker=bad_env)
    res = _extract_json_payload(
        asyncio.run(server.call_tool("start_tower_run", {"preset_code": VALID_LIGHT_PRESET}))
    )
    assert res["ok"] is False
    assert res["admin_mismatch"] is True
    assert "权限不匹配" in res["error"]
    assert called == []


def test_mcp_stdio_initialize_and_tools_list_roundtrip() -> None:
    """Launch the real MCP server over stdio and verify JSON-RPC initialize + tools/list."""
    env = dict(os.environ)
    src_path = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    proc = subprocess.Popen(
        [sys.executable, "-m", "stellasora_vita.mcp_server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None
        init_req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "pytest-client", "version": "1.0"},
            },
        }
        proc.stdin.write(json.dumps(init_req) + "\n")
        proc.stdin.flush()
        init_line = proc.stdout.readline()
        assert init_line, f"No stdout from MCP server. stderr={proc.stderr.read() if proc.stderr else ''}"
        init_resp = json.loads(init_line)
        assert init_resp.get("id") == 1
        assert "result" in init_resp

        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}) + "\n")
        proc.stdin.flush()
        list_line = proc.stdout.readline()
        list_resp = json.loads(list_line)
        tool_names = {t["name"] for t in list_resp["result"]["tools"]}
        assert "start_tower_run" in tool_names
        assert "check_environment" in tool_names
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
