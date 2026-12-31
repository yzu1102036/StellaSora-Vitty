"""Minimal external-project MCP client demo for StellaSora-Vitty.

Demonstrates how another automation project (e.g. daily/stamina assistant) or
AI orchestrator can connect to Vitty's climb-tower MCP module over stdio,
either via Python source or via the packaged `Vitty-CLI.exe --mcp`.

Usage:
    # Connect via Python source
    python examples/mcp_client_demo.py

    # Connect via packaged Windows portable binary (no Python needed on target)
    python examples/mcp_client_demo.py --exe release/dist/Vitty/Vitty-CLI.exe
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SAMPLE_PRESET = "AAAAogAAAHMAAABrzbADbYbBgAAMAGwAAAAA"


def _parse_tool_result(res: Any) -> Any:
    structured = getattr(res, "structuredContent", None) or getattr(res, "structured_content", None)
    if structured is not None:
        return structured
    content = getattr(res, "content", None) or []
    if content and hasattr(content[0], "text"):
        try:
            return json.loads(content[0].text)
        except Exception:
            return content[0].text
    return str(res)


async def run_demo(server_params: StdioServerParameters) -> int:
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            tool_names = [t.name for t in tools.tools]
            print("[1/4] Connected MCP tools:", tool_names)

            env_res = _parse_tool_result(await session.call_tool("check_environment", {}))
            print("[2/4] check_environment -> ready_to_run=", env_res.get("ready_to_run"), "issues=", len(env_res.get("issues") or []))

            dec_res = _parse_tool_result(await session.call_tool("decode_preset", {"preset_code": SAMPLE_PRESET}))
            names = [tk["name"] for tk in dec_res.get("trekkers", [])]
            print(f"[3/4] decode_preset -> ok={dec_res.get('ok')} | tower={dec_res.get('tower_name')} | trekkers={names}")

            bad_res = _parse_tool_result(await session.call_tool("decode_preset", {"preset_code": "bad-code"}))
            print(f"[4/4] decode_preset(invalid) -> ok={bad_res.get('ok')} | error={bad_res.get('error')}")

            status_res = _parse_tool_result(await session.call_tool("get_tower_status", {"report_limit": 2}))
            print(f"[OK]  get_tower_status -> state={status_res.get('state')} | recent_reports={len(status_res.get('recent_reports') or [])}")
            return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="External MCP client integration demo for Vitty")
    parser.add_argument("--exe", type=Path, default=None, help="Path to packaged Vitty-CLI.exe (optional)")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    if args.exe is not None:
        params = StdioServerParameters(
            command=str(args.exe.resolve()),
            args=["--mcp"],
            cwd=str(args.exe.resolve().parent),
        )
    else:
        env = dict(os.environ)
        src = str(repo_root / "src")
        env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "stellasora_vita.mcp_server"],
            cwd=str(repo_root),
            env=env,
        )

    return asyncio.run(run_demo(params))


if __name__ == "__main__":
    raise SystemExit(main())
