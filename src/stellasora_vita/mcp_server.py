"""Model Context Protocol (MCP) server for StellaSora-Vitty auto-tower module.

Designed so external orchestrators, agents, or multi-feature StellaSora tools
can invoke high-ceiling auto-tower climbing cleanly over stdio (or HTTP) without
blocking on long 5~15 minute runs.

Entrypoints:
    python -m stellasora_vita.mcp_server
    stellasora-vita-mcp
    stellasora-vita --mcp
    Vitty-CLI.exe --mcp
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

from stellasora_vita.service import (
    TowerJobManager,
    TowerRunRequest,
    check_environment as service_check_environment,
    decode_preset_info,
    default_log_dir as service_default_log_dir,
    enable_per_monitor_dpi_awareness,
    inspect_checkpoint,
)

try:
    from mcp.server.mcpserver import MCPServer as _MCPServerCls
except ImportError:  # pragma: no cover - compatibility with mcp 1.x
    from mcp.server.fastmcp import FastMCP as _MCPServerCls

MCP_SERVER_INSTRUCTIONS = """\
StellaSora-Vitty (维维塔) — 《星塔旅人》D8 全自动爬塔 MCP 模块（ValueNet v8.1）。

【使用前提与边界（调用前必读）】
1. 账号前提：必须已解锁难度 8（D8）星塔，且「研究计划」全部点满；仅支持 Windows PC 客户端（StellaSora.exe / xtlr.exe），16:9 比例窗口（推荐 1920x1080 窗口化）。
2. 权限一致：若游戏以管理员身份运行，启动本 MCP 的宿主进程也必须以管理员身份运行，否则 start_tower_run 会因 admin_mismatch 拒绝启动。
3. 游戏起始界面：正常新开（resume_checkpoint=false）请停在游戏主界面（可见「出发」）或任意带左上角「返回主页」图标的常规界面，先关闭公告弹窗；挂机期间不要频繁移动鼠标抢焦点。
4. 秘纹与编队：预设码仅定义 3 名旅人与目标潜能，开打前会自动 OCR 识别当前实际装备秘纹并按主控属性自动进塔。指定编队 1~6 若与预设旅人不符会立即安全停机报错；100 条纪录满库时也会立即安全停机提醒。
5. 异步长任务模型：单局爬塔耗时 3~15 分钟，start_tower_run 会立即返回 job_id（内置单实例窗口锁），请轮询 get_tower_status 查看进度与战报，随时可调 stop_tower_run 安全中止。
6. 断点续行（resume_checkpoint=true）限制：仅在 6 小时内、同一预设码、快照有效且游戏仍停在塔内、且暂停期间未手动选牌/买商店/强化时可用；若已退回主界面或手动操作过请传 false 重开。
"""

VITTY_USAGE_GUIDE = MCP_SERVER_INSTRUCTIONS + """
【推荐调用顺序】
1. check_environment() — 确认 ready_to_run=true（窗口、16:9、权限匹配、权重齐全）。
2. decode_preset(preset_code) — 验证预设码有效，确认主控与 3 名旅人。
3. start_tower_run(preset_code, runs=1, party_index=1, enable_650_abort=False) — 异步启动。
4. get_tower_status(job_id) — 查询 state / current_node / recent_logs / recent_reports。
5. stop_tower_run(job_id) — 需要提前终止时安全停止。
"""


def create_mcp_server(
    *,
    job_manager: TowerJobManager | None = None,
    default_log_dir: Path | None = None,
    env_checker: Callable[[], dict[str, Any]] | None = None,
) -> Any:
    """Create and configure the StellaSora-Vitty MCP server instance."""
    log_dir = Path(default_log_dir) if default_log_dir is not None else service_default_log_dir()
    manager = job_manager or TowerJobManager(log_dir=log_dir)
    _check_env = env_checker or service_check_environment

    server = _MCPServerCls(
        name="stellasora-vitty",
        instructions=MCP_SERVER_INSTRUCTIONS,
    )

    @server.resource("vitty://guide", name="vitty_usage_guide", description="StellaSora-Vitty 完整使用前提、防呆机制与参数说明")
    def read_usage_guide() -> str:
        return VITTY_USAGE_GUIDE

    @server.tool()
    def check_environment(
        lang: Annotated[str, Field(description="游戏客户端语言：tw（默认）/ cn / en / jp / kr")] = "tw",
    ) -> dict[str, Any]:
        """检测 StellaSora.exe / xtlr.exe 窗口、16:9 分辨率、管理员权限是否匹配、ValueNet 权重及本地 6 小时断点快照状态。调用 start_tower_run 前建议先调用本工具。"""
        try:
            with contextlib.redirect_stdout(sys.stderr):
                env = _check_env()
            cp = inspect_checkpoint(log_dir)
            return {
                "ready_to_run": env["ready_to_run"],
                "maa_ok": env["maa_ok"],
                "valuenet_weights_ok": env["valuenet_weights_ok"],
                "self_is_admin": env["self_is_admin"],
                "game_is_admin": env["game_is_admin"],
                "admin_mismatch": env["admin_mismatch"],
                "resolution_status": env["resolution_status"],
                "xtlr_window": env["xtlr_window"],
                "issues": env["issues"],
                "checkpoint": cp,
            }
        except Exception as exc:
            return {"ready_to_run": False, "error": str(exc)}

    @server.tool()
    def decode_preset(
        preset_code: Annotated[str, Field(description="游戏内「编队→潜能预设→分享」导出的潜能预设码（短码/长码均可，秘纹会在开打前自动按实际装备识别）")],
        lang: Annotated[str, Field(description="旅人与潜能名称输出语言：tw（默认）/ cn / en / jp / kr")] = "tw",
    ) -> dict[str, Any]:
        """解析游戏内潜能预设码，返回主控与援护 3 名旅人、目标潜能、属性与对应属性塔；若预设码无效或含底表未收录新角色会返回 ok=false 与中文原因。"""
        try:
            info = decode_preset_info(preset_code, lang=lang)
            return {k: v for k, v in info.items() if k != "raw"}
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

    @server.tool()
    def start_tower_run(
        preset_code: Annotated[str, Field(description="必填。游戏内导出的潜能预设码（需与游戏内对应编队一致）")],
        runs: Annotated[int, Field(ge=1, le=99, description="计划刷取的完整局数（1~99，默认 1）")] = 1,
        party_index: Annotated[
            int,
            Field(
                ge=-1,
                le=6,
                description="游戏编队编号：1~6=指定编队（推荐，若与预设旅人不符会立即安全停机报错）；0=沿用当前已选编队；-1=遍历 1~6 自动匹配预设队伍",
            ),
        ] = 1,
        enable_650_abort: Annotated[bool, Field(description="前 5 层 650 辉光币赌局未中时是否自动放弃分解并重开（不扣局数，默认 false）")] = False,
        resume_checkpoint: Annotated[
            bool,
            Field(
                description="是否从 6 小时内本地崩溃快照断点续行（默认 false）。仅当游戏仍在塔内、同预设码、且暂停期间未手动选牌/买商店时设为 true"
            ),
        ] = False,
        lang: Annotated[str, Field(description="游戏客户端语言：tw（默认）/ cn / en / jp / kr")] = "tw",
    ) -> dict[str, Any]:
        """异步启动全自动 D8 爬塔任务并立即返回 job_id（不阻塞超时）。启动前强制校验预设码、游戏窗口、16:9 比例与管理员权限匹配；内置单实例窗口锁与 100 纪录满库自动停机保护。"""
        try:
            decode_preset_info(preset_code, lang=lang)
            with contextlib.redirect_stdout(sys.stderr):
                env = _check_env()
            if not env.get("ready_to_run"):
                issues = env.get("issues") or []
                err = next((i for i in issues if i.get("level") == "error"), None)
                msg = (
                    f"{err['message']} {err.get('hint', '')}".strip()
                    if err
                    else "环境未就绪，请先调用 check_environment 查看详情。"
                )
                return {
                    "ok": False,
                    "error": msg,
                    "admin_mismatch": bool(env.get("admin_mismatch")),
                    "issues": issues,
                }
            if resume_checkpoint:
                cp = inspect_checkpoint(log_dir, preset_code=preset_code)
                if not cp["available"]:
                    return {"ok": False, "error": f"无法断点续行：{cp['reason']}"}

            req = TowerRunRequest(
                preset_code=preset_code.strip(),
                runs=int(runs),
                party_index=int(party_index),
                enable_650_abort=bool(enable_650_abort),
                resume_checkpoint=bool(resume_checkpoint),
                policy="valuenet",
                lang=lang,
                log_dir=log_dir,
                quiet_stdout=True,
            )
            snap = manager.start_job(req)
            return {"ok": True, **snap}
        except (ValueError, RuntimeError) as exc:
            return {"ok": False, "error": str(exc)}

    @server.tool()
    def get_tower_status(
        job_id: Annotated[str | None, Field(description="任务 ID；省略时查询当前运行中或最近一次任务")] = None,
        report_limit: Annotated[int, Field(ge=1, le=20, description="返回的最近结算战报条数（1~20，默认 5）")] = 5,
    ) -> dict[str, Any]:
        """查询爬塔任务的实时状态（idle/running/stopping/succeeded/stopped/failed）、当前节点、最近日志与最新战报摘要。"""
        return manager.get_status(job_id=job_id, report_limit=max(1, min(20, int(report_limit))))

    @server.tool()
    def stop_tower_run(
        job_id: Annotated[str | None, Field(description="要停止的任务 ID；省略时停止当前运行中的任务")] = None,
    ) -> dict[str, Any]:
        """安全中止当前正在运行的爬塔任务（等价于按 F10 急停）。"""
        return manager.stop_job(job_id=job_id)

    return server


def main(argv: list[str] | None = None) -> int:
    enable_per_monitor_dpi_awareness()
    parser = argparse.ArgumentParser(
        prog="stellasora-vita-mcp",
        description="StellaSora-Vitty MCP Server (stdio or streamable-http)",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http", "sse"),
        default="stdio",
        help="MCP transport protocol (default: stdio)",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="Directory for run logs, reports, and checkpoints",
    )
    args = parser.parse_args(argv)

    server = create_mcp_server(default_log_dir=args.log_dir)
    server.run(transport=args.transport)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
