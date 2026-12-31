"""Unified executable launcher for PyInstaller portable build.

- Double-click (no arguments): launches the minimal PySide6 desktop GUI.
- `--mcp`: starts the MCP Server over stdio.
- Any other CLI flags (e.g. `--self-check`, `--loop`, `--single-run`): delegates to CLI.
"""

from __future__ import annotations

import sys

from stellasora_vita.service import enable_per_monitor_dpi_awareness


def main() -> int:
    enable_per_monitor_dpi_awareness()
    argv = sys.argv[1:]
    if not argv:
        from stellasora_vita.gui.app import main as gui_main

        return gui_main([])
    if argv[0] == "--mcp":
        from stellasora_vita.mcp_server import main as mcp_main

        return mcp_main(argv[1:])
    from stellasora_vita.cli import main as cli_main

    return cli_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
