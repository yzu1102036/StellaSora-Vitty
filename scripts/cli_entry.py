"""Console executable entrypoint for PyInstaller portable build (CLI & MCP)."""

from __future__ import annotations

import sys

from stellasora_vita.service import enable_per_monitor_dpi_awareness


def main() -> int:
    enable_per_monitor_dpi_awareness()
    argv = sys.argv[1:]
    if argv and argv[0] == "--mcp":
        from stellasora_vita.mcp_server import main as mcp_main

        return mcp_main(argv[1:])
    from stellasora_vita.cli import main as cli_main

    return cli_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
