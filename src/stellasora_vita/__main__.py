"""Allow invoking the package directly via ``python -m stellasora_vita``."""

from stellasora_vita.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
