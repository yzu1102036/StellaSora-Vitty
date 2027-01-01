"""One-click PyInstaller portable Windows release builder for StellaSora-Vita.

Builds a single shared `--onedir` portable folder + zip archive containing TWO
tiny launchers sharing one `_internal/` directory:
- `Vitty.exe` (console=False): double-click minimal Win11 Fluent desktop GUI
- `Vitty-CLI.exe` (console=True): full CLI and `--mcp` stdio server

Bundles `awei_valuenet_v1.npz` (~190KB numpy-only), `data/v2_3_0/`, and
`maa_substrate/` while excluding PyTorch / CUDA / Rust / training scripts.

Usage:
    python scripts/build_release.py
    python scripts/build_release.py --no-zip
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

EXCLUDED_MODULES = [
    "torch",
    "torchvision",
    "torchaudio",
    "tensorboard",
    "scipy",
    "matplotlib",
    "pytest",
    "IPython",
    "jupyter",
    "tkinter",
    "stellasora_fast",
    # Unused heavy Qt addons (~250MB) not needed by the desktop GUI
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DExtras",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQml",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtDesigner",
]


def _write_spec_file(spec_path: Path) -> None:
    src_dir = (REPO_ROOT / "src").as_posix()
    gui_entry = (REPO_ROOT / "scripts" / "launcher_entry.py").as_posix()
    cli_entry = (REPO_ROOT / "scripts" / "cli_entry.py").as_posix()
    excludes_literal = repr(EXCLUDED_MODULES)

    spec_text = f"""# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_all

datas = []
binaries = []
hiddenimports = [
    "stellasora_vita.mcp_server",
    "stellasora_vita.gui.app",
    "stellasora_vita.cli",
]

for pkg in ("maa", "opencc", "rapidocr_onnxruntime", "qfluentwidgets", "qframelesswindow"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

gui_a = Analysis(
    [{gui_entry!r}],
    pathex=[{src_dir!r}],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={{}},
    runtime_hooks=[],
    excludes={excludes_literal},
    noarchive=False,
)
cli_a = Analysis(
    [{cli_entry!r}],
    pathex=[{src_dir!r}],
    binaries=[],
    datas=[],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={{}},
    runtime_hooks=[],
    excludes={excludes_literal},
    noarchive=False,
)

MERGE((gui_a, "Vitty", "Vitty"), (cli_a, "Vitty-CLI", "Vitty-CLI"))

gui_pyz = PYZ(gui_a.pure)
gui_exe = EXE(
    gui_pyz,
    gui_a.scripts,
    [],
    exclude_binaries=True,
    name="Vitty",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

cli_pyz = PYZ(cli_a.pure)
cli_exe = EXE(
    cli_pyz,
    cli_a.scripts,
    [],
    exclude_binaries=True,
    name="Vitty-CLI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
)

coll = COLLECT(
    gui_exe,
    gui_a.binaries,
    gui_a.datas,
    cli_exe,
    cli_a.binaries,
    cli_a.datas,
    strip=False,
    upx=False,
    name="Vitty",
)
"""
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(spec_text, encoding="utf-8")


def _copy_runtime_assets(dist_app_dir: Path) -> None:
    """Copy lean runtime assets next to the frozen executable / _internal directory."""
    internal_dir = dist_app_dir / "_internal"
    target_root = internal_dir if internal_dir.is_dir() else dist_app_dir

    # 1. ValueNet v8.1 weights (only the active 190KB weights, never dev backups)
    model_dst = target_root / "data" / "models" / "awei_valuenet_v1.npz"
    model_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "data" / "models" / "awei_valuenet_v1.npz", model_dst)

    # 2. v2.3.0 static catalog data
    shutil.copytree(
        REPO_ROOT / "data" / "v2_3_0",
        target_root / "data" / "v2_3_0",
        dirs_exist_ok=True,
    )

    # 3. Config defaults (never copy personal config/teams.toml or gui_presets.json)
    cfg_dst = target_root / "config"
    cfg_dst.mkdir(parents=True, exist_ok=True)
    for name in ("default_d8.toml", "sim_calibration.toml", "maa_option.json", "teams.example.toml"):
        src = REPO_ROOT / "config" / name
        if src.is_file():
            shutil.copy2(src, cfg_dst / name)

    # 4. maa_substrate (excluding runtime logs & __pycache__)
    shutil.copytree(
        REPO_ROOT / "maa_substrate",
        target_root / "maa_substrate",
        ignore=shutil.ignore_patterns("logs", "__pycache__", "*.pyc"),
        dirs_exist_ok=True,
    )

    # 5. License & Credits at top-level of portable folder
    for doc in ("LICENSE", "CREDITS.md", "README.md"):
        src = REPO_ROOT / doc
        if src.is_file():
            shutil.copy2(src, dist_app_dir / doc)


def build(*, make_zip: bool = True, version: str = "1.0.0") -> Path:
    release_dir = REPO_ROOT / "release"
    work_dir = release_dir / "build"
    dist_dir = release_dir / "dist"
    spec_path = release_dir / "Vitty.spec"
    _write_spec_file(spec_path)

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--distpath",
        str(dist_dir),
        "--workpath",
        str(work_dir),
        str(spec_path),
    ]

    print("[BUILD] Running PyInstaller (dual launcher: Vitty.exe + Vitty-CLI.exe)...")
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))

    app_dir = dist_dir / "Vitty"
    print(f"[BUILD] Copying lean runtime assets into {app_dir} ...")
    _copy_runtime_assets(app_dir)

    if make_zip:
        zip_base = release_dir / f"StellaSora-Vitty-v{version}-win64-portable"
        zip_path = Path(shutil.make_archive(str(zip_base), "zip", root_dir=str(dist_dir), base_dir="Vitty"))
        print(f"[BUILD] Portable archive ready: {zip_path}")
        return zip_path

    print(f"[BUILD] Portable folder ready: {app_dir}")
    return app_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Build portable Windows release for StellaSora-Vitty")
    parser.add_argument("--no-zip", action="store_true", help="Skip zipping the dist directory")
    parser.add_argument("--version", type=str, default="1.0.0", help="Release version tag for zip name")
    args = parser.parse_args()
    build(make_zip=not args.no_zip, version=args.version)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
