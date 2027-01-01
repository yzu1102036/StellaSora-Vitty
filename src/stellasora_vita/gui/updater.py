"""Zero-dependency silent multi-source update checker (CDN -> GitHub API fallback)."""

from __future__ import annotations

import json
import re
import urllib.request
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version as pkg_version
from typing import Any

REPO_OWNER = "yzu1102036"
REPO_NAME = "StellaSora-Vitty"
DEFAULT_RELEASE_URL = f"https://github.com/{REPO_OWNER}/{REPO_NAME}/releases/latest"

UPDATE_SOURCES: tuple[str, ...] = (
    f"https://fastly.jsdelivr.net/gh/{REPO_OWNER}/{REPO_NAME}@main/version.json",
    f"https://cdn.jsdelivr.net/gh/{REPO_OWNER}/{REPO_NAME}@main/version.json",
    f"https://api.github.com/repos/{REPO_OWNER}/{REPO_NAME}/releases/latest",
)


def get_app_version() -> str:
    try:
        return pkg_version("stellasora-vita")
    except PackageNotFoundError:
        return "1.0.1"


APP_VERSION = get_app_version()


def parse_version_tuple(raw: str) -> tuple[int, ...]:
    cleaned = str(raw or "").strip().lstrip("vV")
    nums = re.findall(r"\d+", cleaned)
    return tuple(int(n) for n in nums[:4]) if nums else (0,)


def is_newer_version(latest: str, current: str) -> bool:
    a = parse_version_tuple(latest)
    b = parse_version_tuple(current)
    max_len = max(len(a), len(b))
    a_pad = a + (0,) * (max_len - len(a))
    b_pad = b + (0,) * (max_len - len(b))
    return a_pad > b_pad


def _http_fetch_json(url: str, timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": f"StellaSora-Vitty/{APP_VERSION}",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read().decode("utf-8", errors="replace")
    parsed = json.loads(data)
    if not isinstance(parsed, dict):
        raise ValueError("Update payload is not a JSON object")
    return parsed


def _normalize_payload(payload: dict[str, Any], current_version: str) -> dict[str, Any] | None:
    latest = str(payload.get("version") or payload.get("tag_name") or "").strip().lstrip("vV")
    if not latest:
        return None
    release_url = str(
        payload.get("release_url") or payload.get("html_url") or DEFAULT_RELEASE_URL
    ).strip()
    mirror_url = str(payload.get("mirror_url") or "").strip()
    mirror_label = str(payload.get("mirror_label") or "備用下載").strip()
    notes = str(payload.get("notes") or payload.get("body") or "").strip()
    if len(notes) > 360:
        notes = notes[:357].rstrip() + "..."
    return {
        "has_update": is_newer_version(latest, current_version),
        "current": current_version.lstrip("vV"),
        "latest": latest,
        "release_url": release_url,
        "mirror_url": mirror_url,
        "mirror_label": mirror_label,
        "notes": notes,
    }


def check_latest_version(
    current_version: str = APP_VERSION,
    *,
    sources: tuple[str, ...] = UPDATE_SOURCES,
    fetcher: Callable[[str, float], dict[str, Any]] | None = None,
    timeout: float = 4.0,
) -> dict[str, Any] | None:
    """Silently check update sources in priority order; returns None on network failure."""
    fetch = fetcher or _http_fetch_json
    for url in sources:
        try:
            payload = fetch(url, timeout)
            info = _normalize_payload(payload, current_version)
            if info is not None:
                return info
        except Exception:
            continue
    return None
