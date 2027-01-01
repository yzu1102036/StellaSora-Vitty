"""Unit tests for silent multi-source update checker."""

from __future__ import annotations

from typing import Any

from stellasora_vita.gui.updater import (
    check_latest_version,
    is_newer_version,
    parse_version_tuple,
)


def test_version_parsing_and_comparison() -> None:
    assert parse_version_tuple("v1.0.2") == (1, 0, 2)
    assert parse_version_tuple("1.10.0") == (1, 10, 0)
    assert is_newer_version("1.0.2", "1.0.1") is True
    assert is_newer_version("v1.1.0", "1.0.9") is True
    assert is_newer_version("1.0.1", "1.0.1") is False
    assert is_newer_version("1.0.0", "1.0.1") is False


def test_check_latest_version_falls_back_from_cdn_to_github_api() -> None:
    tried: list[str] = []

    def fake_fetch(url: str, timeout: float) -> dict[str, Any]:
        tried.append(url)
        if "jsdelivr" in url:
            raise TimeoutError("CDN blocked")
        return {
            "tag_name": "v1.0.2",
            "html_url": "https://github.com/aerofrix/StellaSora-Vitty/releases/tag/v1.0.2",
            "body": "修复若干问题",
        }

    info = check_latest_version("1.0.1", fetcher=fake_fetch)
    assert len(tried) == 3
    assert info is not None
    assert info["has_update"] is True
    assert info["latest"] == "1.0.2"
    assert info["release_url"].endswith("/v1.0.2")
    assert info["notes"] == "修复若干问题"


def test_check_latest_version_reads_mirror_url_from_version_json() -> None:
    def fake_fetch(url: str, timeout: float) -> dict[str, Any]:
        return {
            "version": "1.0.2",
            "release_url": "https://github.com/aerofrix/StellaSora-Vitty/releases/latest",
            "mirror_url": "https://pan.quark.cn/s/example123",
            "mirror_label": "夸克网盘下载",
            "notes": "新增自动更新检测",
        }

    info = check_latest_version("1.0.1", fetcher=fake_fetch)
    assert info is not None
    assert info["has_update"] is True
    assert info["mirror_url"] == "https://pan.quark.cn/s/example123"
    assert info["mirror_label"] == "夸克网盘下载"


def test_check_latest_version_returns_none_silently_when_all_sources_fail() -> None:
    def always_fail(url: str, timeout: float) -> dict[str, Any]:
        raise ConnectionError("offline")

    assert check_latest_version("1.0.1", fetcher=always_fail) is None
