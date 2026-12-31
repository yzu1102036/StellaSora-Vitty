"""Tests for v2.3.0+calibration GameCatalog integrity."""

from stellasora_vita.catalog import GameCatalog


def test_manifest_all_30_tables_match() -> None:
    cat = GameCatalog()
    mismatches = cat.verify_manifest()
    assert mismatches == {}, f"Manifest row mismatches: {mismatches}"


def test_v230_christmas_character_and_events_present() -> None:
    cat = GameCatalog()
    assert 166 in cat.characters, "v2.3.0 character 166 (小禾·圣夜) missing"
    assert "小禾" in str(cat.characters[166].get("Name", ""))
    assert len(cat.events) == 28
    assert len(cat.event_options) == 86


def test_build_rank_thresholds() -> None:
    cat = GameCatalog()
    assert cat.score_to_build_rank(0) == 1
    assert cat.score_to_build_rank(5800) == 21
    assert cat.score_to_build_rank(8999) == 30
    assert cat.score_to_build_rank(9000) == 31
    assert cat.score_to_build_rank(10650) == 36
    assert cat.score_to_build_rank(12000) == 40
