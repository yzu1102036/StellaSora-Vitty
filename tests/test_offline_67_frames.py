"""Offline regression on user's native 1920x1080 real-game captures (recon + samples)."""

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from stellasora_vita.catalog import GameCatalog
from stellasora_vita.perception.recognizer import (
    FrameRecognizer,
    SceneType,
    extract_clean_int,
    snap_enhancer_price,
    snap_shop_price,
)
from stellasora_vita.perception.synchronizer import StateSynchronizer
from stellasora_vita.policy.analytical_ev import AnalyticalEVPolicy

_RECON_ENV = os.environ.get("STELLASORA_RECON_DIR", "").strip()
RECON_DIR = Path(_RECON_ENV) if _RECON_ENV else Path("__nonexistent_recon_dir__")


def _imread_unicode(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    assert img is not None, f"Failed to decode {path}"
    return img


def test_blue_lobby_banner_does_not_trigger_npc_event() -> None:
    """Ensure non-event blue UI strips without white cards & consequence text return UNKNOWN."""
    cat = GameCatalog()
    rec = FrameRecognizer(cat, ocr_engine=lambda _img: ([], 0.0))
    # Synthetic dark lobby frame with 2 blue banners (BGR=(240, 140, 20))
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    img[300:350, 600:1600] = (240, 140, 20)
    img[450:500, 600:1600] = (240, 140, 20)
    obs = rec.recognize(img)
    assert obs.scene == SceneType.UNKNOWN


def test_ocr_helper_pitfall_fixes() -> None:
    assert extract_clean_int("1,580") == 1580
    assert extract_clean_int("1.610") == 1610
    assert snap_enhancer_price(600) == 60
    assert snap_enhancer_price(1200) == 120
    assert snap_enhancer_price(260) == 260
    assert snap_shop_price("drink_random", [200, 100]) == (100, 5)
    assert snap_shop_price("note_5", [90, 72]) == (72, 8)
    assert snap_shop_price("note_15", [400, 200]) == (200, 5)


@pytest.mark.skipif(not RECON_DIR.exists(), reason="Local 1920x1080 recon screenshots not present")
def test_recon_key_scenes_offline_regression() -> None:
    """Verify real 1920x1080 captures: 2-card enhancer, 20F terminal shop, and shelf parse cleanly."""
    cat = GameCatalog()
    rec = FrameRecognizer(cat)
    sync = StateSynchronizer(cat)
    pol = AnalyticalEVPolicy()

    enh_img_path = RECON_DIR / "03_01_强化机_选择潜能强化.png"
    if enh_img_path.exists():
        obs = rec.recognize(_imread_unicode(enh_img_path))
        assert obs.scene in (SceneType.ENHANCER_SELECT, SceneType.POTENTIAL_SELECT)
        assert len(obs.potential_cards) == 2, f"Expected 2-card enhancer layout, got {len(obs.potential_cards)}"
        sync.observe(obs)
        ctx = sync.build_context(obs)
        assert ctx is not None
        dec = pol.decide(ctx)
        assert dec.chosen.slot_index in (0, 1)

    term_menu = RECON_DIR / "04_01_终局商店菜单.png"
    if term_menu.exists():
        obs = rec.recognize(_imread_unicode(term_menu))
        assert obs.scene == SceneType.SHOP_MENU
        assert obs.is_final_shop is True

    term_shelf = RECON_DIR / "04_02_终局商店货架.png"
    if term_shelf.exists():
        obs = rec.recognize(_imread_unicode(term_shelf))
        assert obs.scene == SceneType.SHOP_SHELF
        assert len(obs.shop_goods) == 8
        avail_goods = [g for g in obs.shop_goods if not g.sold_out]
        assert len(avail_goods) >= 4, f"Expected real unsold goods on 04_02 shelf, got {obs.shop_goods}"
        assert any(g.kind.startswith("drink") for g in avail_goods)
        sync.observe(obs)
        ctx = sync.build_context(obs)
        assert ctx is not None
        dec = pol.decide(ctx)
        assert dec.chosen.type.value == "buy_good", f"Expected BUY_GOOD on 20F shelf, got {dec.chosen}"
