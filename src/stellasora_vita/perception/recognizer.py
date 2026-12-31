"""Screen-first 16:9 scene classifier and OCR/CV recognizer.

Attribution:
- Calibrated 16:9 ROIs, rec-only tight-crop OCR, dark-navy/red shop price ink filter,
  discount pill / drink avatar / sold-out detectors, and white-card vs blue-bar event
  segmentation ported from user's verified ``stellasora-tower-rl/python/stella_assist/vision/parser.py``.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

import cv2
import numpy as np
from rapidfuzz import fuzz, process

from stellasora_vita.catalog import NOTE_NAME_TO_ID, GameCatalog, strip_rich_text
from stellasora_vita.contracts import (
    EventOptionView,
    Observed,
    PotentialCardView,
    ShopGoodView,
)
from stellasora_vita.event_ir import (
    compile_catalog_option,
    extract_live_105_win_prob,
    match_quiz_correct_option,
    parse_blue_bar_outcomes,
)
from stellasora_vita.perception import rois

_INT_CLEAN_RE = re.compile(r"[,，.\s'`]")
_DIGITS_RE = re.compile(r"\d+")
_REC_LVL_RE = re.compile(r"推荐\s*(\d+)\s*级")
_FRAC_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
_ARROW_LVL_RE = re.compile(r"(\d+)\s*[→\->]+\s*(\d+)")
_SINGLE_LVL_RE = re.compile(r"(?:等级|Lv\.?)\s*(\d+)", re.IGNORECASE)

_VALID_SHOP_DISCOUNT_PRICES: dict[int, tuple[int, ...]] = {
    200: (160, 100),
    400: (320, 200),
    90: (72, 45),
}


class SceneType(str, Enum):
    UNKNOWN = "unknown"
    ELEVATOR = "elevator"
    POTENTIAL_SELECT = "potential_select"
    ENHANCER_SELECT = "enhancer_select"
    SHOP_MENU = "shop_menu"
    SHOP_SHELF = "shop_shelf"
    NPC_EVENT = "npc_event"
    CLICK_CONTINUE = "click_continue"
    SETTLEMENT = "settlement"


@dataclass
class ScreenObservation:
    scene: SceneType
    latency_ms: float
    confidence: float
    coins: Observed[int] = field(default_factory=Observed.unknown)
    floor: Observed[int] = field(default_factory=Observed.unknown)
    miracle_left: Observed[int] = field(default_factory=Observed.unknown)
    ascend_left: Observed[int] = field(default_factory=Observed.unknown)
    potential_cards: tuple[PotentialCardView, ...] = ()
    potential_boxes: tuple[rois.NormBox, ...] = ()
    can_reroll_potential: bool = False
    shop_enhancer_cost: Observed[int] = field(default_factory=Observed.unknown)
    is_final_shop: bool = False
    shop_goods: tuple[ShopGoodView, ...] = ()
    shop_restocks_left: Observed[int] = field(default_factory=Observed.unknown)
    event_id: int | None = None
    event_options: tuple[EventOptionView, ...] = ()
    event_boxes: tuple[rois.NormBox, ...] = ()
    settlement_rank: Observed[int] = field(default_factory=Observed.unknown)
    settlement_score: Observed[int] = field(default_factory=Observed.unknown)
    raw_title: str = ""


def _crop(img: np.ndarray, box: rois.NormBox) -> np.ndarray:
    h, w = img.shape[:2]
    x1 = max(0, min(w - 1, int(box[0] * w)))
    y1 = max(0, min(h - 1, int(box[1] * h)))
    x2 = max(x1 + 1, min(w, int(box[2] * w)))
    y2 = max(y1 + 1, min(h, int(box[3] * h)))
    return img[y1:y2, x1:x2]


def extract_clean_int(text: str) -> int | None:
    """Parse integer resilient to RapidOCR turning thousands comma into decimal dot."""
    cleaned = _INT_CLEAN_RE.sub("", text)
    m = _DIGITS_RE.search(cleaned)
    return int(m.group(0)) if m else None


def snap_enhancer_price(raw_val: int | None) -> int | None:
    """Fix RapidOCR reading the coin icon as trailing '0' (600->60, 1200->120)."""
    if raw_val is None:
        return None
    if raw_val in rois.VALID_ENHANCER_PRICES:
        return raw_val
    if raw_val >= 600 and raw_val % 10 == 0 and (raw_val // 10) in rois.VALID_ENHANCER_PRICES:
        return raw_val // 10
    nearest = min(rois.VALID_ENHANCER_PRICES, key=lambda c: abs(c - raw_val))
    return nearest if abs(nearest - raw_val) <= 20 else None


def snap_shop_price(kind: str, candidates: list[int]) -> tuple[int, int]:
    """Select the valid discounted/base price from OCR candidates using official whitelists."""
    if kind.startswith("drink"):
        valid, base = rois.VALID_DRINK_PRICES, 200
    elif kind == "note_15":
        valid, base = rois.VALID_NOTE15_PRICES, 400
    else:
        valid, base = rois.VALID_NOTE5_PRICES, 90

    hits = sorted({c for c in candidates if c in valid})
    price = hits[0] if hits else base
    tier = 5 if price * 2 == base else (8 if abs(price - round(base * 0.8)) <= 2 else 10)
    return price, tier


def _filter_shop_real_price_img(crop: np.ndarray) -> np.ndarray:
    """Isolate bold dark-navy actual price or red unaffordable price on white background."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(hsv, (95, 75, 20), (132, 255, 135))
    red1 = cv2.inRange(hsv, (0, 120, 80), (12, 255, 255))
    red2 = cv2.inRange(hsv, (165, 120, 80), (180, 255, 255))
    mask = cv2.bitwise_or(blue_mask, cv2.bitwise_or(red1, red2))
    out = np.full_like(crop, 255)
    out[mask > 0] = (15, 15, 15)
    up = cv2.resize(out, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(up, 10, 10, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def _filter_white_coin_digits(crop: np.ndarray) -> np.ndarray:
    """Isolate crisp white digits in the dark top-right coin bar."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    white_mask = cv2.inRange(hsv, (0, 0, 175), (180, 65, 255))
    out = np.full_like(crop, 255)
    out[white_mask > 0] = (15, 15, 15)
    up = cv2.resize(out, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(up, 8, 8, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def _detect_slot_sold_out(img: np.ndarray, price_box: rois.NormBox) -> bool:
    gray = cv2.cvtColor(_crop(img, price_box), cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray)) < 145.0


def _detect_discount_pill(img: np.ndarray, slot_box: rois.NormBox) -> bool:
    x1, y1, x2, y2 = slot_box
    w, h = x2 - x1, y2 - y1
    pill = _crop(img, (x1 + 0.02 * w, y1 + 0.48 * h, x1 + 0.42 * w, y1 + 0.66 * h))
    hsv = cv2.cvtColor(pill, cv2.COLOR_BGR2HSV)
    red1 = cv2.inRange(hsv, (0, 120, 120), (12, 255, 255))
    red2 = cv2.inRange(hsv, (162, 120, 120), (180, 255, 255))
    return float(np.mean(cv2.bitwise_or(red1, red2) > 0)) > 0.20


def _detect_drink_has_avatar(img: np.ndarray, slot_box: rois.NormBox) -> bool:
    x1, y1, x2, y2 = slot_box
    w, h = x2 - x1, y2 - y1
    av_crop = _crop(img, (x1 + 0.60 * w, y1 + 0.24 * h, x1 + 0.96 * w, y1 + 0.60 * h))
    hsv = cv2.cvtColor(av_crop, cv2.COLOR_BGR2HSV)
    vivid = cv2.inRange(hsv, (0, 45, 130), (180, 255, 255))
    edge = cv2.Canny(cv2.cvtColor(av_crop, cv2.COLOR_BGR2GRAY), 50, 140)
    return float(np.mean(vivid > 0)) > 0.12 and float(np.mean(edge > 0)) > 0.06


def _box_bg_kind(img: np.ndarray, box: rois.NormBox) -> str:
    """Classify OCR box background as 'white_card', 'blue_bar', or 'dark_bg'."""
    wide = _crop(img, (box[0], box[1], min(0.96, box[2] + 0.06), box[3]))
    whsv = cv2.cvtColor(wide, cv2.COLOR_BGR2HSV)
    white_ratio = float(np.mean((whsv[:, :, 1] < 45) & (whsv[:, :, 2] > 205)))
    hsv = cv2.cvtColor(_crop(img, box), cv2.COLOR_BGR2HSV)
    blue_ratio = float(
        np.mean((hsv[:, :, 0] >= 92) & (hsv[:, :, 0] <= 128) & (hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 80))
    )
    if blue_ratio > 0.40 and white_ratio < 0.45:
        return "blue_bar"
    if white_ratio > 0.40:
        return "white_card"
    return "dark_bg"


class FrameRecognizer:
    """1920x1080 RapidOCR + HSV scene recognizer with rec-only tight-crop reading."""

    def __init__(self, catalog: GameCatalog, *, ocr_engine: Any | None = None) -> None:
        self.catalog = catalog
        self._ocr = ocr_engine
        self._event_desc_index: dict[int, str] = {
            oid: strip_rich_text(opt.get("DescText", ""))
            for oid, opt in catalog.event_options.items()
        }

    @property
    def ocr(self) -> Any:
        if self._ocr is None:
            from rapidocr_onnxruntime import RapidOCR

            self._ocr = RapidOCR()
        return self._ocr

    def _ocr_box(
        self,
        img: np.ndarray,
        box: rois.NormBox,
        preprocess: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> list[tuple[str, float, rois.NormBox]]:
        crop = _crop(img, box)
        if crop.size == 0:
            return []
        if preprocess is not None:
            crop = preprocess(crop)
        res, _ = self.ocr(crop)
        if not res:
            return []
        ch, cw = crop.shape[:2]
        bw, bh = box[2] - box[0], box[3] - box[1]
        out: list[tuple[str, float, rois.NormBox]] = []
        for item in res:
            if not item or len(item) < 3:
                continue
            pts, txt, sc = item[0], item[1], item[2]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            nb = (
                box[0] + (min(xs) / cw) * bw,
                box[1] + (min(ys) / ch) * bh,
                box[0] + (max(xs) / cw) * bw,
                box[1] + (max(ys) / ch) * bh,
            )
            out.append((str(txt).strip(), float(sc), nb))
        return out

    def _ocr_text(self, patch: np.ndarray) -> tuple[str, float]:
        if patch.size == 0:
            return "", 0.0
        res, _ = self.ocr(patch)
        if not res:
            return "", 0.0
        lines = [(str(item[1]).strip(), float(item[2])) for item in res if item and len(item) >= 3]
        if not lines:
            return "", 0.0
        return " ".join(t for t, _ in lines), sum(c for _, c in lines) / len(lines)

    def _ocr_rec_only(
        self,
        img: np.ndarray,
        box: rois.NormBox,
        preprocess: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> tuple[str, float]:
        """Recognition-only OCR (use_det=False) essential for tight single-line labels & numbers."""
        crop = _crop(img, box)
        if crop.size == 0:
            return "", 0.0
        if preprocess is not None:
            crop = preprocess(crop)
        try:
            res, _ = self.ocr(crop, use_det=False, use_cls=False, use_rec=True)
        except TypeError:
            res, _ = self.ocr(crop)
        if not res:
            return "", 0.0
        item = res[0]
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            if isinstance(item[0], str):
                return item[0].strip(), float(item[1])
            if len(item) >= 3:
                return str(item[1]).strip(), float(item[2])
        return str(item).strip(), 0.0

    def _read_coins(self, img: np.ndarray, *, box: rois.NormBox = rois.ROI_TOP_COINS) -> Observed[int]:
        txt, conf = self._ocr_text(_crop(img, box))
        val = extract_clean_int(txt)
        if val is not None and 0 <= val <= 6200:
            return Observed.read(val, confidence=conf)
        txt2, conf2 = self._ocr_rec_only(img, box, preprocess=_filter_white_coin_digits)
        val2 = extract_clean_int(txt2)
        if val2 is not None and 0 <= val2 <= 6200:
            return Observed.read(val2, confidence=conf2)
        return Observed.unknown()

    def _detect_card_boxes(self, img: np.ndarray) -> tuple[rois.NormBox, ...]:
        """Millisecond center-seam luminance check to distinguish 1/2/3-card layouts."""
        center_strip = _crop(img, (0.490, 0.520, 0.510, 0.720))
        left_3_strip = _crop(img, (0.200, 0.520, 0.240, 0.720))
        center_white = float(cv2.cvtColor(center_strip, cv2.COLOR_BGR2GRAY).mean()) > 190.0
        left_3_white = float(cv2.cvtColor(left_3_strip, cv2.COLOR_BGR2GRAY).mean()) > 190.0
        if not center_white:
            return rois.POT_CARD_BOXES_2
        if left_3_white:
            return rois.POT_CARD_BOXES_3
        return rois.POT_CARD_BOXES_1

    def recognize(self, img: np.ndarray, *, current_coins_hint: int = 400) -> ScreenObservation:
        t0 = time.perf_counter()

        # 0. Reject lobby/depot/formation pages quickly
        hdr_txt, _ = self._ocr_rec_only(img, (0.110, 0.038, 0.205, 0.078))
        if any(k in hdr_txt for k in ("探索", "编队", "纪录", "预设", "背包", "秘纹")):
            return ScreenObservation(SceneType.UNKNOWN, (time.perf_counter() - t0) * 1000.0, 0.0, raw_title=hdr_txt)

        # 1. Potential select or Enhancer ("简略描述" toggle or top title)
        sd_txt, _ = self._ocr_rec_only(img, (0.772, 0.032, 0.836, 0.066))
        title_txt, title_conf = self._ocr_text(_crop(img, rois.ROI_TOP_TITLE))
        if "简略" in sd_txt or "描述" in sd_txt or any(k in title_txt for k in ("潜能", "强化", "队伍等级")):
            is_enh = "强化" in title_txt
            return self._parse_potential_or_enhancer(img, title_txt, max(title_conf, 0.85), is_enhancer=is_enh, t0=t0)

        # 2. Shop shelf ("剩余次数" at bottom-right OR first slot name fallback when 0 rolls left)
        roll_txt, _ = self._ocr_text(_crop(img, rois.ROI_SHOP_REMAIN_ROLL))
        if "剩余" in roll_txt or "次数" in roll_txt or "刷新" in roll_txt:
            return self._parse_shop_shelf(img, roll_txt, t0=t0)

        # 3. Shop entry menu ("去商店购物")
        sm_txt, _ = self._ocr_rec_only(img, (0.325, 0.392, 0.430, 0.436))
        if "商店" in sm_txt or "购物" in sm_txt:
            menu_title, _ = self._ocr_text(_crop(img, rois.ROI_SHOP_MENU_TITLE))
            return self._parse_shop_menu(img, menu_title, t0=t0)

        # 4. Elevator HUD ("自动前进中" or "纪录分数")
        el_txt, el_conf = self._ocr_rec_only(img, (0.885, 0.912, 0.985, 0.960))
        sc_txt, sc_conf = self._ocr_rec_only(img, (0.088, 0.742, 0.155, 0.776))
        if any(k in el_txt for k in ("前进", "自动")) or any(k in sc_txt for k in ("纪录", "分数")):
            fl_txt, fl_conf = self._ocr_rec_only(img, rois.ROI_ELEVATOR_FLOOR)
            fl_val = extract_clean_int(fl_txt)
            return ScreenObservation(
                scene=SceneType.ELEVATOR,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                confidence=max(el_conf, sc_conf, fl_conf),
                coins=self._read_coins(img),
                floor=Observed.read(fl_val, fl_conf) if (fl_val is not None and 1 <= fl_val <= 20) else Observed.unknown(),
                raw_title=el_txt or sc_txt,
            )

        # 5. Shop shelf fallback (when refreshes_left == 0 hides bottom-right text)
        shelf_probe, _ = self._ocr_rec_only(img, (0.515, 0.384, 0.585, 0.416))
        if any(k in shelf_probe for k in ("特饮", "潜能", "之音")):
            return self._parse_shop_shelf(img, "剩余0", t0=t0)

        # 6. NPC Event (right-side option cards with blue consequence bars)
        ev_items = self._ocr_box(img, (0.54, 0.365, 0.98, 0.84))
        ev_joined = " ".join(t for t, _, _ in ev_items)
        if any(kw in ev_joined for kw in ("概率", "获得", "消耗", "失去", "潜能", "音符", "生命", "正确回答")):
            if any(_box_bg_kind(img, it[2]) == "blue_bar" for it in ev_items):
                ev_obs = self._parse_npc_event(img, ev_items, current_coins_hint=current_coins_hint, t0=t0)
                if ev_obs is not None:
                    return ev_obs

        # 6.5. Reward / notification toast ("点击空白处继续") OR NPC dialogue ("Space 下一条")
        cont_txt, cont_conf = self._ocr_rec_only(img, rois.ROI_CLICK_CONTINUE)
        if "空白" in cont_txt or "继续" in cont_txt:
            return ScreenObservation(
                scene=SceneType.CLICK_CONTINUE,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                confidence=cont_conf,
                coins=self._read_coins(img),
                raw_title=cont_txt,
            )
        dlg_txt, dlg_conf = self._ocr_text(_crop(img, rois.ROI_DIALOGUE_NEXT))
        if "下一" in dlg_txt or "Space" in dlg_txt:
            return ScreenObservation(
                scene=SceneType.CLICK_CONTINUE,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                confidence=dlg_conf,
                coins=self._read_coins(img),
                raw_title=dlg_txt,
            )

        # 6.6. Modal confirmation popup ("是否离开星塔？" -> click 确认)
        modal_txt, modal_conf = self._ocr_text(_crop(img, rois.ROI_MODAL_BODY))
        if "离开星塔" in modal_txt or "辉光币" in modal_txt:
            return ScreenObservation(
                scene=SceneType.CLICK_CONTINUE,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                confidence=modal_conf,
                raw_title="modal_confirm_leave",
            )

        # 7. Settlement screen (require specific header so transient toasts never false-trigger)
        settle_txt, settle_conf = self._ocr_text(_crop(img, rois.ROI_SETTLEMENT_HEADER))
        if any(k in settle_txt for k in ("探索完成", "纪录详情")):
            return self._parse_settlement(img, settle_txt, settle_conf, t0=t0)

        return ScreenObservation(
            scene=SceneType.UNKNOWN,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            confidence=0.0,
            raw_title=title_txt,
        )

    def _parse_potential_or_enhancer(
        self,
        img: np.ndarray,
        title_txt: str,
        title_conf: float,
        *,
        is_enhancer: bool,
        t0: float,
    ) -> ScreenObservation:
        coins = self._read_coins(img)
        sub_txt, sub_conf = self._ocr_text(_crop(img, rois.ROI_MIRACLE_LEFT))
        sub_num = extract_clean_int(sub_txt)
        miracle_left = Observed.read(sub_num, sub_conf) if ("奇迹" in sub_txt and sub_num is not None) else Observed.unknown()
        ascend_left = Observed.read(sub_num, sub_conf) if ("飞升" in sub_txt and sub_num is not None) else Observed.unknown()

        boxes = self._detect_card_boxes(img)
        cards: list[PotentialCardView] = []
        confs: list[float] = [title_conf]

        for idx, box in enumerate(boxes):
            patch = _crop(img, box)
            ph, pw = patch.shape[:2]
            rec_txt, _ = self._ocr_text(patch[0: int(0.18 * ph), int(0.45 * pw): pw])
            body_txt, body_conf = self._ocr_text(patch[int(0.40 * ph): int(0.85 * ph), :])
            confs.append(body_conf)

            is_rec = "推荐" in rec_txt or "推荐" in body_txt
            rec_m = _REC_LVL_RE.search(rec_txt + " " + body_txt)
            frac_m = _FRAC_RE.search(rec_txt + " " + body_txt)
            arrow_m = _ARROW_LVL_RE.search(body_txt)
            single_m = _SINGLE_LVL_RE.search(body_txt)

            hsv_top = cv2.cvtColor(patch[0: int(0.15 * ph), :], cv2.COLOR_BGR2HSV)
            pink_ratio = float(((hsv_top[:, :, 0] >= 145) & (hsv_top[:, :, 1] >= 80)).mean())
            is_special = (not is_enhancer) and (pink_ratio > 0.12) and (rec_m is None) and (frac_m is None)

            cur_lvl = int(frac_m.group(1)) if frac_m else (int(arrow_m.group(1)) if arrow_m else (int(single_m.group(1)) if single_m else 0))
            target_lvl = int(rec_m.group(1)) if rec_m else (int(frac_m.group(2)) if frac_m else (1 if (is_special and is_rec) else 0))
            if arrow_m:
                after_lvl = int(arrow_m.group(2))
            elif is_enhancer:
                step = 2 if (ascend_left.is_known and (ascend_left.value or 0) > 0) else 1
                after_lvl = min(6, cur_lvl + step)
            else:
                after_lvl = 1 if is_special else min(6, cur_lvl + 1)

            raw_name = body_txt.split(" ")[0] if body_txt else f"card_{idx}"
            pot_id: int | None = None
            if raw_name in self.catalog.potential_by_name:
                pot_id = self.catalog.potential_by_name[raw_name][0]

            cards.append(
                PotentialCardView(
                    slot_index=idx,
                    potential_id=pot_id,
                    raw_name=raw_name,
                    role_slot=-1,
                    is_special=is_special,
                    is_rare=False,
                    is_recommended=is_rec,
                    current_level=cur_lvl,
                    target_level=target_lvl,
                    after_level=after_lvl,
                )
            )

        reroll_txt, _ = self._ocr_rec_only(img, rois.ROI_POT_REROLL_BTN)
        can_reroll = (not is_enhancer) and (not any(c.is_special for c in cards)) and ("40" in reroll_txt or "刷新" in reroll_txt)

        return ScreenObservation(
            scene=SceneType.ENHANCER_SELECT if is_enhancer else SceneType.POTENTIAL_SELECT,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            confidence=sum(confs) / max(1, len(confs)),
            coins=coins,
            miracle_left=miracle_left,
            ascend_left=ascend_left,
            potential_cards=tuple(cards),
            potential_boxes=boxes,
            can_reroll_potential=can_reroll,
            raw_title=title_txt,
        )

    def _parse_shop_menu(self, img: np.ndarray, menu_title: str, *, t0: float) -> ScreenObservation:
        coins = self._read_coins(img)
        enh_txt, enh_conf = self._ocr_text(_crop(img, rois.SHOP_MENU_BOXES[1]))
        leave_txt, leave_conf = self._ocr_text(_crop(img, rois.SHOP_MENU_BOXES[2]))

        if "免费" in enh_txt:
            enh_cost = Observed.read(0, enh_conf)
        else:
            snapped = snap_enhancer_price(extract_clean_int(enh_txt))
            enh_cost = Observed.read(snapped, enh_conf) if snapped is not None else Observed.unknown()

        is_final = any(k in (leave_txt + menu_title) for k in ("离开星", "大甩卖", "最终"))
        return ScreenObservation(
            scene=SceneType.SHOP_MENU,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            confidence=max(enh_conf, leave_conf),
            coins=coins,
            shop_enhancer_cost=enh_cost,
            is_final_shop=is_final,
            raw_title=menu_title,
        )

    def _parse_shop_shelf(self, img: np.ndarray, roll_txt: str, *, t0: float) -> ScreenObservation:
        coins = self._read_coins(img)
        restock_num = extract_clean_int(roll_txt)
        restocks_left = Observed.read(restock_num, 0.9) if restock_num is not None else Observed.unknown()

        goods: list[ShopGoodView] = []
        confs: list[float] = []
        for idx, (x1, y1, x2, y2) in enumerate(rois.SHOP_SLOT_BOXES):
            ry = rois.SHOP_ROWS[idx // 4]
            price_box: rois.NormBox = (x1 + 0.024, ry[2], x2 - 0.002, ry[3])
            name_box: rois.NormBox = (x1 + 0.012, ry[4], x2 - 0.012, ry[5])

            sold_out = _detect_slot_sold_out(img, price_box)
            raw_name, name_sc = self._ocr_rec_only(img, name_box)
            has_disc = (not sold_out) and _detect_discount_pill(img, (x1, y1, x2, y2))

            kind = ""
            note_id: int | None = None
            note_cnt = 0
            std_price = 200
            if any(k in raw_name for k in ("特饮", "潜能", "替能")):
                is_main = _detect_drink_has_avatar(img, (x1, y1, x2, y2))
                kind = "drink_main" if is_main else "drink_random"
                std_price = 200
                confs.append(max(name_sc, 0.88))
            elif "音" in raw_name:
                note_id = next((nid for k, nid in NOTE_NAME_TO_ID.items() if k in raw_name), None)
                is_large = "15" in raw_name
                kind = "note_15" if is_large else "note_5"
                note_cnt = 15 if is_large else 5
                std_price = 400 if is_large else 90
                confs.append(name_sc)
            else:
                sold_out = True
                kind = "note_5"
                std_price = 90

            price = std_price
            if not sold_out and has_disc:
                valid_discs = _VALID_SHOP_DISCOUNT_PRICES.get(std_price, ())
                price = 0
                p_txt_f, _ = self._ocr_rec_only(img, price_box, preprocess=_filter_shop_real_price_img)
                cand_f = extract_clean_int(p_txt_f)
                if cand_f in valid_discs:
                    price = cand_f
                if price == 0:
                    p_txt_raw, _ = self._ocr_rec_only(img, price_box)
                    joined = "".join(_DIGITS_RE.findall(p_txt_raw))
                    for d_val in valid_discs:
                        if joined.endswith(str(d_val)):
                            price = d_val
                            break
                if price == 0:
                    right_box: rois.NormBox = (x1 + 0.048, ry[2], x2 - 0.002, ry[3])
                    p_txt_r, _ = self._ocr_rec_only(img, right_box, preprocess=_filter_shop_real_price_img)
                    cand_r = extract_clean_int(p_txt_r)
                    if cand_r in valid_discs:
                        price = cand_r
                if price == 0 and valid_discs:
                    price = valid_discs[0]

            tier = 5 if price * 2 == std_price else (8 if price < std_price else 10)
            goods.append(
                ShopGoodView(
                    slot_index=idx,
                    kind=kind,
                    price=price,
                    discount_tier=tier,
                    sold_out=sold_out,
                    target_role_slot=0 if kind == "drink_main" else None,
                    note_id=note_id,
                    note_count=note_cnt,
                )
            )

        return ScreenObservation(
            scene=SceneType.SHOP_SHELF,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            confidence=sum(confs) / max(1, len(confs)),
            coins=coins,
            shop_goods=tuple(goods),
            shop_restocks_left=restocks_left,
            raw_title=roll_txt,
        )

    def _parse_npc_event(
        self,
        img: np.ndarray,
        items: list[tuple[str, float, rois.NormBox]],
        *,
        current_coins_hint: int,
        t0: float,
    ) -> ScreenObservation | None:
        coins = self._read_coins(img)
        if not coins.is_known:
            coins = self._read_coins(img, box=rois.ROI_EVENT_COINS_LOWER)
        eff_coins = coins.value_or(current_coins_hint)

        choices: list[tuple[str, float, rois.NormBox]] = []
        conseqs: list[tuple[str, float, rois.NormBox]] = []
        for it in items:
            bg = _box_bg_kind(img, it[2])
            if bg == "blue_bar":
                conseqs.append(it)
            elif bg == "white_card" and it[2][1] >= 0.375:
                choices.append(it)

        if not conseqs:
            return None

        choices.sort(key=lambda x: (x[2][1], x[2][0]))
        merged_choices: list[tuple[str, rois.NormBox]] = []
        for txt, _, box in choices:
            if merged_choices and abs(box[1] - merged_choices[-1][1][1]) < 0.035:
                prev_t, prev_b = merged_choices[-1]
                merged_choices[-1] = (
                    prev_t + txt,
                    (min(prev_b[0], box[0]), min(prev_b[1], box[1]), max(prev_b[2], box[2]), max(prev_b[3], box[3])),
                )
            else:
                merged_choices.append((txt, box))

        if len(merged_choices) < 2:
            return None

        options: list[EventOptionView] = []
        boxes: list[rois.NormBox] = []
        detected_eid: int | None = None
        confs: list[float] = []

        for idx, (c_txt, c_box) in enumerate(merged_choices[:4]):
            cy = c_box[1]
            matched_c = sorted(
                [it for it in conseqs if (cy + 0.015) <= it[2][1] <= (cy + 0.115)],
                key=lambda x: x[2][0],
            )
            eff_txt = "，".join(t for t, _, _ in matched_c)
            opt_box: rois.NormBox = (0.545, max(0.365, cy - 0.032), 0.970, min(0.845, cy + 0.095))
            boxes.append(opt_box)
            confs.append(sum(sc for _, sc, _ in matched_c) / max(1, len(matched_c)))

            # Quiz events (114/115/116) share identical blue-bar text across all options -> match white choice card!
            matched_oid: int | None = None
            if "正确回答" in eff_txt:
                quiz_correct_oid = match_quiz_correct_option(c_txt, eff_txt)
                if quiz_correct_oid is not None:
                    matched_oid = quiz_correct_oid
                    detected_eid = quiz_correct_oid // 100
                else:
                    # Wrong quiz option: bind to event but mark as non-correct (oid ends in 01)
                    if "音符" in eff_txt:
                        matched_oid, detected_eid = 11401, 114
                    elif "稀有" in eff_txt:
                        matched_oid, detected_eid = 11601, 116
                    else:
                        matched_oid, detected_eid = 11501, 115
            elif eff_txt:
                match = process.extractOne(eff_txt, self._event_desc_index, scorer=fuzz.ratio)
                if match and match[1] >= 78.0:
                    matched_oid = int(match[2])
                    detected_eid = self.catalog.option_to_event.get(matched_oid)

            if matched_oid is not None:
                live_p105 = extract_live_105_win_prob(eff_txt) if matched_oid == 10502 else None
                opt_view = compile_catalog_option(
                    self.catalog,
                    matched_oid,
                    slot_index=idx,
                    current_coins=eff_coins,
                    event_105_win_prob=live_p105,
                    effect_text_override=eff_txt,
                )
            else:
                atoms = parse_blue_bar_outcomes(eff_txt)
                opt_view = EventOptionView(
                    slot_index=idx,
                    option_id=None,
                    title_text=c_txt or eff_txt,
                    effect_text=eff_txt,
                    is_quiz_correct=("正确回答" in eff_txt),
                    affordable=True,
                    outcomes=atoms,
                )
            options.append(opt_view)

        return ScreenObservation(
            scene=SceneType.NPC_EVENT,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            confidence=sum(confs) / max(1, len(confs)),
            coins=coins,
            event_id=detected_eid,
            event_options=tuple(options),
            event_boxes=tuple(boxes),
            raw_title=f"event_{detected_eid}",
        )

    def _parse_settlement(self, img: np.ndarray, header_txt: str, header_conf: float, *, t0: float) -> ScreenObservation:
        rank_txt, rank_conf = self._ocr_text(_crop(img, rois.ROI_SETTLEMENT_RANK))
        rank_val = extract_clean_int(rank_txt)
        rank_obs = Observed.read(rank_val, rank_conf) if (rank_val is not None and 1 <= rank_val <= 40) else Observed.unknown()
        return ScreenObservation(
            scene=SceneType.SETTLEMENT,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            confidence=min(header_conf, rank_conf),
            settlement_rank=rank_obs,
            raw_title=header_txt,
        )
