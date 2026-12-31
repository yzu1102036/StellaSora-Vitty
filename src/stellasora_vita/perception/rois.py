"""Calibrated 16:9 (1920x1080) normalized ROI constants and price whitelists.

Attribution:
- Reused from user's verified 67-frame 1920x1080 calibration in
  ``stellasora-tower-rl/python/stella_assist/vision/parser.py``.
"""

from __future__ import annotations

NormBox = tuple[float, float, float, float]

# Top HUD bars (note: coin ROI starts at x1=0.912 to preserve leading digit '1' in '1,610')
ROI_TOP_COINS: NormBox = (0.912, 0.022, 0.985, 0.068)
ROI_EVENT_COINS_LOWER: NormBox = (0.912, 0.100, 0.985, 0.150)  # Quiz events shift coins down
ROI_TOP_TITLE: NormBox = (0.340, 0.015, 0.660, 0.080)
ROI_MIRACLE_LEFT: NormBox = (0.370, 0.078, 0.640, 0.122)
ROI_ELEVATOR_FLOOR: NormBox = (0.180, 0.215, 0.244, 0.285)
ROI_ELEVATOR_AUTO: NormBox = (0.875, 0.905, 0.990, 0.968)
ROI_ELEVATOR_SCORE: NormBox = (0.082, 0.688, 0.175, 0.778)
ROI_POT_REROLL_BTN: NormBox = (0.915, 0.785, 0.985, 0.840)       # Price pill ("40") OCR box
ROI_POT_REROLL_CLICK: NormBox = (0.925, 0.865, 0.978, 0.945)     # Circular refresh button below the price pill
ROI_SHOP_REMAIN_ROLL: NormBox = (0.850, 0.845, 0.932, 0.920)     # MaaStellaSora [1090,610,100,50]@720p "剩余次数:2"
ROI_SHOP_RESTOCK_BTN: NormBox = (0.935, 0.846, 0.973, 0.904)     # MaaStellaSora [1199,609,45,41]@720p circular refresh icon
ROI_SHOP_BUY_CONFIRM: NormBox = (0.470, 0.685, 0.547, 0.757)     # MaaStellaSora [602,493,98,52]@720p "购买" button
ROI_SHOP_BACK_BTN: NormBox = (0.025, 0.025, 0.095, 0.080)
ROI_MODAL_BODY: NormBox = (0.340, 0.440, 0.660, 0.600)           # "当前有未使用完的辉光币 是否离开星塔？"
ROI_MODAL_CONFIRM: NormBox = (0.525, 0.695, 0.695, 0.775)        # Cyan "Space 确认" button on modal popup
ROI_SHOP_MENU_TITLE: NormBox = (0.330, 0.255, 0.670, 0.330)
ROI_SETTLEMENT_HEADER: NormBox = (0.320, 0.050, 0.680, 0.150)
ROI_SETTLEMENT_RANK: NormBox = (0.080, 0.200, 0.280, 0.380)
ROI_CLICK_CONTINUE: NormBox = (0.400, 0.895, 0.600, 0.970)
ROI_DIALOGUE_NEXT: NormBox = (0.880, 0.935, 1.000, 1.000)

# Potential 3-card, 2-card (early Enhancer), and 1-card layouts
POT_CARD_BOXES_3: tuple[NormBox, ...] = (
    (0.115, 0.185, 0.348, 0.810),
    (0.384, 0.185, 0.616, 0.810),
    (0.652, 0.185, 0.885, 0.810),
)
POT_CARD_BOXES_2: tuple[NormBox, ...] = (
    (0.248, 0.185, 0.482, 0.810),
    (0.518, 0.185, 0.752, 0.810),
)
POT_CARD_BOXES_1: tuple[NormBox, ...] = (
    (0.384, 0.185, 0.616, 0.810),
)
POT_CONFIRM_Y: tuple[float, float] = (0.815, 0.875)

# Shop entry menu 3 options
SHOP_MENU_BOXES: tuple[NormBox, ...] = (
    (0.285, 0.365, 0.715, 0.455),  # 0: 去商店购物
    (0.285, 0.518, 0.715, 0.610),  # 1: 强化（免费 / 60 / ...）
    (0.285, 0.672, 0.715, 0.762),  # 2: 不要了，直接上楼吧 / 离开星塔
)

# Shop 8-slot 4x2 shelf
SHOP_COLS: tuple[tuple[float, float], ...] = (
    (0.495, 0.605),
    (0.612, 0.722),
    (0.728, 0.838),
    (0.845, 0.955),
)
SHOP_ROWS: tuple[tuple[float, float, float, float, float, float], ...] = (
    # box_y1, box_y2, price_y1, price_y2, name_y1, name_y2
    (0.200, 0.420, 0.345, 0.386, 0.384, 0.418),
    (0.475, 0.695, 0.620, 0.662, 0.660, 0.694),
)
SHOP_SLOT_BOXES: tuple[NormBox, ...] = tuple(
    (x1, ry[0], x2, ry[1]) for ry in SHOP_ROWS for (x1, x2) in SHOP_COLS
)

# Elevator 9-note bar
ELEVATOR_NOTE_Y: tuple[float, float] = (0.922, 0.962)
ELEVATOR_NOTE_X_SLOTS: tuple[tuple[float, float], ...] = tuple(
    (0.030 + i * 0.0455, 0.075 + i * 0.0455) for i in range(9)
)

# Official validated price whitelists
VALID_DRINK_PRICES: frozenset[int] = frozenset((100, 160, 200))
VALID_NOTE5_PRICES: frozenset[int] = frozenset((45, 72, 90))
VALID_NOTE15_PRICES: frozenset[int] = frozenset((200, 320, 400))
VALID_ENHANCER_PRICES: tuple[int, ...] = (0, 60, 120, 180, 260, 340, 540, 740)
