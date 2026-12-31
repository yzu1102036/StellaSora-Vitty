"""TDD 回归测试：编队选队防圆点遮挡误判（OCR 标题优先 + 主控旅人名二次核验）。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from stellasora_vita.maa_bridge import _ensure_substrate_importable

_root = _ensure_substrate_importable()
from runtime.bootstrap import setup_standalone_paths

setup_standalone_paths(_root)

from custom.climb_tower.auto_tower_ex import prep as prep_mod
from custom.climb_tower.auto_tower_ex.state import Universal650State


def _make_fake_context():
    clicks: list[tuple[int, int]] = []

    class _Waiter:
        def wait(self):
            return self

    class _Controller:
        def post_click(self, x: int, y: int):
            clicks.append((x, y))
            return _Waiter()

    class _Tasker:
        def __init__(self) -> None:
            self.stopping = False
            self.stopped = False
            self.controller = _Controller()

        def post_stop(self):
            self.stopped = True
            self.stopping = True
            return _Waiter()

    ctx = SimpleNamespace(
        tasker=_Tasker(),
        _clicks=clicks,
    )
    return ctx


def test_detect_party_prefers_title_ocr_over_occluded_dots(monkeypatch):
    """小禾武器遮挡顶部圆点导致圆点误判为 3，但标题 OCR 清晰识别为「队伍2」时，必须以标题 OCR 为准返回 2。"""
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    monkeypatch.setattr(prep_mod, "_detect_current_party_from_image", lambda _img: 3)
    monkeypatch.setattr(
        prep_mod,
        "_ocr_region",
        lambda ctx, image, roi=None, expected=None, threshold=0.5: [SimpleNamespace(text="队伍2")],
    )

    got = prep_mod.Universal650SelectPartyAction._detect_party_with_fallback(_make_fake_context(), img)
    assert got == 2


def test_detect_party_falls_back_to_dots_when_title_ocr_has_no_digit(monkeypatch):
    """当玩家自定义队名不含 1~6 数字时，应优雅回退到圆点检测结果。"""
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    monkeypatch.setattr(prep_mod, "_detect_current_party_from_image", lambda _img: 3)
    monkeypatch.setattr(
        prep_mod,
        "_ocr_region",
        lambda ctx, image, roi=None, expected=None, threshold=0.5: [SimpleNamespace(text="水队主力")],
    )

    got = prep_mod.Universal650SelectPartyAction._detect_party_with_fallback(_make_fake_context(), img)
    assert got == 3


def test_select_party_crosschecks_main_trekker_and_falls_back_to_preset_match(monkeypatch):
    """即使 cur == target，若主控位置明确识别出错误旅人（如预期艾蕾却读出小禾），必须触发 _match_preset_party 兜底。"""
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    ctx = _make_fake_context()
    action = prep_mod.Universal650SelectPartyAction()

    old_target = Universal650State.target_party
    old_order = list(Universal650State.trekker_order)
    try:
        Universal650State.target_party = 3
        Universal650State.trekker_order = ["艾蕾", "多娜", "薇洛（盛夏）"]

        monkeypatch.setattr(prep_mod, "capture", lambda _ctx: img)
        monkeypatch.setattr(
            prep_mod.Universal650SelectPartyAction,
            "_detect_party_with_fallback",
            staticmethod(lambda _ctx, _img: 3),
        )
        monkeypatch.setattr(
            prep_mod,
            "_ocr_region",
            lambda _ctx, _img, roi=None, expected=None, threshold=0.5: [SimpleNamespace(text="小禾")],
        )

        called = {"matched": False}

        def _fake_match(_self, _ctx):
            called["matched"] = True
            return True

        monkeypatch.setattr(prep_mod.Universal650SelectPartyAction, "_match_preset_party", _fake_match)

        ok = action.run(ctx, SimpleNamespace(node_name="test", custom_action_param=""))
        assert ok is False
        assert ctx.tasker.stopped is True
        assert called["matched"] is False
    finally:
        Universal650State.target_party = old_target
        Universal650State.trekker_order = old_order


def test_select_party_accepts_when_main_trekker_matches_or_ocr_empty(monkeypatch):
    """当 cur == target 且主控名匹配（或 OCR 为空无法判定）时，直接放行不额外遍历。"""
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    ctx = _make_fake_context()
    action = prep_mod.Universal650SelectPartyAction()

    old_target = Universal650State.target_party
    old_order = list(Universal650State.trekker_order)
    try:
        Universal650State.target_party = 3
        Universal650State.trekker_order = ["艾蕾", "多娜", "薇洛（盛夏）"]

        monkeypatch.setattr(prep_mod, "capture", lambda _ctx: img)
        monkeypatch.setattr(
            prep_mod.Universal650SelectPartyAction,
            "_detect_party_with_fallback",
            staticmethod(lambda _ctx, _img: 3),
        )

        called = {"matched": False}
        monkeypatch.setattr(
            prep_mod.Universal650SelectPartyAction,
            "_match_preset_party",
            lambda _self, _ctx: called.__setitem__("matched", True) or True,
        )

        for ocr_hits in ([SimpleNamespace(text="艾蕾")], []):
            called["matched"] = False
            monkeypatch.setattr(
                prep_mod,
                "_ocr_region",
                lambda _ctx, _img, roi=None, expected=None, threshold=0.5, _hits=ocr_hits: _hits,
            )
            assert action.run(ctx, SimpleNamespace(node_name="test", custom_action_param="")) is True
            assert called["matched"] is False
    finally:
        Universal650State.target_party = old_target
        Universal650State.trekker_order = old_order


def test_select_party_retries_main_ocr_when_first_frame_empty_and_catches_mismatch(monkeypatch):
    """切队过渡动画中首帧主控 OCR 为空时，应短暂等待重截再核验；若第二帧读出错误主控必须触发 _match_preset_party。"""
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    ctx = _make_fake_context()
    action = prep_mod.Universal650SelectPartyAction()

    old_target = Universal650State.target_party
    old_order = list(Universal650State.trekker_order)
    try:
        Universal650State.target_party = 5
        Universal650State.trekker_order = ["猫眼", "枫", "紫槿"]

        monkeypatch.setattr(prep_mod, "capture", lambda _ctx: img)
        monkeypatch.setattr(prep_mod.time, "sleep", lambda _s: None)
        monkeypatch.setattr(
            prep_mod.Universal650SelectPartyAction,
            "_detect_party_with_fallback",
            staticmethod(lambda _ctx, _img: 5),
        )
        ocr_seq = [[], [SimpleNamespace(text="小禾（圣夜）")]]
        monkeypatch.setattr(
            prep_mod,
            "_ocr_region",
            lambda _ctx, _img, roi=None, expected=None, threshold=0.45: ocr_seq.pop(0) if ocr_seq else [],
        )
        called = {"matched": False}
        monkeypatch.setattr(
            prep_mod.Universal650SelectPartyAction,
            "_match_preset_party",
            lambda _self, _ctx: called.__setitem__("matched", True) or True,
        )

        assert action.run(ctx, SimpleNamespace(node_name="test", custom_action_param="")) is False
        assert ctx.tasker.stopped is True
        assert called["matched"] is False
    finally:
        Universal650State.target_party = old_target
        Universal650State.trekker_order = old_order


def test_reset_run_clears_concertos_discovered_cache():
    """跨局连跑调用 reset_run() 时必须清空 concertos_discovered，防止上局秘纹缓存污染下局。"""
    old_disc = Universal650State.concertos_discovered
    old_start = dict(Universal650State.starting_note_counts)
    try:
        Universal650State.concertos_discovered = True
        Universal650State.starting_note_counts = {"melody_of_ventus": 19}
        Universal650State.reset_run()
        assert Universal650State.concertos_discovered is False
        assert Universal650State.starting_note_counts == {}
    finally:
        Universal650State.concertos_discovered = old_disc
        Universal650State.starting_note_counts = old_start


def test_select_party_handles_long_hop_with_dropped_frames(monkeypatch):
    """从队伍 2 切到队伍 6 即使中间丢了 3 帧过渡识别，10 次重试预算仍能可靠落位到队伍 6。"""
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    ctx = _make_fake_context()
    action = prep_mod.Universal650SelectPartyAction()

    old_target = Universal650State.target_party
    old_order = list(Universal650State.trekker_order)
    try:
        Universal650State.target_party = 6
        Universal650State.trekker_order = ["花铃", "乙叶", "珂赛特"]
        monkeypatch.setattr(prep_mod, "capture", lambda _ctx: img)
        monkeypatch.setattr(prep_mod.time, "sleep", lambda _s: None)

        seq = [2, None, 3, None, 4, 5, None, 6]
        monkeypatch.setattr(
            prep_mod.Universal650SelectPartyAction,
            "_detect_party_with_fallback",
            staticmethod(lambda _ctx, _img: seq.pop(0) if seq else 6),
        )
        ocr_called = {"n": 0}

        def _fake_ocr(_ctx, _img, roi=None, expected=None, threshold=0.45):
            ocr_called["n"] += 1
            return [SimpleNamespace(text="花铃")]

        monkeypatch.setattr(prep_mod, "_ocr_region", _fake_ocr)
        assert action.run(ctx, SimpleNamespace(node_name="test", custom_action_param="")) is True
        assert seq == []
        assert ocr_called["n"] >= 1
        assert len(ctx._clicks) == 7
    finally:
        Universal650State.target_party = old_target
        Universal650State.trekker_order = old_order


def test_party_title_roi_covers_full_title_height_and_catches_wrong_subs_when_main_empty(monkeypatch):
    """PARTY_TITLE_ROI 高度需 >= 55px 防止切字；且当主控 OCR 为空时应顺带核验 sub1/sub2，发现非目标队立刻回退按预设匹配。"""
    from custom.climb_tower.auto_tower_ex import state as state_mod

    assert state_mod.PARTY_TITLE_ROI[3] >= 55

    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    ctx = _make_fake_context()
    action = prep_mod.Universal650SelectPartyAction()

    old_target = Universal650State.target_party
    old_order = list(Universal650State.trekker_order)
    try:
        Universal650State.target_party = 6
        Universal650State.trekker_order = ["花铃", "乙叶", "珂赛特"]
        monkeypatch.setattr(prep_mod, "capture", lambda _ctx: img)
        monkeypatch.setattr(prep_mod.time, "sleep", lambda _s: None)
        monkeypatch.setattr(
            prep_mod.Universal650SelectPartyAction,
            "_detect_party_with_fallback",
            staticmethod(lambda _ctx, _img: 6),
        )

        def _fake_ocr(_ctx, _img, roi=None, expected=None, threshold=0.45):
            if roi == action.NAME_ROIS["main"]:
                return []
            if roi == action.NAME_ROIS["sub1"]:
                return [SimpleNamespace(text="火垂")]
            if roi == action.NAME_ROIS["sub2"]:
                return [SimpleNamespace(text="缇莉娅")]
            return []

        monkeypatch.setattr(prep_mod, "_ocr_region", _fake_ocr)
        called = {"matched": False}
        monkeypatch.setattr(
            prep_mod.Universal650SelectPartyAction,
            "_match_preset_party",
            lambda _self, _ctx: called.__setitem__("matched", True) or True,
        )

        assert action.run(ctx, SimpleNamespace(node_name="test", custom_action_param="")) is False
        assert ctx.tasker.stopped is True
        assert called["matched"] is False
    finally:
        Universal650State.target_party = old_target
        Universal650State.trekker_order = old_order


def test_dot_fallback_without_name_confirmation_triggers_preset_match_and_wide_name_rois(monkeypatch):
    """地队串队回归测试：
    1) NAME_ROIS 必须覆盖 1280x720 下主控名下方区域（y+h >= 575），避免截断艾蕾/尘沙/小禾名牌；
    2) 标题 OCR 漏读回退到圆点亮度检测时，若名牌 OCR 也未正面确认目标旅人，严禁盲信圆点，必须回退 _match_preset_party。
    """
    action = prep_mod.Universal650SelectPartyAction()
    assert action.NAME_ROIS["main"][1] + action.NAME_ROIS["main"][3] >= 575
    assert action.NAME_ROIS["sub1"][1] + action.NAME_ROIS["sub1"][3] >= 535
    assert action.NAME_ROIS["sub2"][1] + action.NAME_ROIS["sub2"][3] >= 535

    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    ctx = _make_fake_context()
    old_target = Universal650State.target_party
    old_order = list(Universal650State.trekker_order)
    try:
        Universal650State.target_party = 2
        Universal650State.trekker_order = ["小禾", "格芮", "优叶"]
        monkeypatch.setattr(prep_mod, "capture", lambda _ctx: img)
        monkeypatch.setattr(prep_mod.time, "sleep", lambda _s: None)
        # 标题 OCR 为空，圆点被武器高光误判为 2，且名牌 OCR 也全空
        monkeypatch.setattr(prep_mod, "_detect_current_party_from_image", lambda _img: 2)
        monkeypatch.setattr(prep_mod, "_ocr_region", lambda *_a, **_kw: [])

        called = {"matched": False}
        monkeypatch.setattr(
            prep_mod.Universal650SelectPartyAction,
            "_match_preset_party",
            lambda _self, _ctx: called.__setitem__("matched", True) or True,
        )

        assert action.run(ctx, SimpleNamespace(node_name="test", custom_action_param="")) is False
        assert ctx.tasker.stopped is True
        assert called["matched"] is False, "Dot-luminance fallback without nameplate confirmation must stop instead of silently accepting or switching party"
    finally:
        Universal650State.target_party = old_target
        Universal650State.trekker_order = old_order


def test_select_party_double_confirms_after_arrow_click_and_recovers_from_queued_overshoot(monkeypatch):
    """切队防过冲回归测试：
    从队伍 2 点击左箭头切向队伍 1，首帧看到队伍 1（尘沙）后，0.55s 二次稳定确认帧若因排队点击过冲到队伍 6（花铃），
    严禁直接放行点击下一步，必须自动向右切回队伍 1 并再次稳定确认！
    """
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    ctx = _make_fake_context()
    action = prep_mod.Universal650SelectPartyAction()

    old_target = Universal650State.target_party
    old_order = list(Universal650State.trekker_order)
    try:
        Universal650State.target_party = 1
        Universal650State.trekker_order = ["尘沙（源初）", "火垂", "缇莉娅"]
        monkeypatch.setattr(prep_mod, "capture", lambda _ctx: img)
        monkeypatch.setattr(prep_mod.time, "sleep", lambda _s: None)

        # 帧序列：
        # 1) 初始在队伍 2 -> 点左箭头
        # 2) 切后首帧在队伍 1（尘沙）-> 触发二次稳定确认
        # 3) 稳定确认帧发现因延迟过冲到队伍 6（花铃）-> 不能放行，必须继续纠偏
        # 4) 纠偏后在队伍 1（尘沙）
        # 5) 再次稳定确认仍在队伍 1（尘沙）-> 安全放行
        seq = iter([
            (2, "小禾"),
            (1, "尘沙源初"),
            (6, "花铃"),
            (1, "尘沙源初"),
            (1, "尘沙源初"),
        ])
        state_holder = {"cur": (2, "小禾")}

        def _fake_detect(_ctx, _img):
            state_holder["cur"] = next(seq, (1, "尘沙源初"))
            return state_holder["cur"][0]

        def _fake_ocr(_ctx, _img, roi=None, expected=None, threshold=0.45):
            if roi == action.NAME_ROIS["main"]:
                return [SimpleNamespace(text=state_holder["cur"][1])]
            return []

        monkeypatch.setattr(
            prep_mod.Universal650SelectPartyAction,
            "_detect_party_with_fallback",
            staticmethod(_fake_detect),
        )
        monkeypatch.setattr(prep_mod, "_ocr_region", _fake_ocr)

        ok = action.run(ctx, SimpleNamespace(node_name="test", custom_action_param=""))
        assert ok is True
        # 至少应发生 2 次点击：第 1 次从 2->1，第 2 次在检测到过冲到 6 后纠偏回 1
        assert len(ctx._clicks) >= 2, f"Expected overshoot recovery click, got clicks={ctx._clicks}"
    finally:
        Universal650State.target_party = old_target
        Universal650State.trekker_order = old_order


def _make_fake_pink_handler(offer_names: list[str]):
    from custom.climb_tower.auto_tower_ex.potential_handler import Universal650PriorityHandler

    handler = object.__new__(Universal650PriorityHandler)
    pots = [
        SimpleNamespace(
            name=nm,
            core=True,
            old_level=0,
            new_level=1,
            in_preset=False,
            trekker=SimpleNamespace(name=""),
        )
        for nm in offer_names
    ]
    handler.data = SimpleNamespace(potentials=pots, core_potential=True)
    return handler


def test_1f_pink_core_mismatch_triggers_early_abort():
    """首层粉核界面若 3 张清晰 OCR 卡名均不属于预设 3 名旅人的任何粉核，必须立即触发 need_early_abort 止损重开。"""
    from custom.climb_tower.climb_tower_potential.state import State

    old_preset = Universal650State.decoded_preset
    old_visits = Universal650State.shop_visits
    old_abort = Universal650State.need_early_abort
    old_reason = Universal650State.abort_reason
    old_owned = list(State.owned_potentials.potentials)
    try:
        Universal650State.decoded_preset = {
            "trekkers": [
                {
                    "name": "尘沙（源初）",
                    "pink_cores": ["圣光裁决", "辉耀之翼"],
                    "all_pink_cores": ["圣光裁决", "辉耀之翼", "黎明契约", "光环庇护"],
                },
                {
                    "name": "火垂",
                    "pink_cores": ["炽焰核心"],
                    "all_pink_cores": ["炽焰核心", "熔火之歌", "余烬风暴", "烈阳印记"],
                },
                {
                    "name": "缇莉娅",
                    "pink_cores": ["祈光颂歌"],
                    "all_pink_cores": ["祈光颂歌", "星辉庇护", "圣盾律动", "微光引路"],
                },
            ]
        }
        Universal650State.shop_visits = 0
        Universal650State.need_early_abort = False
        Universal650State.abort_reason = ""
        State.owned_potentials.potentials = []

        # 暗队粉核完全不属于光队 3 人
        handler = _make_fake_pink_handler(["暗影侵蚀", "夜幕降临", "深渊回响"])
        chosen = handler._choose_preset_pink_core()
        assert chosen is not None
        assert Universal650State.need_early_abort is True
        assert "首层粉核" in Universal650State.abort_reason
    finally:
        Universal650State.decoded_preset = old_preset
        Universal650State.shop_visits = old_visits
        Universal650State.need_early_abort = old_abort
        Universal650State.abort_reason = old_reason
        State.owned_potentials.potentials = old_owned


def test_1f_pink_core_off_preset_same_trekker_does_not_false_abort():
    """首层粉核即便未命中预设勾选的 2 张，但属于预设旅人自身的其它粉核（all_pink_cores），绝不可误触发早退。"""
    from custom.climb_tower.climb_tower_potential.state import State

    old_preset = Universal650State.decoded_preset
    old_visits = Universal650State.shop_visits
    old_abort = Universal650State.need_early_abort
    old_reason = Universal650State.abort_reason
    old_owned = list(State.owned_potentials.potentials)
    try:
        Universal650State.decoded_preset = {
            "trekkers": [
                {
                    "name": "尘沙（源初）",
                    "pink_cores": ["圣光裁决", "辉耀之翼"],
                    "all_pink_cores": ["圣光裁决", "辉耀之翼", "黎明契约", "光环庇护"],
                },
            ]
        }
        Universal650State.shop_visits = 0
        Universal650State.need_early_abort = False
        Universal650State.abort_reason = ""
        State.owned_potentials.potentials = []

        # 抽到尘沙的第 3/4 张未勾选粉核 -> 属于本队，绝不误判错队！
        handler = _make_fake_pink_handler(["黎明契约", "光环庇护"])
        handler._choose_preset_pink_core()
        assert Universal650State.need_early_abort is False
    finally:
        Universal650State.decoded_preset = old_preset
        Universal650State.shop_visits = old_visits
        Universal650State.need_early_abort = old_abort
        Universal650State.abort_reason = old_reason
        State.owned_potentials.potentials = old_owned


def test_1f_pink_core_ocr_blank_does_not_false_abort():
    """首层粉核若 OCR 仅识别出 0~1 个有效名称（动画/模糊帧），绝不可误触发早退。"""
    from custom.climb_tower.climb_tower_potential.state import State

    old_preset = Universal650State.decoded_preset
    old_visits = Universal650State.shop_visits
    old_abort = Universal650State.need_early_abort
    old_reason = Universal650State.abort_reason
    old_owned = list(State.owned_potentials.potentials)
    try:
        Universal650State.decoded_preset = {
            "trekkers": [
                {
                    "name": "尘沙（源初）",
                    "pink_cores": ["圣光裁决"],
                    "all_pink_cores": ["圣光裁决", "辉耀之翼", "黎明契约", "光环庇护"],
                },
            ]
        }
        Universal650State.shop_visits = 0
        Universal650State.need_early_abort = False
        Universal650State.abort_reason = ""
        State.owned_potentials.potentials = []

        handler = _make_fake_pink_handler(["", "乱", "未知卡片"])
        handler._choose_preset_pink_core()
        assert Universal650State.need_early_abort is False
    finally:
        Universal650State.decoded_preset = old_preset
        Universal650State.shop_visits = old_visits
        Universal650State.need_early_abort = old_abort
        Universal650State.abort_reason = old_reason
        State.owned_potentials.potentials = old_owned




