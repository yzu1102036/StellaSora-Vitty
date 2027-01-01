"""Integration tests for in-process MaaFramework v6 substrate & v2.3.0 trekker catalog."""

from stellasora_vita.maa_bridge import _ensure_substrate_importable, run_maa_self_check


def test_maa_substrate_self_check_ok() -> None:
    res = run_maa_self_check()
    assert res["ok"] is True, f"MaaFw self-check failed: {res}"
    assert res["resource_loaded"] is True
    assert res["lang"] == "tw"
    assert res["isolated"] is True
    assert res["pipeline_node_count"] >= 130
    assert res["registered_total_custom_nodes"] >= 20


def test_tw_runtime_uses_localized_ocr_and_events() -> None:
    from stellasora_vita.maa_bridge import MaaRunOptions
    from stellasora_vita.perception.capture import game_executable

    root = _ensure_substrate_importable()
    from runtime.maa_engine import RunConfig, StandaloneMaaEngine, build_pipeline_override

    lang = MaaRunOptions().lang
    assert lang == "tw"
    assert game_executable(lang) == "StellaSora.exe"
    assert game_executable("cn") == "xtlr.exe"
    resource = StandaloneMaaEngine(project_root=root).build_resource(lang=lang)
    shop = resource.get_node_data("星塔_节点_进入商店_agent")
    assert "商店購物" in shop["recognition"]["param"]["expected"]
    override = build_pipeline_override(RunConfig(lang=lang), project_root=root)
    entry = override["星塔_入口_agent"]["attach"]
    assert entry["lang"] == "tw"
    assert entry["event_rules"] == "ascension_event_universal650_tw.json"
    cap = override["通用650_纪录满库拦停"]["recognition"]["param"]
    assert "紀錄數量已達上限" in cap["expected"]


def test_substrate_trekker_catalog_has_v230_christmas_content() -> None:
    root = _ensure_substrate_importable()
    from runtime.bootstrap import setup_standalone_paths

    setup_standalone_paths(root)
    from custom.climb_tower.auto_tower_ex.preset import load_trekker_catalog

    cat = load_trekker_catalog()
    raw_str = str(cat)
    assert "圣夜" in raw_str
    assert "掌间星芒" in raw_str


def test_cli_exposes_auto_decompose_and_keep_top_k() -> None:
    from stellasora_vita.cli import build_parser
    from stellasora_vita.maa_bridge import MaaRunOptions

    args_default = build_parser().parse_args(["--loop"])
    assert args_default.auto_decompose is False
    assert args_default.keep_top_k is None

    args = build_parser().parse_args(["--loop", "--auto-decompose", "--keep-top-k", "3"])
    assert args.auto_decompose is True
    assert args.keep_top_k == 3
    opts = MaaRunOptions(enable_auto_decompose=True, keep_top_k=3)
    assert opts.enable_auto_decompose is True
    assert opts.keep_top_k == 3
    assert max(2, min(15, 1)) == 2 and max(2, min(15, 99)) == 15


def test_auto_match_party_stops_cleanly_when_no_party_matches(monkeypatch) -> None:
    root = _ensure_substrate_importable()
    from runtime.bootstrap import setup_standalone_paths

    setup_standalone_paths(root)
    from custom.climb_tower.auto_tower_ex import prep as prep_mod
    from custom.climb_tower.auto_tower_ex.state import Universal650State

    class _FakeJob:
        def wait(self):
            return self

    class _FakeController:
        def __init__(self) -> None:
            self.clicks = 0

        def post_click(self, x: int, y: int):
            self.clicks += 1
            return _FakeJob()

    class _FakeTasker:
        def __init__(self) -> None:
            self.stopping = False
            self.stopped = False
            self.controller = _FakeController()

        def post_stop(self):
            self.stopped = True
            self.stopping = True
            return _FakeJob()

    class _FakeContext:
        def __init__(self) -> None:
            self.tasker = _FakeTasker()

    monkeypatch.setattr(prep_mod, "capture", lambda ctx: object())
    monkeypatch.setattr(prep_mod, "_ocr_region", lambda ctx, img, roi, threshold=0.55: [])
    monkeypatch.setattr(prep_mod.time, "sleep", lambda s: None)

    old_order = list(Universal650State.trekker_order)
    try:
        Universal650State.trekker_order = ["斯帕克拉", "小禾", "科洛妮丝（新春）"]
        ctx = _FakeContext()
        act = prep_mod.Universal650SelectPartyAction()
        ok = act._match_preset_party(ctx)
        assert ok is False
        assert ctx.tasker.stopped is True
        assert ctx.tasker.controller.clicks == 5
    finally:
        Universal650State.trekker_order = old_order


def test_read_setup_cancels_accidental_auto_equip_popup(monkeypatch) -> None:
    root = _ensure_substrate_importable()
    from runtime.bootstrap import setup_standalone_paths

    setup_standalone_paths(root)
    from custom.climb_tower.auto_tower_ex import prep as prep_mod
    from custom.climb_tower.auto_tower_ex.state import Universal650State

    class _FakeJob:
        def wait(self):
            return self

    class _FakeController:
        def __init__(self) -> None:
            self.clicks: list[tuple[int, int]] = []
            self.cached_image = None

        def post_click(self, x: int, y: int):
            self.clicks.append((x, y))
            return _FakeJob()

    class _FakeTasker:
        def __init__(self) -> None:
            self.controller = _FakeController()

    class _FakeContext:
        def __init__(self) -> None:
            self.tasker = _FakeTasker()

    class _FakeHit:
        def __init__(self, text: str, box: list[int]) -> None:
            self.text = text
            self.box = box

    class _FakeArgv:
        box = [1070, 640, 180, 50]

    ocr_calls = {"n": 0}

    def fake_ocr(ctx, img, roi, expected=None, threshold=0.55):
        ocr_calls["n"] += 1
        if ocr_calls["n"] == 1:
            return [_FakeHit("当前编队已有秘纹，是否使用自动编队替换当前秘纹？", [360, 330, 520, 40])]
        if ocr_calls["n"] == 2:
            return [_FakeHit("取消", [450, 480, 100, 45])]
        return []

    monkeypatch.setattr(prep_mod, "capture", lambda ctx: object())
    monkeypatch.setattr(prep_mod, "_ocr_region", fake_ocr)
    monkeypatch.setattr(prep_mod.time, "sleep", lambda s: None)

    old_disc = Universal650State.concertos_discovered
    old_sup = dict(Universal650State.starting_note_counts)
    try:
        Universal650State.concertos_discovered = True
        Universal650State.starting_note_counts = {"地之音": 14}
        ctx = _FakeContext()
        act = prep_mod.Universal650ReadSetupAndStartAction()
        assert act.run(ctx, _FakeArgv()) is True
        # 1st click: start battle; 2nd click: cancel popup; 3rd click: retry start battle
        assert len(ctx.tasker.controller.clicks) == 3
        assert ctx.tasker.controller.clicks[1] == (500, 502)
        assert ctx.tasker.controller.clicks[2][0] >= 1150
    finally:
        Universal650State.concertos_discovered = old_disc
        Universal650State.starting_note_counts = old_sup


def test_explicit_party_slot_mismatch_stops_instead_of_silent_fallback(monkeypatch) -> None:
    root = _ensure_substrate_importable()
    from runtime.bootstrap import setup_standalone_paths

    setup_standalone_paths(root)
    from custom.climb_tower.auto_tower_ex import prep as prep_mod
    from custom.climb_tower.auto_tower_ex.state import Universal650State

    class _FakeJob:
        def wait(self):
            return self

    class _FakeController:
        def post_click(self, x: int, y: int):
            return _FakeJob()

    class _FakeTasker:
        def __init__(self) -> None:
            self.stopping = False
            self.stopped = False
            self.controller = _FakeController()

        def post_stop(self):
            self.stopped = True
            self.stopping = True
            return _FakeJob()

    class _FakeContext:
        def __init__(self) -> None:
            self.tasker = _FakeTasker()

    act = prep_mod.Universal650SelectPartyAction()
    monkeypatch.setattr(prep_mod, "capture", lambda ctx: object())
    monkeypatch.setattr(act, "_detect_party_with_fallback", lambda ctx, img: 3)
    monkeypatch.setattr(act, "_main_trekker_mismatches_preset", lambda ctx, img: (True, "Lv艾蕾", "小禾"))
    fallback_called = []
    monkeypatch.setattr(act, "_match_preset_party", lambda ctx: (fallback_called.append(1) or True))

    old_party = Universal650State.target_party
    try:
        Universal650State.target_party = 3
        ctx = _FakeContext()
        ok = act.run(ctx, None)
        assert ok is False
        assert ctx.tasker.stopped is True
        assert fallback_called == []
    finally:
        Universal650State.target_party = old_party


def test_record_cap_popup_pipeline_and_abort_action() -> None:
    root = _ensure_substrate_importable()
    from runtime.bootstrap import setup_standalone_paths
    from runtime.maa_engine import RunConfig, build_pipeline_override

    setup_standalone_paths(root)
    from custom.climb_tower.auto_tower_ex.prep import Universal650RecordCapAbortAction

    ov = build_pipeline_override(RunConfig(preset_code="AAAAogAAAHMAAABrzbADbYbBgAAMAGwAAAAA"), project_root=root)
    assert ov["星塔_编队角色_点击下一步_agent"]["next"][0] == "通用650_纪录满库拦停"
    assert "通用650_纪录满库拦停" in ov
    assert ov["通用650_纪录满库拦停"]["action"]["param"]["custom_action"] == "u650_record_cap_abort"

    class _FakeTasker:
        stopped = False

        def post_stop(self):
            self.stopped = True

    class _FakeContext:
        def __init__(self) -> None:
            self.tasker = _FakeTasker()

    ctx = _FakeContext()
    ok = Universal650RecordCapAbortAction().run(ctx, None)
    assert ok is False
    assert ctx.tasker.stopped is True

