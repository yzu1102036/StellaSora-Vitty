"""Tests for unified Event IR (28 catalog events + live blue-bar Chinese semantic parser)."""

from stellasora_vita.catalog import GameCatalog
from stellasora_vita.contracts import (
    ActionType,
    CanonicalRunState,
    DecisionContext,
    DecisionKind,
    DomainAction,
    Observed,
)
from stellasora_vita.event_ir import (
    compile_catalog_option,
    extract_live_105_win_prob,
    match_quiz_correct_option,
    parse_blue_bar_outcomes,
)
from stellasora_vita.policy.analytical_ev import AnalyticalEVPolicy


def test_all_28_events_compile_cleanly() -> None:
    cat = GameCatalog()
    for eid, ev in cat.events.items():
        for idx, opt in enumerate(ev.get("Options", [])):
            oid = int(opt["Id"])
            view = compile_catalog_option(cat, oid, slot_index=idx, current_coins=500)
            assert view.option_id == oid
            assert len(view.outcomes) >= 1
            if eid in (114, 115, 116):
                assert view.is_quiz_correct == (oid % 100 == 3)


def test_event_111_picks_potential_not_heal() -> None:
    """Regression for REBOOT_HANDOFF §3 Mistake 2: Event 111 must pick 11102 (potential), never 11101 (heal)."""
    cat = GameCatalog()
    opt0 = compile_catalog_option(cat, 11101, slot_index=0, current_coins=500)
    opt1 = compile_catalog_option(cat, 11102, slot_index=1, current_coins=500)
    ctx = DecisionContext(
        kind=DecisionKind.NPC_EVENT,
        is_terminal_shop=False,
        state=CanonicalRunState(floor=2, coins=Observed.read(500), hp_pct=Observed.read(100)),
        menu=(opt0, opt1),
        legal_actions=(
            DomainAction(ActionType.PICK_EVENT_OPTION, 0),
            DomainAction(ActionType.PICK_EVENT_OPTION, 1),
        ),
        event_id=111,
    )
    dec = AnalyticalEVPolicy().decide(ctx)
    assert dec.chosen == DomainAction(ActionType.PICK_EVENT_OPTION, 1)


def test_blue_bar_semantic_parser_and_dynamic_105() -> None:
    atoms_hp = parse_blue_bar_outcomes("消耗20%生命，获得1个随机普通潜能")
    assert len(atoms_hp) == 1
    assert atoms_hp[0].hp_pct_delta == -20
    assert atoms_hp[0].potential_draws == (("common", "party"),)

    atoms_105 = parse_blue_bar_outcomes("65%概率获得650，35%概率失去200")
    assert len(atoms_105) == 2
    assert abs(atoms_105[0].prob - 0.65) < 1e-6 and atoms_105[0].coin_delta == 650
    assert abs(atoms_105[1].prob - 0.35) < 1e-6 and atoms_105[1].coin_delta == -200
    assert abs((extract_live_105_win_prob("65%概率获得650，35%概率失去200") or 0.0) - 0.65) < 1e-6

    atoms_note = parse_blue_bar_outcomes("获得5个强攻之音")
    assert atoms_note[0].specific_notes == ((90011, 5),)


def test_quiz_choice_text_matches_correct_answer_only() -> None:
    eff114 = "选择正确回答，将获得10个随机音符！"
    assert match_quiz_correct_option("12点？", eff114) == 11403
    assert match_quiz_correct_option("8点？", eff114) is None
    eff115 = "选择正确回答，将获得1个随机潜能！"
    assert match_quiz_correct_option("3？因为总是如此做选择……", eff115) == 11503
    assert match_quiz_correct_option("多吃石头？", eff115) is None
    eff116 = "选择正确回答，将获得1个随机稀有潜能！"
    assert match_quiz_correct_option("1024？", eff116) == 11603
    assert match_quiz_correct_option("256？", eff116) is None
