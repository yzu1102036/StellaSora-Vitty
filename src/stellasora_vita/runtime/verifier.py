"""Post-action transition verifier (borrowed anti-corruption discipline from MaaStellaSora)."""

from __future__ import annotations

from stellasora_vita.contracts import TransitionStatus, UIExecutionPlan
from stellasora_vita.perception.recognizer import ScreenObservation


def verify_transition(
    plan: UIExecutionPlan,
    before: ScreenObservation,
    after: ScreenObservation,
) -> TransitionStatus:
    """Verify whether ``plan`` took effect between ``before`` and ``after`` frames."""
    # 1. Scene exited as expected (or transitioned into a reward toast CLICK_CONTINUE)
    if (plan.expect_scene_exit and after.scene != before.scene) or after.scene.value == "click_continue":
        return TransitionStatus.CONFIRMED

    # 2. Wallet changed by expected delta (e.g. -40 reroll, -100 restock, -price buy)
    if (
        plan.expected_coin_delta is not None
        and before.coins.is_known
        and after.coins.is_known
        and before.coins.value is not None
        and after.coins.value is not None
    ):
        actual_delta = after.coins.value - before.coins.value
        if actual_delta == plan.expected_coin_delta:
            return TransitionStatus.CONFIRMED

    # 3. Same scene but card names / shelf sold-out states changed (e.g. reroll / buy note)
    if after.scene == before.scene:
        before_cards = tuple((c.raw_name, c.current_level, c.after_level) for c in before.potential_cards)
        after_cards = tuple((c.raw_name, c.current_level, c.after_level) for c in after.potential_cards)
        if before_cards and before_cards != after_cards:
            return TransitionStatus.CONFIRMED

        before_sold = tuple((g.sold_out, g.price) for g in before.shop_goods)
        after_sold = tuple((g.sold_out, g.price) for g in after.shop_goods)
        if before_sold and before_sold != after_sold:
            return TransitionStatus.CONFIRMED

        return TransitionStatus.UNCHANGED_RETRY

    # Unexpected scene transition when scene exit was not expected
    return TransitionStatus.AMBIGUOUS_HALT
