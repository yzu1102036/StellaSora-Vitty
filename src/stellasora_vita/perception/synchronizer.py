"""Two-phase commit live state synchronizer (ScreenObservation -> DecisionContext + UIExecutionPlan).

Attribution:
- Anti-corruption confirmation principle (never mutate ledger or deduct wallet until
  post-click transition is CONFIRMED; never coerce UNKNOWN to 0): MaaStellaSora (MIT).
- Bayesian eBel update on confirmed enhancer pull: Tower-Research / CALIBRATION.md §6.2.
"""

from __future__ import annotations

from dataclasses import replace

from stellasora_vita.belief import update_enhance_belief
from stellasora_vita.catalog import GameCatalog
from stellasora_vita.contracts import (
    ActionType,
    CanonicalRunState,
    DecisionContext,
    DecisionKind,
    DomainAction,
    EnhanceBelief,
    Observed,
    PotentialCardView,
    UIExecutionPlan,
)
from stellasora_vita.perception import rois
from stellasora_vita.perception.capture import WindowRect
from stellasora_vita.perception.recognizer import SceneType, ScreenObservation


class StateSynchronizer:
    """Maintains CanonicalRunState across a live run with two-phase action confirmation."""

    def __init__(self, catalog: GameCatalog, *, tower_id: int = 109, tower_group: int = 1) -> None:
        self.catalog = catalog
        self.tower_id = tower_id
        self.tower_group = tower_group
        self.state = self._fresh_state()
        self._pending_coin_jump: int | None = None
        self._in_shop_cluster: bool = False

    def _fresh_state(self) -> CanonicalRunState:
        return CanonicalRunState(
            tower_id=self.tower_id,
            floor=1,
            coins=Observed.carried(400),
            notes={nid: Observed.unknown() for nid in self.catalog.hud_note_ids_for_group(self.tower_group)},
        )

    def reset_run(self) -> None:
        self.state = self._fresh_state()
        self._pending_coin_jump = None
        self._in_shop_cluster = False

    def observe(self, obs: ScreenObservation) -> None:
        """Merge confirmed passive HUD readings (coins, floor, miracle/ascend, per-shop reset)."""
        st = self.state
        # Sanity-guarded coin sync (reject >1200 single-frame OCR spikes until confirmed twice)
        if obs.coins.is_known and obs.coins.value is not None:
            new_c = obs.coins.value
            cur_c = st.coins.value_or(400)
            if st.floor > 1 and abs(new_c - cur_c) > 1200:
                if self._pending_coin_jump == new_c:
                    st = replace(st, coins=obs.coins)
                    self._pending_coin_jump = None
                else:
                    self._pending_coin_jump = new_c
            else:
                self._pending_coin_jump = None
                st = replace(st, coins=obs.coins)

        if obs.floor.is_known and obs.floor.value is not None:
            st = replace(st, floor=obs.floor.value)

        if obs.miracle_left.is_known and obs.miracle_left.value is not None:
            st = replace(st, miracle_h=Observed.read(max(0, min(10, 10 - obs.miracle_left.value)), obs.miracle_left.confidence))

        if obs.ascend_left.is_known and obs.ascend_left.value is not None:
            from fractions import Fraction

            g_true = max(0, min(5, 5 - obs.ascend_left.value))
            if g_true >= 5:
                st = replace(st, enhance_belief=EnhanceBelief(dist=((5, 0, Fraction(1)),)))
            else:
                # Reconcile gE with live screen ascend_left while preserving fE marginal if compatible
                compat = [(g, f, p) for g, f, p in st.enhance_belief.dist if g == g_true and p > 0]
                if compat:
                    tot = sum((p for _, _, p in compat), Fraction(0))
                    st = replace(st, enhance_belief=EnhanceBelief(dist=tuple((g, f, p / tot) for g, f, p in compat)))
                else:
                    st = replace(st, enhance_belief=EnhanceBelief(dist=((g_true, 0, Fraction(1)),)))

        if obs.scene in (SceneType.ELEVATOR, SceneType.NPC_EVENT):
            self._in_shop_cluster = False

        if obs.scene == SceneType.SHOP_MENU:
            if obs.is_final_shop:
                st = replace(st, floor=20, shop_ordinal=4)
            if not self._in_shop_cluster:
                # CALIBRATION §6.3: entering a new shop resets paidIndex to 0 and shelf-visited flag
                self._in_shop_cluster = True
                st = replace(
                    st,
                    shop_ordinal=4 if obs.is_final_shop else min(4, st.shop_ordinal + 1),
                    enhancer_paid_index=0,
                    shop_shelf_visited_this_floor=False,
                )
            if obs.shop_enhancer_cost.is_known and obs.shop_enhancer_cost.value is not None:
                cost = obs.shop_enhancer_cost.value
                if cost == 0:
                    st = replace(st, enhancer_free_available=True)
                elif cost in rois.VALID_ENHANCER_PRICES[1:]:
                    idx = rois.VALID_ENHANCER_PRICES[1:].index(cost)
                    st = replace(st, enhancer_free_available=False, enhancer_paid_index=idx)

        if obs.scene == SceneType.SHOP_SHELF:
            st = replace(st, shop_shelf_visited_this_floor=True)
            if obs.shop_restocks_left.is_known:
                st = replace(st, shop_restocks_left=obs.shop_restocks_left)

        self.state = st

    def build_context(self, obs: ScreenObservation) -> DecisionContext | None:
        """Convert a ScreenObservation into a policy-ready DecisionContext (None if non-decision scene)."""
        st = self.state
        coins = st.coins.value_or(0)

        if obs.scene == SceneType.POTENTIAL_SELECT and obs.potential_cards:
            legal = [DomainAction(ActionType.PICK_POTENTIAL, c.slot_index) for c in obs.potential_cards]
            if obs.can_reroll_potential and coins >= 40:
                legal.append(DomainAction(ActionType.REROLL_POTENTIAL))
            return DecisionContext(
                kind=DecisionKind.POTENTIAL_PICK,
                is_terminal_shop=obs.is_final_shop or (st.floor >= 20),
                state=st,
                menu=obs.potential_cards,
                legal_actions=tuple(legal),
            )

        if obs.scene == SceneType.ENHANCER_SELECT and obs.potential_cards:
            legal = [DomainAction(ActionType.PICK_ENHANCE, c.slot_index) for c in obs.potential_cards]
            return DecisionContext(
                kind=DecisionKind.ENHANCER_PICK,
                is_terminal_shop=obs.is_final_shop or (st.floor >= 20),
                state=st,
                menu=obs.potential_cards,
                legal_actions=tuple(legal),
            )

        if obs.scene == SceneType.SHOP_MENU:
            enh_cost = obs.shop_enhancer_cost.value_or(st.next_enhancer_cost())
            legal = [DomainAction(ActionType.SHOP_OPEN_SHELF)]
            if coins >= enh_cost:
                legal.append(DomainAction(ActionType.SHOP_OPEN_ENHANCER))
            legal.append(DomainAction(ActionType.SHOP_LEAVE))
            return DecisionContext(
                kind=DecisionKind.SHOP_ENTRY,
                is_terminal_shop=obs.is_final_shop or (st.floor >= 20),
                state=st,
                menu={"enhancer_cost": enh_cost, "can_enhance": coins >= enh_cost},
                legal_actions=tuple(legal),
            )

        if obs.scene == SceneType.SHOP_SHELF and obs.shop_goods:
            legal = [
                DomainAction(ActionType.BUY_GOOD, g.slot_index)
                for g in obs.shop_goods
                if not g.sold_out and coins >= g.price
            ]
            if st.shop_restocks_left.value_or(0) > 0 and coins >= 100:
                legal.append(DomainAction(ActionType.RESTOCK_SHOP))
            legal.append(DomainAction(ActionType.EXIT_SUBMENU))
            return DecisionContext(
                kind=DecisionKind.SHOP_SHELF,
                is_terminal_shop=obs.is_final_shop or (st.floor >= 20),
                state=st,
                menu=obs.shop_goods,
                legal_actions=tuple(legal),
            )

        if obs.scene == SceneType.NPC_EVENT and obs.event_options:
            legal = [
                DomainAction(ActionType.PICK_EVENT_OPTION, o.slot_index)
                for o in obs.event_options
                if o.affordable
            ]
            legal.append(DomainAction(ActionType.CLOSE_EVENT))
            return DecisionContext(
                kind=DecisionKind.NPC_EVENT,
                is_terminal_shop=False,
                state=st,
                menu=obs.event_options,
                legal_actions=tuple(legal),
                event_id=obs.event_id,
            )

        if obs.scene == SceneType.SETTLEMENT:
            return DecisionContext(
                kind=DecisionKind.SETTLEMENT,
                is_terminal_shop=True,
                state=st,
                menu={
                    "build_rank": obs.settlement_rank.value if obs.settlement_rank.is_known else None,
                    "effective_u": st.effective_potential_u(),
                },
                legal_actions=(
                    DomainAction(ActionType.SETTLE_SAVE),
                    DomainAction(ActionType.SETTLE_ABANDON),
                    DomainAction(ActionType.HALT_MANUAL),
                ),
            )

        return None

    def plan_ui_execution(
        self,
        action: DomainAction,
        obs: ScreenObservation,
        rect: WindowRect,
    ) -> UIExecutionPlan:
        """Map a DomainAction onto concrete screen click coordinates for the current frame."""
        if action.type in (ActionType.PICK_POTENTIAL, ActionType.PICK_ENHANCE) and action.slot_index is not None:
            box = obs.potential_boxes[action.slot_index]
            card_xy = rect.norm_center_to_screen(box)
            confirm_xy = rect.norm_center_to_screen((box[0], rois.POT_CONFIRM_Y[0], box[2], rois.POT_CONFIRM_Y[1]))
            return UIExecutionPlan(action, (card_xy, confirm_xy), expect_scene_exit=True, description=f"选卡{action.slot_index}+拿走")

        if action.type == ActionType.REROLL_POTENTIAL:
            return UIExecutionPlan(action, (rect.norm_center_to_screen(rois.ROI_POT_REROLL_CLICK),), expected_coin_delta=-40, expect_scene_exit=False, description="40币刷新潜能")

        if action.type == ActionType.SHOP_OPEN_SHELF:
            return UIExecutionPlan(action, (rect.norm_center_to_screen(rois.SHOP_MENU_BOXES[0]),), expect_scene_exit=True, description="去商店购物")

        if action.type == ActionType.SHOP_OPEN_ENHANCER:
            return UIExecutionPlan(action, (rect.norm_center_to_screen(rois.SHOP_MENU_BOXES[1]),), expect_scene_exit=True, description="进入强化机")

        if action.type == ActionType.SHOP_LEAVE:
            return UIExecutionPlan(action, (rect.norm_center_to_screen(rois.SHOP_MENU_BOXES[2]),), expect_scene_exit=True, description="离开商店/星塔")

        if action.type == ActionType.BUY_GOOD and action.slot_index is not None:
            box = rois.SHOP_SLOT_BOXES[action.slot_index]
            good = obs.shop_goods[action.slot_index]
            # Two-step shop purchase: click item slot -> click confirmation popup "购买" button
            return UIExecutionPlan(
                action,
                (
                    rect.norm_center_to_screen(box),
                    rect.norm_center_to_screen(rois.ROI_SHOP_BUY_CONFIRM),
                ),
                expected_coin_delta=-good.price,
                expect_scene_exit=True,  # Drinks -> POTENTIAL_SELECT; Notes -> CLICK_CONTINUE ("获得音符！")
                description=f"购买槽{action.slot_index}+确认购买",
            )

        if action.type == ActionType.RESTOCK_SHOP:
            return UIExecutionPlan(action, (rect.norm_center_to_screen(rois.ROI_SHOP_RESTOCK_BTN),), expected_coin_delta=-100, expect_scene_exit=False, description="100币刷新货架")

        if action.type == ActionType.EXIT_SUBMENU:
            return UIExecutionPlan(action, (rect.norm_center_to_screen(rois.ROI_SHOP_BACK_BTN),), expect_scene_exit=True, description="返回商店菜单")

        if action.type == ActionType.PICK_EVENT_OPTION and action.slot_index is not None:
            box = obs.event_boxes[action.slot_index]
            return UIExecutionPlan(action, (rect.norm_center_to_screen(box),), expect_scene_exit=True, description=f"事件选项{action.slot_index}")

        return UIExecutionPlan(action, (), expect_scene_exit=False, description=action.type.value)

    def commit_confirmed_action(self, action: DomainAction, before_obs: ScreenObservation) -> None:
        """Phase-2 commit: update ledger & Bayesian posteriors ONLY after TransitionStatus.CONFIRMED."""
        st = self.state
        if action.type == ActionType.PICK_POTENTIAL and action.slot_index is not None:
            card = before_obs.potential_cards[action.slot_index]
            key = str(card.potential_id) if card.potential_id is not None else card.raw_name
            new_pots = dict(st.potentials)
            new_pots[key] = replace(card, current_level=card.after_level)
            st = replace(st, potentials=new_pots)
        elif action.type == ActionType.PICK_ENHANCE and action.slot_index is not None:
            cards = before_obs.potential_cards
            card = cards[action.slot_index]
            key = str(card.potential_id) if card.potential_id is not None else card.raw_name
            new_pots = dict(st.potentials)
            new_pots[key] = replace(card, current_level=card.after_level)
            # Bayesian eBel update: ambiguous if all candidates were Lv5->Lv6!
            all_lv5 = all(c.current_level >= 5 for c in cards)
            obs_delta = None if all_lv5 else (2 if (card.after_level - card.current_level) >= 2 else 1)
            new_ebel = update_enhance_belief(st.enhance_belief, observed_delta=obs_delta)
            st = replace(st, potentials=new_pots, enhance_belief=new_ebel)
        elif action.type == ActionType.SHOP_OPEN_SHELF:
            st = replace(st, shop_shelf_visited_this_floor=True)
        elif action.type == ActionType.PICK_EVENT_OPTION and before_obs.event_id is not None:
            st = replace(st, seen_event_ids=st.seen_event_ids | {before_obs.event_id})

        self.state = st
