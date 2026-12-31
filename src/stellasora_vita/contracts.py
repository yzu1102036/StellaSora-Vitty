"""Frozen domain contracts for StellaSora-Vita (v2.3.0+calibration POMDP aligned).

All strategy implementations consume only ``DecisionContext`` (public state +
Bayesian posteriors) and return ``PolicyDecision`` (domain actions). No strategy
ever touches pixels, OCR text coordinates, Win32 handles, or hidden RNG truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from typing import Any, Generic, Protocol, TypeVar

T = TypeVar("T")


class Provenance(str, Enum):
    READ = "read"        # Directly read from current frame with high confidence
    CARRIED = "carried"  # Derived from previous confirmed frame + confirmed action
    CATALOG = "catalog"  # Resolved from official v2.3.0 static catalog
    UNKNOWN = "unknown"  # Unreadable or ambiguous (NEVER coerced to 0)


@dataclass(frozen=True, slots=True)
class Observed(Generic[T]):
    value: T | None
    provenance: Provenance
    confidence: float = 1.0

    @property
    def is_known(self) -> bool:
        return self.value is not None and self.provenance != Provenance.UNKNOWN

    def value_or(self, default: T) -> T:
        return self.value if self.is_known and self.value is not None else default

    @classmethod
    def read(cls, value: T, confidence: float = 1.0) -> Observed[T]:
        return cls(value=value, provenance=Provenance.READ, confidence=confidence)

    @classmethod
    def carried(cls, value: T, confidence: float = 1.0) -> Observed[T]:
        return cls(value=value, provenance=Provenance.CARRIED, confidence=confidence)

    @classmethod
    def catalog(cls, value: T) -> Observed[T]:
        return cls(value=value, provenance=Provenance.CATALOG, confidence=1.0)

    @classmethod
    def unknown(cls) -> Observed[Any]:
        return cls(value=None, provenance=Provenance.UNKNOWN, confidence=0.0)


@dataclass(frozen=True, slots=True)
class EnhanceBelief:
    """Exact Bayesian posterior over hidden enhancer +2 counter (gE in 0..5, fE in 0..3).

    Reference: Tower-Research / CALIBRATION.md §6.1, §6.2, §10.
    """

    dist: tuple[tuple[int, int, Fraction], ...] = ((0, 0, Fraction(1)),)

    def expected_plus2_prob(self) -> float:
        total = Fraction(0)
        for g, f, p in self.dist:
            if g < 5:
                total += p * Fraction(min(3 * (f + 1), 10), 10)
        return float(total)

    def expected_plus2_prob_exact(self) -> Fraction:
        total = Fraction(0)
        for g, f, p in self.dist:
            if g < 5:
                total += p * Fraction(min(3 * (f + 1), 10), 10)
        return total

    def expected_charges_left(self) -> float:
        return float(sum((5 - g) * p for g, _, p in self.dist))


@dataclass(frozen=True, slots=True)
class CoinBelief:
    """Exact Bayesian posterior over hidden battle +50 coin counter (gC, fC, G1).

    Reference: Tower-Research / CALIBRATION.md §8.1, §10.
    """

    dist: tuple[tuple[int, int, int, Fraction], ...] = ((0, 0, 0, Fraction(1)),)

    def expected_bonus_prob(self) -> float:
        total = Fraction(0)
        for g, f, _, p in self.dist:
            if g < 5:
                total += p * Fraction(min(30 * (f + 1), 100), 101)
        return float(total)


class ModelGapError(RuntimeError):
    """Explicitly raised on CALIBRATION.md §12 undefined boundaries (never silently patched)."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        super().__init__(f"{code}: {detail}" if detail else code)


class DecisionKind(str, Enum):
    POTENTIAL_PICK = "potential_pick"
    SHOP_ENTRY = "shop_entry"
    SHOP_SHELF = "shop_shelf"
    ENHANCER_PICK = "enhancer_pick"
    NPC_EVENT = "npc_event"
    SETTLEMENT = "settlement"


@dataclass(frozen=True, slots=True)
class PotentialCardView:
    slot_index: int
    potential_id: int | None
    raw_name: str
    role_slot: int                 # 0=main, 1=assist1, 2=assist2, -1=unknown
    is_special: bool               # Pink core/special potential (not rerollable, cap 1, 180 score)
    is_rare: bool                  # Rare (blue/rainbow) vs common (gold)
    is_recommended: bool           # Screen pink "推荐" tag
    current_level: int             # 0..6 (0 for newly offered card)
    target_level: int              # Preset target level 0..6
    after_level: int               # Level after taking/enhancing (captures 0->3 and +2 ascend)

    @property
    def effective_gain(self) -> int:
        if self.is_special:
            return 1 if self.is_recommended and self.current_level == 0 else 0
        before = min(self.target_level, self.current_level)
        after = min(self.target_level, self.after_level)
        return max(0, after - before)


@dataclass(frozen=True, slots=True)
class ShopGoodView:
    slot_index: int                # 0..7 (4x2 shelf)
    kind: str                      # "drink_main" | "drink_random" | "note_5" | "note_15"
    price: int                     # Validated price (100/160/200, 45/72/90, 200/320/400)
    discount_tier: int             # 10=full, 8=20%off, 5=50%off
    sold_out: bool
    target_role_slot: int | None = None
    note_id: int | None = None
    note_count: int = 0


@dataclass(frozen=True, slots=True)
class EventOutcomeAtom:
    """Unified intermediate representation for both events.json and live blue-bar parsing."""

    prob: float
    coin_delta: int = 0
    hp_pct_delta: int = 0
    potential_draws: tuple[tuple[str, str], ...] = ()  # ((rarity, role_scope), ...)
    specific_notes: tuple[tuple[int, int], ...] = ()   # ((note_id, count), ...)
    random_notes: int = 0


@dataclass(frozen=True, slots=True)
class EventOptionView:
    slot_index: int                # Physical top-to-bottom UI slot 0..3
    option_id: int | None          # Official option ID (e.g., 11403) or None if unseen
    title_text: str
    effect_text: str               # Blue consequence bar text
    is_quiz_correct: bool = False  # True iff 114/115/116 and option_id % 100 == 3
    affordable: bool = True
    has_low_wallet_gap: bool = False
    outcomes: tuple[EventOutcomeAtom, ...] = ()


@dataclass(frozen=True, slots=True)
class ConcertoGoal:
    group_id: int
    current_level: int             # 0..5
    thresholds_by_level: tuple[dict[int, int], ...]  # index 0 = L1 .. index 4 = L5


@dataclass(frozen=True, slots=True)
class ObjectiveConfig:
    mode: str = "combat_effective"  # "combat_effective" | "build_rank_push"
    w_effective_u: float = 1.0
    w_concerto_l: float = 2.0
    w_build_score: float = 0.05
    target_build_rank: int = 34
    target_effective_u: int = 0


@dataclass(frozen=True, slots=True)
class EarlyExitConfig:
    enabled: bool = False
    exit_on_105_fail: bool = False
    min_f5_effective_grabs: int = 0
    min_f12_coins: int = 0
    min_f12_effective_grabs: int = 0


@dataclass(frozen=True, slots=True)
class CanonicalRunState:
    tower_id: int = 109
    route_node: int = 1            # 1..46 (45-step D8 route pointer)
    floor: int = 1                 # 1..20
    shop_ordinal: int = 0          # 0..4 (4 = 20F terminal shop)
    team_level: int = 1            # 1..20
    coins: Observed[int] = field(default_factory=lambda: Observed.carried(400))
    hp_pct: Observed[int] = field(default_factory=lambda: Observed.carried(100))
    potentials: dict[str, PotentialCardView] = field(default_factory=dict)
    special_count: int = 0
    notes: dict[int, Observed[int]] = field(default_factory=dict)
    concerto_goals: tuple[ConcertoGoal, ...] = ()
    new_card_P: Observed[bool] = field(default_factory=lambda: Observed.carried(False))
    new_card_Q: Observed[bool] = field(default_factory=lambda: Observed.carried(False))
    miracle_h: Observed[int] = field(default_factory=lambda: Observed.carried(0))
    enhance_belief: EnhanceBelief = field(default_factory=EnhanceBelief)
    coin_belief: CoinBelief = field(default_factory=CoinBelief)
    enhancer_free_available: bool = True
    enhancer_paid_index: int = 0   # Resets to 0 on each new shop entry (CALIBRATION §6.3)
    shop_restocks_left: Observed[int] = field(default_factory=lambda: Observed.carried(2))
    seen_event_ids: frozenset[int] = field(default_factory=frozenset)
    shop_shelf_visited_this_floor: bool = False
    gamble_105_failed: bool = False
    # Public preset structure per role (0=main, 1=assist1, 2=assist2): (num_lv6_targets, num_lv1_targets)
    role_preset_targets: tuple[tuple[int, int], ...] = ((5, 1), (3, 2), (4, 0))

    def next_enhancer_cost(self, tiers: tuple[int, ...] = (60, 120, 180, 260, 340, 540, 740)) -> int:
        if self.enhancer_free_available:
            return 0
        idx = min(max(0, self.enhancer_paid_index), len(tiers) - 1)
        return tiers[idx]

    def effective_potential_u(self) -> int:
        return sum(
            min(card.target_level, card.current_level)
            for card in self.potentials.values()
            if not card.is_special
        )

    def active_concerto_levels(self) -> int:
        return sum(g.current_level for g in self.concerto_goals)

    def build_score(self) -> int:
        pot_score = sum(
            180 if card.is_special else 60 * card.current_level
            for card in self.potentials.values()
        )
        # Include tracked specials if not stored inside potentials dict
        tracked_specials = sum(1 for c in self.potentials.values() if c.is_special)
        extra_specials = max(0, self.special_count - tracked_specials)
        note_score = sum(obs.value_or(0) * 15 for obs in self.notes.values())
        concerto_score = self.active_concerto_levels() * 120
        return pot_score + extra_specials * 180 + note_score + concerto_score


class ActionType(str, Enum):
    PICK_POTENTIAL = "pick_potential"
    REROLL_POTENTIAL = "reroll_potential"
    SHOP_OPEN_SHELF = "shop_open_shelf"
    SHOP_OPEN_ENHANCER = "shop_open_enhancer"
    SHOP_LEAVE = "shop_leave"
    BUY_GOOD = "buy_good"
    RESTOCK_SHOP = "restock_shop"
    EXIT_SUBMENU = "exit_submenu"
    PICK_ENHANCE = "pick_enhance"
    PICK_EVENT_OPTION = "pick_event_option"
    CLOSE_EVENT = "close_event"
    GIVE_UP_RUN = "give_up_run"
    SETTLE_SAVE = "settle_save"
    SETTLE_ABANDON = "settle_abandon"
    HALT_MANUAL = "halt_manual"


@dataclass(frozen=True, slots=True)
class DomainAction:
    type: ActionType
    slot_index: int | None = None


@dataclass(frozen=True, slots=True)
class DecisionContext:
    kind: DecisionKind
    is_terminal_shop: bool
    state: CanonicalRunState
    menu: Any
    legal_actions: tuple[DomainAction, ...]
    event_id: int | None = None
    reroll_cost: int = 40
    restock_cost: int = 100
    reroll_count: int = 0


@dataclass(frozen=True, slots=True)
class ActionScoreBreakdown:
    action: DomainAction
    total_ev: float
    delta_effective_u: float = 0.0
    delta_concerto_l: float = 0.0
    delta_build_score: float = 0.0
    future_ev: float = 0.0
    coin_delta: int = 0
    reason: str = ""


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    chosen: DomainAction
    ranked: tuple[ActionScoreBreakdown, ...]
    policy_id: str


class DecisionPolicy(Protocol):
    policy_id: str

    def decide(self, ctx: DecisionContext) -> PolicyDecision: ...


class TransitionStatus(str, Enum):
    CONFIRMED = "confirmed"
    UNCHANGED_RETRY = "unchanged_retry"
    AMBIGUOUS_HALT = "ambiguous_halt"


@dataclass(frozen=True, slots=True)
class UIExecutionPlan:
    domain_action: DomainAction
    click_sequence: tuple[tuple[int, int], ...]
    expected_coin_delta: int | None = None
    expect_scene_exit: bool = True
    description: str = ""


class ActionActuator(Protocol):
    def execute(self, plan: UIExecutionPlan) -> None: ...
