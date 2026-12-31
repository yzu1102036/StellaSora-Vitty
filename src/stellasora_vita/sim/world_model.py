"""D8 Full-Tech POMDP World Simulator (Production-in-the-Loop).

Attribution:
- 45-step D8 route, potential RNG chain (role weights, binomial existing, rarity clip,
  ordered-pool partial swap, P/Q/h flags), enhancer/coin pity & Bayesian posteriors,
  and E6 shop joint kernel: Tower-Research (dango636) / CALIBRATION.md §2-§12.
- Calibrated note drop base (3.47/5.55/7.97), per-shop enhancer paidIndex reset,
  3-draw event 105 pity, and Production-in-the-Loop adapter: SuperVita (Yukikumo10) / CALIBRATION.md §13-§14.
"""

from __future__ import annotations

import math
import random
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from stellasora_vita.belief import (
    coin_bonus_prob,
    enhance_plus2_prob,
    update_coin_belief_single,
    update_enhance_belief,
)
from stellasora_vita.catalog import GameCatalog
from stellasora_vita.contracts import (
    ActionType,
    CanonicalRunState,
    CoinBelief,
    ConcertoGoal,
    DecisionContext,
    DecisionKind,
    DecisionPolicy,
    DomainAction,
    EnhanceBelief,
    EventOptionView,
    ModelGapError,
    Observed,
    PotentialCardView,
    ShopGoodView,
)
from stellasora_vita.event_ir import (
    EVENT_POOL_WEIGHTS,
    LOW_WALLET_GAP_THRESHOLDS,
    compile_catalog_option,
)

# CALIBRATION.md §2: exact 45-instruction D8 full-tech route
D8_ROUTE: tuple[tuple[str, int, int], ...] = (
    ("BATTLE", 1, 80), ("CORE", 1, 0), ("EXTRA", 1, 0),
    ("EVENT", 2, 0),
    ("BATTLE", 3, 80), ("DRAW", 3, 0), ("EXTRA", 3, 0),
    ("BATTLE", 4, 320), ("DRAW", 4, 0),
    ("SHOP", 5, 1),
    ("BATTLE", 6, 700), ("CORE", 6, 0), ("DRAW", 6, 0),
    ("BATTLE", 7, 80),
    ("BATTLE", 8, 320), ("CORE", 8, 0), ("DRAW", 8, 0),
    ("EVENT", 9, 0),
    ("BATTLE", 10, 80), ("CORE", 10, 0), ("EXTRA", 10, 0),
    ("BATTLE", 11, 320), ("DRAW", 11, 0), ("DRAW", 11, 0),
    ("SHOP", 12, 2),
    ("BATTLE", 13, 700), ("CORE", 13, 0), ("DRAW", 13, 0),
    ("BATTLE", 14, 80), ("EXTRA", 14, 0),
    ("BATTLE", 15, 320), ("CORE", 15, 0), ("DRAW", 15, 0),
    ("EVENT", 16, 0),
    ("BATTLE", 17, 80), ("DRAW", 17, 0), ("EXTRA", 17, 0),
    ("BATTLE", 18, 320), ("DRAW", 18, 0), ("DRAW", 18, 0),
    ("SHOP", 19, 3),
    ("BATTLE", 20, 700), ("DRAW", 20, 0), ("DRAW", 20, 0),
    ("SHOP", 20, 4),
)

ENHANCER_PAID_TIERS: tuple[int, ...] = (60, 120, 180, 260, 340, 540, 740)


@dataclass(frozen=True, slots=True)
class RolePoolSpec:
    """Public preset target counts for one role's (3 rare + 9 common) regular potential pool."""

    role_slot: int
    rare_targets: tuple[int, int, int]
    common_targets: tuple[int, int, int, int, int, int, int, int, int]

    @property
    def num_lv6_targets(self) -> int:
        return sum(1 for t in self.rare_targets + self.common_targets if t >= 6)

    @property
    def num_lv1_targets(self) -> int:
        return sum(1 for t in self.rare_targets + self.common_targets if t == 1)


@dataclass(frozen=True, slots=True)
class PresetTeamSpec:
    """Exact team & disc preset specification for D8 simulation (defaults to user's Wind D8 preset)."""

    name: str
    tower_id: int
    tower_group: int
    main_disc_ids: tuple[int, int, int]
    roles: tuple[RolePoolSpec, RolePoolSpec, RolePoolSpec]

    @property
    def role_preset_targets(self) -> tuple[tuple[int, int], ...]:
        return tuple((r.num_lv6_targets, r.num_lv1_targets) for r in self.roles)

    @property
    def max_native_effective_grabs(self) -> int:
        reg = sum(sum(r.rare_targets) + sum(r.common_targets) for r in self.roles)
        return 6 + reg

    @classmethod
    def user_wind_d8(cls) -> PresetTeamSpec:
        """Decoded from AAAApgAAAIkAAAB7zbAjAAbDiAMMAKGGwAwAtwADQ/8AA0QrAANEOAADRAAAA0PyAANELAA=.

        - Role 0 (166 小禾·圣夜): Rare=(6,6,0), Common=(6,6,6,1,0,0,0,0,0) -> 5xLv6 + 1xLv1 (铃音满满)
        - Role 1 (137 埃莉诺):    Rare=(6,1,0), Common=(6,6,1,0,0,0,0,0,0) -> 3xLv6 + 2xLv1 (力场牵引, 破阵重击)
        - Role 2 (123 杏子):      Rare=(6,6,6), Common=(6,0,0,0,0,0,0,0,0) -> 4xLv6 + 0xLv1 (natural 4/5 -> 877 target!)
        - Main Discs: 214015 (鹿鸣), 214059 (飞吧，笼中鸟), 214072 (掌间星芒)
        """
        return cls(
            name="wind_balanced(5+1/3+2/4+0)",
            tower_id=209,
            tower_group=2,
            main_disc_ids=(214015, 214059, 214072),
            roles=(
                RolePoolSpec(0, (6, 6, 0), (6, 6, 6, 1, 0, 0, 0, 0, 0)),
                RolePoolSpec(1, (6, 1, 0), (6, 6, 1, 0, 0, 0, 0, 0, 0)),
                RolePoolSpec(2, (6, 6, 6), (6, 0, 0, 0, 0, 0, 0, 0, 0)),
            ),
        )

    @classmethod
    def user_light_chensha50(cls) -> PresetTeamSpec:
        """Decoded from AAAAogAAAHMAAABrzbADbYbBgAAMAGwAAAAA (Light hypercarry 尘沙50).

        - Role 0 (162 尘沙·源初): Rare=(6,6,0), Common=(6,6,6,6,6,6,0,0,0) -> 8xLv6 + 0xLv1 (50/50 hypercarry!)
        - Role 1 (115 火垂):      Rare=(6,0,0), Common=(6,0,0,0,0,0,0,0,0) -> 2xLv6 + 0xLv1 (3 steps below tau=5)
        - Role 2 (107 缇莉娅):    Rare=(6,0,0), Common=(0,0,0,0,0,0,0,0,0) -> 1xLv6 + 0xLv1 (4 steps below tau=5)
        - Main Discs: 214066, 214038, 214007 (all Light EET=5, tower_group=1)
        """
        return cls(
            name="light_chensha50(8+0/2+0/1+0)",
            tower_id=109,
            tower_group=1,
            main_disc_ids=(214066, 214038, 214007),
            roles=(
                RolePoolSpec(0, (6, 6, 0), (6, 6, 6, 6, 6, 6, 0, 0, 0)),
                RolePoolSpec(1, (6, 0, 0), (6, 0, 0, 0, 0, 0, 0, 0, 0)),
                RolePoolSpec(2, (6, 0, 0), (0, 0, 0, 0, 0, 0, 0, 0, 0)),
            ),
        )

    @classmethod
    def archetype_dual_carry(cls) -> PresetTeamSpec:
        """Fire dual-carry (6+1 / 5+0 / 1+2): Role 2 sits 2 below tau=5, Role 1 naturally seals at 5."""
        return cls(
            name="fire_dual_carry(6+1/5+0/1+2)",
            tower_id=309,
            tower_group=3,
            main_disc_ids=(214001, 214013, 214017),
            roles=(
                RolePoolSpec(0, (6, 6, 0), (6, 6, 6, 6, 1, 0, 0, 0, 0)),
                RolePoolSpec(1, (6, 6, 0), (6, 6, 6, 0, 0, 0, 0, 0, 0)),
                RolePoolSpec(2, (6, 0, 0), (1, 1, 0, 0, 0, 0, 0, 0, 0)),
            ),
        )

    @classmethod
    def archetype_tri_balanced(cls) -> PresetTeamSpec:
        """Water tri-core balanced (4+1 / 4+1 / 4+1): all 3 roles share Lv.6 core load evenly."""
        return cls(
            name="water_tri_core(4+1/4+1/4+1)",
            tower_id=209,
            tower_group=2,
            main_disc_ids=(214005, 214008, 214011),
            roles=(
                RolePoolSpec(0, (6, 6, 0), (6, 6, 1, 0, 0, 0, 0, 0, 0)),
                RolePoolSpec(1, (6, 6, 0), (6, 6, 1, 0, 0, 0, 0, 0, 0)),
                RolePoolSpec(2, (6, 6, 0), (6, 6, 1, 0, 0, 0, 0, 0, 0)),
            ),
        )

    @classmethod
    def archetype_heavy_mech(cls) -> PresetTeamSpec:
        """Dark heavy-mechanism (4+2 / 3+3 / 3+2): high Lv.1 count tests pool purity & 19F-20F completion."""
        return cls(
            name="dark_heavy_mech(4+2/3+3/3+2)",
            tower_id=309,
            tower_group=3,
            main_disc_ids=(214004, 214006, 214012),
            roles=(
                RolePoolSpec(0, (6, 6, 0), (6, 6, 1, 1, 0, 0, 0, 0, 0)),
                RolePoolSpec(1, (6, 1, 0), (6, 6, 1, 1, 0, 0, 0, 0, 0)),
                RolePoolSpec(2, (6, 1, 0), (6, 6, 1, 0, 0, 0, 0, 0, 0)),
            ),
        )

    @classmethod
    def user_earth_d8(cls) -> PresetTeamSpec:
        """Decoded from AAAAnAAAAJUAAAChwYEDbAZgADsMAMwAAIwA (Earth: 小禾+格芮+优叶, 5+1 / 3+1 / 2+1, max_nat=69)."""
        return cls(
            name="real2_earth(5+1/3+1/2+1)",
            tower_id=109,
            tower_group=1,
            main_disc_ids=(214014, 214023, 214033),
            roles=(
                RolePoolSpec(0, (6, 1, 0), (6, 6, 6, 6, 0, 0, 0, 0, 0)),
                RolePoolSpec(1, (6, 1, 0), (6, 6, 0, 0, 0, 0, 0, 0, 0)),
                RolePoolSpec(2, (6, 0, 0), (6, 1, 0, 0, 0, 0, 0, 0, 0)),
            ),
        )

    @classmethod
    def user_water_d8(cls) -> PresetTeamSpec:
        """Decoded from AAAAiwAAAIIAAACgzbADAAbNgAAMADAGweYG (Water: 艾蕾+多娜+薇洛, 5+0 / 3+0 / 4+0+2opt3, max_nat=84)."""
        return cls(
            name="real3_water(5+0/3+0/4+0+2x3)",
            tower_id=209,
            tower_group=2,
            main_disc_ids=(214005, 214008, 214011),
            roles=(
                RolePoolSpec(0, (6, 6, 0), (6, 6, 6, 0, 0, 0, 0, 0, 0)),
                RolePoolSpec(1, (6, 6, 0), (6, 0, 0, 0, 0, 0, 0, 0, 0)),
                RolePoolSpec(2, (6, 3, 0), (6, 6, 6, 3, 0, 0, 0, 0, 0)),
            ),
        )

    @classmethod
    def user_fire_d8(cls) -> PresetTeamSpec:
        """Decoded from AAAAcgAAAHkAAAB+MAbDbADNsAMAAMwGGAGB (Fire holdout: 猫眼+枫+紫槿, 5+0 / 4+0 / 4+1, max_nat=85)."""
        return cls(
            name="real5_fire(5+0/4+0/4+1)",
            tower_id=309,
            tower_group=3,
            main_disc_ids=(214001, 214013, 214017),
            roles=(
                RolePoolSpec(0, (6, 6, 0), (6, 6, 6, 0, 0, 0, 0, 0, 0)),
                RolePoolSpec(1, (6, 6, 0), (6, 6, 0, 0, 0, 0, 0, 0, 0)),
                RolePoolSpec(2, (0, 0, 0), (6, 6, 6, 6, 1, 0, 0, 0, 0)),
            ),
        )

    @classmethod
    def user_dark_d8(cls) -> PresetTeamSpec:
        """Decoded from AAAAnQAAAJEAAACOzbADAADNgBsAAG2AwAww (Dark holdout: 花铃+乙叶+珂赛特, 4+0 / 4+0 / 5+0, max_nat=84)."""
        return cls(
            name="real6_dark(4+0/4+0/5+0)",
            tower_id=309,
            tower_group=3,
            main_disc_ids=(214004, 214006, 214012),
            roles=(
                RolePoolSpec(0, (6, 6, 0), (6, 6, 0, 0, 0, 0, 0, 0, 0)),
                RolePoolSpec(1, (6, 6, 0), (6, 6, 0, 0, 0, 0, 0, 0, 0)),
                RolePoolSpec(2, (6, 6, 0), (6, 6, 6, 0, 0, 0, 0, 0, 0)),
            ),
        )

    @classmethod
    def real_six_elements(cls) -> tuple[PresetTeamSpec, ...]:
        """All 6 real player element teams (Party 1..6: Light, Earth, Water, Wind, Fire, Dark)."""
        return (
            cls.user_light_chensha50(),
            cls.user_earth_d8(),
            cls.user_water_d8(),
            cls.user_wind_d8(),
            cls.user_fire_d8(),
            cls.user_dark_d8(),
        )

    @classmethod
    def five_archetypes(cls) -> tuple[PresetTeamSpec, ...]:
        """Standard 5-archetype multi-structure CRN benchmark suite (Phase 2)."""
        return (
            cls.user_wind_d8(),
            cls.user_light_chensha50(),
            cls.archetype_dual_carry(),
            cls.archetype_tri_balanced(),
            cls.archetype_heavy_mech(),
        )


@dataclass
class SimCalibrationConfig:
    tower_id: int = 209
    tower_group: int = 2
    opening_coins: int = 400
    potential_max_level: int = 6
    max_coins_cap: int = 6200
    max_decision_steps: int = 346
    event_trigger_model: str = "supervita_30pct_per_battle"
    extra_coin_model: str = "tower_research_30_101_pity"
    event_105_model: str = "three_draw_pity_30_65_100"
    shop_restocks_reset_per_shop: bool = False
    enhancer_paid_tiers: tuple[int, ...] = ENHANCER_PAID_TIERS
    potential_reroll_cost: int = 40
    shop_restock_cost: int = 100
    shop_restock_max: int = 2
    normal_note_base: float = 3.47
    elite_note_base: float = 5.55
    boss_note_base: float = 7.97
    initial_notes: int = 45
    battle_core_note_bias: float = 0.15  # Calibrated to live 5-run 65.8% core / 34.2% junk & ~7.4 concerto (was 0.72/0.70)
    strict_model_gap: bool = False  # True -> raise ModelGapError on §12 boundaries

    @classmethod
    def from_toml(cls, path: Path | str) -> SimCalibrationConfig:
        with Path(path).open("rb") as fh:
            raw = tomllib.load(fh)
        game = raw.get("game", {})
        sim = raw.get("sim", {})
        nd = raw.get("note_drops", {})
        return cls(
            tower_id=int(sim.get("tower_id", game.get("tower_id", 209))),
            tower_group=int(sim.get("tower_group", game.get("tower_group", 2))),
            opening_coins=int(sim.get("opening_coins", 400)),
            potential_max_level=int(sim.get("potential_max_level", 6)),
            max_coins_cap=int(sim.get("max_coins_cap", 6200)),
            max_decision_steps=int(sim.get("max_decision_steps", 346)),
            event_trigger_model=str(sim.get("event_trigger_model", "supervita_30pct_per_battle")),
            extra_coin_model=str(sim.get("extra_coin_model", "tower_research_30_101_pity")),
            event_105_model=str(sim.get("event_105_model", "three_draw_pity_30_65_100")),
            shop_restocks_reset_per_shop=bool(sim.get("shop_restocks_reset_per_shop", False)),
            enhancer_paid_tiers=tuple(int(x) for x in sim.get("enhancer_paid_tiers", ENHANCER_PAID_TIERS)),
            potential_reroll_cost=int(sim.get("potential_reroll_cost", 40)),
            shop_restock_cost=int(sim.get("shop_restock_cost", 100)),
            shop_restock_max=int(sim.get("shop_restock_max", 2)),
            normal_note_base=float(nd.get("normal_base", 3.47)),
            elite_note_base=float(nd.get("elite_base", 5.55)),
            boss_note_base=float(nd.get("boss_base", 7.97)),
            initial_notes=int(nd.get("initial_notes", 45)),
        )


@dataclass
class _PoolCard:
    key: str
    role_slot: int
    is_rare: bool
    target_level: int
    level: int = 0


@dataclass
class EpisodeSummary:
    seed: int
    policy_id: str
    gave_up: bool
    decision_steps: int
    f5_coins: int
    f12_coins: int
    f19_coins: int
    f20_coins: int
    final_coins: int
    final_effective_u: int
    final_concerto_l: int
    final_build_score: int
    final_build_rank: int
    final_notes: int
    gamble_105_attempts: int
    gamble_105_wins: int
    events_seen: int
    enhancer_uses: int
    native_effective_grabs: int = 0
    max_native_effective_grabs: int = 81
    total_raw_grabs: int = 0
    unopened_lv6_count: int = 0
    unopened_lv1_count: int = 0
    all_cores_opened: bool = False


class WorldSimulator:
    """Calibrated D8 full-tech POMDP simulator driving any ``DecisionPolicy``."""

    def __init__(
        self,
        catalog: GameCatalog,
        config: SimCalibrationConfig | None = None,
        main_disc_ids: tuple[int, int, int] | None = None,
        preset_spec: PresetTeamSpec | None = None,
    ) -> None:
        self.catalog = catalog
        self.preset_spec = preset_spec or PresetTeamSpec.user_wind_d8()
        self.cfg = config or SimCalibrationConfig(
            tower_id=self.preset_spec.tower_id,
            tower_group=self.preset_spec.tower_group,
        )
        if main_disc_ids is not None:
            self.main_disc_ids = main_disc_ids
        elif self.preset_spec.main_disc_ids:
            self.main_disc_ids = self.preset_spec.main_disc_ids
        else:
            valid = [
                did for did, row in sorted(catalog.discs.items())
                if int(row.get("SecondarySkillGroupId1") or 0) > 0
                and int(row.get("SecondarySkillGroupId2") or 0) > 0
            ]
            self.main_disc_ids = tuple(valid[:3])
        self.hud_note_ids = catalog.hud_note_ids_for_group(self.cfg.tower_group)
        self._event_105_pity_stage = 0  # 0->30%, 1->65%, 2->100% across runs

    def _binomial(self, rng: random.Random, n: int, p: float) -> int:
        return sum(1 for _ in range(n) if rng.random() < p)

    def _init_pools(self, rng: random.Random) -> dict[tuple[int, bool], list[_PoolCard]]:
        """Initialize 3 roles x (3 rare + 9 common) ordered pools (CALIBRATION §4)."""
        pools: dict[tuple[int, bool], list[_PoolCard]] = {}
        for role_spec in self.preset_spec.roles:
            role = role_spec.role_slot
            rares = [
                _PoolCard(f"r{role}_R{i}", role, True, int(t))
                for i, t in enumerate(role_spec.rare_targets)
            ]
            commons = [
                _PoolCard(f"r{role}_C{i}", role, False, int(t))
                for i, t in enumerate(role_spec.common_targets)
            ]
            rng.shuffle(rares)
            rng.shuffle(commons)
            pools[(role, True)] = rares
            pools[(role, False)] = commons
        return pools

    def _init_notes(self, rng: random.Random) -> dict[int, int]:
        notes = {nid: 0 for nid in self.hud_note_ids}
        # Distribute initial_notes across the 9 tower-valid notes (weighted toward concerto needs)
        goals = self.catalog.build_concerto_goals(self.main_disc_ids, notes)
        needed: set[int] = set()
        for g in goals:
            if g.thresholds_by_level:
                needed.update(g.thresholds_by_level[0].keys())
        pool = [nid for nid in self.hud_note_ids if nid in needed] or list(self.hud_note_ids)
        for _ in range(self.cfg.initial_notes):
            nid = rng.choice(pool if rng.random() < self.cfg.battle_core_note_bias else self.hud_note_ids)
            notes[nid] = notes.get(nid, 0) + 1
        return notes

    def _compute_concertos(self, notes: dict[int, int]) -> tuple[ConcertoGoal, ...]:
        return self.catalog.build_concerto_goals(self.main_disc_ids, notes)

    def _select_role(self, rng: random.Random, owned: dict[str, _PoolCard], role_scope: str) -> int:
        if role_scope == "main":
            return 0
        if role_scope == "support":
            return rng.choice((1, 2))
        weights: list[int] = []
        for role, tau, mult in ((0, 6, 4), (1, 5, 3), (2, 5, 3)):
            c_r = sum(1 for card in owned.values() if card.role_slot == role)
            d_r = min(4, max(0, tau - c_r))
            w_r = max(1, min(100, 30 * d_r - 10))
            weights.append(mult * w_r)
        return rng.choices((0, 1, 2), weights=weights, k=1)[0]

    def _draw_potential_page(
        self,
        rng: random.Random,
        pools: dict[tuple[int, bool], list[_PoolCard]],
        owned: dict[str, _PoolCard],
        *,
        rarity: str,
        role_scope: str,
        bound_role: int | None,
        flag_P: bool,
        flag_Q: bool,
        miracle_h: int,
    ) -> tuple[list[tuple[_PoolCard, bool, int, int]], int, bool, bool]:
        """CALIBRATION §4: Exact RNG chain for 3-card normal potential page."""
        role = bound_role if bound_role is not None else self._select_role(rng, owned, role_scope)
        tau = 6 if role == 0 else 5
        c = sum(1 for card in owned.values() if card.role_slot == role)
        owned_eligible = [
            card for card in owned.values()
            if card.role_slot == role and 1 <= card.level < self.cfg.potential_max_level
        ]
        u = len(owned_eligible)

        if c <= 1:
            q = 0.0
        elif c <= 3:
            q = 0.51
        elif c < tau:
            q = 0.75
        else:
            q = 1.0

        j_val = self._binomial(rng, 3, q)
        o_cnt = min(j_val, u)
        n_cnt = 3 - o_cnt

        avail_new_r = pools[(role, True)]
        avail_new_c = pools[(role, False)]
        if n_cnt > len(avail_new_r) + len(avail_new_c):
            if self.cfg.strict_model_gap:
                raise ModelGapError("NEW_POOL_EXHAUSTED", f"role={role}, need={n_cnt}")
            n_cnt = len(avail_new_r) + len(avail_new_c)
            o_cnt = min(3 - n_cnt, u)

        p_r = 0.2 if rarity == "regular" else (1.0 if rarity == "rare" else 0.0)

        # Draw existing cards
        owned_r = [card for card in owned_eligible if card.is_rare]
        owned_c = [card for card in owned_eligible if not card.is_rare]
        b_o = self._binomial(rng, o_cnt, p_r)
        r_o = min(min(o_cnt, len(owned_r)), max(max(0, o_cnt - len(owned_c)), b_o))
        c_o = o_cnt - r_o
        chosen_existing = rng.sample(owned_r, r_o) + rng.sample(owned_c, c_o)

        # Draw new cards with ordered-pool partial swap (CALIBRATION §4.5)
        b_n = self._binomial(rng, n_cnt, p_r)
        r_n = min(min(n_cnt, len(avail_new_r)), max(max(0, n_cnt - len(avail_new_c)), b_n))
        c_n = n_cnt - r_n

        def partial_swap(pool: list[_PoolCard], k: int) -> list[tuple[_PoolCard, int]]:
            m = len(pool)
            if k <= 0:
                return []
            if k >= m:
                return [(pool[i], i) for i in range(m)]
            for idx in range(k):
                v = rng.randint(idx, m - 1)
                pool[idx], pool[v] = pool[v], pool[idx]
            return [(pool[i], i) for i in range(k)]

        new_r = partial_swap(avail_new_r, r_n)
        new_c = partial_swap(avail_new_c, c_n)

        # Assign display levels for new cards: rare first, then common (CALIBRATION §4.6)
        offers: list[tuple[_PoolCard, bool, int, int]] = []  # (card, is_new, after_lvl, pool_idx)
        for card, pool_idx in new_r + new_c:
            if (not flag_P) and (rng.random() < 0.49):
                lvl = 1
                flag_P = True
            else:
                if miracle_h >= 10:
                    lvl = 2
                    flag_P = False
                    flag_Q = False
                elif flag_Q:
                    lvl = 3
                    flag_P = False
                    flag_Q = False
                else:
                    lvl = 2 if rng.random() < (1.0 / 3.0) else 3
                    flag_P = False
                    flag_Q = (lvl == 2)
            offers.append((card, True, lvl, pool_idx))

        for card in chosen_existing:
            offers.append((card, False, min(self.cfg.potential_max_level, card.level + 1), -1))

        return offers, role, flag_P, flag_Q

    def _generate_shop_shelf(
        self,
        rng: random.Random,
        shop_ordinal: int,
        *,
        is_restock: bool,
        concerto_goals: tuple[ConcertoGoal, ...],
    ) -> list[ShopGoodView]:
        """CALIBRATION §7: E6 8-slot joint shelf kernel + 4-slot discount kernel."""
        b = 1 if shop_ordinal == 1 else 0
        u, v = rng.sample(range(10), 2)
        y_val = 1 if u < 6 else 0
        b_pack = 1 if v < 8 else 0
        x_val = min(2, self._binomial(rng, 4, 0.65 - 0.05 * y_val))
        g_drinks = 2 - b + x_val
        m_drinks = b + y_val
        small_packs = max(0, 6 - x_val - y_val - b_pack)

        raw_items: list[tuple[str, int, int | None, int | None, int]] = []
        for _ in range(m_drinks):
            raw_items.append(("drink_main", 200, 0, None, 0))
        for _ in range(g_drinks):
            raw_items.append(("drink_random", 200, None, None, 0))

        # Note types: weighted toward concerto needs (SubNotePrimaryDropProbe=8000)
        needed = [nid for g in concerto_goals for nid in (g.thresholds_by_level[0].keys() if g.thresholds_by_level else ())]
        needed_unique = sorted(set(needed)) or list(self.hud_note_ids)

        def pick_note() -> int:
            return rng.choice(needed_unique if rng.random() < 0.72 else self.hud_note_ids)

        if b_pack:
            raw_items.append(("note_15", 400, None, pick_note(), 15))
        for _ in range(small_packs):
            raw_items.append(("note_5", 90, None, pick_note(), 5))
        while len(raw_items) < 8:
            raw_items.append(("note_5", 90, None, pick_note(), 5))
        raw_items = raw_items[:8]
        rng.shuffle(raw_items)

        # 4/8 discount slots; D in {0, 1, 2} are 50% off
        p_d = 0.75 if (not is_restock and shop_ordinal in (2, 3)) else 0.70
        d_50 = min(2, self._binomial(rng, 3, p_d))
        disc_indices = rng.sample(range(8), 4)
        half_indices = set(rng.sample(disc_indices, d_50))
        eight_indices = set(disc_indices) - half_indices

        goods: list[ShopGoodView] = []
        for idx, (kind, base_price, role_slot, note_id, note_cnt) in enumerate(raw_items):
            if idx in half_indices:
                tier, price = 5, base_price // 2
            elif idx in eight_indices:
                tier, price = 8, int(round(base_price * 0.8))
            else:
                tier, price = 10, base_price
            goods.append(
                ShopGoodView(
                    slot_index=idx,
                    kind=kind,
                    price=price,
                    discount_tier=tier,
                    sold_out=False,
                    target_role_slot=role_slot,
                    note_id=note_id,
                    note_count=note_cnt,
                )
            )
        return goods

    def run_episode(self, policy: DecisionPolicy, *, seed: int = 42) -> EpisodeSummary:
        """Execute a full calibrated D8 run using the exact production ``DecisionPolicy``."""
        rng = random.Random(seed)
        pools = self._init_pools(rng)
        owned: dict[str, _PoolCard] = {}
        notes = self._init_notes(rng)

        coins = self.cfg.opening_coins
        hp_pct = 100
        special_count = 0
        team_level = 1

        # Hidden true counters (NEVER exposed to policy!)
        true_gE, true_fE = 0, 0
        true_gC, true_fC, true_G1 = 0, 0, 0
        e_bel = EnhanceBelief()
        c_bel = CoinBelief()

        flag_P, flag_Q, miracle_h = False, False, 0
        enhancer_free = True
        enhancer_paid_idx = 0
        restocks_left = self.cfg.shop_restock_max
        seen_events: set[int] = set()
        k_npc = 0
        f1_had_extra = 0
        npc3_event_reward = False
        gamble_105_failed = False

        f5_coins = f12_coins = f19_coins = f20_coins = 0
        decision_steps = 0
        gamble_attempts = gamble_wins = 0
        enhancer_uses = 0
        gave_up = False

        def make_public_state(
            route_node: int,
            floor: int,
            shop_ordinal: int,
            shop_shelf_visited: bool = False,
        ) -> CanonicalRunState:
            pot_views = {
                k: PotentialCardView(
                    slot_index=0,
                    potential_id=None,
                    raw_name=c.key,
                    role_slot=c.role_slot,
                    is_special=False,
                    is_rare=c.is_rare,
                    is_recommended=c.target_level > 0,
                    current_level=c.level,
                    target_level=c.target_level,
                    after_level=c.level,
                )
                for k, c in owned.items()
            }
            return CanonicalRunState(
                tower_id=self.cfg.tower_id,
                route_node=route_node,
                floor=floor,
                shop_ordinal=shop_ordinal,
                team_level=team_level,
                coins=Observed.read(coins),
                hp_pct=Observed.read(hp_pct),
                potentials=pot_views,
                special_count=special_count,
                notes={nid: Observed.read(cnt) for nid, cnt in notes.items()},
                concerto_goals=self._compute_concertos(notes),
                new_card_P=Observed.carried(flag_P),
                new_card_Q=Observed.carried(flag_Q),
                miracle_h=Observed.carried(miracle_h),
                enhance_belief=e_bel,
                coin_belief=c_bel,
                enhancer_free_available=enhancer_free,
                enhancer_paid_index=enhancer_paid_idx,
                shop_restocks_left=Observed.read(restocks_left),
                seen_event_ids=frozenset(seen_events),
                shop_shelf_visited_this_floor=shop_shelf_visited,
                gamble_105_failed=gamble_105_failed,
                role_preset_targets=self.preset_spec.role_preset_targets,
            )

        def add_notes(count_float: float) -> None:
            base = int(math.floor(count_float))
            extra = 1 if rng.random() < (count_float - base) else 0
            total = base + extra
            goals = self._compute_concertos(notes)
            needed = [nid for g in goals for nid in (g.thresholds_by_level[0].keys() if g.thresholds_by_level else ())]
            needed_u = sorted(set(needed)) or list(self.hud_note_ids)
            for _ in range(total):
                nid = rng.choice(needed_u if rng.random() < self.cfg.battle_core_note_bias else self.hud_note_ids)
                notes[nid] = notes.get(nid, 0) + 1

        def handle_potential_draw(
            route_node: int,
            floor: int,
            shop_ordinal: int,
            rarity: str,
            role_scope: str,
        ) -> None:
            nonlocal coins, flag_P, flag_Q, miracle_h, decision_steps, gave_up
            bound = rng.choice((1, 2)) if role_scope == "support" else (0 if role_scope == "main" else None)
            screen_rerolls = 0
            while True:
                if decision_steps >= self.cfg.max_decision_steps:
                    return
                offers, _role, flag_P, flag_Q = self._draw_potential_page(
                    rng,
                    pools,
                    owned,
                    rarity=rarity,
                    role_scope=role_scope,
                    bound_role=bound,
                    flag_P=flag_P,
                    flag_Q=flag_Q,
                    miracle_h=miracle_h,
                )
                if not offers:
                    return
                menu = tuple(
                    PotentialCardView(
                        slot_index=idx,
                        potential_id=None,
                        raw_name=card.key,
                        role_slot=card.role_slot,
                        is_special=False,
                        is_rare=card.is_rare,
                        is_recommended=card.target_level > 0,
                        current_level=0 if is_new else card.level,
                        target_level=card.target_level,
                        after_level=after_lvl,
                    )
                    for idx, (card, is_new, after_lvl, _) in enumerate(offers)
                )
                legal = [DomainAction(ActionType.PICK_POTENTIAL, i) for i in range(len(menu))]
                if coins >= self.cfg.potential_reroll_cost:
                    legal.append(DomainAction(ActionType.REROLL_POTENTIAL))
                ctx = DecisionContext(
                    kind=DecisionKind.POTENTIAL_PICK,
                    is_terminal_shop=(shop_ordinal == 4),
                    state=make_public_state(route_node, floor, shop_ordinal),
                    menu=menu,
                    legal_actions=tuple(legal),
                    reroll_cost=self.cfg.potential_reroll_cost,
                    reroll_count=screen_rerolls,
                )
                decision = policy.decide(ctx)
                decision_steps += 1
                if decision.chosen.type == ActionType.GIVE_UP_RUN:
                    gave_up = True
                    return
                if decision.chosen.type == ActionType.REROLL_POTENTIAL and coins >= self.cfg.potential_reroll_cost:
                    coins -= self.cfg.potential_reroll_cost
                    screen_rerolls += 1
                    continue
                slot = decision.chosen.slot_index if decision.chosen.slot_index is not None else 0
                slot = min(max(0, slot), len(offers) - 1)
                card, is_new, after_lvl, pool_idx = offers[slot]
                if is_new:
                    pool = pools[(card.role_slot, card.is_rare)]
                    # Overwrite chosen slot with tail and pop (CALIBRATION §4.5)
                    pool[pool_idx] = pool[-1]
                    pool.pop()
                    card.level = after_lvl
                    owned[card.key] = card
                    if after_lvl >= 3:
                        miracle_h = min(10, miracle_h + 1)
                        if miracle_h >= 10:
                            flag_Q = False
                else:
                    card.level = after_lvl
                return

        def handle_event(route_node: int, floor: int) -> None:
            nonlocal coins, hp_pct, decision_steps, gave_up, gamble_attempts, gamble_wins, gamble_105_failed, npc3_event_reward
            if decision_steps >= self.cfg.max_decision_steps:
                return
            # Choose event type (CALIBRATION §9.1)
            if floor < 5 and 105 not in seen_events and rng.random() < 0.70:
                eid = 105
            else:
                avail = [(e, w) for e, w in EVENT_POOL_WEIGHTS.items() if e != 105 and e not in seen_events and w > 0]
                if not avail:
                    if self.cfg.strict_model_gap:
                        raise ModelGapError("EVENT_POOL_EXHAUSTED")
                    return
                eids, weights = zip(*avail)
                eid = rng.choices(eids, weights=weights, k=1)[0]
            seen_events.add(eid)

            ev = self.catalog.events[eid]
            all_opts = [int(o["Id"]) for o in ev.get("Options", [])]
            # Quiz events 114/115/116 always include correct option + 2 wrong
            if eid in (114, 115, 116):
                correct = eid * 100 + 3
                wrongs = [o for o in all_opts if o != correct]
                shown_ids = [correct] + rng.sample(wrongs, min(2, len(wrongs)))
                rng.shuffle(shown_ids)
            elif eid == 107:
                spec = rng.sample([o for o in all_opts if o != 10708], 2)
                shown_ids = spec + [10708]
            elif eid == 108:
                spec = rng.sample([o for o in all_opts if o not in (10808, 10809)], 2)
                shown_ids = spec + [10808, 10809]
            else:
                shown_ids = list(all_opts)

            # Determine live event 105 win probability
            p105: float | None = None
            if eid == 105:
                if self.cfg.event_105_model == "three_draw_pity_30_65_100":
                    p105 = (0.30, 0.65, 1.00)[min(2, self._event_105_pity_stage)]
                else:
                    p105 = 50 / 99

            menu = tuple(
                compile_catalog_option(
                    self.catalog,
                    oid,
                    slot_index=idx,
                    current_coins=coins,
                    event_105_win_prob=p105,
                )
                for idx, oid in enumerate(shown_ids)
            )
            legal = [
                DomainAction(ActionType.PICK_EVENT_OPTION, o.slot_index)
                for o in menu
                if o.affordable
            ]
            legal.append(DomainAction(ActionType.CLOSE_EVENT))
            ctx = DecisionContext(
                kind=DecisionKind.NPC_EVENT,
                is_terminal_shop=False,
                state=make_public_state(route_node, floor, 0),
                menu=menu,
                legal_actions=tuple(legal),
                event_id=eid,
            )
            decision = policy.decide(ctx)
            decision_steps += 1
            if decision.chosen.type == ActionType.GIVE_UP_RUN:
                gave_up = True
                return
            if decision.chosen.type == ActionType.CLOSE_EVENT:
                return
            slot = decision.chosen.slot_index if decision.chosen.slot_index is not None else 0
            opt = menu[min(max(0, slot), len(menu) - 1)]
            if opt.has_low_wallet_gap and self.cfg.strict_model_gap:
                raise ModelGapError("LOW_WALLET_RANDOM_LOSS", f"oid={opt.option_id}, coins={coins}")

            if not opt.outcomes:
                return
            probs = [max(0.0, a.prob) for a in opt.outcomes]
            if sum(probs) <= 0:
                chosen_atom = opt.outcomes[0]
            else:
                chosen_atom = rng.choices(opt.outcomes, weights=probs, k=1)[0]

            if opt.option_id == 10502:
                gamble_attempts += 1
                if chosen_atom.coin_delta > 0:
                    gamble_wins += 1
                    self._event_105_pity_stage = 0
                else:
                    gamble_105_failed = True
                    self._event_105_pity_stage = min(2, self._event_105_pity_stage + 1)

            coins = min(self.cfg.max_coins_cap, max(0, coins + chosen_atom.coin_delta))
            hp_pct = min(100, max(1, hp_pct + chosen_atom.hp_pct_delta))
            for nid, cnt in chosen_atom.specific_notes:
                notes[nid] = max(0, notes.get(nid, 0) + cnt)
            if chosen_atom.random_notes > 0:
                add_notes(float(chosen_atom.random_notes))
            elif chosen_atom.random_notes < 0:
                for _ in range(-chosen_atom.random_notes):
                    nonzero = [nid for nid, c in notes.items() if c > 0]
                    if nonzero:
                        notes[rng.choice(nonzero)] -= 1
            for rarity, scope in chosen_atom.potential_draws:
                if floor < 3:
                    npc3_event_reward = True
                handle_potential_draw(route_node, floor, 0, rarity, scope)
                if gave_up:
                    return

        def handle_shop(route_node: int, floor: int, shop_ordinal: int) -> None:
            nonlocal coins, enhancer_free, enhancer_paid_idx, restocks_left, true_gE, true_fE, e_bel
            nonlocal decision_steps, gave_up, enhancer_uses
            # CALIBRATION §6.3: paidIndex resets to 0 on every new shop entry!
            enhancer_paid_idx = 0
            if self.cfg.shop_restocks_reset_per_shop:
                restocks_left = self.cfg.shop_restock_max

            is_terminal = (shop_ordinal == 4)
            shelf = self._generate_shop_shelf(
                rng, shop_ordinal, is_restock=False, concerto_goals=self._compute_concertos(notes)
            )
            visited_shelf = False

            while decision_steps < self.cfg.max_decision_steps and not gave_up:
                enh_cost = 0 if enhancer_free else self.cfg.enhancer_paid_tiers[min(enhancer_paid_idx, len(self.cfg.enhancer_paid_tiers) - 1)]
                enh_eligible = [c for c in owned.values() if 1 <= c.level < self.cfg.potential_max_level]
                can_enh = bool(enh_eligible) and coins >= enh_cost

                # Shop entry menu
                legal_entry = [DomainAction(ActionType.SHOP_OPEN_SHELF)]
                if can_enh:
                    legal_entry.append(DomainAction(ActionType.SHOP_OPEN_ENHANCER))
                legal_entry.append(DomainAction(ActionType.SHOP_LEAVE))

                ctx_entry = DecisionContext(
                    kind=DecisionKind.SHOP_ENTRY,
                    is_terminal_shop=is_terminal,
                    state=make_public_state(route_node, floor, shop_ordinal, shop_shelf_visited=visited_shelf),
                    menu={"enhancer_cost": enh_cost, "can_enhance": can_enh, "shelf": tuple(shelf)},
                    legal_actions=tuple(legal_entry),
                )
                dec_entry = policy.decide(ctx_entry)
                decision_steps += 1
                if dec_entry.chosen.type == ActionType.GIVE_UP_RUN:
                    gave_up = True
                    return
                if dec_entry.chosen.type == ActionType.SHOP_LEAVE:
                    return

                if dec_entry.chosen.type == ActionType.SHOP_OPEN_ENHANCER and can_enh:
                    # Pay enhancer cost & roll hidden +2 pity
                    coins -= enh_cost
                    enhancer_uses += 1
                    if enhancer_free:
                        enhancer_free = False
                    else:
                        enhancer_paid_idx = min(len(self.cfg.enhancer_paid_tiers) - 1, enhancer_paid_idx + 1)

                    p2 = float(enhance_plus2_prob(true_gE, true_fE))
                    if rng.random() < p2:
                        delta = 2
                        true_gE, true_fE = (5, 0) if true_gE + 1 >= 5 else (true_gE + 1, 0)
                    else:
                        delta = 1
                        true_gE, true_fE = (5, 0) if true_gE >= 5 else (true_gE, min(true_fE + 1, 3))

                    cands = rng.sample(enh_eligible, min(3, len(enh_eligible)))
                    # Bayesian observation: ambiguous if all candidates are Lv5 -> Lv6!
                    all_lv5 = all(c.level >= self.cfg.potential_max_level - 1 for c in cands)
                    e_bel = update_enhance_belief(e_bel, observed_delta=None if all_lv5 else delta)

                    menu_enh = tuple(
                        PotentialCardView(
                            slot_index=idx,
                            potential_id=None,
                            raw_name=c.key,
                            role_slot=c.role_slot,
                            is_special=False,
                            is_rare=c.is_rare,
                            is_recommended=c.target_level > 0,
                            current_level=c.level,
                            target_level=c.target_level,
                            after_level=min(self.cfg.potential_max_level, c.level + delta),
                        )
                        for idx, c in enumerate(cands)
                    )
                    ctx_enh = DecisionContext(
                        kind=DecisionKind.ENHANCER_PICK,
                        is_terminal_shop=is_terminal,
                        state=make_public_state(route_node, floor, shop_ordinal, shop_shelf_visited=visited_shelf),
                        menu=menu_enh,
                        legal_actions=tuple(DomainAction(ActionType.PICK_ENHANCE, i) for i in range(len(menu_enh))),
                    )
                    dec_enh = policy.decide(ctx_enh)
                    decision_steps += 1
                    slot = min(max(0, dec_enh.chosen.slot_index or 0), len(cands) - 1)
                    cands[slot].level = min(self.cfg.potential_max_level, cands[slot].level + delta)
                    continue

                # Open shelf loop
                visited_shelf = True
                while decision_steps < self.cfg.max_decision_steps and not gave_up:
                    legal_shelf = [
                        DomainAction(ActionType.BUY_GOOD, g.slot_index)
                        for g in shelf
                        if not g.sold_out and coins >= g.price
                    ]
                    if restocks_left > 0 and coins >= self.cfg.shop_restock_cost:
                        legal_shelf.append(DomainAction(ActionType.RESTOCK_SHOP))
                    legal_shelf.append(DomainAction(ActionType.EXIT_SUBMENU))

                    ctx_shelf = DecisionContext(
                        kind=DecisionKind.SHOP_SHELF,
                        is_terminal_shop=is_terminal,
                        state=make_public_state(route_node, floor, shop_ordinal, shop_shelf_visited=True),
                        menu=tuple(shelf),
                        legal_actions=tuple(legal_shelf),
                        restock_cost=self.cfg.shop_restock_cost,
                    )
                    dec_shelf = policy.decide(ctx_shelf)
                    decision_steps += 1
                    if dec_shelf.chosen.type == ActionType.GIVE_UP_RUN:
                        gave_up = True
                        return
                    if dec_shelf.chosen.type == ActionType.EXIT_SUBMENU:
                        break
                    if dec_shelf.chosen.type == ActionType.RESTOCK_SHOP and restocks_left > 0 and coins >= self.cfg.shop_restock_cost:
                        coins -= self.cfg.shop_restock_cost
                        restocks_left -= 1
                        shelf = self._generate_shop_shelf(
                            rng, shop_ordinal, is_restock=True, concerto_goals=self._compute_concertos(notes)
                        )
                        continue
                    if dec_shelf.chosen.type == ActionType.BUY_GOOD and dec_shelf.chosen.slot_index is not None:
                        idx = dec_shelf.chosen.slot_index
                        good = shelf[idx]
                        if good.sold_out or coins < good.price:
                            break
                        coins -= good.price
                        shelf[idx] = ShopGoodView(
                            slot_index=good.slot_index,
                            kind=good.kind,
                            price=good.price,
                            discount_tier=good.discount_tier,
                            sold_out=True,
                            target_role_slot=good.target_role_slot,
                            note_id=good.note_id,
                            note_count=good.note_count,
                        )
                        if good.kind == "drink_main":
                            handle_potential_draw(route_node, floor, shop_ordinal, "regular", "main")
                        elif good.kind == "drink_random":
                            handle_potential_draw(route_node, floor, shop_ordinal, "regular", "party")
                        elif good.note_id is not None:
                            notes[good.note_id] = notes.get(good.note_id, 0) + good.note_count

        # --- Execute 45-step D8 route ---
        for node_idx, (kind, floor, param) in enumerate(D8_ROUTE, start=1):
            if gave_up or decision_steps >= self.cfg.max_decision_steps:
                break
            if kind == "BATTLE":
                coins = min(self.cfg.max_coins_cap, coins + param)
                # Extra +50 coin bonus (competing hypotheses §14)
                if self.cfg.extra_coin_model == "supervita_50pct_scratch":
                    bonus_hit = (true_gC < 5) and (rng.random() < 0.50)
                    if bonus_hit:
                        true_gC += 1
                else:
                    pb = float(coin_bonus_prob(true_gC, true_fC))
                    bonus_hit = rng.random() < pb
                    if bonus_hit:
                        true_gC, true_fC = (5, 0) if true_gC + 1 >= 5 else (true_gC + 1, 0)
                    else:
                        true_gC, true_fC = (5, 0) if true_gC >= 5 else (true_gC, min(true_fC + 1, 3))
                if bonus_hit:
                    coins = min(self.cfg.max_coins_cap, coins + 50)
                if floor == 1:
                    true_G1 = 1 if bonus_hit else 0
                c_bel = update_coin_belief_single(
                    c_bel, bonus_triggered=bonus_hit, is_floor_1=(floor == 1), clear_g1=(floor > 3)
                )

                # Calibrated note drop (SuperVita §13: normal=3.47, elite=5.55, boss=7.97)
                if param == 80:
                    add_notes(self.cfg.normal_note_base)
                elif param == 320:
                    add_notes(self.cfg.elite_note_base)
                    hp_pct = min(100, hp_pct + 50)  # 100% prob -> +50% HP
                else:
                    add_notes(self.cfg.boss_note_base + (4.5 if floor < 20 else 0.0))
                    hp_pct = min(100, hp_pct + 50)
                # Surprise note tech (30501: 20% + 6 notes)
                if rng.random() < 0.18:
                    add_notes(6.0)

                k_npc = min(4, k_npc + 1)
                # SuperVita competing hypothesis: 30% post-battle event on normal/elite rooms
                if self.cfg.event_trigger_model == "supervita_30pct_per_battle" and param in (80, 320):
                    if rng.random() < 0.30:
                        handle_event(node_idx, floor)
            elif kind == "CORE":
                special_count = min(6, special_count + 1)
                team_level = min(20, team_level + 1)
            elif kind == "DRAW":
                team_level = min(20, team_level + 1)
                handle_potential_draw(node_idx, floor, 0, "regular", "party")
            elif kind == "EXTRA":
                if self.cfg.event_trigger_model == "tower_research_k_pity":
                    if floor == 3:
                        g1_eff = true_G1 * (0 if npc3_event_reward else 1)
                        p_extra = (50 - 30 * f1_had_extra + 30 * g1_eff) / 101.0
                    else:
                        p_extra = min(30 * k_npc, 100) / 101.0
                    if rng.random() < p_extra:
                        k_npc = 0
                        if floor == 1:
                            f1_had_extra = 1
                        handle_event(node_idx, floor)
                    if floor == 3:
                        f1_had_extra = 0
                        true_G1 = 0
                        npc3_event_reward = False
            elif kind == "EVENT":
                handle_event(node_idx, floor)
            elif kind == "SHOP":
                if param == 1:
                    f5_coins = coins
                elif param == 2:
                    f12_coins = coins
                elif param == 3:
                    f19_coins = coins
                elif param == 4:
                    f20_coins = coins
                handle_shop(node_idx, floor, param)

        final_state = make_public_state(46, 20, 4)
        final_score = final_state.build_score()
        eff_u = final_state.effective_potential_u()
        native_grabs = special_count + eff_u
        raw_grabs = special_count + sum(c.level for c in owned.values())
        tot_lv6_targets = sum(r.num_lv6_targets for r in self.preset_spec.roles)
        tot_lv1_targets = sum(r.num_lv1_targets for r in self.preset_spec.roles)
        opened_lv6 = sum(1 for c in owned.values() if c.target_level >= 6 and c.level >= 1)
        opened_lv1 = sum(1 for c in owned.values() if c.target_level == 1 and c.level >= 1)
        unopened_lv6 = max(0, tot_lv6_targets - opened_lv6)
        unopened_lv1 = max(0, tot_lv1_targets - opened_lv1)
        all_opened = (unopened_lv6 == 0) and (unopened_lv1 == 0) and (special_count >= 6)
        return EpisodeSummary(
            seed=seed,
            policy_id=policy.policy_id,
            gave_up=gave_up,
            decision_steps=decision_steps,
            f5_coins=f5_coins,
            f12_coins=f12_coins,
            f19_coins=f19_coins,
            f20_coins=f20_coins,
            final_coins=coins,
            final_effective_u=eff_u,
            final_concerto_l=final_state.active_concerto_levels(),
            final_build_score=final_score,
            final_build_rank=self.catalog.score_to_build_rank(final_score),
            final_notes=sum(notes.values()),
            gamble_105_attempts=gamble_attempts,
            gamble_105_wins=gamble_wins,
            events_seen=len(seen_events),
            enhancer_uses=enhancer_uses,
            native_effective_grabs=native_grabs,
            max_native_effective_grabs=self.preset_spec.max_native_effective_grabs,
            total_raw_grabs=raw_grabs,
            unopened_lv6_count=unopened_lv6,
            unopened_lv1_count=unopened_lv1,
            all_cores_opened=all_opened,
        )
