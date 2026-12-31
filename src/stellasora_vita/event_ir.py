"""Unified Event Intermediate Representation (IR) for official events.json and live blue bars.

Both the 28 official v2.3.0 events (CALIBRATION.md §9.3) and any unseen future event
read from a live blue consequence bar compile into the exact same ``tuple[EventOutcomeAtom, ...]``.
"""

from __future__ import annotations

import re
from typing import Any

from stellasora_vita.catalog import NOTE_NAME_TO_ID, GameCatalog, strip_rich_text
from stellasora_vita.contracts import EventOptionView, EventOutcomeAtom

# CALIBRATION.md §12.1: options with undefined low-wallet random-loss boundaries
LOW_WALLET_GAP_THRESHOLDS: dict[int, int] = {
    10501: 100,
    10502: 200,
    11701: 100,
    11801: 100,
    11901: 120,
}

# CALIBRATION.md §9.3: exact calibrated weights & event outcomes for D8
EVENT_POOL_WEIGHTS: dict[int, int] = {
    101: 5, 102: 3, 103: 30, 104: 2, 105: 0, 106: 2, 107: 20, 108: 10,
    109: 4, 110: 2, 111: 4, 112: 4, 113: 1, 114: 10, 115: 5, 116: 1,
    117: 30, 118: 4, 119: 1, 120: 10, 121: 4, 122: 1, 123: 4, 124: 4,
    125: 2, 126: 4, 127: 20, 128: 2,
}

# Calibrated multi-outcome probabilities where events.json lacks explicit weights
CALIBRATED_OUTCOME_PROBS: dict[int, tuple[float, ...]] = {
    10501: (0.5, 0.5),
    10502: (50 / 99, 49 / 99),          # Overridden dynamically by pity or live blue bar
    10601: (0.5, 0.5),
    10901: (0.5, 0.5),
    11001: (0.5, 0.5),
    11701: (0.25, 0.25, 0.25, 0.25),
    11801: (1 / 3, 1 / 3, 1 / 6, 1 / 6), # Calibrated §9.3: +100, -100, no-op/HP, regular pot
    11901: (1 / 3, 1 / 3, 1 / 3),
    12002: (0.5, 0.5),
    12102: (0.5, 0.5),
    12202: (0.5, 0.5),
    12401: (1 / 3, 1 / 3, 1 / 3),
    12501: (1 / 3, 1 / 3, 1 / 3),
    12502: (1 / 3, 1 / 3, 1 / 3),
}

_HP_EFFECT_DELTA: dict[int, int] = {
    989981: -20,
    989982: -30,
    989983: -40,
    989984: -50,
    989991: 20,
    989992: 30,
}

_POT_POOL_TO_RARITY: dict[int, str] = {
    101: "regular",
    103: "common",
    104: "rare",
}

_POT_POS_TO_SCOPE: dict[int, str] = {
    0: "party",
    1: "main",
    2: "support",
    3: "support",
}


def _parse_result_atom(result: dict[str, Any], prob: float) -> EventOutcomeAtom:
    coin_delta = 0
    hp_delta = 0
    pot_draws: list[tuple[str, str]] = []
    spec_notes: list[tuple[int, int]] = []
    rand_notes = 0

    for key in ("Effect1", "Effect2", "Effect3"):
        eff = result.get(key)
        if not isinstance(eff, dict):
            continue
        name = str(eff.get("name", ""))
        params = eff.get("params") or []
        p0 = int(params[0]) if len(params) >= 1 else 0
        p1 = int(params[1]) if len(params) >= 2 else 0

        if name == "GetStarCoin":
            coin_delta += p0
        elif name in ("ExpendStarCoin", "LossStarCoin"):
            coin_delta -= p0
        elif name == "GetPotential":
            rarity = _POT_POOL_TO_RARITY.get(p0, "regular")
            scope = _POT_POS_TO_SCOPE.get(p1, "party")
            pot_draws.append((rarity, scope))
        elif name == "RecoveryHP":
            hp_delta += _HP_EFFECT_DELTA.get(p0, 0)
        elif name == "GetRandomSubNodeSkill":
            rand_notes += p0
        elif name == "LossRandomSubNodeSkill":
            rand_notes -= p0
        elif name == "GetSpecificSubNodeSkill":
            spec_notes.append((p0, p1))

    return EventOutcomeAtom(
        prob=prob,
        coin_delta=coin_delta,
        hp_pct_delta=hp_delta,
        potential_draws=tuple(pot_draws),
        specific_notes=tuple(spec_notes),
        random_notes=rand_notes,
    )


def option_fixed_coin_cost(option: dict[str, Any]) -> int:
    """Return upfront deterministic coin cost (ExpendStarCoin) required before picking."""
    results = option.get("Results") or []
    if not results:
        return 0
    for key in ("Effect1", "Effect2", "Effect3"):
        eff = results[0].get(key)
        if isinstance(eff, dict) and eff.get("name") == "ExpendStarCoin":
            params = eff.get("params") or []
            if params:
                return int(params[0])
    return 0


def compile_catalog_option(
    catalog: GameCatalog,
    option_id: int,
    *,
    slot_index: int,
    current_coins: int,
    event_105_win_prob: float | None = None,
    effect_text_override: str | None = None,
) -> EventOptionView:
    """Compile an official v2.3.0 event option into a canonical EventOptionView."""
    opt = catalog.event_options[option_id]
    event_id = catalog.option_to_event[option_id]
    raw_results = opt.get("Results") or []

    # Collapse support-slot duplicate results (e.g. pos=2 and pos=3 -> single support outcome)
    if option_id in (10201, 12601, 12701, 12801) and raw_results:
        raw_results = [raw_results[0]]

    # Special calibrated 11801 (4 calibrated branches vs 5 raw rows)
    if option_id == 11801:
        atoms = (
            EventOutcomeAtom(prob=1 / 3, coin_delta=100),
            EventOutcomeAtom(prob=1 / 3, coin_delta=-100),
            EventOutcomeAtom(prob=1 / 6, hp_pct_delta=0),
            EventOutcomeAtom(prob=1 / 6, potential_draws=(("regular", "party"),)),
        )
    elif option_id == 10502:
        win_p = event_105_win_prob if event_105_win_prob is not None else (50 / 99)
        atoms = (
            EventOutcomeAtom(prob=win_p, coin_delta=650),
            EventOutcomeAtom(prob=max(0.0, 1.0 - win_p), coin_delta=-200),
        )
    else:
        n = len(raw_results)
        probs = CALIBRATED_OUTCOME_PROBS.get(option_id)
        if probs is None or len(probs) != n:
            probs = tuple(1.0 / n for _ in range(n)) if n > 0 else ()
        atoms = tuple(_parse_result_atom(r, p) for r, p in zip(raw_results, probs))

    fixed_cost = option_fixed_coin_cost(opt)
    affordable = current_coins >= fixed_cost
    gap_thresh = LOW_WALLET_GAP_THRESHOLDS.get(option_id)
    has_gap = gap_thresh is not None and current_coins < gap_thresh
    is_quiz = event_id in (114, 115, 116) and (option_id % 100 == 3)
    desc = effect_text_override or strip_rich_text(opt.get("DescText", ""))

    return EventOptionView(
        slot_index=slot_index,
        option_id=option_id,
        title_text=desc,
        effect_text=desc,
        is_quiz_correct=is_quiz,
        affordable=affordable,
        has_low_wallet_gap=has_gap,
        outcomes=atoms,
    )


# --- Live Blue Consequence Bar Semantic Parser (unseen events & dynamic 105%) ---

_PROB_CLAUSE_RE = re.compile(r"(\d{1,3})\s*%\s*(?:概率|几率)([^，。；;]+)")
_COIN_GAIN_RE = re.compile(r"(?:获得|增加)\s*(\d+)\s*(?:枚|个)?(?:辉光币|金币|币)?")
_COIN_LOSS_RE = re.compile(r"(?:消耗|失去|减少|扣除)\s*(\d+)\s*(?:枚|个)?(?:辉光币|金币|币)?")
_HP_LOSS_RE = re.compile(r"(?:消耗|失去|扣除|减少)\s*(\d+)\s*%\s*(?:生命|血量|HP)")
_HP_GAIN_RE = re.compile(r"(?:恢复|回复)\s*(\d+)\s*%\s*(?:生命|血量|HP)")
_SPEC_NOTE_RE = re.compile(
    r"(?:获得|获取)\s*(\d+)\s*个?\s*(强攻|幸运|暴发|体力|专注|技巧|绝招|水|火|风|地|光|暗)(?:之音)?"
)
_RAND_NOTE_GAIN_RE = re.compile(r"(?:获得|获取)\s*(\d+)\s*个?\s*随机音符")
_RAND_NOTE_LOSS_RE = re.compile(r"(?:消耗|失去)\s*(\d+)\s*个?\s*随机音符")
_POT_RE = re.compile(r"(?:获得|获取)\s*(\d+)\s*个?\s*(?:随机)?(主控|援护)?(稀有|普通)?潜能")


def _parse_single_clause(text: str, prob: float) -> EventOutcomeAtom:
    coin_delta = 0
    hp_delta = 0
    pot_draws: list[tuple[str, str]] = []
    spec_notes: list[tuple[int, int]] = []
    rand_notes = 0

    for m in _HP_LOSS_RE.finditer(text):
        hp_delta -= int(m.group(1))
    for m in _HP_GAIN_RE.finditer(text):
        hp_delta += int(m.group(1))

    # Avoid matching percentages or note counts as coins by stripping already matched phrases
    stripped = _HP_LOSS_RE.sub("", text)
    stripped = _HP_GAIN_RE.sub("", stripped)

    for m in _SPEC_NOTE_RE.finditer(stripped):
        cnt = int(m.group(1))
        nid = NOTE_NAME_TO_ID.get(m.group(2))
        if nid is not None:
            spec_notes.append((nid, cnt))
    stripped = _SPEC_NOTE_RE.sub("", stripped)

    for m in _RAND_NOTE_GAIN_RE.finditer(stripped):
        rand_notes += int(m.group(1))
    stripped = _RAND_NOTE_GAIN_RE.sub("", stripped)

    for m in _RAND_NOTE_LOSS_RE.finditer(stripped):
        rand_notes -= int(m.group(1))
    stripped = _RAND_NOTE_LOSS_RE.sub("", stripped)

    for m in _POT_RE.finditer(stripped):
        cnt = int(m.group(1))
        scope_zh = m.group(2) or ""
        rarity_zh = m.group(3) or ""
        scope = "main" if scope_zh == "主控" else ("support" if scope_zh == "援护" else "party")
        rarity = "rare" if rarity_zh == "稀有" else ("common" if rarity_zh == "普通" else "regular")
        for _ in range(cnt):
            pot_draws.append((rarity, scope))
    stripped = _POT_RE.sub("", stripped)

    for m in _COIN_LOSS_RE.finditer(stripped):
        coin_delta -= int(m.group(1))
    for m in _COIN_GAIN_RE.finditer(stripped):
        coin_delta += int(m.group(1))

    return EventOutcomeAtom(
        prob=prob,
        coin_delta=coin_delta,
        hp_pct_delta=hp_delta,
        potential_draws=tuple(pot_draws),
        specific_notes=tuple(spec_notes),
        random_notes=rand_notes,
    )


def parse_blue_bar_outcomes(text: str) -> tuple[EventOutcomeAtom, ...]:
    """Parse live Chinese blue consequence bar text into EventOutcomeAtom tuples.

    Handles deterministic clauses (e.g. ``消耗20%生命，获得1个随机普通潜能``) and
    explicit probabilistic clauses (e.g. ``65%概率获得650，35%概率失去200``).
    """
    cleaned = strip_rich_text(text)
    if not cleaned:
        return ()

    prob_matches = list(_PROB_CLAUSE_RE.finditer(cleaned))
    if prob_matches:
        # Check if there is an unconditional prefix before the first percentage (e.g. cost)
        prefix = cleaned[: prob_matches[0].start()].strip(" ，,;；。")
        base = _parse_single_clause(prefix, 1.0) if prefix else EventOutcomeAtom(prob=1.0)
        atoms: list[EventOutcomeAtom] = []
        total_p = 0.0
        for m in prob_matches:
            p = int(m.group(1)) / 100.0
            total_p += p
            branch = _parse_single_clause(m.group(2), p)
            atoms.append(
                EventOutcomeAtom(
                    prob=p,
                    coin_delta=base.coin_delta + branch.coin_delta,
                    hp_pct_delta=base.hp_pct_delta + branch.hp_pct_delta,
                    potential_draws=base.potential_draws + branch.potential_draws,
                    specific_notes=base.specific_notes + branch.specific_notes,
                    random_notes=base.random_notes + branch.random_notes,
                )
            )
        if total_p < 0.99:
            atoms.append(
                EventOutcomeAtom(
                    prob=max(0.0, 1.0 - total_p),
                    coin_delta=base.coin_delta,
                    hp_pct_delta=base.hp_pct_delta,
                )
            )
        return tuple(atoms)

    return (_parse_single_clause(cleaned, 1.0),)


# Official CN quiz 114/115/116 correct answer labels (oid % 100 == 3)
# Attribution: MaaStellaSora/MaaStellaSora (MIT) climb_tower_neural/data/event_text.json
QUIZ_CORRECT_LABELS: dict[int, tuple[str, ...]] = {
    11403: ("12点？", "均衡饮食？", "今朝有酒今朝醉！", "做好计划认真执行。"),
    11503: ("3？因为总是如此做选择……", "多吃蔬菜？", "忠于欲望的人。", "志存高远的人。"),
    11603: ("1024？", "少久坐？", "12个？", "6个？"),
}


def match_quiz_correct_option(choice_text: str, effect_text: str) -> int | None:
    """Return 11403/11503/11603 if ``choice_text`` matches a known correct quiz answer, else None."""
    if "正确回答" not in effect_text or not choice_text:
        return None
    from rapidfuzz import fuzz

    # Narrow by reward text when possible (音符->11403, 稀有->11603, else 11503)
    if "音符" in effect_text:
        cands = (11403,)
    elif "稀有" in effect_text:
        cands = (11603,)
    elif "潜能" in effect_text:
        cands = (11503,)
    else:
        cands = (11403, 11503, 11603)

    clean_c = strip_rich_text(choice_text)
    best_oid: int | None = None
    best_score = 0.0
    for oid in cands:
        for lbl in QUIZ_CORRECT_LABELS[oid]:
            sc = fuzz.ratio(clean_c, lbl)
            if sc > best_score:
                best_score = sc
                best_oid = oid
    return best_oid if best_score >= 72.0 else None


def extract_live_105_win_prob(effect_text: str) -> float | None:
    """Extract live dynamic win probability (e.g. 0.30, 0.65, 1.00) from event 105 blue bar."""
    cleaned = strip_rich_text(effect_text)
    if "650" not in cleaned:
        return None
    for m in _PROB_CLAUSE_RE.finditer(cleaned):
        if "650" in m.group(2):
            return int(m.group(1)) / 100.0
    if "获得650" in cleaned and "%" not in cleaned:
        return 1.0
    return None
