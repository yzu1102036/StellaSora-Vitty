"""Exact Fraction Bayesian belief updaters for POMDP hidden counters.

Mechanism attribution:
- Enhance +2 hidden counter pity b_E(g, f) = min(3*(f+1), 10)/10 (cap 5) and
  all-5->6 Bayesian ambiguity update: Tower-Research (dango636) / CALIBRATION.md §6.1, §6.2, §10.
- Battle +50 coin hidden counter pity b_C(g, f) = min(30*(f+1), 100)/101 (cap 5):
  Tower-Research (dango636) / CALIBRATION.md §8.1, §10.
"""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction

from stellasora_vita.contracts import CoinBelief, EnhanceBelief


def enhance_plus2_prob(g: int, f: int) -> Fraction:
    """CALIBRATION §6.1: exact +2 trigger probability for hidden state (gE, fE)."""
    if g >= 5:
        return Fraction(0)
    return Fraction(min(3 * (f + 1), 10), 10)


def _normalize_enhance(acc: dict[tuple[int, int], Fraction]) -> EnhanceBelief:
    total = sum(acc.values(), Fraction(0))
    if total <= 0:
        raise ValueError("EnhanceBelief posterior has zero probability mass")
    items = tuple(
        (g, f, p / total)
        for (g, f), p in sorted(acc.items())
        if p > 0
    )
    return EnhanceBelief(dist=items)


def update_enhance_belief(
    belief: EnhanceBelief,
    *,
    observed_delta: int | None,
) -> EnhanceBelief:
    """Update eBel after an enhancer pull.

    Args:
        belief: Prior EnhanceBelief.
        observed_delta:
            - ``2``: unambiguously observed +2 upgrade (e.g. a card <= Lv4 jumped +2).
            - ``1``: unambiguously observed +1 upgrade (e.g. a card <= Lv4 jumped +1).
            - ``None``: ambiguous observation (all displayed cards were Lv5 -> Lv6),
              so BOTH delta=1 and delta=2 paths remain in the posterior (CALIBRATION §6.2).
    """
    acc: dict[tuple[int, int], Fraction] = defaultdict(Fraction)
    for g, f, p in belief.dist:
        if p <= 0:
            continue
        p2 = enhance_plus2_prob(g, f)
        p1 = Fraction(1) - p2

        next_hit = (5, 0) if g + 1 >= 5 else (g + 1, 0)
        next_miss = (5, 0) if g >= 5 else (g, min(f + 1, 3))

        if observed_delta == 2:
            if p2 > 0:
                acc[next_hit] += p * p2
        elif observed_delta == 1:
            if p1 > 0:
                acc[next_miss] += p * p1
        elif observed_delta is None:
            # Ambiguous (all candidates 5->6): keep both branches weighted by likelihood
            if p2 > 0:
                acc[next_hit] += p * p2
            if p1 > 0:
                acc[next_miss] += p * p1
        else:
            raise ValueError(f"Invalid observed_delta={observed_delta!r}; expected 1, 2, or None")

    total = sum(acc.values(), Fraction(0))
    if total <= 0:
        # Live mid-run restart or OCR mismatch: if observed +1 when belief expected 100% +2,
        # all 5 ascend charges are exhausted -> snap cleanly to (5, 0) instead of crashing.
        if observed_delta == 1:
            return EnhanceBelief(dist=((5, 0, Fraction(1)),))
        return EnhanceBelief(dist=((0, 0, Fraction(1)),))
    return _normalize_enhance(acc)


def coin_bonus_prob(g: int, f: int) -> Fraction:
    """CALIBRATION §8.1: exact +50 coin bonus probability for hidden state (gC, fC)."""
    if g >= 5:
        return Fraction(0)
    return Fraction(min(30 * (f + 1), 100), 101)


def _normalize_coin(acc: dict[tuple[int, int, int], Fraction]) -> CoinBelief:
    total = sum(acc.values(), Fraction(0))
    if total <= 0:
        raise ValueError("CoinBelief posterior has zero probability mass")
    items = tuple(
        (g, f, g1, p / total)
        for (g, f, g1), p in sorted(acc.items())
        if p > 0
    )
    return CoinBelief(dist=items)


def update_coin_belief_single(
    belief: CoinBelief,
    *,
    bonus_triggered: bool | None,
    is_floor_1: bool = False,
    clear_g1: bool = False,
) -> CoinBelief:
    """Advance cBel through one battle.

    Args:
        belief: Prior CoinBelief.
        bonus_triggered:
            - ``True``: +50 bonus observed.
            - ``False``: no +50 bonus observed.
            - ``None``: unobserved (e.g., F7 before F8 summary).
        is_floor_1: Record G1 = 1 on bonus hit for F3 extra NPC kernel.
        clear_g1: Reset G1 to 0 after F3 check.
    """
    acc: dict[tuple[int, int, int], Fraction] = defaultdict(Fraction)
    for g, f, g1, p in belief.dist:
        if p <= 0:
            continue
        pb = coin_bonus_prob(g, f)
        pm = Fraction(1) - pb

        hit_g1 = 0 if clear_g1 else (1 if is_floor_1 else g1)
        miss_g1 = 0 if clear_g1 else (0 if is_floor_1 else g1)
        next_hit = (5, 0, hit_g1) if g + 1 >= 5 else (g + 1, 0, hit_g1)
        next_miss = (5, 0, miss_g1) if g >= 5 else (g, min(f + 1, 3), miss_g1)

        if bonus_triggered is True:
            if pb > 0:
                acc[next_hit] += p * pb
        elif bonus_triggered is False:
            if pm > 0:
                acc[next_miss] += p * pm
        else:
            if pb > 0:
                acc[next_hit] += p * pb
            if pm > 0:
                acc[next_miss] += p * pm

    return _normalize_coin(acc)


def update_coin_belief_aggregate(
    belief: CoinBelief,
    *,
    num_battles: int,
    observed_bonus_count: int,
) -> CoinBelief:
    """Update cBel after ``num_battles`` battles where only aggregate +50 count is observed.

    Handles F7+F8 or F14+F15 merged coin observations (CALIBRATION §8.2).
    """
    if not (0 <= observed_bonus_count <= num_battles):
        raise ValueError(
            f"observed_bonus_count={observed_bonus_count} out of range for num_battles={num_battles}"
        )
    # DP over (g, f, g1, hits_so_far)
    layer: dict[tuple[int, int, int, int], Fraction] = {
        (g, f, g1, 0): p for g, f, g1, p in belief.dist if p > 0
    }
    for _ in range(num_battles):
        nxt: dict[tuple[int, int, int, int], Fraction] = defaultdict(Fraction)
        for (g, f, g1, hits), p in layer.items():
            pb = coin_bonus_prob(g, f)
            pm = Fraction(1) - pb
            if pb > 0 and hits + 1 <= observed_bonus_count:
                ng, nf = (5, 0) if g + 1 >= 5 else (g + 1, 0)
                nxt[(ng, nf, g1, hits + 1)] += p * pb
            if pm > 0:
                ng, nf = (5, 0) if g >= 5 else (g, min(f + 1, 3))
                nxt[(ng, nf, g1, hits)] += p * pm
        layer = nxt

    acc: dict[tuple[int, int, int], Fraction] = defaultdict(Fraction)
    for (g, f, g1, hits), p in layer.items():
        if hits == observed_bonus_count and p > 0:
            acc[(g, f, g1)] += p
    return _normalize_coin(acc)
