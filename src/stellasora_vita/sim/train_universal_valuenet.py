"""Domain-Randomized RTX 3060 Trainer for Zero-Shot Universal ValueNet (v5-universal, 64-dim).

Trains a 64-dim scale-invariant + R4-topology-aware 3-head SiLU MLP ``[V_afterstate, V_predraw_party, V_predraw_main]``
across thousands of randomly sampled team topologies and mixed/non-optimal 3-disc setups, while
strictly holding out real user teams ``1_光 (8+0/2+0/1+0)``, ``5_火 (5+0/4+0/4+1)``,
``6_暗 (4+0/4+0/5+0)``, and stress test ``fire_dual_carry (6+1/5+0/1+2)`` as 100% unseen zero-shot test sets.
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from stellasora_vita.catalog import GameCatalog
from stellasora_vita.contracts import (
    ActionType,
    DecisionContext,
    DecisionKind,
    DecisionPolicy,
    PolicyDecision,
    PotentialCardView,
    ShopGoodView,
)
from stellasora_vita.policy.awei_formula import AweiFormulaPolicy
from stellasora_vita.policy.value_net import (
    FEATURE_DIM_V5,
    ValueNetPolicy,
    encode_public_state_v5,
    simulate_note_buy_afterstate,
    simulate_pick_afterstate,
)
from stellasora_vita.sim.world_model import EpisodeSummary, PresetTeamSpec, RolePoolSpec, WorldSimulator

# Strictly excluded exact (lv6, lv1) topologies -> 100% unseen zero-shot holdout test teams!
HOLDOUT_TOPOLOGIES: frozenset[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = frozenset({
    ((8, 0), (2, 0), (1, 0)),  # 1_光 尘沙50
    ((5, 0), (4, 0), (4, 1)),  # 5_火 猫眼+枫+紫槿
    ((4, 0), (4, 0), (5, 0)),  # 6_暗 花铃+乙叶+珂赛特
    ((6, 1), (5, 0), (1, 2)),  # fire_dual_carry
})

TOWER_GROUP_EETS: dict[int, tuple[int, int]] = {
    1: (5, 3),  # Light, Earth
    2: (1, 4),  # Water, Wind
    3: (2, 6),  # Fire, Dark
}
TOWER_GROUP_IDS: dict[int, int] = {1: 109, 2: 209, 3: 309}


def universal_terminal_utility(ep: EpisodeSummary) -> float:
    """Scale-invariant terminal utility aligned across 65..90 max_native teams."""
    max_nat = max(1, ep.max_native_effective_grabs)
    nat_ratio = float(ep.native_effective_grabs) / float(max_nat)
    # Centered around ~0.72 so +1% max_native ≈ +0.95 utility (~+1.25/grab across 69..85 teams)
    u_grab = (nat_ratio - 0.72) * 95.0
    u_open = (
        9.5
        if ep.all_cores_opened
        else (-3.5 * float(ep.unopened_lv6_count) - 2.2 * float(ep.unopened_lv1_count))
    )
    if ep.final_build_score >= 9000:
        u_rainbow = 4.5 + min(1.5, (float(ep.final_build_score) - 9000.0) / 2000.0)
    else:
        u_rainbow = max(-6.5, (float(ep.final_build_score) - 9000.0) / 320.0)

    u_conc = 0.25 * float(ep.final_concerto_l)

    u_grad = 0.0
    if ep.final_build_score >= 9000 and ep.all_cores_opened:
        if ep.native_effective_grabs >= max_nat - 3:
            u_grad += 4.5
        if ep.native_effective_grabs >= max_nat - 1:
            u_grad += 4.0
    return u_grab + u_open + u_rainbow + u_conc + u_grad


def _build_role_pool(rng: random.Random, slot: int, n6: int, n1: int, n3: int = 0) -> RolePoolSpec:
    """Distribute n6 Lv.6, n1 Lv.1, n3 Lv.3 targets across 3 rare + 9 common slots."""
    total = min(12, n6 + n1 + n3)
    # Realistic rare split: 0..min(3, n6) rare Lv.6
    r6 = rng.randint(0, min(3, n6))
    c6 = min(9, n6 - r6)
    r1 = rng.randint(0, min(3 - r6, n1))
    c1 = min(9 - c6, n1 - r1)
    r3 = rng.randint(0, min(3 - r6 - r1, n3))
    c3 = min(9 - c6 - c1, n3 - r3)
    rares = [6] * r6 + [1] * r1 + [3] * r3
    rares += [0] * (3 - len(rares))
    commons = [6] * c6 + [1] * c1 + [3] * c3
    commons += [0] * (9 - len(commons))
    return RolePoolSpec(slot, tuple(rares[:3]), tuple(commons[:9]))  # type: ignore[arg-type]


class DomainRandomizer:
    """Samples diverse team topologies and matching/mixed 3-disc combos while excluding holdout teams."""

    def __init__(self, catalog: GameCatalog) -> None:
        self.catalog = catalog
        self.discs_by_eet: dict[int, list[int]] = {}
        self.all_valid_discs: list[int] = []
        for did, row in sorted(catalog.discs.items()):
            if (
                int(row.get("SecondarySkillGroupId1") or 0) > 0
                and int(row.get("SecondarySkillGroupId2") or 0) > 0
            ):
                eet = int(row.get("EET") or 0)
                self.discs_by_eet.setdefault(eet, []).append(did)
                self.all_valid_discs.append(did)

    def sample_team(self, rng: random.Random) -> PresetTeamSpec:
        for _ in range(30):
            family = rng.choices(
                ("hypercarry", "dual_carry", "tri_balanced", "balanced_mech", "heavy_mech", "low_total"),
                weights=(24, 18, 18, 16, 12, 12),
                k=1,
            )[0]
            if family == "hypercarry":
                n6 = [rng.choice((7, 8)), rng.randint(1, 3), rng.randint(1, 3)]
                n1 = [rng.choice((0, 0, 1)), rng.choice((0, 0, 1)), rng.choice((0, 0, 1))]
                n3 = [0, 0, 0]
            elif family == "dual_carry":
                n6 = [rng.randint(5, 7), rng.randint(4, 6), rng.randint(1, 2)]
                n1 = [rng.choice((0, 1)), rng.choice((0, 1)), rng.randint(0, 2)]
                n3 = [0, 0, 0]
            elif family == "tri_balanced":
                n6 = [rng.randint(4, 5), rng.randint(3, 5), rng.randint(3, 5)]
                n1 = [rng.choice((0, 1)), rng.choice((0, 1)), rng.choice((0, 1))]
                n3 = [0, 0, rng.choice((0, 0, 1, 2))]
            elif family == "balanced_mech":
                n6 = [rng.randint(4, 5), rng.randint(3, 4), rng.randint(3, 4)]
                n1 = [rng.randint(1, 2), rng.randint(1, 2), rng.randint(0, 2)]
                n3 = [0, 0, 0]
            elif family == "heavy_mech":
                n6 = [rng.randint(3, 4), rng.randint(3, 4), rng.randint(2, 4)]
                n1 = [rng.randint(1, 2), rng.randint(2, 3), rng.randint(1, 2)]
                n3 = [0, 0, 0]
            else:  # low_total (max_nat ~63..74)
                n6 = [rng.randint(4, 5), rng.randint(2, 3), rng.randint(2, 3)]
                n1 = [rng.randint(0, 1), rng.randint(0, 1), rng.randint(0, 1)]
                n3 = [0, 0, 0]

            topo = ((n6[0], n1[0]), (n6[1], n1[1]), (n6[2], n1[2]))
            topo_swapped = ((n6[0], n1[0]), (n6[2], n1[2]), (n6[1], n1[1]))
            if topo in HOLDOUT_TOPOLOGIES or topo_swapped in HOLDOUT_TOPOLOGIES:
                continue
            tot_lv6 = sum(n6)
            if not (9 <= tot_lv6 <= 14):
                continue

            group = rng.choice((1, 2, 3))
            eet_pair = TOWER_GROUP_EETS[group]
            primary_eet = rng.choice(eet_pair)
            same_pool = self.discs_by_eet.get(primary_eet, self.all_valid_discs)
            # 50% same-element discs, 50% mixed/non-optimal discs (explicitly handles incomplete disc collections!)
            if rng.random() < 0.50 and len(same_pool) >= 3:
                discs = tuple(rng.sample(same_pool, 3))
            else:
                k_same = rng.choice((1, 2))
                chosen = rng.sample(same_pool, min(k_same, len(same_pool)))
                rem_pool = [d for d in self.all_valid_discs if d not in chosen]
                chosen.extend(rng.sample(rem_pool, 3 - len(chosen)))
                discs = tuple(chosen[:3])

            roles = (
                _build_role_pool(rng, 0, n6[0], n1[0], n3[0]),
                _build_role_pool(rng, 1, n6[1], n1[1], n3[1]),
                _build_role_pool(rng, 2, n6[2], n1[2], n3[2]),
            )
            return PresetTeamSpec(
                name=f"dr_{family}",
                tower_id=TOWER_GROUP_IDS[group],
                tower_group=group,
                main_disc_ids=discs,  # type: ignore[arg-type]
                roles=roles,
            )
        return PresetTeamSpec.user_wind_d8()


class UniversalCollectorPolicy:
    """Collects 56-dim (feat, head_idx) transitions with epsilon-exploration."""

    policy_id: str = "universal_collector"

    def __init__(self, base: DecisionPolicy, *, eps: float = 0.12, rng_seed: int = 1) -> None:
        self.base = base
        self.eps = eps
        self.rng = random.Random(rng_seed)
        self.episode_records: list[tuple[np.ndarray, int]] = []

    def reset_episode(self) -> None:
        self.episode_records = []

    def decide(self, ctx: DecisionContext) -> PolicyDecision:
        dec = self.base.decide(ctx)
        chosen = dec.chosen

        if self.eps > 0.0 and len(ctx.legal_actions) > 1 and self.rng.random() < self.eps:
            safe_actions = [a for a in ctx.legal_actions if a.type != ActionType.GIVE_UP_RUN]
            if len(dec.ranked) >= 2 and self.rng.random() < 0.70:
                alt = dec.ranked[1].action
                if alt.type != ActionType.GIVE_UP_RUN:
                    chosen = alt
            elif safe_actions:
                chosen = self.rng.choice(safe_actions)
            dec = PolicyDecision(chosen=chosen, ranked=dec.ranked, policy_id=dec.policy_id)

        if ctx.kind == DecisionKind.POTENTIAL_PICK:
            cards: tuple[PotentialCardView, ...] = ctx.menu
            if cards and not any(c.is_special for c in cards):
                is_main_bound = ctx.state.shop_ordinal > 0 and all(c.role_slot == 0 for c in cards)
                self.episode_records.append((encode_public_state_v5(ctx.state), 2 if is_main_bound else 1))
                if chosen.type == ActionType.PICK_POTENTIAL and chosen.slot_index is not None:
                    slot = min(max(0, chosen.slot_index), len(cards) - 1)
                    after_st = simulate_pick_afterstate(ctx.state, cards[slot])
                    self.episode_records.append((encode_public_state_v5(after_st), 0))

        elif ctx.kind == DecisionKind.ENHANCER_PICK:
            cards_e: tuple[PotentialCardView, ...] = ctx.menu
            if cards_e and chosen.slot_index is not None:
                slot = min(max(0, chosen.slot_index), len(cards_e) - 1)
                after_st = simulate_pick_afterstate(ctx.state, cards_e[slot])
                self.episode_records.append((encode_public_state_v5(after_st), 0))

        elif ctx.kind == DecisionKind.SHOP_SHELF:
            goods: tuple[ShopGoodView, ...] = ctx.menu
            if chosen.type == ActionType.BUY_GOOD and chosen.slot_index is not None:
                g = goods[chosen.slot_index]
                if g.note_id is not None:
                    after_st = simulate_note_buy_afterstate(ctx.state, g)
                    self.episode_records.append((encode_public_state_v5(after_st), 0))

        return dec


class UniversalValueNetTorch(nn.Module):
    def __init__(self, in_dim: int = FEATURE_DIM_V5, h1: int = 192, h2: int = 96) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, 3)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(self.act(self.fc2(self.act(self.fc1(x)))))


def collect_dr_dataset(
    catalog: GameCatalog,
    dr: DomainRandomizer,
    policies_with_eps: list[tuple[DecisionPolicy, float, int]],
    *,
    start_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feats: list[np.ndarray] = []
    heads: list[int] = []
    targets: list[float] = []
    seed = start_seed
    dr_rng = random.Random(start_seed + 99991)

    for base_pol, eps, count in policies_with_eps:
        collector = UniversalCollectorPolicy(base_pol, eps=eps, rng_seed=seed + 777)
        for i in range(count):
            spec = dr.sample_team(dr_rng)
            sim = WorldSimulator(catalog, preset_spec=spec)
            collector.reset_episode()
            ep = sim.run_episode(collector, seed=seed)
            seed += 1
            if ep.gave_up or not collector.episode_records:
                continue
            ret = universal_terminal_utility(ep)
            for f_vec, h_idx in collector.episode_records:
                feats.append(f_vec)
                heads.append(h_idx)
                targets.append(ret)
            if (i + 1) % 600 == 0:
                print(f"    collected {i + 1}/{count} eps (eps={eps:.2f}, total_samples={len(feats):,})", flush=True)

    return (
        np.asarray(feats, dtype=np.float32),
        np.asarray(heads, dtype=np.int64),
        np.asarray(targets, dtype=np.float32),
    )


def fit_and_export_universal(
    x: np.ndarray,
    heads: np.ndarray,
    y: np.ndarray,
    out_path: Path,
    *,
    epochs: int = 40,
    batch_size: int = 2048,
    lr: float = 1.5e-3,
) -> dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[UniversalValueNet] Training on {device} | samples={len(x):,} | feat_dim={x.shape[1]}", flush=True)

    n = len(x)
    perm = np.random.default_rng(20261228).permutation(n)
    x, heads, y = x[perm], heads[perm], y[perm]
    split = int(0.90 * n)

    x_tr, h_tr, y_tr = x[:split], heads[:split], y[:split]
    x_va, h_va, y_va = x[split:], heads[split:], y[split:]

    x_mean = x_tr.mean(axis=0)
    x_std = np.maximum(x_tr.std(axis=0), 1e-4)
    y_mean = np.array([y_tr.mean()] * 3, dtype=np.float32)
    y_std = np.array([max(float(y_tr.std()), 1e-3)] * 3, dtype=np.float32)

    x_tr_t = torch.from_numpy((x_tr - x_mean) / x_std).to(device)
    h_tr_t = torch.from_numpy(h_tr).to(device)
    y_tr_t = torch.from_numpy((y_tr - y_mean[0]) / y_std[0]).to(device)

    x_va_t = torch.from_numpy((x_va - x_mean) / x_std).to(device)
    h_va_t = torch.from_numpy(h_va).to(device)
    y_va_t = torch.from_numpy((y_va - y_mean[0]) / y_std[0]).to(device)

    torch.manual_seed(2026)
    model = UniversalValueNetTorch(in_dim=x.shape[1], h1=192, h2=96).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.SmoothL1Loss(beta=0.5)

    best_val_loss = float("inf")
    best_r2 = 0.0
    best_state: dict[str, np.ndarray] | None = None
    n_tr = len(x_tr_t)

    for ep in range(1, epochs + 1):
        model.train()
        idx_perm = torch.randperm(n_tr, device=device)
        tr_loss = 0.0
        batches = 0
        for s in range(0, n_tr, batch_size):
            bi = idx_perm[s : s + batch_size]
            pred_all = model(x_tr_t[bi])
            pred = pred_all.gather(1, h_tr_t[bi].unsqueeze(1)).squeeze(1)
            loss = loss_fn(pred, y_tr_t[bi])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += float(loss.item())
            batches += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            va_pred_all = model(x_va_t)
            va_pred = va_pred_all.gather(1, h_va_t.unsqueeze(1)).squeeze(1)
            va_loss = float(loss_fn(va_pred, y_va_t).item())
            va_mse = float(torch.mean((va_pred - y_va_t) ** 2).item())
            val_r2 = 1.0 - va_mse / max(float(torch.var(y_va_t).item()), 1e-6)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_r2 = val_r2
            best_state = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}

        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(
                f"  epoch {ep:2d}/{epochs} | train_huber={tr_loss / max(1, batches):.4f} "
                f"| val_huber={va_loss:.4f} | val_R2={val_r2:.4f}",
                flush=True,
            )

    assert best_state is not None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        w1=best_state["fc1.weight"].astype(np.float32),
        b1=best_state["fc1.bias"].astype(np.float32),
        w2=best_state["fc2.weight"].astype(np.float32),
        b2=best_state["fc2.bias"].astype(np.float32),
        w3=best_state["fc3.weight"].astype(np.float32),
        b3=best_state["fc3.bias"].astype(np.float32),
        x_mean=x_mean.astype(np.float32),
        x_std=x_std.astype(np.float32),
        y_mean=y_mean.astype(np.float32),
        y_std=y_std.astype(np.float32),
        feature_version=np.array([5], dtype=np.int32),
    )
    print(f"[UniversalValueNet] Exported weights to {out_path} ({out_path.stat().st_size:,} bytes, best_R2={best_r2:.4f})", flush=True)
    return {"best_val_huber": best_val_loss, "best_val_r2": best_r2, "samples": float(n)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train v5-universal Domain-Randomized POMDP ValueNet on RTX 3060")
    parser.add_argument("--round1-episodes", type=int, default=4800)
    parser.add_argument("--round2-episodes", type=int, default=3600)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/models/awei_valuenet_v5_universal.npz"),
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    cat = GameCatalog()
    dr = DomainRandomizer(cat)
    out_path = args.out.resolve()

    n1 = args.round1_episodes
    print(f"[Round 1] Generating {n1} domain-randomized trajectories (mixed discs, holdout teams excluded)...", flush=True)
    x1, h1, y1 = collect_dr_dataset(
        cat,
        dr,
        [
            (AweiFormulaPolicy(enable_877_block=True), 0.0, n1 // 3),
            (AweiFormulaPolicy(enable_877_block=True), 0.14, n1 // 3),
            (AweiFormulaPolicy(enable_877_block=True), 0.22, n1 - 2 * (n1 // 3)),
        ],
        start_seed=30000,
    )
    fit_and_export_universal(x1, h1, y1, out_path, epochs=args.epochs)

    n2 = args.round2_episodes
    if n2 > 0:
        print(f"[Round 2] Policy Iteration: generating {n2} on-policy domain-randomized trajectories...", flush=True)
        vnet_r1 = ValueNetPolicy(out_path, blend_alpha=0.45)
        x2, h2, y2 = collect_dr_dataset(
            cat,
            dr,
            [
                (vnet_r1, 0.0, n2 // 2),
                (vnet_r1, 0.10, n2 - n2 // 2),
            ],
            start_seed=60000,
        )
        x_all = np.concatenate([x1, x2], axis=0)
        h_all = np.concatenate([h1, h2], axis=0)
        y_all = np.concatenate([y1, y2], axis=0)
        fit_and_export_universal(x_all, h_all, y_all, out_path, epochs=args.epochs + 5)

    # Select optimal blend_alpha strictly on SEEN validation teams (Wind, Earth, Water) on disjoint seeds 10000..10199
    # Holdout teams (1_光, 5_火, 6_暗, fire_dual_carry) and test seeds (2026..2525) remain 100% untouched!
    val_specs = (PresetTeamSpec.user_wind_d8(), PresetTeamSpec.user_earth_d8(), PresetTeamSpec.user_water_d8())
    best_alpha = 0.40
    best_val_obj = -1e9
    print("\n[Validation] Sweeping blend_alpha on seen teams (Wind/Earth/Water, 150 eps each, seeds 10000..10149)...", flush=True)
    for alpha in (0.20, 0.25, 0.35, 0.45):
        cand = ValueNetPolicy(out_path, blend_alpha=alpha, policy_id=f"v5_a{alpha}")
        tot_obj = 0.0
        parts: list[str] = []
        for sp in val_specs:
            sim = WorldSimulator(cat, preset_spec=sp)
            eps = [sim.run_episode(cand, seed=10000 + i) for i in range(150)]
            u_avg = sum(universal_terminal_utility(e) for e in eps) / len(eps)
            ao = sum(1 for e in eps if e.all_cores_opened) / len(eps) * 100.0
            r9 = sum(1 for e in eps if e.final_build_score >= 9000) / len(eps) * 100.0
            tot_obj += u_avg
            parts.append(f"{sp.name[:10]}(u={u_avg:.2f},ao={ao:.1f}%,r9={r9:.1f}%)")
        avg_obj = tot_obj / len(val_specs)
        print(f"  alpha={alpha:.2f} | avg_u={avg_obj:.3f} | " + " | ".join(parts), flush=True)
        if avg_obj > best_val_obj:
            best_val_obj = avg_obj
            best_alpha = alpha

    with np.load(out_path) as raw_existing:
        existing = {k: raw_existing[k] for k in raw_existing.files}
    existing["best_alpha"] = np.array([best_alpha], dtype=np.float32)
    np.savez_compressed(out_path, **existing)
    print(
        f"\n[UniversalValueNet] Done! best_alpha={best_alpha:.2f} saved to {out_path} "
        f"(total elapsed {time.perf_counter() - t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
