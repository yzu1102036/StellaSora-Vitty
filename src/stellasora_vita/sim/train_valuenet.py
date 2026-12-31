"""RTX 3060 (PyTorch CUDA) Offline POMDP Value Network Trainer (2-Round Policy Iteration).

Trains the 3-head SiLU MLP ``[V_afterstate, V_predraw_party, V_predraw_main]`` on exact
calibrated D8 POMDP rollouts using ONLY public state + Bayesian posteriors, then exports
pure-NumPy weights to ``data/models/awei_valuenet_v1.npz``.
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
    FEATURE_DIM,
    ValueNetPolicy,
    default_valuenet_path,
    encode_public_state,
    simulate_note_buy_afterstate,
    simulate_pick_afterstate,
)
from stellasora_vita.sim.benchmark import run_crn_benchmark
from stellasora_vita.sim.world_model import EpisodeSummary, WorldSimulator


def terminal_graduation_utility(ep: EpisodeSummary) -> float:
    """Smooth + milestone terminal objective aligned with non-edit 78+/80+ Rainbow graduation."""
    # Scale around ~0..30 so gradients and deltas match AweiFormulaPolicy (~1.35 per effective grab)
    u_grab = (float(ep.native_effective_grabs) - 55.0) * 1.35
    u_open = 6.5 if ep.all_cores_opened else -2.2 * float(ep.unopened_lv6_count) - 1.8 * float(ep.unopened_lv1_count)
    if ep.final_build_score >= 9000:
        u_rainbow = 4.5 + min(1.5, (float(ep.final_build_score) - 9000.0) / 2000.0)
    else:
        u_rainbow = max(-6.0, (float(ep.final_build_score) - 9000.0) / 350.0)

    u_grad = 0.0
    if ep.final_build_score >= 9000 and ep.all_cores_opened:
        if ep.native_effective_grabs >= 78:
            u_grad += 4.0
        if ep.native_effective_grabs >= 80:
            u_grad += 4.0
        if ep.total_raw_grabs >= 80:
            u_grad += 3.5
    return u_grab + u_open + u_rainbow + u_grad


class TrajectoryCollectorPolicy:
    """Wraps a base policy with epsilon-exploration and records (feat, head_idx) transitions."""

    policy_id: str = "collector"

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

        # Epsilon exploration over top-2/random legal actions (never randomly GIVE_UP_RUN!)
        if self.eps > 0.0 and len(ctx.legal_actions) > 1 and self.rng.random() < self.eps:
            safe_actions = [a for a in ctx.legal_actions if a.type != ActionType.GIVE_UP_RUN]
            if len(dec.ranked) >= 2 and self.rng.random() < 0.70:
                alt = dec.ranked[1].action
                if alt.type != ActionType.GIVE_UP_RUN:
                    chosen = alt
            elif safe_actions:
                chosen = self.rng.choice(safe_actions)
            dec = PolicyDecision(chosen=chosen, ranked=dec.ranked, policy_id=dec.policy_id)

        # Record pre-draw states (Head 1 = party predraw, Head 2 = main-only predraw)
        if ctx.kind == DecisionKind.POTENTIAL_PICK:
            cards: tuple[PotentialCardView, ...] = ctx.menu
            if cards and not any(c.is_special for c in cards):
                is_main_bound = (
                    ctx.state.shop_ordinal > 0
                    and all(c.role_slot == 0 for c in cards)
                )
                pre_feat = encode_public_state(ctx.state)
                self.episode_records.append((pre_feat, 2 if is_main_bound else 1))

                if chosen.type == ActionType.PICK_POTENTIAL and chosen.slot_index is not None:
                    slot = min(max(0, chosen.slot_index), len(cards) - 1)
                    after_st = simulate_pick_afterstate(ctx.state, cards[slot])
                    self.episode_records.append((encode_public_state(after_st), 0))

        elif ctx.kind == DecisionKind.ENHANCER_PICK:
            cards_e: tuple[PotentialCardView, ...] = ctx.menu
            if cards_e and chosen.slot_index is not None:
                slot = min(max(0, chosen.slot_index), len(cards_e) - 1)
                after_st = simulate_pick_afterstate(ctx.state, cards_e[slot])
                self.episode_records.append((encode_public_state(after_st), 0))

        elif ctx.kind == DecisionKind.SHOP_SHELF:
            goods: tuple[ShopGoodView, ...] = ctx.menu
            if chosen.type == ActionType.BUY_GOOD and chosen.slot_index is not None:
                g = goods[chosen.slot_index]
                if g.note_id is not None:
                    after_st = simulate_note_buy_afterstate(ctx.state, g)
                    self.episode_records.append((encode_public_state(after_st), 0))
            elif chosen.type == ActionType.EXIT_SUBMENU:
                self.episode_records.append((encode_public_state(ctx.state), 0))

        return dec


class TorchValueMLP(nn.Module):
    def __init__(self, in_dim: int = FEATURE_DIM, hidden: int = 128) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, 3)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(self.act(self.fc2(self.act(self.fc1(x)))))


def collect_dataset(
    sim: WorldSimulator,
    policies_with_eps: list[tuple[DecisionPolicy, float, int]],
    *,
    start_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feats_list: list[np.ndarray] = []
    heads_list: list[int] = []
    targets_list: list[float] = []

    seed_cursor = start_seed
    for base_pol, eps, n_eps in policies_with_eps:
        collector = TrajectoryCollectorPolicy(base_pol, eps=eps, rng_seed=seed_cursor + 7)
        for _ in range(n_eps):
            collector.reset_episode()
            ep = sim.run_episode(collector, seed=seed_cursor)
            seed_cursor += 1
            if ep.gave_up:
                continue
            g_ret = terminal_graduation_utility(ep)
            for feat, h_idx in collector.episode_records:
                feats_list.append(feat)
                heads_list.append(h_idx)
                targets_list.append(g_ret)

    x_arr = np.stack(feats_list, axis=0).astype(np.float32)
    h_arr = np.array(heads_list, dtype=np.int64)
    y_arr = np.array(targets_list, dtype=np.float32)
    return x_arr, h_arr, y_arr


def fit_and_export_valuenet(
    x_arr: np.ndarray,
    h_arr: np.ndarray,
    y_arr: np.ndarray,
    out_path: Path,
    *,
    epochs: int = 35,
    batch_size: int = 2048,
    lr: float = 2.5e-3,
) -> dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"[ValueNet] Training on device={device} ({dev_name}) | samples={len(x_arr):,}")

    # Train/val split (90/10)
    n = len(x_arr)
    perm = np.random.default_rng(2026).permutation(n)
    split = int(n * 0.90)
    tr_idx, va_idx = perm[:split], perm[split:]

    x_mean = x_arr[tr_idx].mean(axis=0)
    x_std = np.maximum(x_arr[tr_idx].std(axis=0), 1e-4)
    y_mean = np.array([y_arr[tr_idx].mean()], dtype=np.float32).repeat(3)
    y_std = np.array([max(float(y_arr[tr_idx].std()), 1e-4)], dtype=np.float32).repeat(3)

    for head_i in (0, 1, 2):
        mask_h = h_arr[tr_idx] == head_i
        if mask_h.sum() >= 50:
            y_mean[head_i] = y_arr[tr_idx][mask_h].mean()
            y_std[head_i] = max(float(y_arr[tr_idx][mask_h].std()), 1e-4)

    xn_tr = torch.from_numpy(((x_arr[tr_idx] - x_mean) / x_std).astype(np.float32)).to(device)
    hn_tr = torch.from_numpy(h_arr[tr_idx]).to(device)
    yn_tr = torch.from_numpy(((y_arr[tr_idx] - y_mean[h_arr[tr_idx]]) / y_std[h_arr[tr_idx]]).astype(np.float32)).to(device)

    xn_va = torch.from_numpy(((x_arr[va_idx] - x_mean) / x_std).astype(np.float32)).to(device)
    hn_va = torch.from_numpy(h_arr[va_idx]).to(device)
    yn_va = torch.from_numpy(((y_arr[va_idx] - y_mean[h_arr[va_idx]]) / y_std[h_arr[va_idx]]).astype(np.float32)).to(device)

    model = TorchValueMLP(FEATURE_DIM, hidden=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    loss_fn = nn.HuberLoss(delta=1.25)

    best_val_loss = 1e9
    best_state = None
    n_tr = len(xn_tr)

    for ep in range(1, epochs + 1):
        model.train()
        shuf = torch.randperm(n_tr, device=device)
        tr_loss_sum = 0.0
        steps = 0
        for start in range(0, n_tr, batch_size):
            idx = shuf[start : start + batch_size]
            preds_all = model(xn_tr[idx])
            pred_h = preds_all.gather(1, hn_tr[idx].unsqueeze(1)).squeeze(1)
            loss = loss_fn(pred_h, yn_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss_sum += float(loss.item())
            steps += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            va_preds = model(xn_va).gather(1, hn_va.unsqueeze(1)).squeeze(1)
            va_loss = float(loss_fn(va_preds, yn_va).item())
            # Explained variance / R2 on validation
            ss_res = float(((va_preds - yn_va) ** 2).mean().item())
            ss_tot = float(((yn_va - yn_va.mean()) ** 2).mean().item())
            val_r2 = 1.0 - ss_res / max(1e-6, ss_tot)
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
        if ep in (1, 10, 20, epochs):
            print(
                f"  epoch {ep:2d}/{epochs} | train_huber={tr_loss_sum / max(1, steps):.4f} "
                f"| val_huber={va_loss:.4f} | val_R2={val_r2:.4f}"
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
    )
    print(f"[ValueNet] Exported weights to {out_path} ({out_path.stat().st_size:,} bytes)")
    return {"best_val_huber": best_val_loss, "samples": float(n)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RTX 3060 POMDP Value Network for StellaSora-Vita")
    parser.add_argument("--round1-episodes", type=int, default=3200, help="Teacher + exploratory episodes in Round 1")
    parser.add_argument("--round2-episodes", type=int, default=2400, help="Policy-iteration episodes in Round 2")
    parser.add_argument("--eval-episodes", type=int, default=1000, help="Held-out CRN benchmark episodes (seed=2026..)")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--out", type=Path, default=None, help="Output .npz path (default: awei_valuenet_v1.npz)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cat = GameCatalog()
    sim = WorldSimulator(cat)
    out_path = args.out.resolve() if args.out is not None else default_valuenet_path()

    # Strictly disjoint training seeds (seed >= 20000) so held-out CRN seeds 2026..3025 are 100% unseen!
    n1 = args.round1_episodes
    print(f"[Round 1] Generating {n1} POMDP trajectories (Teacher Awei 877 + exploratory mixture)...")
    x1, h1, y1 = collect_dataset(
        sim,
        [
            (AweiFormulaPolicy(enable_877_block=True), 0.0, n1 // 3),
            (AweiFormulaPolicy(enable_877_block=True), 0.16, n1 // 3),
            (AweiFormulaPolicy(enable_877_block=False), 0.24, n1 - 2 * (n1 // 3)),
        ],
        start_seed=20000,
    )
    fit_and_export_valuenet(x1, h1, y1, out_path, epochs=args.epochs)

    n2 = args.round2_episodes
    if n2 > 0:
        print(f"[Round 2] Policy Iteration: generating {n2} on-policy ValueNet trajectories...")
        vnet_r1 = ValueNetPolicy(out_path, blend_alpha=0.50)
        x2, h2, y2 = collect_dataset(
            sim,
            [
                (vnet_r1, 0.0, n2 // 2),
                (vnet_r1, 0.12, n2 - n2 // 2),
            ],
            start_seed=50000,
        )
        x_all = np.concatenate([x1, x2], axis=0)
        h_all = np.concatenate([h1, h2], axis=0)
        y_all = np.concatenate([y1, y2], axis=0)
        fit_and_export_valuenet(x_all, h_all, y_all, out_path, epochs=args.epochs + 5)

    # Select optimal blend_alpha on a validation seed range (10000..10299), STILL disjoint from test 2026..3025!
    best_alpha = 0.45
    best_val_obj = -1e9
    for alpha in (0.25, 0.35, 0.45, 0.55, 0.65):
        cand = ValueNetPolicy(out_path, blend_alpha=alpha, policy_id=f"vnet_a{alpha}")
        rep = run_crn_benchmark(WorldSimulator(cat), cand, num_episodes=300, base_seed=10000)
        score_obj = (
            rep.mean_native_grabs
            + 6.0 * rep.all_cores_opened_rate
            + 5.0 * rep.rainbow_9000_rate
            + 12.0 * rep.grad_78_native_rainbow_rate
            + 10.0 * rep.grad_80_raw_rainbow_rate
        )
        print(
            f"  [Val alpha={alpha:.2f}] native={rep.mean_native_grabs:.2f} | all_open={rep.all_cores_opened_rate:.2%} "
            f"| rainbow={rep.rainbow_9000_rate:.2%} | grad78_nat={rep.grad_78_native_rainbow_rate:.2%} "
            f"| grad80_raw={rep.grad_80_raw_rainbow_rate:.2%} | obj={score_obj:.3f}"
        )
        if score_obj > best_val_obj:
            best_val_obj = score_obj
            best_alpha = alpha

    # Persist recommended alpha inside the .npz archive as well
    existing = dict(np.load(out_path))
    existing["best_alpha"] = np.array([best_alpha], dtype=np.float32)
    np.savez_compressed(out_path, **existing)
    print(f"[ValueNet] Selected optimal blend_alpha={best_alpha:.2f} (total time {time.perf_counter() - t0:.1f}s)")

    # Final held-out 1,000-episode CRN evaluation (seeds 2026..3025)
    print(f"\n=== Held-Out {args.eval_episodes}-Episode CRN Benchmark (seeds 2026..{2026 + args.eval_episodes - 1}) ===")
    from stellasora_vita.policy.analytical_ev import AnalyticalEVPolicy
    from stellasora_vita.policy.official_vita import OfficialVitaBaselinePolicy

    eval_policies: list[DecisionPolicy] = [
        OfficialVitaBaselinePolicy(),
        AnalyticalEVPolicy(),
        AweiFormulaPolicy(enable_877_block=False),
        AweiFormulaPolicy(enable_877_block=True),
    ]
    v1_path = default_valuenet_path()
    if out_path != v1_path and v1_path.is_file():
        eval_policies.append(ValueNetPolicy(v1_path, policy_id="valuenet_v1_frozen"))
    eval_policies.extend([
        ValueNetPolicy(out_path, blend_alpha=best_alpha, policy_id="valuenet_v2_new"),
        ValueNetPolicy(out_path, blend_alpha=best_alpha, god_roll_abort=True, policy_id="valuenet_v2_abort"),
    ])
    for pol in eval_policies:
        r = run_crn_benchmark(WorldSimulator(cat), pol, num_episodes=args.eval_episodes, base_seed=2026)
        print(
            f"{r.policy_id:20s} | comp={r.completed_episodes:4d}/{r.episodes} "
            f"| native={r.mean_native_grabs:5.2f}/{r.max_native_grabs} (p50={r.p50_native_grabs:.0f}, p90={r.p90_native_grabs:.0f}) "
            f"| raw={r.mean_total_raw_grabs:5.2f} | all_open={r.all_cores_opened_rate:6.2%} "
            f"| rainbow={r.rainbow_9000_rate:6.2%} | score={r.mean_build_score:7.1f} "
            f"| grad78_nat={r.grad_78_native_rainbow_rate:6.2%} | grad80_nat={r.grad_80_native_rainbow_rate:6.2%} "
            f"| grad80_raw={r.grad_80_raw_rainbow_rate:6.2%}"
        )


if __name__ == "__main__":
    main()
