"""Multi-Objective Decomposed ValueNet v7 Trainer (Rust 4.4M DAgger + RTX 3060, Episode-Grouped Val).

Architecture: Shared 64 -> 256 (SiLU) -> 128 (SiLU) backbone with:
  - Primary 3 heads (`fc3`): [V_afterstate, V_predraw_party, V_predraw_main] (drop-in compatible with v6!)
  - Multi-Task Auxiliary 3 heads (`fc_aux`): [E(nat_ratio), logit P(AllOpen), logit P(R9000)]

Multi-task supervision forces the shared representation to disentangle Core Opening, Native Grab Ratio,
and 9000 Rainbow probability cleanly, while strict episode-grouped validation prevents trajectory leakage.
"""

from __future__ import annotations

import argparse
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import stellasora_fast as sf
from stellasora_vita.catalog import GameCatalog
from stellasora_vita.policy.value_net import FEATURE_DIM_V5
from stellasora_vita.sim.fast_bridge import compile_rust_sim_config, load_rust_valuenet_dict
from stellasora_vita.sim.train_universal_valuenet import DomainRandomizer
from stellasora_vita.sim.world_model import PresetTeamSpec


class MultiTaskValueNetV7Torch(nn.Module):
    def __init__(self, in_dim: int = FEATURE_DIM_V5, h1: int = 256, h2: int = 128) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, 3)      # [V_afterstate, V_predraw_party, V_predraw_main]
        self.fc_aux = nn.Linear(h2, 3)   # [E_nat_ratio, logit_all_open, logit_r9000]
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.act(self.fc2(self.act(self.fc1(x))))
        return self.fc3(h), self.fc_aux(h)


def _collect_v7_chunk(
    catalog: GameCatalog,
    dr: DomainRandomizer,
    *,
    num_teams: int,
    eps_splits: list[tuple[float, int]],
    start_seed: int,
    ep_id_offset: int = 0,
    vn_dict: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    dr_rng = random.Random(start_seed + 99991)
    cfgs = [compile_rust_sim_config(catalog, dr.sample_team(dr_rng)) for _ in range(num_teams)]

    xs, hs, ys, auxs, eids = [], [], [], [], []
    seed = start_seed
    cur_ep_off = ep_id_offset

    for eps_val, eps_per_team in eps_splits:
        seeds_per_cfg: list[list[int]] = []
        for _ in range(num_teams):
            seeds_per_cfg.append(list(range(seed, seed + eps_per_team)))
            seed += eps_per_team
        t0 = time.perf_counter()
        fb, hb, tb, ab, eb = sf.collect_v7_dataset(cfgs, seeds_per_cfg, float(eps_val), vn_dict, None)
        dt = time.perf_counter() - t0
        x = np.frombuffer(fb, dtype="<f4").reshape(-1, FEATURE_DIM_V5).copy()
        h = np.frombuffer(hb, dtype=np.uint8).astype(np.int64)
        y = np.frombuffer(tb, dtype="<f4").copy()
        a = np.frombuffer(ab, dtype="<f4").reshape(-1, 3).copy()
        e = np.frombuffer(eb, dtype="<u4").astype(np.int64) + cur_ep_off
        cur_ep_off += num_teams * eps_per_team
        print(
            f"  [RustCollectV7] eps={eps_val:.2f} | {num_teams * eps_per_team:,} eps "
            f"-> {len(x):,} samples in {dt:.2f}s ({(num_teams * eps_per_team) / max(dt, 1e-4):,.0f} eps/s)",
            flush=True,
        )
        xs.append(x)
        hs.append(h)
        ys.append(y)
        auxs.append(a)
        eids.append(e)

    return (
        np.concatenate(xs, axis=0),
        np.concatenate(hs, axis=0),
        np.concatenate(ys, axis=0),
        np.concatenate(auxs, axis=0),
        np.concatenate(eids, axis=0),
        cur_ep_off,
    )


def fit_and_export_v7(
    x: np.ndarray,
    heads: np.ndarray,
    y: np.ndarray,
    aux: np.ndarray,
    ep_ids: np.ndarray,
    out_path: Path,
    *,
    h1: int = 256,
    h2: int = 128,
    epochs: int = 45,
    batch_size: int = 4096,
    lr: float = 1.5e-3,
    best_alpha: float = 0.30,
) -> dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = len(x)
    # Strict episode-grouped train/val split (zero transitions from same episode across train & val!)
    va_mask = (ep_ids % 12) == 0
    tr_idx = np.flatnonzero(~va_mask)
    va_idx = np.flatnonzero(va_mask)
    print(
        f"[ValueNetV7-MultiTask] Training on {device} | train={len(tr_idx):,} val={len(va_idx):,} (episode-grouped) "
        f"| arch={x.shape[1]}->{h1}->{h2}->(3+3)",
        flush=True,
    )

    x_mean = x[tr_idx].mean(axis=0).astype(np.float32)
    x_std = np.maximum(x[tr_idx].std(axis=0), 1e-4).astype(np.float32)
    y_mean_s = float(y[tr_idx].mean())
    y_std_s = max(float(y[tr_idx].std()), 1e-3)
    y_mean = np.array([y_mean_s] * 3, dtype=np.float32)
    y_std = np.array([y_std_s] * 3, dtype=np.float32)

    x_tr_t = torch.from_numpy((x[tr_idx] - x_mean) / x_std).to(device)
    h_tr_t = torch.from_numpy(heads[tr_idx]).to(device)
    y_tr_t = torch.from_numpy((y[tr_idx] - y_mean_s) / y_std_s).to(device)
    a_tr_t = torch.from_numpy(aux[tr_idx]).to(device)

    x_va_t = torch.from_numpy((x[va_idx] - x_mean) / x_std).to(device)
    h_va_t = torch.from_numpy(heads[va_idx]).to(device)
    y_va_t = torch.from_numpy((y[va_idx] - y_mean_s) / y_std_s).to(device)
    a_va_t = torch.from_numpy(aux[va_idx]).to(device)

    torch.manual_seed(20261229)
    model = MultiTaskValueNetV7Torch(in_dim=x.shape[1], h1=h1, h2=h2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    huber_main = nn.SmoothL1Loss(beta=0.5)
    huber_nat = nn.SmoothL1Loss(beta=0.05)
    bce_logits = nn.BCEWithLogitsLoss()

    best_val_main = float("inf")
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
            pred_v, pred_aux = model(x_tr_t[bi])
            v_sel = pred_v.gather(1, h_tr_t[bi].unsqueeze(1)).squeeze(1)
            l_main = huber_main(v_sel, y_tr_t[bi])
            l_nat = huber_nat(pred_aux[:, 0], a_tr_t[bi, 0])
            l_open = bce_logits(pred_aux[:, 1], a_tr_t[bi, 1])
            l_r9 = bce_logits(pred_aux[:, 2], a_tr_t[bi, 2])
            loss = l_main + 0.80 * l_nat + 0.12 * l_open + 0.12 * l_r9
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += float(l_main.item())
            batches += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            va_vs, va_auxs = [], []
            for s in range(0, len(x_va_t), 32768):
                pv, pa = model(x_va_t[s : s + 32768])
                va_vs.append(pv.gather(1, h_va_t[s : s + 32768].unsqueeze(1)).squeeze(1))
                va_auxs.append(pa)
            va_v = torch.cat(va_vs, dim=0)
            va_a = torch.cat(va_auxs, dim=0)
            va_main = float(huber_main(va_v, y_va_t).item())
            va_mse = float(torch.mean((va_v - y_va_t) ** 2).item())
            val_r2 = 1.0 - va_mse / max(float(torch.var(y_va_t).item()), 1e-6)
            acc_open = float(((va_a[:, 1] > 0.0) == (a_va_t[:, 1] > 0.5)).float().mean().item()) * 100.0
            acc_r9 = float(((va_a[:, 2] > 0.0) == (a_va_t[:, 2] > 0.5)).float().mean().item()) * 100.0

        if va_main < best_val_main:
            best_val_main = va_main
            best_r2 = val_r2
            best_state = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"  epoch {ep:2d}/{epochs} | tr_huber={tr_loss / max(1, batches):.4f} "
                f"| va_huber={va_main:.4f} | va_R2(ep-grp)={val_r2:.4f} | acc_Open={acc_open:.1f}% | acc_R9={acc_r9:.1f}%",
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
        w_aux=best_state["fc_aux.weight"].astype(np.float32),
        b_aux=best_state["fc_aux.bias"].astype(np.float32),
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
        feature_version=np.array([5], dtype=np.int32),
        best_alpha=np.array([best_alpha], dtype=np.float32),
    )
    print(f"[ValueNetV7] Exported to {out_path} ({out_path.stat().st_size:,} bytes, ep-grp R2={best_r2:.4f})", flush=True)
    return {"best_val_huber": best_val_main, "best_val_r2": best_r2, "samples": float(n)}


def sweep_alpha_v7(catalog: GameCatalog, npz_path: Path, episodes: int = 500) -> float:
    seen_specs = [
        PresetTeamSpec.user_wind_d8(),
        PresetTeamSpec.user_earth_d8(),
        PresetTeamSpec.user_water_d8(),
        PresetTeamSpec.archetype_heavy_mech(),
    ]
    cfgs = [compile_rust_sim_config(catalog, s) for s in seen_specs]
    seeds = list(range(90000, 90000 + episodes))

    print(f"\n[AlphaSweepV7] Sweeping blend_alpha on 4 SEEN teams x {episodes} eps in Rust...", flush=True)
    best_alpha = 0.30
    best_u = -1e9
    for alpha in (0.20, 0.25, 0.30, 0.35, 0.40):
        vn = load_rust_valuenet_dict(npz_path, alpha_override=alpha)
        us, scs, r9s, aos = [], [], [], []
        for cfg in cfgs:
            res = sf.run_batch_episodes(cfg, seeds, vn, 0, 0, None)
            us.append(statistics.fmean(r[8] for r in res))
            scs.append(statistics.fmean(r[0] for r in res))
            r9s.append(statistics.fmean(1.0 if r[0] >= 9000 else 0.0 for r in res))
            aos.append(statistics.fmean(1.0 if r[3] else 0.0 for r in res))
        mu = statistics.fmean(us)
        print(
            f"  alpha={alpha:.2f} | MeanUtil={mu:+.3f} | MeanScore={statistics.fmean(scs):.1f} "
            f"| R9000={100.0 * statistics.fmean(r9s):.1f}% | AllOpen={100.0 * statistics.fmean(aos):.1f}%",
            flush=True,
        )
        if mu > best_u:
            best_u = mu
            best_alpha = alpha

    with np.load(npz_path) as d:
        payload = {k: d[k] for k in d.files}
    payload["best_alpha"] = np.array([best_alpha], dtype=np.float32)
    np.savez_compressed(npz_path, **payload)
    print(f"[AlphaSweepV7] Selected best_alpha={best_alpha:.2f} (saved into {npz_path})", flush=True)
    return best_alpha


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Multi-Objective ValueNet v7 via Rust + RTX 3060")
    parser.add_argument("--out", type=Path, default=Path("data/models/awei_valuenet_v7_multitask.npz"))
    parser.add_argument("--r1-teams", type=int, default=150)
    parser.add_argument("--r2-teams", type=int, default=150)
    parser.add_argument("--epochs-r1", type=int, default=25)
    parser.add_argument("--epochs-r2", type=int, default=40)
    args = parser.parse_args()

    t0 = time.perf_counter()
    cat = GameCatalog()
    dr = DomainRandomizer(cat)
    out_path = args.out.resolve()

    print("=== Round 1: Rust v7 Policy (ev=0.085, fish12, rst180) Collection ===", flush=True)
    x1, h1, y1, a1, e1, ep_off = _collect_v7_chunk(
        cat,
        dr,
        num_teams=args.r1_teams,
        eps_splits=[(0.0, 72), (0.10, 63), (0.20, 45)],
        start_seed=200000,
        ep_id_offset=0,
        vn_dict=None,
    )
    fit_and_export_v7(x1, h1, y1, a1, e1, out_path, epochs=args.epochs_r1, best_alpha=0.30)

    print("\n=== Round 2: Rust DAgger Collection under Multi-Task ValueNet v7_r1 ===", flush=True)
    vn_r1 = load_rust_valuenet_dict(out_path, alpha_override=0.30)
    x2, h2, y2, a2, e2, _ = _collect_v7_chunk(
        cat,
        dr,
        num_teams=args.r2_teams,
        eps_splits=[(0.0, 60), (0.08, 36), (0.16, 24)],
        start_seed=600000,
        ep_id_offset=ep_off,
        vn_dict=vn_r1,
    )

    x_all = np.concatenate([x1, x2], axis=0)
    h_all = np.concatenate([h1, h2], axis=0)
    y_all = np.concatenate([y1, y2], axis=0)
    a_all = np.concatenate([a1, a2], axis=0)
    e_all = np.concatenate([e1, e2], axis=0)
    del x1, h1, y1, a1, e1, x2, h2, y2, a2, e2

    print(f"\n=== Final Training: Multi-Task ValueNet v7 on {len(x_all):,} samples ===", flush=True)
    fit_and_export_v7(x_all, h_all, y_all, a_all, e_all, out_path, epochs=args.epochs_r2, best_alpha=0.30)

    sweep_alpha_v7(cat, out_path, episodes=500)
    print(f"\n[DONE] Total elapsed: {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
