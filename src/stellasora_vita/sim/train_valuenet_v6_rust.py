"""Ultra-Fast Rust + RTX 3060 Trainer for ValueNet v6 (64-dim, 256->128 SiLU MLP, 3.5M+ samples).

Uses `stellasora_fast.collect_v6_dataset` to collect ~3.7M domain-randomized transitions under the
v4.0 Pareto policy (Round 1) + DAgger iterative policy improvement (Round 2) in seconds, while
strictly excluding all 4 zero-shot holdout topologies (`1_光`, `5_火`, `6_暗`, `fire_dual_carry`).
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


class ValueNetV6Torch(nn.Module):
    def __init__(self, in_dim: int = FEATURE_DIM_V5, h1: int = 256, h2: int = 128) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, 3)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(self.act(self.fc2(self.act(self.fc1(x)))))


def _collect_rust_chunk(
    catalog: GameCatalog,
    dr: DomainRandomizer,
    *,
    num_teams: int,
    eps_splits: list[tuple[float, int]],
    start_seed: int,
    vn_dict: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dr_rng = random.Random(start_seed + 99991)
    cfgs = [compile_rust_sim_config(catalog, dr.sample_team(dr_rng)) for _ in range(num_teams)]

    xs: list[np.ndarray] = []
    hs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    seed = start_seed

    for eps_val, eps_per_team in eps_splits:
        seeds_per_cfg: list[list[int]] = []
        for _ in range(num_teams):
            seeds_per_cfg.append(list(range(seed, seed + eps_per_team)))
            seed += eps_per_team
        t0 = time.perf_counter()
        fb, hb, tb = sf.collect_v6_dataset(cfgs, seeds_per_cfg, float(eps_val), vn_dict, None)
        dt = time.perf_counter() - t0
        x = np.frombuffer(fb, dtype=np.float32).reshape(-1, FEATURE_DIM_V5).copy()
        h = np.frombuffer(hb, dtype=np.uint8).astype(np.int64)
        y = np.frombuffer(tb, dtype=np.float32).copy()
        print(
            f"  [RustCollect] eps={eps_val:.2f} | {num_teams} teams x {eps_per_team} = {num_teams * eps_per_team:,} eps "
            f"-> {len(x):,} samples in {dt:.2f}s ({(num_teams * eps_per_team) / max(dt, 1e-4):,.0f} eps/s)",
            flush=True,
        )
        xs.append(x)
        hs.append(h)
        ys.append(y)

    return np.concatenate(xs, axis=0), np.concatenate(hs, axis=0), np.concatenate(ys, axis=0)


def fit_and_export_v6(
    x: np.ndarray,
    heads: np.ndarray,
    y: np.ndarray,
    out_path: Path,
    *,
    h1: int = 256,
    h2: int = 128,
    epochs: int = 40,
    batch_size: int = 4096,
    lr: float = 1.5e-3,
    best_alpha: float = 0.25,
) -> dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = len(x)
    print(f"[ValueNetV6] Training on {device} | samples={n:,} | arch={x.shape[1]}->{h1}->{h2}->3", flush=True)

    rng = np.random.default_rng(20261229)
    perm = rng.permutation(n)
    split = int(0.92 * n)
    tr_idx, va_idx = perm[:split], perm[split:]

    x_mean = x[tr_idx].mean(axis=0).astype(np.float32)
    x_std = np.maximum(x[tr_idx].std(axis=0), 1e-4).astype(np.float32)
    y_mean_s = float(y[tr_idx].mean())
    y_std_s = max(float(y[tr_idx].std()), 1e-3)
    y_mean = np.array([y_mean_s] * 3, dtype=np.float32)
    y_std = np.array([y_std_s] * 3, dtype=np.float32)

    # Normalize in-place-friendly chunks to keep VRAM usage low on RTX 3060 (12GB)
    x_tr_t = torch.from_numpy((x[tr_idx] - x_mean) / x_std).to(device)
    h_tr_t = torch.from_numpy(heads[tr_idx]).to(device)
    y_tr_t = torch.from_numpy((y[tr_idx] - y_mean_s) / y_std_s).to(device)

    x_va_t = torch.from_numpy((x[va_idx] - x_mean) / x_std).to(device)
    h_va_t = torch.from_numpy(heads[va_idx]).to(device)
    y_va_t = torch.from_numpy((y[va_idx] - y_mean_s) / y_std_s).to(device)

    torch.manual_seed(20261229)
    model = ValueNetV6Torch(in_dim=x.shape[1], h1=h1, h2=h2).to(device)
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
            va_preds = []
            for s in range(0, len(x_va_t), 32768):
                pa = model(x_va_t[s : s + 32768])
                va_preds.append(pa.gather(1, h_va_t[s : s + 32768].unsqueeze(1)).squeeze(1))
            va_pred = torch.cat(va_preds, dim=0)
            va_loss = float(loss_fn(va_pred, y_va_t).item())
            va_mse = float(torch.mean((va_pred - y_va_t) ** 2).item())
            val_r2 = 1.0 - va_mse / max(float(torch.var(y_va_t).item()), 1e-6)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_r2 = val_r2
            best_state = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}

        if ep == 1 or ep % 5 == 0 or ep == epochs:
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
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
        feature_version=np.array([5], dtype=np.int32),
        best_alpha=np.array([best_alpha], dtype=np.float32),
    )
    print(f"[ValueNetV6] Exported to {out_path} ({out_path.stat().st_size:,} bytes, best_R2={best_r2:.4f})", flush=True)
    return {"best_val_huber": best_val_loss, "best_val_r2": best_r2, "samples": float(n)}


def sweep_alpha_rust(catalog: GameCatalog, npz_path: Path, episodes: int = 500) -> float:
    """Sweep blend_alpha on 4 SEEN teams (never holdout!) in Rust to pick optimal alpha."""
    seen_specs = [
        PresetTeamSpec.user_wind_d8(),
        PresetTeamSpec.user_earth_d8(),
        PresetTeamSpec.user_water_d8(),
        PresetTeamSpec.archetype_heavy_mech(),
    ]
    cfgs = [compile_rust_sim_config(catalog, s) for s in seen_specs]
    seeds = list(range(90000, 90000 + episodes))

    print(f"\n[AlphaSweep] Sweeping blend_alpha on 4 SEEN teams x {episodes} eps in Rust...", flush=True)
    base_u = []
    base_sc = []
    for cfg in cfgs:
        res = sf.run_batch_episodes(cfg, seeds, None, 0, 0, None)
        base_u.append(statistics.fmean(r[8] for r in res))
        base_sc.append(statistics.fmean(r[0] for r in res))
    print(f"  alpha=0.00 (white-box) | MeanUtil={statistics.fmean(base_u):+.3f} | MeanScore={statistics.fmean(base_sc):.1f}", flush=True)

    best_alpha = 0.25
    best_u = -1e9
    for alpha in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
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
            f"  alpha={alpha:.2f}             | MeanUtil={mu:+.3f} | MeanScore={statistics.fmean(scs):.1f} "
            f"| R9000={100.0 * statistics.fmean(r9s):.1f}% | AllOpen={100.0 * statistics.fmean(aos):.1f}%",
            flush=True,
        )
        if mu > best_u:
            best_u = mu
            best_alpha = alpha

    # Rewrite best_alpha into npz
    with np.load(npz_path) as d:
        payload = {k: d[k] for k in d.files}
    payload["best_alpha"] = np.array([best_alpha], dtype=np.float32)
    np.savez_compressed(npz_path, **payload)
    print(f"[AlphaSweep] Selected best_alpha={best_alpha:.2f} (saved into {npz_path})", flush=True)
    return best_alpha


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ValueNet v6 via Rust fast collector + RTX 3060")
    parser.add_argument("--out", type=Path, default=Path("data/models/awei_valuenet_v6_universal.npz"))
    parser.add_argument("--r1-teams", type=int, default=150)
    parser.add_argument("--r2-teams", type=int, default=150)
    parser.add_argument("--epochs-r1", type=int, default=30)
    parser.add_argument("--epochs-r2", type=int, default=45)
    args = parser.parse_args()

    t0 = time.perf_counter()
    cat = GameCatalog()
    dr = DomainRandomizer(cat)
    out_path = args.out.resolve()

    print("=== Round 1: Rust v4.0 Pareto White-Box Collection (27,000 eps, ~2.2M samples) ===", flush=True)
    x1, h1, y1 = _collect_rust_chunk(
        cat,
        dr,
        num_teams=args.r1_teams,
        eps_splits=[(0.0, 72), (0.10, 63), (0.20, 45)],
        start_seed=100000,
        vn_dict=None,
    )
    fit_and_export_v6(x1, h1, y1, out_path, epochs=args.epochs_r1, best_alpha=0.25)

    print("\n=== Round 2: Rust DAgger Collection under ValueNet v6_r1 (18,000 eps, ~1.5M samples) ===", flush=True)
    vn_r1 = load_rust_valuenet_dict(out_path, alpha_override=0.25)
    x2, h2, y2 = _collect_rust_chunk(
        cat,
        dr,
        num_teams=args.r2_teams,
        eps_splits=[(0.0, 60), (0.08, 36), (0.16, 24)],
        start_seed=500000,
        vn_dict=vn_r1,
    )

    x_all = np.concatenate([x1, x2], axis=0)
    h_all = np.concatenate([h1, h2], axis=0)
    y_all = np.concatenate([y1, y2], axis=0)
    del x1, h1, y1, x2, h2, y2

    print(f"\n=== Final Training: ValueNet v6 (256->128) on {len(x_all):,} combined samples ===", flush=True)
    fit_and_export_v6(x_all, h_all, y_all, out_path, epochs=args.epochs_r2, best_alpha=0.25)

    sweep_alpha_rust(cat, out_path, episodes=500)
    print(f"\n[DONE] Total elapsed: {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
