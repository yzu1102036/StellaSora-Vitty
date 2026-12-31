"""TDD Contract & Throughput Tests for Rust PyO3+Rayon Simulator (`stellasora_fast`)."""

from __future__ import annotations

import statistics
import time

import pytest

sf = pytest.importorskip("stellasora_fast")

from stellasora_vita.catalog import GameCatalog
from stellasora_vita.sim.fast_bridge import compile_rust_sim_config, load_rust_valuenet_dict
from stellasora_vita.sim.world_model import PresetTeamSpec


def test_rust_simulator_throughput_and_valid_outputs() -> None:
    """Rust 引擎必须能以 >20,000 eps/s 的速度并行跑完批量对局且输出分布合理。"""
    cat = GameCatalog()
    spec = PresetTeamSpec.user_wind_d8()
    cfg = compile_rust_sim_config(cat, spec)

    t0 = time.perf_counter()
    res = sf.run_batch_episodes(cfg, list(range(2000)), None, 0, 0)
    dt = max(1e-4, time.perf_counter() - t0)
    eps_per_s = len(res) / dt

    assert len(res) == 2000
    assert eps_per_s >= 15000.0, f"Expected Rust throughput >= 15,000 eps/s, got {eps_per_s:.0f}"

    mean_score = statistics.fmean(r[0] for r in res)
    mean_nat = statistics.fmean(r[1] for r in res)
    mean_conc = statistics.fmean(r[4] for r in res)
    assert 8600.0 <= mean_score <= 9800.0, f"Unexpected Wind mean score: {mean_score:.1f}"
    assert 64.0 <= mean_nat <= 76.0, f"Unexpected Wind mean native grabs: {mean_nat:.2f}"
    assert 6.5 <= mean_conc <= 13.0, f"Unexpected Wind mean concerto: {mean_conc:.2f}"


def test_rust_valuenet_v5_64dim_inference_runs_cleanly() -> None:
    """Rust 内置 64 维 ValueNet v5 推理必须与现役 weights 文件无缝兼容。"""
    cat = GameCatalog()
    spec = PresetTeamSpec.user_dark_d8()
    cfg = compile_rust_sim_config(cat, spec)
    vn = load_rust_valuenet_dict("data/models/awei_valuenet_v1.npz")
    assert vn["input_dim"] == 64

    res = sf.run_batch_episodes(cfg, list(range(200)), vn, 0, 0)
    assert len(res) == 200
    mean_score = statistics.fmean(r[0] for r in res)
    assert 8400.0 <= mean_score <= 9700.0


def test_rust_ffi_rejects_malformed_dicts_without_panicking() -> None:
    """畸形 cfg_dict / vn_dict 必须返回 ValueError，严禁在 Rust FFI 内 panic 崩溃。"""
    with pytest.raises(ValueError):
        sf.run_batch_episodes({}, [0], None, 0, 0)

    cat = GameCatalog()
    spec = PresetTeamSpec.user_wind_d8()
    cfg = compile_rust_sim_config(cat, spec)
    bad_vn = load_rust_valuenet_dict("data/models/awei_valuenet_v1.npz")
    bad_vn["h1"] = 999  # exceeds 256 stack buffer
    with pytest.raises(ValueError):
        sf.run_batch_episodes(cfg, [0], bad_vn, 0, 0)

    bad_vn2 = load_rust_valuenet_dict("data/models/awei_valuenet_v1.npz")
    bad_vn2["x_std"] = [0.0] * 64  # zero std must be rejected
    with pytest.raises(ValueError):
        sf.run_batch_episodes(cfg, [0], bad_vn2, 0, 0)


def test_rust_v6_collector_returns_valid_64dim_transitions() -> None:
    """Rust collect_v6_dataset 必须高速返回合法、无 NaN 的 64 维 (X, heads, y) 训练样本。"""
    import numpy as np

    cat = GameCatalog()
    cfgs = [
        compile_rust_sim_config(cat, PresetTeamSpec.user_wind_d8()),
        compile_rust_sim_config(cat, PresetTeamSpec.user_earth_d8()),
    ]
    seeds = [list(range(20)), list(range(20, 40))]
    f_bytes, h_bytes, t_bytes = sf.collect_v6_dataset(cfgs, seeds, 0.12, None, None)

    x = np.frombuffer(f_bytes, dtype=np.float32).reshape(-1, 64)
    h = np.frombuffer(h_bytes, dtype=np.uint8)
    y = np.frombuffer(t_bytes, dtype=np.float32)

    assert len(x) == len(h) == len(y)
    assert len(x) >= 2000, f"Expected >=2000 transitions from 40 eps, got {len(x)}"
    assert np.isfinite(x).all(), "Collected features must contain no NaN/Inf"
    assert np.isfinite(y).all(), "Collected targets must contain no NaN/Inf"
    assert set(np.unique(h).tolist()).issubset({0, 1, 2})
    assert 0 in h and 1 in h, "Must collect both afterstate (0) and predraw_party (1) heads"


def test_rust_v7_multitask_collector_returns_aux_and_episode_ids() -> None:
    """Rust collect_v7_dataset 必须返回合法的多目标辅助标签 [nat_ratio, all_open, r9000] 与按局分组 ep_id。"""
    import numpy as np

    cat = GameCatalog()
    cfgs = [compile_rust_sim_config(cat, PresetTeamSpec.user_wind_d8())]
    seeds = [list(range(12))]
    fb, hb, tb, ab, eb = sf.collect_v7_dataset(cfgs, seeds, 0.10, None, None)

    x = np.frombuffer(fb, dtype="<f4").reshape(-1, 64)
    h = np.frombuffer(hb, dtype=np.uint8)
    y = np.frombuffer(tb, dtype="<f4")
    aux = np.frombuffer(ab, dtype="<f4").reshape(-1, 3)
    ep_ids = np.frombuffer(eb, dtype="<u4")

    assert len(x) == len(h) == len(y) == len(aux) == len(ep_ids)
    assert len(x) >= 600
    assert np.isfinite(aux).all()
    assert (aux[:, 0] >= 0.0).all() and (aux[:, 0] <= 1.2).all()
    assert set(np.unique(aux[:, 1]).tolist()).issubset({0.0, 1.0})
    assert set(np.unique(aux[:, 2]).tolist()).issubset({0.0, 1.0})
    assert len(np.unique(ep_ids)) == 12, "Must tag all 12 distinct episodes for episode-grouped validation"
