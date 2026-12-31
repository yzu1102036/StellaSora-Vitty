"""Python <-> Rust (`stellasora_fast`) bridge for high-throughput D8 POMDP simulation & Online Rollout Search."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from stellasora_vita.catalog import GameCatalog
from stellasora_vita.event_ir import EVENT_POOL_WEIGHTS, compile_catalog_option, option_fixed_coin_cost
from stellasora_vita.sim.world_model import PresetTeamSpec, SimCalibrationConfig


def compile_rust_sim_config(
    catalog: GameCatalog,
    spec: PresetTeamSpec,
    cfg: SimCalibrationConfig | None = None,
) -> dict[str, Any]:
    """Compile a `PresetTeamSpec` + `GameCatalog` into a flat dict for Rust `stellasora_fast`."""
    c = cfg or SimCalibrationConfig(tower_id=spec.tower_id, tower_group=spec.tower_group)
    hud_ids = list(catalog.hud_note_ids_for_group(spec.tower_group))
    nid_to_idx = {nid: idx for idx, nid in enumerate(hud_ids)}

    targets: list[int] = []
    role_n6: list[int] = []
    role_n1: list[int] = []
    for rp in spec.roles:
        cards12 = list(rp.rare_targets) + list(rp.common_targets)
        targets.extend(int(t) for t in cards12[:12])
        role_n6.append(rp.num_lv6_targets)
        role_n1.append(rp.num_lv1_targets)

    # Compile concerto goals
    dummy_notes = {nid: 0 for nid in hud_ids}
    goals = catalog.build_concerto_goals(spec.main_disc_ids, dummy_notes)
    concertos_rust: list[list[tuple[bool, list[tuple[int, int]]]]] = []
    needed_set: set[int] = set()
    distinct_notes: set[int] = set()
    for g in goals:
        tiers_rust: list[tuple[bool, list[tuple[int, int]]]] = []
        for t_idx, req_map in enumerate(g.thresholds_by_level):
            reachable = True
            reqs: list[tuple[int, int]] = []
            for nid, req_cnt in req_map.items():
                distinct_notes.add(nid)
                if nid in nid_to_idx:
                    idx = nid_to_idx[nid]
                    reqs.append((idx, int(req_cnt)))
                    if t_idx == 0:
                        needed_set.add(idx)
                else:
                    if req_cnt > 0:
                        reachable = False
                    reqs.append((255, int(req_cnt)))
            tiers_rust.append((reachable, reqs))
        concertos_rust.append(tiers_rust)

    # Compile events
    rarity_map = {"regular": 0, "rare": 1, "common": 2}
    scope_map = {"party": 0, "main": 1, "support": 2}
    events_rust: list[tuple[int, int, list[Any]]] = []
    for eid, weight in sorted(EVENT_POOL_WEIGHTS.items()):
        ev = catalog.events.get(eid)
        if not ev:
            continue
        all_opts = [int(o["Id"]) for o in ev.get("Options", [])]
        if eid in (114, 115, 116):
            # Include correct option (always shown) + first 2 wrongs
            correct = eid * 100 + 3
            shown = [correct] + [o for o in all_opts if o != correct][:2]
        elif eid in (107, 108):
            # Pass all options so Rust replicates world_model's 2-sampled + fixed-tail (10708 / 10808, 10809) sampling
            shown = all_opts
        else:
            shown = all_opts[:4]
        opts_rust: list[Any] = []
        for slot_i, oid in enumerate(shown):
            opt_v = compile_catalog_option(
                catalog,
                oid,
                slot_index=slot_i,
                current_coins=2000,
                event_105_win_prob=0.30 if eid == 105 else None,
            )
            min_coins = 200 if oid == 10502 else int(option_fixed_coin_cost(catalog.event_options[oid]))
            atoms_rust = []
            for a in opt_v.outcomes:
                spec_notes = [
                    (nid_to_idx[nid], int(cnt))
                    for nid, cnt in a.specific_notes
                    if nid in nid_to_idx
                ]
                draws = [
                    (rarity_map.get(rar, 0), scope_map.get(sc, 0))
                    for rar, sc in a.potential_draws
                ]
                atoms_rust.append((
                    float(a.prob),
                    int(a.coin_delta),
                    int(a.hp_pct_delta),
                    int(a.random_notes),
                    spec_notes,
                    draws,
                ))
            opts_rust.append((int(oid), int(min_coins), atoms_rust))
        events_rust.append((int(eid), int(weight), opts_rust))

    return {
        "targets": targets,
        "role_n6": role_n6,
        "role_n1": role_n1,
        "max_native_grabs": int(spec.max_native_effective_grabs),
        "concertos": concertos_rust,
        "needed_note_indices": sorted(needed_set),
        "distinct_concerto_note_count": len(distinct_notes),
        "events": events_rust,
        "opening_coins": int(c.opening_coins),
        "initial_notes": int(c.initial_notes),
        "battle_core_note_bias": float(c.battle_core_note_bias),
        "normal_note_base": float(c.normal_note_base),
        "elite_note_base": float(c.elite_note_base),
        "boss_note_base": float(c.boss_note_base),
        "event_30pct_per_battle": (c.event_trigger_model == "supervita_30pct_per_battle"),
    }


def load_rust_valuenet_dict(
    path: str | Path = "data/models/awei_valuenet_v1.npz",
    alpha_override: float | None = None,
) -> dict[str, Any]:
    """Load an `.npz` ValueNet weight file into a flat dict for Rust `stellasora_fast`."""
    with np.load(path) as raw:
        w1 = raw["w1"].astype(np.float32)
        w2 = raw["w2"].astype(np.float32)
        w3 = raw["w3"].astype(np.float32)
        alpha = (
            float(alpha_override)
            if alpha_override is not None
            else (float(raw["best_alpha"].reshape(-1)[0]) if "best_alpha" in raw else 0.25)
        )
        out: dict[str, Any] = {
            "input_dim": int(w1.shape[1]),
            "h1": int(w1.shape[0]),
            "h2": int(w2.shape[0]),
            "w1": w1.reshape(-1).tolist(),
            "b1": raw["b1"].astype(np.float32).reshape(-1).tolist(),
            "w2": w2.reshape(-1).tolist(),
            "b2": raw["b2"].astype(np.float32).reshape(-1).tolist(),
            "w3": w3.reshape(-1).tolist(),
            "b3": raw["b3"].astype(np.float32).reshape(-1).tolist(),
            "x_mean": raw["x_mean"].astype(np.float32).reshape(-1).tolist(),
            "x_std": np.maximum(raw["x_std"].astype(np.float32), 1e-5).reshape(-1).tolist(),
            "y_mean": raw["y_mean"].astype(np.float32).reshape(-1).tolist(),
            "y_std": raw["y_std"].astype(np.float32).reshape(-1).tolist(),
            "alpha": alpha,
        }
        if "w_aux" in raw and "b_aux" in raw:
            out["w_aux"] = raw["w_aux"].astype(np.float32).reshape(-1).tolist()
            out["b_aux"] = raw["b_aux"].astype(np.float32).reshape(-1).tolist()
        return out
