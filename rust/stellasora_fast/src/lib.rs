//! PyO3 + Rayon Python extension for ultra-fast StellaSora D8 POMDP simulation & Online Rollout Search.

mod policy;
mod rng;
mod sim;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use rayon::prelude::*;

use crate::policy::{run_collect_episode_v7, run_full_episode, PolicyParams, ValueNetWeights, FEAT_DIM_V5};
use crate::sim::{
    ConcertoSpec, ConcertoTier, EventOptionSpec, EventOutcomeAtom, EventSpec, SimConfig,
    TOTAL_CARDS,
};

fn req_item<'py>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    d.get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("Missing required key: '{key}'")))
}

fn parse_sim_config(cfg_dict: &Bound<'_, PyDict>) -> PyResult<SimConfig> {
    let targets_vec: Vec<u8> = req_item(cfg_dict, "targets")?.extract()?;
    if targets_vec.len() < TOTAL_CARDS {
        return Err(PyValueError::new_err(format!(
            "targets must have at least {TOTAL_CARDS} elements, got {}",
            targets_vec.len()
        )));
    }
    let mut targets = [0u8; TOTAL_CARDS];
    targets.copy_from_slice(&targets_vec[..TOTAL_CARDS]);
    let role_n6_vec: Vec<u8> = req_item(cfg_dict, "role_n6")?.extract()?;
    let role_n1_vec: Vec<u8> = req_item(cfg_dict, "role_n1")?.extract()?;
    if role_n6_vec.len() != 3 || role_n1_vec.len() != 3 {
        return Err(PyValueError::new_err("role_n6 and role_n1 must have length 3"));
    }
    let role_n6 = [role_n6_vec[0], role_n6_vec[1], role_n6_vec[2]];
    let role_n1 = [role_n1_vec[0], role_n1_vec[1], role_n1_vec[2]];
    let max_native_grabs: u16 = req_item(cfg_dict, "max_native_grabs")?.extract()?;

    // concertos: list of list of (reachable: bool, reqs: list[(note_idx, req_cnt)])
    let raw_conc: Vec<Vec<(bool, Vec<(u8, u16)>)>> = req_item(cfg_dict, "concertos")?.extract()?;
    let concertos: Vec<ConcertoSpec> = raw_conc
        .into_iter()
        .map(|tiers| ConcertoSpec {
            tiers: tiers
                .into_iter()
                .map(|(reachable, reqs)| ConcertoTier { reqs, reachable })
                .collect(),
        })
        .collect();

    let needed_note_indices: Vec<u8> = req_item(cfg_dict, "needed_note_indices")?.extract()?;
    let distinct_concerto_note_count: u8 =
        req_item(cfg_dict, "distinct_concerto_note_count")?.extract()?;

    // events: list of (event_id, weight, options)
    // option: (option_id, min_coins, atoms)
    // atom: (prob, coin_delta, hp_delta, random_notes, specific_notes, potential_draws)
    type RawAtom = (f64, i32, i32, i32, Vec<(u8, i32)>, Vec<(u8, u8)>);
    type RawOpt = (i32, i32, Vec<RawAtom>);
    type RawEv = (i32, u32, Vec<RawOpt>);
    let raw_events: Vec<RawEv> = req_item(cfg_dict, "events")?.extract()?;
    if raw_events.len() > 64 {
        return Err(PyValueError::new_err(format!(
            "events length {} exceeds 64-bit seen_events_mask capacity",
            raw_events.len()
        )));
    }
    let events: Vec<EventSpec> = raw_events
        .into_iter()
        .map(|(event_id, weight, opts)| EventSpec {
            event_id,
            weight,
            options: opts
                .into_iter()
                .map(|(option_id, min_coins, atoms)| EventOptionSpec {
                    option_id,
                    min_coins,
                    outcomes: atoms
                        .into_iter()
                        .map(
                            |(prob, coin_delta, hp_delta, random_notes, specific_notes, potential_draws)| {
                                EventOutcomeAtom {
                                    prob,
                                    coin_delta,
                                    hp_delta,
                                    random_notes,
                                    specific_notes,
                                    potential_draws,
                                }
                            },
                        )
                        .collect(),
                })
                .collect(),
        })
        .collect();

    Ok(SimConfig {
        targets,
        role_n6,
        role_n1,
        max_native_grabs,
        concertos,
        needed_note_indices,
        distinct_concerto_note_count,
        events,
        opening_coins: cfg_dict
            .get_item("opening_coins")?
            .map(|v| v.extract().unwrap_or(400))
            .unwrap_or(400),
        initial_notes: cfg_dict
            .get_item("initial_notes")?
            .map(|v| v.extract().unwrap_or(45))
            .unwrap_or(45),
        battle_core_note_bias: cfg_dict
            .get_item("battle_core_note_bias")?
            .map(|v| v.extract().unwrap_or(0.15))
            .unwrap_or(0.15),
        normal_note_base: cfg_dict
            .get_item("normal_note_base")?
            .map(|v| v.extract().unwrap_or(3.47))
            .unwrap_or(3.47),
        elite_note_base: cfg_dict
            .get_item("elite_note_base")?
            .map(|v| v.extract().unwrap_or(5.55))
            .unwrap_or(5.55),
        boss_note_base: cfg_dict
            .get_item("boss_note_base")?
            .map(|v| v.extract().unwrap_or(7.97))
            .unwrap_or(7.97),
        event_30pct_per_battle: cfg_dict
            .get_item("event_30pct_per_battle")?
            .map(|v| v.extract().unwrap_or(true))
            .unwrap_or(true),
    })
}

fn parse_valuenet(vn_dict: Option<&Bound<'_, PyDict>>) -> PyResult<Option<ValueNetWeights>> {
    let Some(d) = vn_dict else {
        return Ok(None);
    };
    let input_dim: usize = req_item(d, "input_dim")?.extract()?;
    let h1: usize = req_item(d, "h1")?.extract()?;
    let h2: usize = req_item(d, "h2")?.extract()?;
    if input_dim == 0 || input_dim > FEAT_DIM_V5 || h1 == 0 || h1 > 256 || h2 == 0 || h2 > 128 {
        return Err(PyValueError::new_err(format!(
            "Invalid ValueNet dims: input_dim={input_dim} (<= {FEAT_DIM_V5}), h1={h1} (<= 256), h2={h2} (<= 128)"
        )));
    }
    let w1: Vec<f32> = req_item(d, "w1")?.extract()?;
    let b1: Vec<f32> = req_item(d, "b1")?.extract()?;
    let w2: Vec<f32> = req_item(d, "w2")?.extract()?;
    let b2: Vec<f32> = req_item(d, "b2")?.extract()?;
    let w3: Vec<f32> = req_item(d, "w3")?.extract()?;
    let b3: Vec<f32> = req_item(d, "b3")?.extract()?;
    let x_mean: Vec<f32> = req_item(d, "x_mean")?.extract()?;
    let x_std: Vec<f32> = req_item(d, "x_std")?.extract()?;
    let y_mean_v: Vec<f32> = req_item(d, "y_mean")?.extract()?;
    let y_std_v: Vec<f32> = req_item(d, "y_std")?.extract()?;
    let alpha: f32 = req_item(d, "alpha")?.extract()?;

    if w1.len() != h1 * input_dim
        || b1.len() != h1
        || w2.len() != h2 * h1
        || b2.len() != h2
        || w3.len() != 3 * h2
        || b3.len() != 3
        || x_mean.len() != input_dim
        || x_std.len() != input_dim
        || y_mean_v.len() != 3
        || y_std_v.len() != 3
    {
        return Err(PyValueError::new_err("ValueNet weight/stat array length mismatch"));
    }
    if x_std.iter().any(|&s| !s.is_finite() || s <= 0.0) {
        return Err(PyValueError::new_err("ValueNet x_std must be strictly positive and finite"));
    }

    let w_aux: Option<Vec<f32>> = match d.get_item("w_aux")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };
    let b_aux: Option<Vec<f32>> = match d.get_item("b_aux")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };
    if let (Some(wa), Some(ba)) = (&w_aux, &b_aux) {
        if wa.len() != 3 * h2 || ba.len() != 3 {
            return Err(PyValueError::new_err("ValueNet w_aux/b_aux length mismatch"));
        }
    }

    Ok(Some(ValueNetWeights {
        input_dim,
        h1,
        h2,
        w1,
        b1,
        w2,
        b2,
        w3,
        b3,
        w_aux,
        b_aux,
        x_mean,
        x_std,
        y_mean: [y_mean_v[0], y_mean_v[1], y_mean_v[2]],
        y_std: [y_std_v[0], y_std_v[1], y_std_v[2]],
        alpha,
    }))
}

fn parse_policy_params(p_dict: Option<&Bound<'_, PyDict>>) -> PyResult<PolicyParams> {
    let mut p = PolicyParams::default();
    let Some(d) = p_dict else {
        return Ok(p);
    };
    if let Some(v) = d.get_item("early_fish_max_floor")? { p.early_fish_max_floor = v.extract()?; }
    if let Some(v) = d.get_item("early_fish_min_coins")? { p.early_fish_min_coins = v.extract()?; }
    if let Some(v) = d.get_item("early_fish_max_rerolls")? { p.early_fish_max_rerolls = v.extract()?; }
    if let Some(v) = d.get_item("f12_drink_res")? { p.f12_drink_res = v.extract()?; }
    if let Some(v) = d.get_item("f19_drink_res_low")? { p.f19_drink_res_low = v.extract()?; }
    if let Some(v) = d.get_item("f19_drink_res_high")? { p.f19_drink_res_high = v.extract()?; }
    if let Some(v) = d.get_item("f19_restock_min_coins")? { p.f19_restock_min_coins = v.extract()?; }
    if let Some(v) = d.get_item("lam_f5")? { p.lam_f5 = v.extract()?; }
    if let Some(v) = d.get_item("lam_f12")? { p.lam_f12 = v.extract()?; }
    if let Some(v) = d.get_item("lam_f19")? { p.lam_f19 = v.extract()?; }
    if let Some(v) = d.get_item("w_concerto")? { p.w_concerto = v.extract()?; }
    if let Some(v) = d.get_item("note_focus_near")? { p.note_focus_near = v.extract()?; }
    if let Some(v) = d.get_item("note_focus_far")? { p.note_focus_far = v.extract()?; }
    if let Some(v) = d.get_item("rainbow_45c_thresh")? { p.rainbow_45c_thresh = v.extract()?; }
    if let Some(v) = d.get_item("allow_note15_320_min_dl")? { p.allow_note15_320_min_dl = v.extract()?; }
    if let Some(v) = d.get_item("late_open_lv6_16f")? { p.late_open_lv6_16f = v.extract()?; }
    if let Some(v) = d.get_item("late_open_lv6_19f")? { p.late_open_lv6_19f = v.extract()?; }
    if let Some(v) = d.get_item("expectimax_flags")? { p.expectimax_flags = v.extract()?; }
    if let Some(v) = d.get_item("shop_vn_alpha")? { p.shop_vn_alpha = v.extract()?; }
    if let Some(v) = d.get_item("f20_rainbow_bonus")? { p.f20_rainbow_bonus = v.extract()?; }
    if let Some(v) = d.get_item("f20_w_concerto")? { p.f20_w_concerto = v.extract()?; }
    if let Some(v) = d.get_item("f20_restock_min_coins")? { p.f20_restock_min_coins = v.extract()?; }
    if let Some(v) = d.get_item("event_rand_note_val")? { p.event_rand_note_val = v.extract()?; }
    if let Some(v) = d.get_item("aux_w_open")? { p.aux_w_open = v.extract()?; }
    if let Some(v) = d.get_item("aux_w_r9_bubble")? { p.aux_w_r9_bubble = v.extract()?; }
    if let Some(v) = d.get_item("aux_w_nat_safe")? { p.aux_w_nat_safe = v.extract()?; }
    if let Some(v) = d.get_item("f20_flags")? { p.f20_flags = v.extract()?; }
    Ok(p)
}

/// Run `seeds.len()` episodes in parallel across all CPU cores via Rayon (GIL released).
/// Returns list of tuples: (score, native_grabs, raw_grabs, all_open, concerto_l, unop6, unop1, coins, utility).
#[pyfunction]
#[pyo3(signature = (cfg_dict, seeds, vn_dict=None, rollout_pot_k=0, rollout_shop_k=0, params_dict=None))]
fn run_batch_episodes(
    py: Python<'_>,
    cfg_dict: &Bound<'_, PyDict>,
    seeds: Vec<u64>,
    vn_dict: Option<&Bound<'_, PyDict>>,
    rollout_pot_k: usize,
    rollout_shop_k: usize,
    params_dict: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<(i32, i32, i32, bool, i32, i32, i32, i32, f64)>> {
    let cfg = parse_sim_config(cfg_dict)?;
    let vn = parse_valuenet(vn_dict)?;
    let params = parse_policy_params(params_dict)?;

    let results = py.allow_threads(|| {
        seeds
            .par_iter()
            .map(|&s| {
                let r = run_full_episode(&cfg, s, &params, vn.as_ref(), rollout_pot_k, rollout_shop_k);
                (
                    r.final_build_score,
                    r.native_effective_grabs,
                    r.total_raw_grabs,
                    r.all_cores_opened,
                    r.final_concerto_l,
                    r.unopened_lv6,
                    r.unopened_lv1,
                    r.final_coins,
                    r.utility,
                )
            })
            .collect()
    });
    Ok(results)
}

/// Collect `(features_bytes, heads_bytes, targets_bytes)` in parallel across multiple team configs.
/// Features are contiguous little-endian float32 `[N, 64]`, heads are uint8 `[N]`, targets are float32 `[N]`.
#[pyfunction]
#[pyo3(signature = (cfg_dicts, seeds_per_cfg, eps=0.0, vn_dict=None, params_dict=None))]
fn collect_v6_dataset<'py>(
    py: Python<'py>,
    cfg_dicts: Vec<Bound<'py, PyDict>>,
    seeds_per_cfg: Vec<Vec<u64>>,
    eps: f64,
    vn_dict: Option<&Bound<'py, PyDict>>,
    params_dict: Option<&Bound<'py, PyDict>>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    if cfg_dicts.len() != seeds_per_cfg.len() {
        return Err(PyValueError::new_err("cfg_dicts and seeds_per_cfg must have identical length"));
    }
    let cfgs: Vec<SimConfig> = cfg_dicts
        .iter()
        .map(|d| parse_sim_config(d))
        .collect::<PyResult<Vec<_>>>()?;
    let vn = parse_valuenet(vn_dict)?;
    let params = parse_policy_params(params_dict)?;

    // Flatten (cfg_idx, seed) jobs for balanced Rayon scheduling across all cores
    let mut jobs: Vec<(usize, u64)> = Vec::new();
    for (ci, seeds) in seeds_per_cfg.iter().enumerate() {
        for &s in seeds {
            jobs.push((ci, s));
        }
    }

    let (feat_bytes, head_bytes, target_bytes): (Vec<u8>, Vec<u8>, Vec<u8>) = py.allow_threads(|| {
        let ep_outputs: Vec<(Vec<[f32; FEAT_DIM_V5]>, Vec<u8>, f32, [f32; 3])> = jobs
            .par_iter()
            .map(|&(ci, s)| run_collect_episode_v7(&cfgs[ci], s, eps, &params, vn.as_ref()))
            .collect();

        let total_samples: usize = ep_outputs.iter().map(|(f, _, _, _)| f.len()).sum();
        let mut f_buf: Vec<u8> = Vec::with_capacity(total_samples * FEAT_DIM_V5 * 4);
        let mut h_buf: Vec<u8> = Vec::with_capacity(total_samples);
        let mut t_buf: Vec<u8> = Vec::with_capacity(total_samples * 4);

        for (feats, heads, ret, _aux) in ep_outputs {
            let ret_le = ret.to_le_bytes();
            for (fv, hd) in feats.into_iter().zip(heads.into_iter()) {
                for val in fv {
                    f_buf.extend_from_slice(&val.to_le_bytes());
                }
                h_buf.push(hd);
                t_buf.extend_from_slice(&ret_le);
            }
        }
        (f_buf, h_buf, t_buf)
    });

    Ok((
        PyBytes::new(py, &feat_bytes),
        PyBytes::new(py, &head_bytes),
        PyBytes::new(py, &target_bytes),
    ))
}

/// Multi-Task v7 collector: returns `(feat_bytes, head_bytes, target_u_bytes, aux3_bytes, ep_id_bytes)`
/// where `aux3` is `[N, 3]` float32 `[nat_ratio, all_open, r9000]` and `ep_id` is `[N]` uint32 for episode-grouped splits.
#[pyfunction]
#[pyo3(signature = (cfg_dicts, seeds_per_cfg, eps=0.0, vn_dict=None, params_dict=None))]
fn collect_v7_dataset<'py>(
    py: Python<'py>,
    cfg_dicts: Vec<Bound<'py, PyDict>>,
    seeds_per_cfg: Vec<Vec<u64>>,
    eps: f64,
    vn_dict: Option<&Bound<'py, PyDict>>,
    params_dict: Option<&Bound<'py, PyDict>>,
) -> PyResult<(
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
)> {
    if cfg_dicts.len() != seeds_per_cfg.len() {
        return Err(PyValueError::new_err("cfg_dicts and seeds_per_cfg must have identical length"));
    }
    let cfgs: Vec<SimConfig> = cfg_dicts
        .iter()
        .map(|d| parse_sim_config(d))
        .collect::<PyResult<Vec<_>>>()?;
    let vn = parse_valuenet(vn_dict)?;
    let params = parse_policy_params(params_dict)?;

    let mut jobs: Vec<(usize, u64)> = Vec::new();
    for (ci, seeds) in seeds_per_cfg.iter().enumerate() {
        for &s in seeds {
            jobs.push((ci, s));
        }
    }

    let (fb, hb, tb, ab, eb) = py.allow_threads(|| {
        let ep_outputs: Vec<(Vec<[f32; FEAT_DIM_V5]>, Vec<u8>, f32, [f32; 3])> = jobs
            .par_iter()
            .map(|&(ci, s)| run_collect_episode_v7(&cfgs[ci], s, eps, &params, vn.as_ref()))
            .collect();

        let total: usize = ep_outputs.iter().map(|(f, _, _, _)| f.len()).sum();
        let mut f_buf: Vec<u8> = Vec::with_capacity(total * FEAT_DIM_V5 * 4);
        let mut h_buf: Vec<u8> = Vec::with_capacity(total);
        let mut t_buf: Vec<u8> = Vec::with_capacity(total * 4);
        let mut a_buf: Vec<u8> = Vec::with_capacity(total * 3 * 4);
        let mut e_buf: Vec<u8> = Vec::with_capacity(total * 4);

        for (ep_idx, (feats, heads, ret, aux)) in ep_outputs.into_iter().enumerate() {
            let ret_le = ret.to_le_bytes();
            let ep_le = (ep_idx as u32).to_le_bytes();
            let a0 = aux[0].to_le_bytes();
            let a1 = aux[1].to_le_bytes();
            let a2 = aux[2].to_le_bytes();
            for (fv, hd) in feats.into_iter().zip(heads.into_iter()) {
                for val in fv {
                    f_buf.extend_from_slice(&val.to_le_bytes());
                }
                h_buf.push(hd);
                t_buf.extend_from_slice(&ret_le);
                a_buf.extend_from_slice(&a0);
                a_buf.extend_from_slice(&a1);
                a_buf.extend_from_slice(&a2);
                e_buf.extend_from_slice(&ep_le);
            }
        }
        (f_buf, h_buf, t_buf, a_buf, e_buf)
    });

    Ok((
        PyBytes::new(py, &fb),
        PyBytes::new(py, &hb),
        PyBytes::new(py, &tb),
        PyBytes::new(py, &ab),
        PyBytes::new(py, &eb),
    ))
}

#[pymodule]
fn stellasora_fast(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_batch_episodes, m)?)?;
    m.add_function(wrap_pyfunction!(collect_v6_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(collect_v7_dataset, m)?)?;
    Ok(())
}
