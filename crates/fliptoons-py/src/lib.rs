mod vec_env_v4;
use fliptoons_core::card::{CardRegistry, Season};
use fliptoons_core::nn::PolicyValueNet;
use fliptoons_core::rl::{
    compute_after_flip_moments, compute_final_fame_margin, encode_afterstate_observation,
    evaluate_terminal_win_probs, RlState, RlSubphase, AFTER_FLIP_K, AFTER_FLIP_MOMENTS_DIM,
    CARD_BINS, F_GLOBAL, F_SEAT, NUM_ACTIONS,
};
use fliptoons_core::rng::{splitmix64, Xoshiro256PlusPlus};
use fliptoons_core::search_v3::{advise_search_v3, compute_completed_q_policy, SearchV3Config};
use fliptoons_core::state::{GameState, MAX_PLAYERS};
use std::sync::atomic::{AtomicUsize, Ordering};
use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

struct EnvSlot {
    rl: RlState,
    rng: Xoshiro256PlusPlus,
    episode_idx: u64,
}

impl EnvSlot {
    fn new(
        registry: &CardRegistry,
        season: Season,
        seed: u64,
        mix: [f64; 4],
    ) -> Self {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let n_players = sample_num_players(&mut rng, mix);
        let m_seed = rng.next_u64();
        let f_seed = rng.next_u64();
        let mut rl = RlState::new(GameState::new(registry, season, n_players, m_seed, f_seed));
        rl.advance_to_decision_or_terminal(registry);
        Self {
            rl,
            rng,
            episode_idx: 0,
        }
    }

    fn reset(&mut self, registry: &CardRegistry, season: Season, mix: [f64; 4]) {
        self.episode_idx = self.episode_idx.wrapping_add(1);
        let n_players = sample_num_players(&mut self.rng, mix);
        let m_seed = self.rng.next_u64();
        let f_seed = self.rng.next_u64();
        self.rl = RlState::new(GameState::new(registry, season, n_players, m_seed, f_seed));
        self.rl.advance_to_decision_or_terminal(registry);
    }
}

#[inline]
fn sample_num_players(rng: &mut Xoshiro256PlusPlus, mix: [f64; 4]) -> u8 {
    let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    if u < mix[0] {
        2
    } else if u < mix[0] + mix[1] {
        3
    } else if u < mix[0] + mix[1] + mix[2] {
        4
    } else if (rng.next_u64() & 1) == 0 {
        5
    } else {
        6
    }
}

fn parse_season(s: &str) -> PyResult<Season> {
    match s.to_ascii_lowercase().as_str() {
        "s1" | "season1" => Ok(Season::Season1),
        "s2" | "season2" => Ok(Season::Season2),
        "combined" => Ok(Season::Combined),
        _ => Err(PyValueError::new_err(format!(
            "invalid season '{s}': expected 's1', 's2', or 'combined'"
        ))),
    }
}

/// Wrapper allowing parallel Rayon writes into disjoint non-overlapping chunks of pre-allocated NumPy buffers.
struct SyncPtr<T>(*mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    #[inline]
    unsafe fn slice_mut(&self, offset: usize, len: usize) -> &mut [T] {
        std::slice::from_raw_parts_mut(self.0.add(offset), len)
    }

    #[inline]
    unsafe fn write(&self, offset: usize, val: T) {
        *self.0.add(offset) = val;
    }
}

#[pyclass]
pub struct VecEnv {
    num_envs: usize,
    season: Season,
    m_flips: u32,
    player_mix: [f64; 4],
    registry: CardRegistry,
    envs: Vec<EnvSlot>,
    pool: Option<rayon::ThreadPool>,

    // Persistent zero-copy NumPy buffers updated in place by reset() / step().
    obs_seat: Py<PyArray3<f32>>,
    obs_global: Py<PyArray2<f32>>,
    seat_mask: Py<PyArray2<bool>>,
    action_mask: Py<PyArray2<bool>>,
    subphase: Py<PyArray1<i32>>,
    same_turn_next: Py<PyArray1<bool>>,
    hidden_reveal_occurred: Py<PyArray1<bool>>,
    active_seat: Py<PyArray1<i32>>,
    num_players: Py<PyArray1<i32>>,
    done: Py<PyArray1<bool>>,
    p_vec: Py<PyArray2<f32>>,
    next_flip_fame: Py<PyArray2<f32>>,
    flip_occurred: Py<PyArray1<bool>>,
    remaining_rounds: Py<PyArray1<f32>>,
    round_number: Py<PyArray1<i32>>,

    // Additive v3 pre-flip afterstate & terminal margin buffers.
    after_valid: Py<PyArray1<bool>>,
    after_obs_seat: Py<PyArray3<f32>>,
    after_obs_global: Py<PyArray2<f32>>,
    after_seat_mask: Py<PyArray2<bool>>,
    after_flip_moments: Py<PyArray3<f32>>,
    final_fame_margin: Py<PyArray2<f32>>,
}

#[pymethods]
impl VecEnv {
    #[new]
    #[pyo3(signature = (num_envs, seed=42, season="s2", m_flips=64, player_mix=None, num_threads=None))]
    pub fn new(
        py: Python<'_>,
        num_envs: usize,
        seed: u64,
        season: &str,
        m_flips: u32,
        player_mix: Option<(f64, f64, f64, f64)>,
        num_threads: Option<usize>,
    ) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be >= 1"));
        }
        let season_enum = parse_season(season)?;
        let mix = match player_mix {
            Some((p2, p3, p4, p56)) => {
                let sum = p2 + p3 + p4 + p56;
                if sum <= 0.0 || p2 < 0.0 || p3 < 0.0 || p4 < 0.0 || p56 < 0.0 {
                    return Err(PyValueError::new_err("invalid player_mix probabilities"));
                }
                [p2 / sum, p3 / sum, p4 / sum, p56 / sum]
            }
            None => [0.50, 0.25, 0.20, 0.05],
        };
        let pool = match num_threads {
            Some(t) if t >= 1 => Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(t)
                    .build()
                    .map_err(|e| PyValueError::new_err(format!("thread pool error: {e}")))?,
            ),
            _ => None,
        };

        let registry = CardRegistry::new();
        let envs: Vec<EnvSlot> = (0..num_envs)
            .into_par_iter()
            .map(|i| {
                let env_seed = splitmix64(seed ^ ((i as u64).wrapping_mul(0x9E3779B97F4A7C15)));
                EnvSlot::new(&registry, season_enum, env_seed, mix)
            })
            .collect();

        let obs_seat = PyArray3::<f32>::zeros(py, [num_envs, MAX_PLAYERS, F_SEAT], false).unbind();
        let obs_global = PyArray2::<f32>::zeros(py, [num_envs, F_GLOBAL], false).unbind();
        let seat_mask = PyArray2::<bool>::zeros(py, [num_envs, MAX_PLAYERS], false).unbind();
        let action_mask = PyArray2::<bool>::zeros(py, [num_envs, NUM_ACTIONS], false).unbind();
        let subphase = PyArray1::<i32>::zeros(py, [num_envs], false).unbind();
        let same_turn_next = PyArray1::<bool>::zeros(py, [num_envs], false).unbind();
        let hidden_reveal_occurred = PyArray1::<bool>::zeros(py, [num_envs], false).unbind();
        let active_seat = PyArray1::<i32>::zeros(py, [num_envs], false).unbind();
        let num_players = PyArray1::<i32>::zeros(py, [num_envs], false).unbind();
        let done = PyArray1::<bool>::zeros(py, [num_envs], false).unbind();
        let p_vec = PyArray2::<f32>::zeros(py, [num_envs, MAX_PLAYERS], false).unbind();
        let next_flip_fame = PyArray2::<f32>::zeros(py, [num_envs, MAX_PLAYERS], false).unbind();
        let flip_occurred = PyArray1::<bool>::zeros(py, [num_envs], false).unbind();
        let remaining_rounds = PyArray1::<f32>::zeros(py, [num_envs], false).unbind();
        let round_number = PyArray1::<i32>::zeros(py, [num_envs], false).unbind();

        let after_valid = PyArray1::<bool>::zeros(py, [num_envs], false).unbind();
        let after_obs_seat =
            PyArray3::<f32>::zeros(py, [num_envs, MAX_PLAYERS, F_SEAT], false).unbind();
        let after_obs_global = PyArray2::<f32>::zeros(py, [num_envs, F_GLOBAL], false).unbind();
        let after_seat_mask = PyArray2::<bool>::zeros(py, [num_envs, MAX_PLAYERS], false).unbind();
        let after_flip_moments =
            PyArray3::<f32>::zeros(py, [num_envs, MAX_PLAYERS, AFTER_FLIP_MOMENTS_DIM], false)
                .unbind();
        let final_fame_margin =
            PyArray2::<f32>::zeros(py, [num_envs, MAX_PLAYERS], false).unbind();

        let mut vec_env = Self {
            num_envs,
            season: season_enum,
            m_flips: m_flips.max(1),
            player_mix: mix,
            registry,
            envs,
            pool,
            obs_seat,
            obs_global,
            seat_mask,
            action_mask,
            subphase,
            same_turn_next,
            hidden_reveal_occurred,
            active_seat,
            num_players,
            done,
            p_vec,
            next_flip_fame,
            flip_occurred,
            remaining_rounds,
            round_number,
            after_valid,
            after_obs_seat,
            after_obs_global,
            after_seat_mask,
            after_flip_moments,
            final_fame_margin,
        };
        vec_env.encode_all_current(py)?;
        Ok(vec_env)
    }

    #[getter]
    pub fn num_envs(&self) -> usize {
        self.num_envs
    }

    /// Resets all parallel environments and returns a dict of zero-copy NumPy buffers.
    pub fn reset<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let obs_seat_ptr = SyncPtr(unsafe { self.obs_seat.bind(py).as_slice_mut()? }.as_mut_ptr());
        let obs_global_ptr = SyncPtr(unsafe { self.obs_global.bind(py).as_slice_mut()? }.as_mut_ptr());
        let seat_mask_ptr = SyncPtr(unsafe { self.seat_mask.bind(py).as_slice_mut()? }.as_mut_ptr());
        let action_mask_ptr = SyncPtr(unsafe { self.action_mask.bind(py).as_slice_mut()? }.as_mut_ptr());
        let subphase_ptr = SyncPtr(unsafe { self.subphase.bind(py).as_slice_mut()? }.as_mut_ptr());
        let same_turn_ptr = SyncPtr(unsafe { self.same_turn_next.bind(py).as_slice_mut()? }.as_mut_ptr());
        let reveal_ptr = SyncPtr(unsafe { self.hidden_reveal_occurred.bind(py).as_slice_mut()? }.as_mut_ptr());
        let active_ptr = SyncPtr(unsafe { self.active_seat.bind(py).as_slice_mut()? }.as_mut_ptr());
        let n_players_ptr = SyncPtr(unsafe { self.num_players.bind(py).as_slice_mut()? }.as_mut_ptr());
        let done_ptr = SyncPtr(unsafe { self.done.bind(py).as_slice_mut()? }.as_mut_ptr());
        let p_vec_ptr = SyncPtr(unsafe { self.p_vec.bind(py).as_slice_mut()? }.as_mut_ptr());
        let nff_ptr = SyncPtr(unsafe { self.next_flip_fame.bind(py).as_slice_mut()? }.as_mut_ptr());
        let flip_ptr = SyncPtr(unsafe { self.flip_occurred.bind(py).as_slice_mut()? }.as_mut_ptr());
        let rem_ptr = SyncPtr(unsafe { self.remaining_rounds.bind(py).as_slice_mut()? }.as_mut_ptr());
        let round_ptr = SyncPtr(unsafe { self.round_number.bind(py).as_slice_mut()? }.as_mut_ptr());

        let after_valid_ptr = SyncPtr(unsafe { self.after_valid.bind(py).as_slice_mut()? }.as_mut_ptr());
        let after_seat_ptr = SyncPtr(unsafe { self.after_obs_seat.bind(py).as_slice_mut()? }.as_mut_ptr());
        let after_global_ptr = SyncPtr(unsafe { self.after_obs_global.bind(py).as_slice_mut()? }.as_mut_ptr());
        let after_sm_ptr = SyncPtr(unsafe { self.after_seat_mask.bind(py).as_slice_mut()? }.as_mut_ptr());
        let after_mom_ptr = SyncPtr(unsafe { self.after_flip_moments.bind(py).as_slice_mut()? }.as_mut_ptr());
        let margin_ptr = SyncPtr(unsafe { self.final_fame_margin.bind(py).as_slice_mut()? }.as_mut_ptr());

        let registry = &self.registry;
        let season = self.season;
        let mix = self.player_mix;
        let envs = &mut self.envs;
        let pool = &self.pool;

        py.allow_threads(|| {
            let mut work = || {
                envs.par_iter_mut().enumerate().for_each(|(i, slot)| {
                    slot.reset(registry, season, mix);
                    write_env_obs(
                        i,
                        &slot.rl,
                        registry,
                        &obs_seat_ptr,
                        &obs_global_ptr,
                        &seat_mask_ptr,
                        &action_mask_ptr,
                        &subphase_ptr,
                        &active_ptr,
                        &n_players_ptr,
                    );
                    unsafe {
                        same_turn_ptr.write(i, false);
                        reveal_ptr.write(i, false);
                        done_ptr.write(i, false);
                        flip_ptr.write(i, false);
                        rem_ptr.write(i, -1.0);
                        round_ptr.write(i, slot.rl.game.round as i32);
                        p_vec_ptr.slice_mut(i * MAX_PLAYERS, MAX_PLAYERS).fill(0.0);
                        nff_ptr.slice_mut(i * MAX_PLAYERS, MAX_PLAYERS).fill(0.0);

                        after_valid_ptr.write(i, false);
                        after_seat_ptr
                            .slice_mut(i * MAX_PLAYERS * F_SEAT, MAX_PLAYERS * F_SEAT)
                            .fill(0.0);
                        after_global_ptr
                            .slice_mut(i * F_GLOBAL, F_GLOBAL)
                            .fill(0.0);
                        after_sm_ptr
                            .slice_mut(i * MAX_PLAYERS, MAX_PLAYERS)
                            .fill(false);
                        after_mom_ptr
                            .slice_mut(
                                i * MAX_PLAYERS * AFTER_FLIP_MOMENTS_DIM,
                                MAX_PLAYERS * AFTER_FLIP_MOMENTS_DIM,
                            )
                            .fill(0.0);
                        margin_ptr.slice_mut(i * MAX_PLAYERS, MAX_PLAYERS).fill(0.0);
                    }
                });
            };
            if let Some(p) = pool {
                p.install(work);
            } else {
                work();
            }
        });

        self.build_output_dict(py)
    }

    /// Steps all `num_envs` environments in parallel with canonical actions `0..85`
    /// (accepts `int64` or `int32` 1D NumPy array) and returns the zero-copy NumPy buffer dict.
    pub fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let act_vec: Vec<usize> = if let Ok(arr64) = actions.extract::<PyReadonlyArray1<'_, i64>>() {
            let s = arr64.as_slice()?;
            if s.len() != self.num_envs {
                return Err(PyValueError::new_err(format!(
                    "actions length {} != num_envs {}",
                    s.len(),
                    self.num_envs
                )));
            }
            s.iter().map(|&a| a as usize).collect()
        } else if let Ok(arr32) = actions.extract::<PyReadonlyArray1<'_, i32>>() {
            let s = arr32.as_slice()?;
            if s.len() != self.num_envs {
                return Err(PyValueError::new_err(format!(
                    "actions length {} != num_envs {}",
                    s.len(),
                    self.num_envs
                )));
            }
            s.iter().map(|&a| a as usize).collect()
        } else {
            return Err(PyValueError::new_err(
                "actions must be a contiguous 1D numpy array of int64 or int32",
            ));
        };

        let obs_seat_ptr = SyncPtr(unsafe { self.obs_seat.bind(py).as_slice_mut()? }.as_mut_ptr());
        let obs_global_ptr = SyncPtr(unsafe { self.obs_global.bind(py).as_slice_mut()? }.as_mut_ptr());
        let seat_mask_ptr = SyncPtr(unsafe { self.seat_mask.bind(py).as_slice_mut()? }.as_mut_ptr());
        let action_mask_ptr = SyncPtr(unsafe { self.action_mask.bind(py).as_slice_mut()? }.as_mut_ptr());
        let subphase_ptr = SyncPtr(unsafe { self.subphase.bind(py).as_slice_mut()? }.as_mut_ptr());
        let same_turn_ptr = SyncPtr(unsafe { self.same_turn_next.bind(py).as_slice_mut()? }.as_mut_ptr());
        let reveal_ptr = SyncPtr(unsafe { self.hidden_reveal_occurred.bind(py).as_slice_mut()? }.as_mut_ptr());
        let active_ptr = SyncPtr(unsafe { self.active_seat.bind(py).as_slice_mut()? }.as_mut_ptr());
        let n_players_ptr = SyncPtr(unsafe { self.num_players.bind(py).as_slice_mut()? }.as_mut_ptr());
        let done_ptr = SyncPtr(unsafe { self.done.bind(py).as_slice_mut()? }.as_mut_ptr());
        let p_vec_ptr = SyncPtr(unsafe { self.p_vec.bind(py).as_slice_mut()? }.as_mut_ptr());
        let nff_ptr = SyncPtr(unsafe { self.next_flip_fame.bind(py).as_slice_mut()? }.as_mut_ptr());
        let flip_ptr = SyncPtr(unsafe { self.flip_occurred.bind(py).as_slice_mut()? }.as_mut_ptr());
        let rem_ptr = SyncPtr(unsafe { self.remaining_rounds.bind(py).as_slice_mut()? }.as_mut_ptr());
        let round_ptr = SyncPtr(unsafe { self.round_number.bind(py).as_slice_mut()? }.as_mut_ptr());

        let after_valid_ptr = SyncPtr(unsafe { self.after_valid.bind(py).as_slice_mut()? }.as_mut_ptr());
        let after_seat_ptr = SyncPtr(unsafe { self.after_obs_seat.bind(py).as_slice_mut()? }.as_mut_ptr());
        let after_global_ptr = SyncPtr(unsafe { self.after_obs_global.bind(py).as_slice_mut()? }.as_mut_ptr());
        let after_sm_ptr = SyncPtr(unsafe { self.after_seat_mask.bind(py).as_slice_mut()? }.as_mut_ptr());
        let after_mom_ptr = SyncPtr(unsafe { self.after_flip_moments.bind(py).as_slice_mut()? }.as_mut_ptr());
        let margin_ptr = SyncPtr(unsafe { self.final_fame_margin.bind(py).as_slice_mut()? }.as_mut_ptr());

        let registry = &self.registry;
        let season = self.season;
        let mix = self.player_mix;
        let m_flips = self.m_flips;
        let envs = &mut self.envs;
        let pool = &self.pool;

        let err: Option<String> = py.allow_threads(|| {
            let mut work = || {
                envs.par_iter_mut()
                    .enumerate()
                    .find_map_first(|(i, slot)| {
                        let act = act_vec[i];
                        let (meta, after_opt) = match slot.rl.step_with_afterstate(registry, act) {
                            Ok(res) => res,
                            Err(reason) => {
                                return Some(format!(
                                    "illegal action {act} in env {i} (subphase={:?}, reason={reason:?})",
                                    slot.rl.game.subphase
                                ));
                            }
                        };

                        unsafe {
                            same_turn_ptr.write(i, meta.same_turn_next);
                            reveal_ptr.write(i, meta.hidden_reveal_occurred);
                            done_ptr.write(i, meta.done);
                        }

                        if let Some(s_after) = after_opt {
                            let mut axs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
                            let mut axg = [0.0f32; F_GLOBAL];
                            let mut asm = [false; MAX_PLAYERS];
                            encode_afterstate_observation(&s_after, registry, &mut axs, &mut axg, &mut asm);
                            let after_seed = slot.rng.next_u64();
                            let moments =
                                compute_after_flip_moments(&s_after, registry, AFTER_FLIP_K, after_seed);

                            unsafe {
                                after_valid_ptr.write(i, true);
                                let seat_slice = after_seat_ptr
                                    .slice_mut(i * MAX_PLAYERS * F_SEAT, MAX_PLAYERS * F_SEAT);
                                for k in 0..MAX_PLAYERS {
                                    seat_slice[k * F_SEAT..(k + 1) * F_SEAT]
                                        .copy_from_slice(&axs[k]);
                                }
                                after_global_ptr
                                    .slice_mut(i * F_GLOBAL, F_GLOBAL)
                                    .copy_from_slice(&axg);
                                after_sm_ptr
                                    .slice_mut(i * MAX_PLAYERS, MAX_PLAYERS)
                                    .copy_from_slice(&asm);
                                let mom_slice = after_mom_ptr.slice_mut(
                                    i * MAX_PLAYERS * AFTER_FLIP_MOMENTS_DIM,
                                    MAX_PLAYERS * AFTER_FLIP_MOMENTS_DIM,
                                );
                                for k in 0..MAX_PLAYERS {
                                    mom_slice[k * AFTER_FLIP_MOMENTS_DIM
                                        ..(k + 1) * AFTER_FLIP_MOMENTS_DIM]
                                        .copy_from_slice(&moments[k]);
                                }
                            }
                        } else {
                            unsafe {
                                after_valid_ptr.write(i, false);
                                after_seat_ptr
                                    .slice_mut(i * MAX_PLAYERS * F_SEAT, MAX_PLAYERS * F_SEAT)
                                    .fill(0.0);
                                after_global_ptr
                                    .slice_mut(i * F_GLOBAL, F_GLOBAL)
                                    .fill(0.0);
                                after_sm_ptr
                                    .slice_mut(i * MAX_PLAYERS, MAX_PLAYERS)
                                    .fill(false);
                                after_mom_ptr
                                    .slice_mut(
                                        i * MAX_PLAYERS * AFTER_FLIP_MOMENTS_DIM,
                                        MAX_PLAYERS * AFTER_FLIP_MOMENTS_DIM,
                                    )
                                    .fill(0.0);
                            }
                        }

                        if meta.done {
                            let eval_seed = slot.rng.next_u64();
                            let (p_vec, final_mean_fame) = evaluate_terminal_win_probs(
                                &slot.rl.game,
                                registry,
                                m_flips,
                                eval_seed,
                            );
                            let term_n = slot.rl.game.num_players as usize;
                            let margin = compute_final_fame_margin(term_n, &final_mean_fame);
                            let term_round = slot.rl.game.round as i32;
                            unsafe {
                                p_vec_ptr
                                    .slice_mut(i * MAX_PLAYERS, MAX_PLAYERS)
                                    .copy_from_slice(&p_vec);
                                nff_ptr
                                    .slice_mut(i * MAX_PLAYERS, MAX_PLAYERS)
                                    .copy_from_slice(&final_mean_fame);
                                margin_ptr
                                    .slice_mut(i * MAX_PLAYERS, MAX_PLAYERS)
                                    .copy_from_slice(&margin);
                                flip_ptr.write(i, true);
                                rem_ptr.write(i, 0.0);
                                round_ptr.write(i, term_round);
                            }
                            // Auto-reset completed environment for next episode.
                            slot.reset(registry, season, mix);
                        } else {
                            unsafe {
                                p_vec_ptr.slice_mut(i * MAX_PLAYERS, MAX_PLAYERS).fill(0.0);
                                margin_ptr.slice_mut(i * MAX_PLAYERS, MAX_PLAYERS).fill(0.0);
                                flip_ptr.write(i, meta.flip_occurred);
                                let nff_slice = nff_ptr.slice_mut(i * MAX_PLAYERS, MAX_PLAYERS);
                                if meta.flip_occurred {
                                    for s in 0..MAX_PLAYERS {
                                        nff_slice[s] = meta.last_flip_fame[s] as f32;
                                    }
                                } else {
                                    nff_slice.fill(0.0);
                                }
                                rem_ptr.write(i, -1.0);
                                round_ptr.write(i, slot.rl.game.round as i32);
                            }
                        }

                        write_env_obs(
                            i,
                            &slot.rl,
                            registry,
                            &obs_seat_ptr,
                            &obs_global_ptr,
                            &seat_mask_ptr,
                            &action_mask_ptr,
                            &subphase_ptr,
                            &active_ptr,
                            &n_players_ptr,
                        );
                        None
                    })
            };
            if let Some(p) = pool {
                p.install(work)
            } else {
                work()
            }
        });

        if let Some(msg) = err {
            return Err(PyValueError::new_err(msg));
        }
        self.build_output_dict(py)
    }
}

impl VecEnv {
    fn encode_all_current(&mut self, py: Python<'_>) -> PyResult<()> {
        let obs_seat_ptr = SyncPtr(unsafe { self.obs_seat.bind(py).as_slice_mut()? }.as_mut_ptr());
        let obs_global_ptr = SyncPtr(unsafe { self.obs_global.bind(py).as_slice_mut()? }.as_mut_ptr());
        let seat_mask_ptr = SyncPtr(unsafe { self.seat_mask.bind(py).as_slice_mut()? }.as_mut_ptr());
        let action_mask_ptr = SyncPtr(unsafe { self.action_mask.bind(py).as_slice_mut()? }.as_mut_ptr());
        let subphase_ptr = SyncPtr(unsafe { self.subphase.bind(py).as_slice_mut()? }.as_mut_ptr());
        let active_ptr = SyncPtr(unsafe { self.active_seat.bind(py).as_slice_mut()? }.as_mut_ptr());
        let n_players_ptr = SyncPtr(unsafe { self.num_players.bind(py).as_slice_mut()? }.as_mut_ptr());
        let rem_ptr = SyncPtr(unsafe { self.remaining_rounds.bind(py).as_slice_mut()? }.as_mut_ptr());
        let round_ptr = SyncPtr(unsafe { self.round_number.bind(py).as_slice_mut()? }.as_mut_ptr());

        let registry = &self.registry;
        let envs = &self.envs;
        py.allow_threads(|| {
            envs.par_iter().enumerate().for_each(|(i, slot)| {
                write_env_obs(
                    i,
                    &slot.rl,
                    registry,
                    &obs_seat_ptr,
                    &obs_global_ptr,
                    &seat_mask_ptr,
                    &action_mask_ptr,
                    &subphase_ptr,
                    &active_ptr,
                    &n_players_ptr,
                );
                unsafe {
                    rem_ptr.write(i, -1.0);
                    round_ptr.write(i, slot.rl.game.round as i32);
                }
            });
        });
        Ok(())
    }

    fn build_output_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("obs_seat", self.obs_seat.bind(py))?;
        d.set_item("obs_global", self.obs_global.bind(py))?;
        d.set_item("seat_mask", self.seat_mask.bind(py))?;
        d.set_item("action_mask", self.action_mask.bind(py))?;
        d.set_item("subphase", self.subphase.bind(py))?;
        d.set_item("same_turn_next", self.same_turn_next.bind(py))?;
        d.set_item("hidden_reveal_occurred", self.hidden_reveal_occurred.bind(py))?;
        d.set_item("active_seat", self.active_seat.bind(py))?;
        d.set_item("num_players", self.num_players.bind(py))?;
        d.set_item("done", self.done.bind(py))?;
        d.set_item("p_vec", self.p_vec.bind(py))?;
        d.set_item("next_flip_fame", self.next_flip_fame.bind(py))?;
        d.set_item("flip_occurred", self.flip_occurred.bind(py))?;
        d.set_item("remaining_rounds", self.remaining_rounds.bind(py))?;
        d.set_item("round_number", self.round_number.bind(py))?;

        d.set_item("after_valid", self.after_valid.bind(py))?;
        d.set_item("after_obs_seat", self.after_obs_seat.bind(py))?;
        d.set_item("after_obs_global", self.after_obs_global.bind(py))?;
        d.set_item("after_seat_mask", self.after_seat_mask.bind(py))?;
        d.set_item("after_flip_moments", self.after_flip_moments.bind(py))?;
        d.set_item("final_fame_margin", self.final_fame_margin.bind(py))?;
        Ok(d)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn write_env_obs(
    i: usize,
    rl: &RlState,
    registry: &CardRegistry,
    obs_seat_ptr: &SyncPtr<f32>,
    obs_global_ptr: &SyncPtr<f32>,
    seat_mask_ptr: &SyncPtr<bool>,
    action_mask_ptr: &SyncPtr<bool>,
    subphase_ptr: &SyncPtr<i32>,
    active_ptr: &SyncPtr<i32>,
    n_players_ptr: &SyncPtr<i32>,
) {
    let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
    let mut xg = [0.0f32; F_GLOBAL];
    let mut sm = [false; MAX_PLAYERS];
    let mut am = [false; NUM_ACTIONS];
    rl.encode_observation(registry, &mut xs, &mut xg, &mut sm);
    rl.fill_action_mask(registry, &mut am);

    unsafe {
        let seat_slice = obs_seat_ptr.slice_mut(i * MAX_PLAYERS * F_SEAT, MAX_PLAYERS * F_SEAT);
        for k in 0..MAX_PLAYERS {
            seat_slice[k * F_SEAT..(k + 1) * F_SEAT].copy_from_slice(&xs[k]);
        }
        obs_global_ptr
            .slice_mut(i * F_GLOBAL, F_GLOBAL)
            .copy_from_slice(&xg);
        seat_mask_ptr
            .slice_mut(i * MAX_PLAYERS, MAX_PLAYERS)
            .copy_from_slice(&sm);
        action_mask_ptr
            .slice_mut(i * NUM_ACTIONS, NUM_ACTIONS)
            .copy_from_slice(&am);
        subphase_ptr.write(i, rl.rl_subphase() as i32);
        active_ptr.write(i, rl.game.active_player as i32);
        n_players_ptr.write(i, rl.game.num_players as i32);
    }
}

/// Runs the pure-Rust `PolicyValueNet` (auto-detecting `FTN2` vs `FTN3`) loaded from `.bin` f16 bytes
/// on a batch of observations, returning `(logits, v_vec, v_after)`.
#[pyfunction]
pub fn nn_forward_bin<'py>(
    py: Python<'py>,
    weights_bytes: &[u8],
    obs_seat: PyReadonlyArray3<'py, f32>,
    obs_global: PyReadonlyArray2<'py, f32>,
    seat_mask: PyReadonlyArray2<'py, bool>,
    subphase: PyReadonlyArray1<'py, i32>,
) -> PyResult<(
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
)> {
    let net = PolicyValueNet::from_f16_bytes(weights_bytes).map_err(PyValueError::new_err)?;
    let shape_s = obs_seat.shape();
    let b = shape_s[0];
    if shape_s != [b, MAX_PLAYERS, F_SEAT]
        || obs_global.shape() != [b, F_GLOBAL]
        || seat_mask.shape() != [b, MAX_PLAYERS]
        || subphase.shape() != [b]
    {
        return Err(PyValueError::new_err("input tensor shape mismatch"));
    }
    let xs = obs_seat.as_slice()?;
    let xg = obs_global.as_slice()?;
    let sm = seat_mask.as_slice()?;
    let subs_raw = subphase.as_slice()?;
    let mut subs = Vec::with_capacity(b);
    for &v in subs_raw {
        let sp = RlSubphase::from_u8(v as u8)
            .ok_or_else(|| PyValueError::new_err(format!("invalid subphase {v}")))?;
        subs.push(sp);
    }

    let mut out_logits = vec![0.0f32; b * NUM_ACTIONS];
    let mut out_v = vec![0.0f32; b * MAX_PLAYERS];
    let mut out_v_after = vec![0.0f32; b * MAX_PLAYERS];
    py.allow_threads(|| {
        net.forward_batch_with_v_after(
            xs,
            xg,
            sm,
            &subs,
            b,
            &mut out_logits,
            &mut out_v,
            &mut out_v_after,
        );
    });

    let logits_arr = PyArray2::from_vec2(
        py,
        &out_logits
            .chunks_exact(NUM_ACTIONS)
            .map(|c| c.to_vec())
            .collect::<Vec<_>>(),
    )?;
    let v_arr = PyArray2::from_vec2(
        py,
        &out_v
            .chunks_exact(MAX_PLAYERS)
            .map(|c| c.to_vec())
            .collect::<Vec<_>>(),
    )?;
    let v_after_arr = PyArray2::from_vec2(
        py,
        &out_v_after
            .chunks_exact(MAX_PLAYERS)
            .map(|c| c.to_vec())
            .collect::<Vec<_>>(),
    )?;
    Ok((logits_arr, v_arr, v_after_arr))
}

struct ReanalyzeDecision {
    obs_seat: [[f32; F_SEAT]; MAX_PLAYERS],
    obs_global: [f32; F_GLOBAL],
    seat_mask: [bool; MAX_PLAYERS],
    action_mask: [bool; NUM_ACTIONS],
    subphase: i32,
    pi_search: [f32; NUM_ACTIONS],
    v_search_root: [f32; MAX_PLAYERS],
    z_game: [f32; MAX_PLAYERS],
    active_seat: u8,
    round_num: i32,
    num_players: i32,
}

struct ReanalyzeAfterstate {
    obs_seat: [[f32; F_SEAT]; MAX_PLAYERS],
    obs_global: [f32; F_GLOBAL],
    seat_mask: [bool; MAX_PLAYERS],
    after_z: [f32; MAX_PLAYERS],
}

#[inline]
fn sample_legal_action(
    pi: &[f32; NUM_ACTIONS],
    mask: &[bool; NUM_ACTIONS],
    rng: &mut Xoshiro256PlusPlus,
) -> usize {
    let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let mut cdf = 0.0f64;
    let mut last_legal = 0usize;
    for a in 0..NUM_ACTIONS {
        if mask[a] {
            last_legal = a;
            cdf += (pi[a] as f64).max(0.0);
            if u < cdf {
                return a;
            }
        }
    }
    last_legal
}

#[inline]
fn argmax_legal_action(pi: &[f32; NUM_ACTIONS], mask: &[bool; NUM_ACTIONS]) -> usize {
    let mut best_a = 0usize;
    let mut best_p = f32::NEG_INFINITY;
    for a in 0..NUM_ACTIONS {
        if mask[a] && pi[a] > best_p {
            best_p = pi[a];
            best_a = a;
        }
    }
    best_a
}

#[allow(clippy::too_many_arguments)]
fn run_single_reanalyze_game(
    game_seed: u64,
    season: Season,
    mix: [f64; 4],
    registry: &CardRegistry,
    net: &PolicyValueNet,
    fast_worlds: u32,
    deep_worlds_late: u32,
    m0_crn: f64,
    tau_phase: f64,
    c_scale: f64,
) -> (Vec<ReanalyzeDecision>, Vec<ReanalyzeAfterstate>) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(game_seed);
    let n_players = sample_num_players(&mut rng, mix);
    let m_seed = rng.next_u64();
    let f_seed = rng.next_u64();
    let mut rl = RlState::new(GameState::new(registry, season, n_players, m_seed, f_seed));
    rl.advance_to_decision_or_terminal(registry);

    let cfg_early = SearchV3Config {
        fast_budget_ms: 500.0,
        max_budget_ms: 500.0,
        fast_worlds: fast_worlds.max(1),
        max_deep_worlds: 0,
        tau_phase,
        m0_crn,
        instant_flip_rollouts: 32,
        ..SearchV3Config::default()
    };
    let cfg_late = SearchV3Config {
        fast_budget_ms: 500.0,
        max_budget_ms: if deep_worlds_late > 0 { 15_000.0 } else { 500.0 },
        fast_worlds: fast_worlds.max(1),
        max_deep_worlds: deep_worlds_late,
        deep_batch_worlds: 16.min(deep_worlds_late.max(1)),
        tau_phase,
        m0_crn,
        instant_flip_rollouts: 32,
        ..SearchV3Config::default()
    };

    let mut decisions: Vec<ReanalyzeDecision> = Vec::with_capacity(48);
    let mut afterstates: Vec<ReanalyzeAfterstate> = Vec::with_capacity(10);

    let n = n_players as usize;
    let mut guard = 0u32;
    while !rl.is_terminal() && guard < 1024 {
        guard += 1;
        let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
        let mut xg = [0.0f32; F_GLOBAL];
        let mut sm = [false; MAX_PLAYERS];
        let mut am = [false; NUM_ACTIONS];
        rl.encode_observation(registry, &mut xs, &mut xg, &mut sm);
        rl.fill_action_mask(registry, &mut am);

        let n_legal = am.iter().filter(|&&ok| ok).count();
        if n_legal == 0 {
            break;
        }
        let sub = rl.rl_subphase();

        let mut root_logits = [0.0f32; NUM_ACTIONS];
        let mut rel_v = [0.0f32; MAX_PLAYERS];
        net.forward_one(&xs, &xg, &sm, sub, &mut root_logits, &mut rel_v);
        let v_root = (rel_v[0] as f64).clamp(0.0, 1.0);

        let cfg = if rl.game.round <= 3 { &cfg_early } else { &cfg_late };
        let search_seed = rng.next_u64();
        let advice = advise_search_v3(&rl.game, registry, net, cfg, search_seed);
        let pi_search =
            compute_completed_q_policy(&rl, &root_logits, &am, &advice, v_root, c_scale);

        // Hero receives best candidate win_prob; remaining active seats scale proportionally from root v_vec.
        let v_hero = advice
            .candidates
            .first()
            .map(|c| c.win_prob)
            .filter(|v| v.is_finite())
            .unwrap_or(v_root)
            .clamp(0.0, 1.0);
        let rem = (1.0 - v_hero).max(0.0);
        let mut v_search_root = [0.0f32; MAX_PLAYERS];
        v_search_root[0] = v_hero as f32;
        if n > 1 {
            let opp_sum: f64 = (1..n).map(|k| (rel_v[k] as f64).max(0.0)).sum();
            if opp_sum > 1e-8 {
                for k in 1..n {
                    v_search_root[k] = (rem * (rel_v[k] as f64).max(0.0) / opp_sum) as f32;
                }
            } else {
                let share = (rem / ((n - 1) as f64)) as f32;
                for k in 1..n {
                    v_search_root[k] = share;
                }
            }
        }

        let active_seat = rl.game.active_player;
        let round_num = rl.game.round as i32;

        // Sample proportionally from pi_search on Rounds 1-4 for trajectory diversity, argmax on Round 5+.
        let chosen_action = if rl.game.round <= 4 {
            sample_legal_action(&pi_search, &am, &mut rng)
        } else {
            argmax_legal_action(&pi_search, &am)
        };

        decisions.push(ReanalyzeDecision {
            obs_seat: xs,
            obs_global: xg,
            seat_mask: sm,
            action_mask: am,
            subphase: sub as i32,
            pi_search,
            v_search_root,
            z_game: [0.0f32; MAX_PLAYERS],
            active_seat,
            round_num,
            num_players: n_players as i32,
        });

        match rl.step_with_afterstate(registry, chosen_action) {
            Ok((meta, after_opt)) => {
                if let Some(s_after) = after_opt {
                    let mut axs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
                    let mut axg = [0.0f32; F_GLOBAL];
                    let mut asm = [false; MAX_PLAYERS];
                    encode_afterstate_observation(&s_after, registry, &mut axs, &mut axg, &mut asm);
                    afterstates.push(ReanalyzeAfterstate {
                        obs_seat: axs,
                        obs_global: axg,
                        seat_mask: asm,
                        after_z: [0.0f32; MAX_PLAYERS],
                    });
                }
                if meta.done {
                    break;
                }
            }
            Err(_) => break,
        }
    }

    let (z_abs, _) = evaluate_terminal_win_probs(&rl.game, registry, 64, rng.next_u64());
    for dec in &mut decisions {
        let active = dec.active_seat as usize;
        let mut z_rot = [0.0f32; MAX_PLAYERS];
        for k in 0..n {
            z_rot[k] = z_abs[(active + k) % n];
        }
        dec.z_game = z_rot;
    }
    for after in &mut afterstates {
        after.after_z = z_abs;
    }

    (decisions, afterstates)
}

/// Multi-threaded Rust Stage 2 Reanalyze self-play data generator.
/// Runs phase-allocated `advise_search_v3` (fast-only R1-3, 2-round deepening R4+),
/// computes Gumbel MuZero completed-Q policy targets, samples R1-4 / argmax R5+,
/// captures pre-Flip afterstates, and backfills terminal `z_game` onto all decisions and afterstates.
#[pyfunction]
#[pyo3(signature = (
    bin_bytes,
    num_games,
    seed=42,
    season="s2",
    player_mix=[0.50, 0.25, 0.20, 0.05],
    fast_worlds=16,
    deep_worlds_late=16,
    m0_crn=2.0,
    tau_phase=0.010,
    c_scale=15.0,
    num_threads=0
))]
#[allow(clippy::too_many_arguments)]
pub fn generate_reanalyze_batch(
    py: Python<'_>,
    bin_bytes: &[u8],
    num_games: usize,
    seed: u64,
    season: &str,
    player_mix: [f64; 4],
    fast_worlds: u32,
    deep_worlds_late: u32,
    m0_crn: f64,
    tau_phase: f64,
    c_scale: f64,
    num_threads: usize,
) -> PyResult<Py<PyDict>> {
    let net = PolicyValueNet::from_f16_bytes(bin_bytes).map_err(PyValueError::new_err)?;
    let season_enum = parse_season(season)?;
    let mix_sum: f64 = player_mix.iter().sum();
    if mix_sum <= 0.0 || player_mix.iter().any(|&p| !p.is_finite() || p < 0.0) {
        return Err(PyValueError::new_err("invalid player_mix probabilities"));
    }
    let mix = [
        player_mix[0] / mix_sum,
        player_mix[1] / mix_sum,
        player_mix[2] / mix_sum,
        player_mix[3] / mix_sum,
    ];

    let threads = if num_threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        num_threads
    }
    .min(num_games.max(1));

    let registry = CardRegistry::new();
    let mut game_results: Vec<(usize, Vec<ReanalyzeDecision>, Vec<ReanalyzeAfterstate>)> =
        py.allow_threads(|| {
            if num_games == 0 {
                return Vec::new();
            }
            let next_game = AtomicUsize::new(0);
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(threads);
                for _ in 0..threads {
                    let next_ref = &next_game;
                    let reg_ref = &registry;
                    let net_ref = &net;
                    handles.push(s.spawn(move || {
                        let mut local = Vec::new();
                        loop {
                            let g = next_ref.fetch_add(1, Ordering::Relaxed);
                            if g >= num_games {
                                break;
                            }
                            let g_seed = splitmix64(
                                seed ^ ((g as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                            );
                            let (decs, afters) = run_single_reanalyze_game(
                                g_seed,
                                season_enum,
                                mix,
                                reg_ref,
                                net_ref,
                                fast_worlds,
                                deep_worlds_late,
                                m0_crn,
                                tau_phase,
                                c_scale,
                            );
                            local.push((g, decs, afters));
                        }
                        local
                    }));
                }
                let mut merged = Vec::with_capacity(num_games);
                for h in handles {
                    merged.extend(h.join().expect("reanalyze worker thread panicked"));
                }
                merged.sort_unstable_by_key(|(g, _, _)| *g);
                merged
            })
        });

    let total_m: usize = game_results.iter().map(|(_, d, _)| d.len()).sum();
    let total_k: usize = game_results.iter().map(|(_, _, a)| a.len()).sum();

    let obs_seat = PyArray3::<f32>::zeros(py, [total_m, MAX_PLAYERS, F_SEAT], false);
    let obs_global = PyArray2::<f32>::zeros(py, [total_m, F_GLOBAL], false);
    let seat_mask = PyArray2::<bool>::zeros(py, [total_m, MAX_PLAYERS], false);
    let action_mask = PyArray2::<bool>::zeros(py, [total_m, NUM_ACTIONS], false);
    let subphase = PyArray1::<i32>::zeros(py, [total_m], false);
    let pi_search = PyArray2::<f32>::zeros(py, [total_m, NUM_ACTIONS], false);
    let v_search_root = PyArray2::<f32>::zeros(py, [total_m, MAX_PLAYERS], false);
    let z_game = PyArray2::<f32>::zeros(py, [total_m, MAX_PLAYERS], false);
    let round_num = PyArray1::<i32>::zeros(py, [total_m], false);
    let num_players = PyArray1::<i32>::zeros(py, [total_m], false);

    let after_obs_seat = PyArray3::<f32>::zeros(py, [total_k, MAX_PLAYERS, F_SEAT], false);
    let after_obs_global = PyArray2::<f32>::zeros(py, [total_k, F_GLOBAL], false);
    let after_seat_mask = PyArray2::<bool>::zeros(py, [total_k, MAX_PLAYERS], false);
    let after_z = PyArray2::<f32>::zeros(py, [total_k, MAX_PLAYERS], false);

    {
        let obs_seat_s = unsafe { obs_seat.as_slice_mut()? };
        let obs_global_s = unsafe { obs_global.as_slice_mut()? };
        let seat_mask_s = unsafe { seat_mask.as_slice_mut()? };
        let action_mask_s = unsafe { action_mask.as_slice_mut()? };
        let subphase_s = unsafe { subphase.as_slice_mut()? };
        let pi_search_s = unsafe { pi_search.as_slice_mut()? };
        let v_search_root_s = unsafe { v_search_root.as_slice_mut()? };
        let z_game_s = unsafe { z_game.as_slice_mut()? };
        let round_num_s = unsafe { round_num.as_slice_mut()? };
        let num_players_s = unsafe { num_players.as_slice_mut()? };

        let after_seat_s = unsafe { after_obs_seat.as_slice_mut()? };
        let after_global_s = unsafe { after_obs_global.as_slice_mut()? };
        let after_sm_s = unsafe { after_seat_mask.as_slice_mut()? };
        let after_z_s = unsafe { after_z.as_slice_mut()? };

        let mut mi = 0usize;
        let mut ki = 0usize;
        for (_, decs, afters) in game_results.drain(..) {
            for dec in decs {
                let s_base = mi * MAX_PLAYERS * F_SEAT;
                for s in 0..MAX_PLAYERS {
                    obs_seat_s[s_base + s * F_SEAT..s_base + (s + 1) * F_SEAT]
                        .copy_from_slice(&dec.obs_seat[s]);
                }
                obs_global_s[mi * F_GLOBAL..(mi + 1) * F_GLOBAL].copy_from_slice(&dec.obs_global);
                seat_mask_s[mi * MAX_PLAYERS..(mi + 1) * MAX_PLAYERS]
                    .copy_from_slice(&dec.seat_mask);
                action_mask_s[mi * NUM_ACTIONS..(mi + 1) * NUM_ACTIONS]
                    .copy_from_slice(&dec.action_mask);
                subphase_s[mi] = dec.subphase;
                pi_search_s[mi * NUM_ACTIONS..(mi + 1) * NUM_ACTIONS]
                    .copy_from_slice(&dec.pi_search);
                v_search_root_s[mi * MAX_PLAYERS..(mi + 1) * MAX_PLAYERS]
                    .copy_from_slice(&dec.v_search_root);
                z_game_s[mi * MAX_PLAYERS..(mi + 1) * MAX_PLAYERS].copy_from_slice(&dec.z_game);
                round_num_s[mi] = dec.round_num;
                num_players_s[mi] = dec.num_players;
                mi += 1;
            }
            for after in afters {
                let s_base = ki * MAX_PLAYERS * F_SEAT;
                for s in 0..MAX_PLAYERS {
                    after_seat_s[s_base + s * F_SEAT..s_base + (s + 1) * F_SEAT]
                        .copy_from_slice(&after.obs_seat[s]);
                }
                after_global_s[ki * F_GLOBAL..(ki + 1) * F_GLOBAL]
                    .copy_from_slice(&after.obs_global);
                after_sm_s[ki * MAX_PLAYERS..(ki + 1) * MAX_PLAYERS]
                    .copy_from_slice(&after.seat_mask);
                after_z_s[ki * MAX_PLAYERS..(ki + 1) * MAX_PLAYERS]
                    .copy_from_slice(&after.after_z);
                ki += 1;
            }
        }
    }

    let d = PyDict::new(py);
    d.set_item("obs_seat", obs_seat)?;
    d.set_item("obs_global", obs_global)?;
    d.set_item("seat_mask", seat_mask)?;
    d.set_item("action_mask", action_mask)?;
    d.set_item("subphase", subphase)?;
    d.set_item("pi_search", pi_search)?;
    d.set_item("v_search_root", v_search_root)?;
    d.set_item("z_game", z_game)?;
    d.set_item("round_num", round_num)?;
    d.set_item("num_players", num_players)?;

    d.set_item("after_obs_seat", after_obs_seat)?;
    d.set_item("after_obs_global", after_obs_global)?;
    d.set_item("after_seat_mask", after_seat_mask)?;
    d.set_item("after_z", after_z)?;
    Ok(d.unbind())
}

#[pymodule]
fn fliptoons_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VecEnv>()?;
    m.add_function(wrap_pyfunction!(nn_forward_bin, m)?)?;
    m.add_function(wrap_pyfunction!(generate_reanalyze_batch, m)?)?;
    m.add("F_SEAT", F_SEAT)?;
    m.add("F_GLOBAL", F_GLOBAL)?;
    m.add("NUM_ACTIONS", NUM_ACTIONS)?;
    m.add("MAX_PLAYERS", MAX_PLAYERS)?;
    m.add("CARD_BINS", CARD_BINS)?;
    m.add_class::<vec_env_v4::VecEnvV4>()?;
    m.add_function(wrap_pyfunction!(vec_env_v4::eval_ftn4_bin_parity, m)?)?;
    m.add_function(wrap_pyfunction!(vec_env_v4::get_static_card_props_v4, m)?)?;
    m.add_function(wrap_pyfunction!(vec_env_v4::generate_reanalyze_v4_batch, m)?)?;
    Ok(())
}
