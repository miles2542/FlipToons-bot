use fliptoons_core::card::{CardRegistry, Season};
use fliptoons_core::nn::PolicyValueNet;
use fliptoons_core::rl::{
    compute_after_flip_moments, compute_final_fame_margin, encode_afterstate_observation,
    evaluate_terminal_win_probs, RlState, RlSubphase, AFTER_FLIP_K, AFTER_FLIP_MOMENTS_DIM,
    CARD_BINS, F_GLOBAL, F_SEAT, NUM_ACTIONS,
};
use fliptoons_core::rng::{splitmix64, Xoshiro256PlusPlus};
use fliptoons_core::state::{GameState, MAX_PLAYERS};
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

#[pymodule]
fn fliptoons_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VecEnv>()?;
    m.add_function(wrap_pyfunction!(nn_forward_bin, m)?)?;
    m.add("F_SEAT", F_SEAT)?;
    m.add("F_GLOBAL", F_GLOBAL)?;
    m.add("NUM_ACTIONS", NUM_ACTIONS)?;
    m.add("MAX_PLAYERS", MAX_PLAYERS)?;
    m.add("CARD_BINS", CARD_BINS)?;
    Ok(())
}
