use std::fs;
use std::time::Instant;

use fliptoons_core::card::{CardId, CardRegistry, Season, StarterMode, NUM_CARDS};
use fliptoons_core::deck::{CardInstance, DeckBuf};
use fliptoons_core::deck_summary::{DeckEvalContext, DeckSummary};
use fliptoons_core::nn::PolicyValueNet;
use fliptoons_core::nn_v4::{NnScratchV4, PolicyValueNetV4, FTN4_MAGIC};
use fliptoons_core::rl::{
    advance_phases_capturing_afterstate, encode_observation_from_seat, evaluate_terminal_win_probs,
    rl_subphase_of, RlState, RlSubphase, F_GLOBAL, F_SEAT, NUM_ACTIONS,
};
use fliptoons_core::rl_v4::{
    encode_afterstate_observation_v4_into, encode_observation_v4_with_raccoon_into,
    fill_legal_action_mask_v4, index_to_action_v4_with_raccoon, ObsV4, ACT_PASS_V4,
    ACT_RACCOON_PILE_START_V4, NUM_ACTIONS_V4,
};
use fliptoons_core::rng::{splitmix64, SplitRng, Xoshiro256PlusPlus};
use fliptoons_core::solver::evaluate_deck_flip_ev;
use fliptoons_core::state::{Action, GameConfig, GameState, Phase, SubPhase, MAX_PLAYERS};

const S2_AFTERSTATES_PER_N: usize = 100; // 300 total across 2P/3P/4P
const RB_K_SMALL: usize = 32;
const RB_K_ORACLE: usize = 256;
const CALIB_TOTAL_STATES: usize = 5_000;
const CALIB_ORACLE_ROLLOUTS: u32 = 256;

#[derive(Clone)]
struct SampledAfterstate {
    state: GameState,
    num_players: usize,
    round: u32,
}

#[derive(Default)]
struct RegStats {
    n: u64,
    sum_pred: f64,
    sum_true: f64,
    sum_true_sq: f64,
    sum_sq_err: f64,
    sum_abs_err: f64,
}

impl RegStats {
    fn push(&mut self, pred: f64, truth: f64) {
        self.n += 1;
        self.sum_pred += pred;
        self.sum_true += truth;
        self.sum_true_sq += truth * truth;
        let err = pred - truth;
        self.sum_sq_err += err * err;
        self.sum_abs_err += err.abs();
    }

    fn mae(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.sum_abs_err / (self.n as f64)
        }
    }

    fn rmse(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            (self.sum_sq_err / (self.n as f64)).sqrt()
        }
    }

    fn r2(&self) -> f64 {
        if self.n < 2 {
            return 0.0;
        }
        let nf = self.n as f64;
        let mean_y = self.sum_true / nf;
        let ss_tot = (self.sum_true_sq - nf * mean_y * mean_y).max(1e-12);
        1.0 - self.sum_sq_err / ss_tot
    }
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn sample_policy_action(
    logits: &[f32; NUM_ACTIONS],
    mask: &[bool; NUM_ACTIONS],
    temp: f32,
    rng: &mut Xoshiro256PlusPlus,
) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for i in 0..NUM_ACTIONS {
        if mask[i] && logits[i] > best_val {
            best_val = logits[i];
            best_idx = i;
        }
    }
    if temp <= 0.0 {
        return best_idx;
    }
    let inv_t = 1.0f32 / temp;
    let mut probs = [0.0f32; NUM_ACTIONS];
    let mut sum = 0.0f32;
    for i in 0..NUM_ACTIONS {
        if mask[i] {
            let p = ((logits[i] - best_val) * inv_t).exp();
            probs[i] = p;
            sum += p;
        }
    }
    if !sum.is_finite() || sum <= 0.0 {
        return best_idx;
    }
    let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let mut target = (u as f32) * sum;
    let mut last_legal = best_idx;
    for i in 0..NUM_ACTIONS {
        if mask[i] {
            last_legal = i;
            target -= probs[i];
            if target <= 0.0 {
                return i;
            }
        }
    }
    last_legal
}

enum DiagNet {
    V23(PolicyValueNet),
    V4 {
        net: PolicyValueNetV4,
        structural_only: bool,
    },
}

fn sample_policy_action_v4(
    logits: &[f32; NUM_ACTIONS_V4],
    mask: &[bool; NUM_ACTIONS_V4],
    temp: f32,
    rng: &mut Xoshiro256PlusPlus,
) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for i in 0..NUM_ACTIONS_V4 {
        if mask[i] && logits[i] > best_val {
            best_val = logits[i];
            best_idx = i;
        }
    }
    if temp <= 0.0 {
        return best_idx;
    }
    let inv_t = 1.0f32 / temp;
    let mut probs = [0.0f32; NUM_ACTIONS_V4];
    let mut sum = 0.0f32;
    for i in 0..NUM_ACTIONS_V4 {
        if mask[i] {
            let p = ((logits[i] - best_val) * inv_t).exp();
            probs[i] = p;
            sum += p;
        }
    }
    if !sum.is_finite() || sum <= 0.0 {
        return best_idx;
    }
    let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let mut target = (u as f32) * sum;
    let mut last_legal = best_idx;
    for i in 0..NUM_ACTIONS_V4 {
        if mask[i] {
            last_legal = i;
            target -= probs[i];
            if target <= 0.0 {
                return i;
            }
        }
    }
    last_legal
}

fn rotate_state_seats(state: &GameState, shift: usize) -> GameState {
    let mut rot = *state;
    let n = state.num_players as usize;
    let shift = shift % n;
    for s in 0..n {
        rot.players[(s + shift) % n] = state.players[s];
    }
    rot.first_player = (((state.first_player as usize) + shift) % n) as u8;
    rot.active_player = (((state.active_player as usize) + shift) % n) as u8;
    rot.critics_choice = state
        .critics_choice
        .map(|c| (((c as usize) + shift) % n) as u8);
    rot
}

fn eval_v_after_from_seat(
    net: &DiagNet,
    registry: &CardRegistry,
    state: &GameState,
    perspective_seat: usize,
) -> [f64; MAX_PLAYERS] {
    let mut abs_v = [0.0f64; MAX_PLAYERS];
    let n = state.num_players as usize;
    match net {
        DiagNet::V23(v23) => {
            let mut x_seat = [[0.0f32; F_SEAT]; MAX_PLAYERS];
            let mut x_global = [0.0f32; F_GLOBAL];
            let mut seat_mask = [false; MAX_PLAYERS];
            encode_observation_from_seat(
                state,
                registry,
                perspective_seat,
                None,
                &mut x_seat,
                &mut x_global,
                &mut seat_mask,
            );
            let rel_v = v23.forward_v_after(&x_seat, &x_global, &seat_mask);
            let p = perspective_seat % n;
            for k in 0..n {
                abs_v[(p + k) % n] = rel_v[k] as f64;
            }
        }
        DiagNet::V4 {
            net: v4,
            structural_only,
        } => {
            let shift = perspective_seat % n;
            let eval_state = if shift == 0 {
                *state
            } else {
                rotate_state_seats(state, shift)
            };
            let mut obs = ObsV4::zeroed();
            let mut scratch = NnScratchV4::new(1);
            encode_afterstate_observation_v4_into(&eval_state, registry, *structural_only, &mut obs);
            let rel_v = v4.forward_v_after(&obs, &mut scratch);
            // `rel_v[r]` corresponds to seat `(eval_state.first_player + r) % n` in `eval_state`,
            // which holds original seat `(state.first_player + r) % n`.
            let orig_first = (state.first_player as usize) % n;
            for r in 0..n {
                abs_v[(orig_first + r) % n] = rel_v[r] as f64;
            }
        }
    }
    abs_v
}

/// Samples `S2_AFTERSTATES_PER_N` regular pre-Flip afterstates per player count (`2P/3P/4P`, 300 total)
/// by rolling out `net` self-play games and sampling across rounds R1–R7.
fn sample_s2_afterstates(
    net: &DiagNet,
    registry: &CardRegistry,
    seed: u64,
) -> Vec<SampledAfterstate> {
    let mut out = Vec::with_capacity(S2_AFTERSTATES_PER_N * 3);

    for &n_u8 in &[2u8, 3u8, 4u8] {
        let n = n_u8 as usize;
        let mut collected = 0usize;
        let mut game_idx = 0u64;

        while collected < S2_AFTERSTATES_PER_N {
            game_idx += 1;
            let g_seed = splitmix64(
                seed ^ ((n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ game_idx.wrapping_mul(0xBF58_476D_1CE4_E5B9),
            );
            let m_seed = splitmix64(g_seed ^ 0xA5A5_5A5A_F0F0_0F0F);
            let f_seed = splitmix64(g_seed ^ 0x5A5A_A5A5_0F0F_F0F0);
            let mut p_rng = Xoshiro256PlusPlus::seed_from_u64(splitmix64(g_seed ^ 0x1357_2468));

            let mut game_afterstates: Vec<SampledAfterstate> = Vec::new();
            match net {
                DiagNet::V23(v23) => {
                    let mut rl = RlState::new(GameState::new(
                        registry,
                        Season::Season2,
                        n_u8,
                        m_seed,
                        f_seed,
                    ));
                    rl.advance_to_decision_or_terminal(registry);

                    let mut x_seat = [[0.0f32; F_SEAT]; MAX_PLAYERS];
                    let mut x_global = [0.0f32; F_GLOBAL];
                    let mut seat_mask = [false; MAX_PLAYERS];
                    let mut mask = [false; NUM_ACTIONS];
                    let mut logits = [0.0f32; NUM_ACTIONS];
                    let mut v_dec = [0.0f32; MAX_PLAYERS];

                    while !rl.is_terminal() && rl.game.round <= 12 {
                        rl.encode_observation(registry, &mut x_seat, &mut x_global, &mut seat_mask);
                        rl.fill_action_mask(registry, &mut mask);
                        v23.forward_one(
                            &x_seat,
                            &x_global,
                            &seat_mask,
                            rl.rl_subphase(),
                            &mut logits,
                            &mut v_dec,
                        );
                        let act = sample_policy_action(&logits, &mask, 0.5, &mut p_rng);
                        match rl.step_with_afterstate(registry, act) {
                            Ok((_, Some(after))) if after.phase == Phase::Flip => {
                                game_afterstates.push(SampledAfterstate {
                                    state: after,
                                    num_players: n,
                                    round: after.round,
                                });
                            }
                            Ok(_) => {}
                            Err(_) => break,
                        }
                    }
                }
                DiagNet::V4 {
                    net: v4,
                    structural_only,
                } => {
                    let mut g = GameState::new(registry, Season::Season2, n_u8, m_seed, f_seed);
                    let _ = advance_phases_capturing_afterstate(&mut g, registry);
                    let mut obs = ObsV4::zeroed();
                    let mut scratch = NnScratchV4::new(1);
                    let mut mask = [false; NUM_ACTIONS_V4];

                    while !matches!(g.phase, Phase::GameOver | Phase::FinalFlip) && g.round <= 12 {
                        let persp = g.active_player as usize;
                        let action_opt = if rl_subphase_of(&g, None) == RlSubphase::RaccoonPile {
                            fill_legal_action_mask_v4(&g, None, registry, &mut mask);
                            encode_observation_v4_with_raccoon_into(
                                &g,
                                persp,
                                None,
                                registry,
                                *structural_only,
                                &mut obs,
                            );
                            let (logits, _) = v4.forward(&obs, &mut scratch);
                            let pile_act = sample_policy_action_v4(&logits, &mask, 0.5, &mut p_rng);
                            if pile_act == ACT_PASS_V4 {
                                Some(Action::RaccoonChoose(None))
                            } else {
                                let rel_seat = pile_act - ACT_RACCOON_PILE_START_V4;
                                let abs_pile = ((persp + rel_seat) % n) as u8;
                                fill_legal_action_mask_v4(&g, Some(abs_pile), registry, &mut mask);
                                encode_observation_v4_with_raccoon_into(
                                    &g,
                                    persp,
                                    Some(abs_pile),
                                    registry,
                                    *structural_only,
                                    &mut obs,
                                );
                                let (logits2, _) = v4.forward(&obs, &mut scratch);
                                let card_act =
                                    sample_policy_action_v4(&logits2, &mask, 0.5, &mut p_rng);
                                index_to_action_v4_with_raccoon(
                                    &g,
                                    card_act,
                                    persp,
                                    Some(abs_pile),
                                    registry,
                                )
                            }
                        } else {
                            fill_legal_action_mask_v4(&g, None, registry, &mut mask);
                            encode_observation_v4_with_raccoon_into(
                                &g,
                                persp,
                                None,
                                registry,
                                *structural_only,
                                &mut obs,
                            );
                            let (logits, _) = v4.forward(&obs, &mut scratch);
                            let act_idx = sample_policy_action_v4(&logits, &mask, 0.5, &mut p_rng);
                            index_to_action_v4_with_raccoon(&g, act_idx, persp, None, registry)
                        };

                        let Some(act) = action_opt else {
                            break;
                        };
                        if g.apply_action(registry, act).is_err() {
                            break;
                        }
                        let (_, _, after_opt) = advance_phases_capturing_afterstate(&mut g, registry);
                        if let Some(after) = after_opt {
                            if after.phase == Phase::Flip {
                                game_afterstates.push(SampledAfterstate {
                                    state: after,
                                    num_players: n,
                                    round: after.round,
                                });
                            }
                        }
                    }
                }
            }

            if !game_afterstates.is_empty() {
                let pick = p_rng.gen_range_usize(game_afterstates.len());
                out.push(game_afterstates.swap_remove(pick));
                collected += 1;
            }
        }
    }

    out
}

/// Evaluates `k` independent post-Flip `V_dec` vectors from `afterstate` using batched NN forward passes.
fn eval_post_flip_v_dec_mean(
    net: &DiagNet,
    registry: &CardRegistry,
    afterstate: &GameState,
    k_flips: usize,
    base_seed: u64,
) -> [f64; MAX_PLAYERS] {
    let n = afterstate.num_players as usize;
    let mut sum_v = [0.0f64; MAX_PLAYERS];

    match net {
        DiagNet::V23(v23) => {
            let mut dec_x_seat: Vec<f32> = Vec::with_capacity(k_flips * MAX_PLAYERS * F_SEAT);
            let mut dec_x_global: Vec<f32> = Vec::with_capacity(k_flips * F_GLOBAL);
            let mut dec_seat_mask: Vec<bool> = Vec::with_capacity(k_flips * MAX_PLAYERS);
            let mut dec_subphases: Vec<RlSubphase> = Vec::with_capacity(k_flips);
            let mut dec_active: Vec<usize> = Vec::with_capacity(k_flips);

            let mut xs_buf = [[0.0f32; F_SEAT]; MAX_PLAYERS];
            let mut xg_buf = [0.0f32; F_GLOBAL];
            let mut sm_buf = [false; MAX_PLAYERS];

            for j in 0..k_flips {
                let f_seed = splitmix64(base_seed ^ (j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let m_seed = splitmix64(f_seed ^ 0xA5A5_5A5A_F0F0_0F0F);

                let mut g = *afterstate;
                g.rng = SplitRng::new(m_seed, f_seed);
                g.toon_deck.shuffle(&mut g.rng.market_rng);

                let mut rl_post = RlState::new(g);
                rl_post.advance_to_decision_or_terminal(registry);

                if rl_post.is_terminal() {
                    let (p_term, _) = evaluate_terminal_win_probs(
                        &rl_post.game,
                        registry,
                        64,
                        splitmix64(f_seed ^ 0xCAFE),
                    );
                    for s in 0..n {
                        sum_v[s] += p_term[s] as f64;
                    }
                } else {
                    rl_post.encode_observation(registry, &mut xs_buf, &mut xg_buf, &mut sm_buf);
                    for seat_row in &xs_buf {
                        dec_x_seat.extend_from_slice(seat_row);
                    }
                    dec_x_global.extend_from_slice(&xg_buf);
                    dec_seat_mask.extend_from_slice(&sm_buf);
                    dec_subphases.push(rl_post.rl_subphase());
                    dec_active.push(rl_post.game.active_player as usize);
                }
            }

            let b = dec_subphases.len();
            if b > 0 {
                let mut out_logits = vec![0.0f32; b * NUM_ACTIONS];
                let mut out_v_dec = vec![0.0f32; b * MAX_PLAYERS];
                v23.forward_batch(
                    &dec_x_seat,
                    &dec_x_global,
                    &dec_seat_mask,
                    &dec_subphases,
                    b,
                    &mut out_logits,
                    &mut out_v_dec,
                );
                for i in 0..b {
                    let active = dec_active[i];
                    let v_slice = &out_v_dec[i * MAX_PLAYERS..(i + 1) * MAX_PLAYERS];
                    for rel in 0..n {
                        sum_v[(active + rel) % n] += v_slice[rel] as f64;
                    }
                }
            }
        }
        DiagNet::V4 {
            net: v4,
            structural_only,
        } => {
            let mut dec_obs: Vec<ObsV4> = Vec::with_capacity(k_flips);
            let mut dec_active: Vec<usize> = Vec::with_capacity(k_flips);

            for j in 0..k_flips {
                let f_seed = splitmix64(base_seed ^ (j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let m_seed = splitmix64(f_seed ^ 0xA5A5_5A5A_F0F0_0F0F);

                let mut g = *afterstate;
                g.rng = SplitRng::new(m_seed, f_seed);
                g.toon_deck.shuffle(&mut g.rng.market_rng);

                let mut rl_post = RlState::new(g);
                rl_post.advance_to_decision_or_terminal(registry);

                if rl_post.is_terminal() {
                    let (p_term, _) = evaluate_terminal_win_probs(
                        &rl_post.game,
                        registry,
                        64,
                        splitmix64(f_seed ^ 0xCAFE),
                    );
                    for s in 0..n {
                        sum_v[s] += p_term[s] as f64;
                    }
                } else {
                    let active = rl_post.game.active_player as usize;
                    let mut obs = ObsV4::zeroed();
                    encode_observation_v4_with_raccoon_into(
                        &rl_post.game,
                        active,
                        None,
                        registry,
                        *structural_only,
                        &mut obs,
                    );
                    dec_obs.push(obs);
                    dec_active.push(active);
                }
            }

            let b = dec_obs.len();
            if b > 0 {
                let mut scratch = NnScratchV4::new(b);
                let mut out_logits = vec![[0.0f32; NUM_ACTIONS_V4]; b];
                let mut out_v_dec = vec![[0.0f32; MAX_PLAYERS]; b];
                v4.forward_batch(&dec_obs, &mut scratch, &mut out_logits, &mut out_v_dec);
                for i in 0..b {
                    let active = dec_active[i];
                    for rel in 0..n {
                        sum_v[(active + rel) % n] += out_v_dec[i][rel] as f64;
                    }
                }
            }
        }
    }

    let inv_k = 1.0 / (k_flips as f64);
    for s in 0..n {
        sum_v[s] *= inv_k;
    }
    sum_v
}

/// Builds a player's full shuffled deck (`deck + grid`) matching Cleanup before next Flip.
fn build_full_player_deck(state: &GameState, seat: usize) -> DeckBuf {
    let p = &state.players[seat];
    let mut d = p.deck;
    for stack in &p.grid.stacks {
        for gc in stack.as_slice() {
            d.push_bottom(gc.to_instance());
        }
    }
    d
}

/// Samples a diverse set of Market decision states for `season` using a hire-biased random rollout
/// so decks span early, mid, and late-game compositions across 2P/3P/4P.
fn sample_calibration_states(
    registry: &CardRegistry,
    season: Season,
    target_count: usize,
    seed: u64,
) -> Vec<GameState> {
    let mut states = Vec::with_capacity(target_count);
    let mut game_idx = 0u64;

    while states.len() < target_count {
        game_idx += 1;
        let num_players = [2u8, 3u8, 4u8][(game_idx as usize) % 3];
        let g_seed = splitmix64(
            seed ^ ((season as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95))
                ^ game_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15),
        );
        let m_seed = splitmix64(g_seed ^ 0xA5A5_5A5A_F0F0_0F0F);
        let f_seed = splitmix64(g_seed ^ 0x5A5A_A5A5_0F0F_F0F0);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(splitmix64(g_seed ^ 0x1111_2222_3333_4444));

        let mut cfg = GameConfig::new(season, num_players);
        if season == Season::Combined {
            cfg.starter_mode = StarterMode::RandomPerPlayer;
        }
        if season != Season::Season2 && (game_idx % 4 == 0) {
            cfg.include_pig = true;
        }

        let mut st = GameState::new_with_config(registry, cfg, m_seed, f_seed);
        let mut game_cands: Vec<GameState> = Vec::new();
        let mut steps = 0u32;

        loop {
            st.advance_until_decision(registry);
            if st.phase == Phase::GameOver || st.round > 10 || steps > 200 {
                break;
            }
            if st.phase == Phase::Market && st.subphase == SubPhase::MarketAction {
                game_cands.push(st);
            }
            let legal = st.legal_actions(registry, false);
            if legal.is_empty() {
                break;
            }
            // Prefer non-pass market actions (80% chance) so decks build rich card synergies.
            let non_pass_cnt = legal
                .iter()
                .filter(|a| !matches!(a, Action::PassMarketTurn))
                .count();
            let chosen = if non_pass_cnt > 0 && rng.gen_range_usize(10) < 8 {
                let mut pick = rng.gen_range_usize(non_pass_cnt);
                let mut selected = legal[0];
                for &a in &legal {
                    if !matches!(a, Action::PassMarketTurn) {
                        if pick == 0 {
                            selected = a;
                            break;
                        }
                        pick -= 1;
                    }
                }
                selected
            } else {
                legal[rng.gen_range_usize(legal.len())]
            };
            if st.apply_action(registry, chosen).is_err() {
                break;
            }
            steps += 1;
        }

        // Take up to 3 distinct states per game to maximize deck diversity.
        let take = 3usize.min(game_cands.len()).min(target_count - states.len());
        for _ in 0..take {
            let idx = rng.gen_range_usize(game_cands.len());
            states.push(game_cands.swap_remove(idx));
        }
    }

    states
}

pub fn run_diag_f3(weights_path: &str, seed: u64, structural_only: bool) -> Result<(), String> {
    let t_total = Instant::now();
    let bytes = fs::read(weights_path)
        .map_err(|e| format!("Failed to read weights '{weights_path}': {e}"))?;
    let net = if bytes.len() >= 4 && bytes[..4] == FTN4_MAGIC {
        let v4 = PolicyValueNetV4::from_bytes(&bytes)
            .map_err(|e| format!("Failed to parse FTN4 weights '{weights_path}': {e}"))?;
        println!(
            "=== F3 DIAGNOSTIC SUITE === weights={weights_path} format=FTN4 arch_variant={} structural_only={structural_only} params={} seed={seed}",
            v4.arch_variant(),
            v4.param_count()
        );
        DiagNet::V4 {
            net: v4,
            structural_only,
        }
    } else {
        let v23 = PolicyValueNet::from_f16_bytes(&bytes)
            .map_err(|e| format!("Failed to parse weights '{weights_path}': {e}"))?;
        println!(
            "=== F3 DIAGNOSTIC SUITE === weights={weights_path} format=FTN2/3 is_v3={} params={} seed={seed}",
            v23.is_v3(),
            v23.param_count()
        );
        DiagNet::V23(v23)
    };
    let registry = CardRegistry::default();

    // ------------------------------------------------------------------------
    // Collect 300 S2 afterstates (100 each 2P/3P/4P) for Diagnostics 1, 2, 3
    // ------------------------------------------------------------------------
    let t_samp = Instant::now();
    let afterstates = sample_s2_afterstates(&net, &registry, seed);
    println!(
        "\n[Setup] Sampled {} S2 pre-Flip afterstates (2P/3P/4P x {}) in {:.2}s",
        afterstates.len(),
        S2_AFTERSTATES_PER_N,
        t_samp.elapsed().as_secs_f64()
    );

    // ------------------------------------------------------------------------
    // Diagnostic 1: V_after seat asymmetry on v3-Gen2
    // ------------------------------------------------------------------------
    let t_d1 = Instant::now();
    let mut asym_by_n: [Vec<f64>; 5] = Default::default(); // indices 2, 3, 4
    let mut asym_all: Vec<f64> = Vec::new();
    let mut asym_first_vs_0: Vec<f64> = Vec::new();
    let mut v_after_0_cache: Vec<[f64; MAX_PLAYERS]> = Vec::with_capacity(afterstates.len());

    for item in &afterstates {
        let n = item.num_players;
        let v0 = eval_v_after_from_seat(&net, &registry, &item.state, 0);
        v_after_0_cache.push(v0);

        let first = item.state.first_player as usize;
        for k in 1..n {
            let vk = eval_v_after_from_seat(&net, &registry, &item.state, k);
            for s in 0..n {
                let diff = (vk[s] - v0[s]).abs();
                asym_by_n[n].push(diff);
                asym_all.push(diff);
                if k == first {
                    asym_first_vs_0.push(diff);
                }
            }
        }
    }

    println!(
        "\n[F3.1] V_after Seat Asymmetry |V_after_rot[s] - V_after_0[s]| ({:.2}s)",
        t_d1.elapsed().as_secs_f64()
    );
    println!("  scope       | pairs |    mean |     p95 |     max");
    let [_, _, a2, a3, a4] = &mut asym_by_n;
    for (label, vals) in [
        ("2P (all k)", a2),
        ("3P (all k)", a3),
        ("4P (all k)", a4),
        ("ALL (all k)", &mut asym_all),
        ("first vs 0", &mut asym_first_vs_0),
    ] {
        vals.sort_by(|a, b| a.total_cmp(b));
        let mean = if vals.is_empty() {
            0.0
        } else {
            vals.iter().sum::<f64>() / (vals.len() as f64)
        };
        let p95 = percentile_sorted(vals, 0.95);
        let max_v = vals.last().copied().unwrap_or(0.0);
        println!(
            "  {label:11} | {:5} | {mean:7.5} | {p95:7.5} | {max_v:7.5}",
            vals.len()
        );
    }

    // ------------------------------------------------------------------------
    // Diagnostic 2 & 3: K=32 RB variance vs 256-Flip oracle & V_dec - V_after offset
    // ------------------------------------------------------------------------
    let t_d23 = Instant::now();
    let mut rb_by_n: [RegStats; 5] = Default::default();
    let mut rb_all = RegStats::default();

    // Round buckets R1..R7+ (index 0 => R1, ..., index 6 => R7+)
    #[derive(Default)]
    struct RoundOffsetAcc {
        states: u64,
        seat_pairs: u64,
        sum_signed_seat0: f64,
        sum_signed_first: f64,
        sum_signed_leader: f64,
        sum_abs_all: f64,
        sum_sq_all: f64,
    }
    let mut round_acc: [RoundOffsetAcc; 7] = Default::default();
    let mut round_all = RoundOffsetAcc::default();

    for (idx, item) in afterstates.iter().enumerate() {
        let n = item.num_players;
        let s_seed_32 = splitmix64(
            seed ^ 0xF302_0000_0000_0032u64 ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        );
        let s_seed_256 = splitmix64(
            seed ^ 0xF302_0000_0000_0256u64 ^ (idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9),
        );

        let v_rb32 = eval_post_flip_v_dec_mean(&net, &registry, &item.state, RB_K_SMALL, s_seed_32);
        let v_oracle =
            eval_post_flip_v_dec_mean(&net, &registry, &item.state, RB_K_ORACLE, s_seed_256);

        for s in 0..n {
            rb_by_n[n].push(v_rb32[s], v_oracle[s]);
            rb_all.push(v_rb32[s], v_oracle[s]);
        }

        // Calibration offset: post-Flip E[V_dec] - pre-Flip V_after
        let v_after = v_after_0_cache[idx];
        let first = item.state.first_player as usize;
        let mut leader = 0usize;
        for s in 1..n {
            if v_after[s] > v_after[leader] {
                leader = s;
            }
        }

        let r_bucket = (item.round.saturating_sub(1) as usize).min(6);
        for acc in [&mut round_acc[r_bucket], &mut round_all] {
            acc.states += 1;
            acc.sum_signed_seat0 += v_oracle[0] - v_after[0];
            acc.sum_signed_first += v_oracle[first] - v_after[first];
            acc.sum_signed_leader += v_oracle[leader] - v_after[leader];
            for s in 0..n {
                let d = v_oracle[s] - v_after[s];
                acc.seat_pairs += 1;
                acc.sum_abs_all += d.abs();
                acc.sum_sq_all += d * d;
            }
        }
    }

    println!(
        "\n[F3.2] K={} Rao-Blackwellized V_after vs K={} Oracle ({:.2}s)",
        RB_K_SMALL,
        RB_K_ORACLE,
        t_d23.elapsed().as_secs_f64()
    );
    println!("  scope | pairs |    RMSE |     MAE |      R2");
    for (label, st) in [
        ("2P", &rb_by_n[2]),
        ("3P", &rb_by_n[3]),
        ("4P", &rb_by_n[4]),
        ("ALL", &rb_all),
    ] {
        println!(
            "  {label:5} | {:5} | {:7.5} | {:7.5} | {:7.5}",
            st.n,
            st.rmse(),
            st.mae(),
            st.r2()
        );
    }

    println!("\n[F3.3] V_dec (256-Flip Oracle) - V_after Calibration Offset by Round (R1-R7+)");
    println!("  round | states | bias(s0) | bias(1st) | bias(lead) |     MAE |    RMSE");
    for r in 0..7 {
        let acc = &round_acc[r];
        let label = if r < 6 {
            format!("R{}", r + 1)
        } else {
            "R7+".to_string()
        };
        if acc.states == 0 {
            println!("  {label:5} |      0 |      n/a |       n/a |        n/a |     n/a |     n/a");
        } else {
            let sf = acc.states as f64;
            let pf = acc.seat_pairs as f64;
            println!(
                "  {label:5} | {:6} | {:+8.5} | {:+9.5} | {:+10.5} | {:7.5} | {:7.5}",
                acc.states,
                acc.sum_signed_seat0 / sf,
                acc.sum_signed_first / sf,
                acc.sum_signed_leader / sf,
                acc.sum_abs_all / pf,
                (acc.sum_sq_all / pf).sqrt()
            );
        }
    }
    if round_all.states > 0 {
        let sf = round_all.states as f64;
        let pf = round_all.seat_pairs as f64;
        println!(
            "  ALL   | {:6} | {:+8.5} | {:+9.5} | {:+10.5} | {:7.5} | {:7.5}",
            round_all.states,
            round_all.sum_signed_seat0 / sf,
            round_all.sum_signed_first / sf,
            round_all.sum_signed_leader / sf,
            round_all.sum_abs_all / pf,
            (round_all.sum_sq_all / pf).sqrt()
        );
    }

    // ------------------------------------------------------------------------
    // Diagnostic 4: 5,000-state DeckSummary calibration across S1, S2, Combined
    // ------------------------------------------------------------------------
    let t_d4 = Instant::now();
    let mode_specs: [(&str, Season, usize); 3] = [
        ("S1", Season::Season1, CALIB_TOTAL_STATES / 3 + 1),
        ("S2", Season::Season2, CALIB_TOTAL_STATES / 3 + 1),
        ("Combined", Season::Combined, CALIB_TOTAL_STATES - 2 * (CALIB_TOTAL_STATES / 3 + 1)),
    ];

    let mut all_ev_stats = RegStats::default();
    let mut all_delta_stats = RegStats::default();
    let mut all_lat_us: Vec<f64> = Vec::with_capacity(CALIB_TOTAL_STATES);
    let mut card_resid_cnt = [0u64; NUM_CARDS];
    let mut card_resid_signed = [0.0f64; NUM_CARDS];
    let mut card_resid_abs = [0.0f64; NUM_CARDS];

    println!(
        "\n[F3.4] DeckSummary Calibration ({CALIB_TOTAL_STATES} states vs evaluate_deck_flip_ev({CALIB_ORACLE_ROLLOUTS}))"
    );
    println!(
        "  mode     | states | R2(EV) | MAE(EV) | RMSE(EV) | deltas | R2(dEV) | MAE(dEV) | med_us | p95_us"
    );

    for (mode_idx, &(mode_name, season, count)) in mode_specs.iter().enumerate() {
        let states = sample_calibration_states(
            &registry,
            season,
            count,
            splitmix64(seed ^ 0xF304_0000_0000_0000 ^ (mode_idx as u64)),
        );
        let mut ev_stats = RegStats::default();
        let mut delta_stats = RegStats::default();
        let mut mode_lat_us: Vec<f64> = Vec::with_capacity(states.len());
        let mut hire_rng = Xoshiro256PlusPlus::seed_from_u64(splitmix64(
            seed ^ 0xD317_A000 ^ (mode_idx as u64),
        ));

        for (i, st) in states.iter().enumerate() {
            let seat = st.active_player as usize;
            let player = &st.players[seat];
            let full_deck = build_full_player_deck(st, seat);
            let ctx = DeckEvalContext::from_state_solo(st, &registry);

            // Benchmark DeckSummary::from_player + eval_fame_moments (10x batch to beat clock quantization).
            let t0 = Instant::now();
            let mut summary = DeckSummary::empty();
            let mut moments = Default::default();
            for _ in 0..10 {
                summary = DeckSummary::from_player(player, &registry);
                moments = summary.eval_fame_moments(&ctx, &registry);
            }
            let lat_us = (t0.elapsed().as_nanos() as f64) / 10_000.0;
            mode_lat_us.push(lat_us);
            all_lat_us.push(lat_us);

            let flip_seed = splitmix64(
                seed ^ 0xF304_1234_0000_0000
                    ^ ((mode_idx as u64) << 32)
                    ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            );
            let oracle_base = evaluate_deck_flip_ev(
                &registry,
                &full_deck,
                &player.dismissed,
                st.active_market(),
                Some(&st.toon_deck),
                CALIB_ORACLE_ROLLOUTS,
                flip_seed,
            )
            .mean_fame;

            let pred_ev = moments.mean_fame as f64;
            ev_stats.push(pred_ev, oracle_base);
            all_ev_stats.push(pred_ev, oracle_base);

            let err = pred_ev - oracle_base;
            for cid_idx in 0..NUM_CARDS {
                if summary.counts[cid_idx] > 0 {
                    card_resid_cnt[cid_idx] += 1;
                    card_resid_signed[cid_idx] += err;
                    card_resid_abs[cid_idx] += err.abs();
                }
            }

            // Evaluate up to 2 legal market hires using CRN paired flip_seed.
            let slot_cnt = st.market_slot_count();
            let mut legal_slots = [0usize; 7];
            let mut legal_len = 0usize;
            if player.actions_remaining > 0 {
                for slot in 0..slot_cnt {
                    if st.market[slot].is_some() && player.spendable_fame >= st.market_price(slot) {
                        legal_slots[legal_len] = slot;
                        legal_len += 1;
                    }
                }
            }
            let num_eval_hires = legal_len.min(2);
            for h in 0..num_eval_hires {
                let pick = h + hire_rng.gen_range_usize(legal_len - h);
                legal_slots.swap(h, pick);
                let slot = legal_slots[h];
                let Some(ci) = st.market[slot] else { continue };

                let mut market_after = st.market;
                market_after[slot] = None;
                let ctx_after = ctx.without_market_slot(ci.card, &market_after[..slot_cnt]);
                let pred_after = summary
                    .with_added(ci.card, &registry)
                    .eval_fame_moments(&ctx_after, &registry)
                    .mean_fame as f64;
                let pred_delta = pred_after - pred_ev;

                let mut deck_after = full_deck;
                deck_after.push_bottom(CardInstance::new(ci.card, 60_000));
                let oracle_after = evaluate_deck_flip_ev(
                    &registry,
                    &deck_after,
                    &player.dismissed,
                    &market_after[..slot_cnt],
                    Some(&st.toon_deck),
                    CALIB_ORACLE_ROLLOUTS,
                    flip_seed,
                )
                .mean_fame;
                let true_delta = oracle_after - oracle_base;

                delta_stats.push(pred_delta, true_delta);
                all_delta_stats.push(pred_delta, true_delta);
            }
        }

        mode_lat_us.sort_by(|a, b| a.total_cmp(b));
        println!(
            "  {mode_name:8} | {:6} | {:6.4} | {:7.4} | {:8.4} | {:6} | {:7.4} | {:8.4} | {:6.2} | {:6.2}",
            ev_stats.n,
            ev_stats.r2(),
            ev_stats.mae(),
            ev_stats.rmse(),
            delta_stats.n,
            delta_stats.r2(),
            delta_stats.mae(),
            percentile_sorted(&mode_lat_us, 0.50),
            percentile_sorted(&mode_lat_us, 0.95),
        );
    }

    all_lat_us.sort_by(|a, b| a.total_cmp(b));
    let med_us = percentile_sorted(&all_lat_us, 0.50);
    let p95_us = percentile_sorted(&all_lat_us, 0.95);
    println!(
        "  ALL      | {:6} | {:6.4} | {:7.4} | {:8.4} | {:6} | {:7.4} | {:8.4} | {:6.2} | {:6.2}",
        all_ev_stats.n,
        all_ev_stats.r2(),
        all_ev_stats.mae(),
        all_ev_stats.rmse(),
        all_delta_stats.n,
        all_delta_stats.r2(),
        all_delta_stats.mae(),
        med_us,
        p95_us,
    );

    // Top-10 worst-case card residuals (by MAE when card is in deck, min 20 occurrences).
    let mut card_rows: Vec<(usize, u64, f64, f64)> = (0..NUM_CARDS)
        .filter(|&c| card_resid_cnt[c] >= 20)
        .map(|c| {
            let n = card_resid_cnt[c] as f64;
            (c, card_resid_cnt[c], card_resid_signed[c] / n, card_resid_abs[c] / n)
        })
        .collect();
    card_rows.sort_by(|a, b| b.3.total_cmp(&a.3));

    println!(
        "\n  Top-10 Card Residuals (DeckSummary - Oracle256, {:.2}s):",
        t_d4.elapsed().as_secs_f64()
    );
    println!("  card            | count |    bias |     MAE");
    for &(cid_idx, cnt, bias, mae) in card_rows.iter().take(10) {
        let name = registry.get(CardId(cid_idx as u8)).name;
        println!("  {name:15} | {:5} | {:+7.4} | {:7.4}", cnt, bias, mae);
    }

    let pass_r2 = all_ev_stats.r2() >= 0.90;
    let pass_delta = all_delta_stats.r2() >= 0.85;
    let pass_mae = all_ev_stats.mae() < 1.2;
    let pass_lat = med_us <= 4.0;
    let overall_pass = pass_r2 && pass_delta && pass_mae && pass_lat;

    println!(
        "\n[F3 GATE VERDICT] {} | R2(EV)={:.4} (>=0.90:{}) R2(dEV)={:.4} (>=0.85:{}) MAE={:.4} (<1.20:{}) med_us={:.2} (<=4.00:{}) | total_elapsed={:.2}s",
        if overall_pass { "PASS" } else { "FAIL" },
        all_ev_stats.r2(),
        pass_r2,
        all_delta_stats.r2(),
        pass_delta,
        all_ev_stats.mae(),
        pass_mae,
        med_us,
        pass_lat,
        t_total.elapsed().as_secs_f64()
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ftn4_diag_f3_v_after_is_rotation_invariant_and_rb_finite() {
        let registry = CardRegistry::default();
        for &arch in &[0u32, 1u32] {
            let v4 = PolicyValueNetV4::new_deterministic(55 + arch as u64, arch).unwrap();
            let net = DiagNet::V4 {
                net: v4,
                structural_only: arch == 0,
            };
            let mut g = GameState::new(&registry, Season::Season2, 3, 101, 202);
            let _ = advance_phases_capturing_afterstate(&mut g, &registry);
            // Force a pre-Flip afterstate snapshot by applying pass until Flip.
            let mut after_opt = None;
            for _ in 0..30 {
                if matches!(g.phase, Phase::GameOver | Phase::FinalFlip) {
                    break;
                }
                let legal = g.legal_actions(&registry, false);
                if legal.is_empty() {
                    break;
                }
                let act = legal
                    .iter()
                    .copied()
                    .find(|a| matches!(a, Action::PassMarketTurn))
                    .unwrap_or(legal[0]);
                if g.apply_action(&registry, act).is_err() {
                    break;
                }
                let (_, _, after) = advance_phases_capturing_afterstate(&mut g, &registry);
                if let Some(a) = after {
                    if a.phase == Phase::Flip {
                        after_opt = Some(a);
                        break;
                    }
                }
            }
            let after = after_opt.expect("expected to reach a pre-Flip afterstate");
            let v0 = eval_v_after_from_seat(&net, &registry, &after, 0);
            for k in 1..3 {
                let vk = eval_v_after_from_seat(&net, &registry, &after, k);
                for s in 0..3 {
                    assert!(
                        (vk[s] - v0[s]).abs() < 1e-6,
                        "arch={arch} rot={k} seat={s}: vk={} vs v0={}",
                        vk[s],
                        v0[s]
                    );
                }
            }
            let v_rb = eval_post_flip_v_dec_mean(&net, &registry, &after, 4, 999);
            let sum: f64 = v_rb[0..3].iter().sum();
            assert!((sum - 1.0).abs() < 1e-4, "RB mean must sum to ~1.0, got {sum}");
        }
    }
}
