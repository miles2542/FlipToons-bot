use fliptoons_core::card::{CardId, CardRegistry, Season, StarterMode};
use fliptoons_core::deck::{DeckBuf, DismissedPile};
use fliptoons_core::flip::{execute_player_flip, score_player_grid, ScoreContext};
use fliptoons_core::grid::PlayerGrid;
use fliptoons_core::nn_v4::{NnScratchV4, PolicyValueNetV4};
use fliptoons_core::rl::{
    advance_phases_capturing_afterstate, compute_final_fame_margin, effective_raccoon_pile,
    evaluate_terminal_win_probs, final_flips_are_independent, rl_subphase_of, RlSubphase,
    StepMeta, AFTER_FLIP_K, AFTER_FLIP_MOMENTS_DIM,
};
use fliptoons_core::rl_v4::{
    encode_afterstate_observation_v4_into, encode_observation_v4_with_raccoon_into,
    fill_legal_action_mask_v4, index_to_action_v4_with_raccoon, static_card_props_v4, ObsV4,
    ACT_GRID_TARGET_START_V4, ACT_HORSE_DISCARD_V4, ACT_HORSE_KEEP_V4, ACT_MARKET_START_V4,
    ACT_PASS_V4, ACT_PIG_START_V4, ACT_PIG_TOON_DECK_V4, ACT_RACCOON_CARD_START_V4,
    ACT_RACCOON_PILE_START_V4, CARD_BINS_V4, EMPTY_CARD_ID_V4, F_DISMISS_V4, F_GLOBAL_SCALARS_V4,
    F_MKT_SCALARS_V4, F_SEAT_SCALARS_V4, MARKET_SLOTS_V4, NUM_ACTIONS_V4,
};
use fliptoons_core::rng::{splitmix64, Xoshiro256PlusPlus};
use fliptoons_core::solver::{
    enumerate_market_turn_candidates, evaluate_deck_flip_ev, sanitize_search_state,
    solve_final_flip, TurnCandidate,
};
use fliptoons_core::state::{
    Action, GameConfig, GameState, IllegalActionReason, Phase, SubPhase, CRITICS_CHOICE_BONUS,
    MAX_PLAYERS,
};
use numpy::{
    PyArray1, PyArray2, PyArray3, PyArray4, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyReadonlyArray4, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

pub const NEXT_FLIP_PMF_BINS: usize = 25;
#[allow(dead_code)]
pub const DEFAULT_M_FLIPS_INDEP: u32 = 128;
#[allow(dead_code)]
pub const DEFAULT_M_FLIPS_COUPLED: u32 = 64;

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

/// 147-action RL state wrapper for v4 (mirrors `fliptoons_core::rl::RlState` with v4 action space).
#[derive(Clone, Copy, Debug)]
struct RlStateV4 {
    game: GameState,
    raccoon_selected_pile: Option<u8>,
}

impl RlStateV4 {
    fn new(game: GameState) -> Self {
        Self {
            game,
            raccoon_selected_pile: None,
        }
    }

    #[inline]
    fn is_terminal(&self) -> bool {
        matches!(self.game.phase, Phase::FinalFlip | Phase::GameOver)
    }

    #[inline]
    fn effective_raccoon_pile(&self) -> Option<u8> {
        effective_raccoon_pile(&self.game, self.raccoon_selected_pile)
    }

    #[inline]
    fn rl_subphase(&self) -> RlSubphase {
        rl_subphase_of(&self.game, self.raccoon_selected_pile)
    }

    #[inline]
    fn fill_action_mask(&self, registry: &CardRegistry, mask: &mut [bool; NUM_ACTIONS_V4]) {
        fill_legal_action_mask_v4(&self.game, self.raccoon_selected_pile, registry, mask);
    }

    fn apply_single_canonical_action(
        &mut self,
        registry: &CardRegistry,
        action_id: usize,
    ) -> Result<(bool, bool), IllegalActionReason> {
        if let SubPhase::RaccoonHire { .. } = self.game.subphase {
            if (ACT_RACCOON_PILE_START_V4..ACT_HORSE_KEEP_V4).contains(&action_id) {
                let rel_seat = action_id - ACT_RACCOON_PILE_START_V4;
                let n = self.game.num_players as usize;
                if rel_seat >= n || self.effective_raccoon_pile().is_some() {
                    return Err(IllegalActionReason::InvalidTarget);
                }
                let abs_seat = ((self.game.active_player as usize) + rel_seat) % n;
                if self.game.players[abs_seat].dismissed.is_empty() {
                    return Err(IllegalActionReason::InvalidTarget);
                }
                self.raccoon_selected_pile = Some(abs_seat as u8);
                return Ok((false, false));
            }
        }

        let engine_action = index_to_action_v4_with_raccoon(
            &self.game,
            action_id,
            self.game.active_player as usize,
            self.raccoon_selected_pile,
            registry,
        )
        .ok_or(IllegalActionReason::InvalidTarget)?;

        let prev_toon_len = self.game.toon_deck.len();
        let is_pig_toon = matches!(engine_action, Action::PigPlaceInDeck(None));
        let is_crow_hire = matches!(engine_action, Action::CrowChoose(Some(_)));
        let is_horse_last = matches!(
            self.game.subphase,
            SubPhase::HorseMarketCycle { market_slot, .. } if (market_slot as usize) + 1 >= self.game.market_slot_count()
        );
        let is_pass_turn = matches!(engine_action, Action::PassMarketTurn);

        self.game.apply_action(registry, engine_action)?;
        self.raccoon_selected_pile = None;

        let toon_drew = self.game.toon_deck.len() < prev_toon_len;
        let hidden_reveal = is_pig_toon || ((is_crow_hire || is_horse_last) && toon_drew);
        Ok((hidden_reveal, is_pass_turn))
    }

    fn advance_to_decision_or_terminal(&mut self, registry: &CardRegistry) -> StepMeta {
        let prev_round = self.game.round;
        let prev_phase = self.game.phase;
        let prev_active = self.game.active_player;
        let mut hidden_reveal = false;
        let mut flip_occurred = false;
        let mut last_flip_fame = [0i16; MAX_PLAYERS];
        let mut turn_finished = false;

        loop {
            let (flipped, fames, _) = advance_phases_capturing_afterstate(&mut self.game, registry);
            if flipped {
                flip_occurred = true;
                last_flip_fame = fames;
                turn_finished = true;
            }
            if self.is_terminal() {
                self.raccoon_selected_pile = None;
                return StepMeta {
                    done: true,
                    same_turn_next: false,
                    hidden_reveal_occurred: hidden_reveal,
                    flip_occurred,
                    last_flip_fame,
                };
            }
            if !matches!(self.game.subphase, SubPhase::RaccoonHire { .. }) {
                self.raccoon_selected_pile = None;
            }

            let mut mask = [false; NUM_ACTIONS_V4];
            self.fill_action_mask(registry, &mut mask);
            let mut count = 0usize;
            let mut sole_action = 0usize;
            for (i, &legal) in mask.iter().enumerate() {
                if legal {
                    count += 1;
                    sole_action = i;
                }
            }
            if count == 1 {
                let (rev, ended_turn) = self
                    .apply_single_canonical_action(registry, sole_action)
                    .expect("sole legal canonical v4 action must succeed");
                if rev {
                    hidden_reveal = true;
                }
                if ended_turn {
                    turn_finished = true;
                }
                continue;
            }

            let same_turn_next = !turn_finished
                && self.game.round == prev_round
                && self.game.phase == prev_phase
                && self.game.active_player == prev_active;
            return StepMeta {
                done: false,
                same_turn_next,
                hidden_reveal_occurred: hidden_reveal,
                flip_occurred,
                last_flip_fame,
            };
        }
    }

    fn step_with_afterstate(
        &mut self,
        registry: &CardRegistry,
        action_id: usize,
    ) -> Result<(StepMeta, Option<GameState>), IllegalActionReason> {
        if self.is_terminal() || action_id >= NUM_ACTIONS_V4 {
            return Err(IllegalActionReason::WrongPhase);
        }
        let prev_round = self.game.round;
        let prev_phase = self.game.phase;
        let prev_active = self.game.active_player;

        let (mut hidden_reveal, mut turn_finished) =
            self.apply_single_canonical_action(registry, action_id)?;
        let mut flip_occurred = false;
        let mut last_flip_fame = [0i16; MAX_PLAYERS];
        let mut captured_afterstate: Option<GameState> = None;

        loop {
            let (flipped, fames, after) =
                advance_phases_capturing_afterstate(&mut self.game, registry);
            if after.is_some() {
                captured_afterstate = after;
            }
            if flipped {
                flip_occurred = true;
                last_flip_fame = fames;
                turn_finished = true;
            }
            if self.is_terminal() {
                self.raccoon_selected_pile = None;
                return Ok((
                    StepMeta {
                        done: true,
                        same_turn_next: false,
                        hidden_reveal_occurred: hidden_reveal,
                        flip_occurred,
                        last_flip_fame,
                    },
                    captured_afterstate,
                ));
            }
            if !matches!(self.game.subphase, SubPhase::RaccoonHire { .. }) {
                self.raccoon_selected_pile = None;
            }

            let mut mask = [false; NUM_ACTIONS_V4];
            self.fill_action_mask(registry, &mut mask);
            let mut count = 0usize;
            let mut sole_action = 0usize;
            for (i, &legal) in mask.iter().enumerate() {
                if legal {
                    count += 1;
                    sole_action = i;
                }
            }
            if count == 1 {
                let (rev, ended_turn) = self.apply_single_canonical_action(registry, sole_action)?;
                if rev {
                    hidden_reveal = true;
                }
                if ended_turn {
                    turn_finished = true;
                }
                continue;
            }

            let same_turn_next = !turn_finished
                && self.game.round == prev_round
                && self.game.phase == prev_phase
                && self.game.active_player == prev_active;
            return Ok((
                StepMeta {
                    done: false,
                    same_turn_next,
                    hidden_reveal_occurred: hidden_reveal,
                    flip_occurred,
                    last_flip_fame,
                },
                captured_afterstate,
            ));
        }
    }
}

#[inline]
fn next_unit_f64(rng: &mut Xoshiro256PlusPlus) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn season_to_mode_id(season: Season) -> i32 {
    match season {
        Season::Season1 => 0,
        Season::Season2 => 1,
        Season::Combined => 2,
    }
}

#[inline]
fn sample_season(rng: &mut Xoshiro256PlusPlus, mode_mix: [f64; 3]) -> Season {
    let u = next_unit_f64(rng);
    if u < mode_mix[0] {
        Season::Combined
    } else if u < mode_mix[0] + mode_mix[1] {
        Season::Season2
    } else {
        Season::Season1
    }
}

#[inline]
fn sample_num_players_v4(rng: &mut Xoshiro256PlusPlus, player_mix: [f64; 3]) -> u8 {
    let u = next_unit_f64(rng);
    if u < player_mix[0] {
        2
    } else if u < player_mix[0] + player_mix[1] {
        3
    } else {
        4
    }
}

#[inline]
fn sample_game_config(
    rng: &mut Xoshiro256PlusPlus,
    mode_mix: [f64; 3],
    player_mix: [f64; 3],
) -> GameConfig {
    let season = sample_season(rng, mode_mix);
    let num_players = sample_num_players_v4(rng, player_mix);

    // Combined starters: 65% RandomPerPlayer / 20% Season2 / 15% Season1.
    let starter_mode = match season {
        Season::Combined => {
            let u = next_unit_f64(rng);
            if u < 0.65 {
                StarterMode::RandomPerPlayer
            } else if u < 0.85 {
                StarterMode::Season2
            } else {
                StarterMode::Season1
            }
        }
        Season::Season1 | Season::Season2 => StarterMode::Default,
    };

    // include_pig: 85% false / 15% true (Pig is a Season 1 card; engine filters it out in S2).
    let include_pig = match season {
        Season::Season2 => false,
        Season::Season1 | Season::Combined => next_unit_f64(rng) < 0.15,
    };

    GameConfig {
        season,
        num_players,
        starter_mode,
        include_pig,
        verified_only: false,
    }
}

/// Lightweight per-episode randomized heuristic personality for Tier-3 native `McEvBot` opponents.
#[derive(Clone, Copy, Debug)]
struct McEvPersonality {
    cc_mult: f64,
    bloat_mult: f64,
    var_bias: f64,
    disrupt_mult: f64,
    midgame_rollouts: u32,
    final_flip_rollouts: u32,
    max_candidates: usize,
}

impl McEvPersonality {
    fn sample(rng: &mut Xoshiro256PlusPlus) -> Self {
        Self {
            cc_mult: 0.70 + 0.65 * next_unit_f64(rng),
            bloat_mult: 0.55 + 0.90 * next_unit_f64(rng),
            var_bias: -0.10 + 0.25 * next_unit_f64(rng),
            disrupt_mult: 0.60 + 0.90 * next_unit_f64(rng),
            midgame_rollouts: 16,
            final_flip_rollouts: 48,
            max_candidates: 48,
        }
    }

    fn deck_has_size_scaler(deck: &DeckBuf) -> bool {
        for i in 0..deck.len() {
            if let Some(c) = deck.get(i) {
                if matches!(c.card, CardId::HIPPOPOTAMUS | CardId::CAPYBARA) {
                    return true;
                }
            }
        }
        false
    }

    fn score_midgame_candidate(
        &self,
        base_state: &GameState,
        cand: &TurnCandidate,
        registry: &CardRegistry,
        eval_seed: u64,
    ) -> f64 {
        let hero = base_state.active_player as usize;
        let n = base_state.num_players as usize;

        let stats = evaluate_deck_flip_ev(
            registry,
            &cand.final_decks[hero],
            &cand.final_dismissed[hero],
            &cand.final_market,
            Some(&cand.final_toon_deck),
            self.midgame_rollouts,
            eval_seed,
        );

        let mut max_opp_fame: i16 = 0;
        let mut leader_seat: usize = (hero + 1) % n;
        for s in 0..n {
            if s != hero && base_state.players[s].fame >= max_opp_fame {
                max_opp_fame = base_state.players[s].fame;
                leader_seat = s;
            }
        }

        let opp_pressure = ((max_opp_fame as f64 - 16.0) / 12.0).clamp(0.0, 1.0);
        let round_pressure = ((base_state.round as f64 - 2.0) / 5.0).clamp(0.0, 1.0);
        let depletion_pressure = if base_state.toon_deck.len() <= 8 {
            ((8.0 - base_state.toon_deck.len() as f64) / 8.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let race_pressure = opp_pressure.max(round_pressure).max(depletion_pressure);

        let mut score = stats.mean_fame * (1.0 + 0.15 * race_pressure);
        let cc_weight =
            (4.0 + 6.5 * race_pressure + 1.5 * ((n.saturating_sub(2)) as f64)) * self.cc_mult;
        score += cc_weight * stats.p_ge_30;

        let deck_size = cand.final_decks[hero].len() as f64;
        if !Self::deck_has_size_scaler(&cand.final_decks[hero]) {
            let bloat = (deck_size - 6.0).max(0.0);
            score -= 0.55 * self.bloat_mult * bloat * (1.0 - 0.65 * race_pressure);
        }

        let fame_gap = stats.mean_fame - (max_opp_fame as f64);
        let var_w = if fame_gap < -2.0 {
            0.12 + self.var_bias
        } else if fame_gap > 2.0 {
            -0.08 + self.var_bias
        } else {
            self.var_bias
        };
        score += var_w * stats.std_fame;

        for s in 0..n {
            if s != hero {
                let base_owned = base_state.players[s].total_owned_cards();
                let new_owned = cand.final_decks[s].len();
                if new_owned > base_owned {
                    let added = (new_owned - base_owned) as f64;
                    let base_w = if s == leader_seat { 2.2 } else { 1.2 };
                    score += base_w * self.disrupt_mult * added;
                }
            }
        }
        score
    }

    fn choose_engine_action(
        &self,
        state: &GameState,
        registry: &CardRegistry,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Action {
        let eval_seed = splitmix64(
            rng.next_u64() ^ ((state.round as u64) << 16) ^ (state.active_player as u64),
        );
        let search_state = sanitize_search_state(state, eval_seed);
        let is_final_market_turn = search_state.phase == Phase::Market
            && (search_state.final_flip_triggered || search_state.market_count() == 0);

        if is_final_market_turn {
            let sol = solve_final_flip(
                &search_state,
                registry,
                self.final_flip_rollouts,
                eval_seed,
            );
            if let Some(best) = sol.candidates.first() {
                if let Some(&first) = best.actions.first() {
                    return first;
                }
            }
        } else {
            let (candidates, _) =
                enumerate_market_turn_candidates(&search_state, registry, self.max_candidates);
            if !candidates.is_empty() {
                let mut best_idx = 0usize;
                let mut best_score = f64::NEG_INFINITY;
                for (i, cand) in candidates.iter().enumerate() {
                    let sc = self.score_midgame_candidate(&search_state, cand, registry, eval_seed);
                    if sc > best_score {
                        best_score = sc;
                        best_idx = i;
                    }
                }
                if let Some(&first) = candidates[best_idx].actions.first() {
                    return first;
                }
            }
        }

        let legal = search_state.legal_actions(registry, false);
        legal[0]
    }
}

/// Maps an engine `Action` to a canonical v4 action ID (`0..147`), validating against `mask`.
fn engine_action_to_canonical_v4(
    rl: &RlStateV4,
    action: Action,
    mask: &[bool; NUM_ACTIONS_V4],
) -> usize {
    let state = &rl.game;
    let active = state.active_player as usize;
    let n = state.num_players as usize;
    let sp = rl.rl_subphase();

    let candidate: Option<usize> = match sp {
        RlSubphase::MarketAction => match action {
            Action::HireMarketSlot(slot) if slot < MARKET_SLOTS_V4 => {
                Some(ACT_MARKET_START_V4 + slot)
            }
            Action::DismissGridCard { slot_idx, depth } => state.players[active]
                .grid
                .stacks
                .get(slot_idx)
                .and_then(|st| st.as_slice().get(depth))
                .map(|gc| ACT_GRID_TARGET_START_V4 + gc.card.index()),
            Action::PassMarketTurn => Some(ACT_PASS_V4),
            _ => None,
        },
        RlSubphase::CrowHire => match action {
            Action::CrowChoose(Some(slot)) if slot < MARKET_SLOTS_V4 => {
                Some(ACT_MARKET_START_V4 + slot)
            }
            Action::CrowChoose(None) => Some(ACT_PASS_V4),
            _ => None,
        },
        RlSubphase::PantherDismiss
        | RlSubphase::ButterflyDismiss
        | RlSubphase::SkunkDismiss
        | RlSubphase::AlligatorDismiss => match action {
            Action::TargetGridCard(Some((slot_idx, depth))) => state.players[active]
                .grid
                .stacks
                .get(slot_idx)
                .and_then(|st| st.as_slice().get(depth))
                .map(|gc| ACT_GRID_TARGET_START_V4 + gc.card.index()),
            Action::TargetGridCard(None) => Some(ACT_PASS_V4),
            _ => None,
        },
        RlSubphase::RaccoonPile => match action {
            Action::RaccoonChoose(Some((owner_seat, _))) => {
                let rel = ((owner_seat as usize) + n - active) % n;
                Some(ACT_RACCOON_PILE_START_V4 + rel)
            }
            Action::RaccoonChoose(None) => Some(ACT_PASS_V4),
            _ => None,
        },
        RlSubphase::RaccoonCard => match action {
            Action::RaccoonChoose(Some((owner_seat, dismissed_idx))) => {
                if rl.effective_raccoon_pile() == Some(owner_seat) {
                    state.players[owner_seat as usize]
                        .dismissed
                        .as_slice()
                        .get(dismissed_idx)
                        .map(|ci| ACT_RACCOON_CARD_START_V4 + ci.card.index())
                } else {
                    None
                }
            }
            Action::RaccoonChoose(None) => Some(ACT_PASS_V4),
            _ => None,
        },
        RlSubphase::HorseMarketCycle => match action {
            Action::HorseDiscardSlot(false) => Some(ACT_HORSE_KEEP_V4),
            Action::HorseDiscardSlot(true) => Some(ACT_HORSE_DISCARD_V4),
            _ => None,
        },
        RlSubphase::PigPlacement => match action {
            Action::PigPlaceInDeck(Some(seat)) => {
                let rel = ((seat as usize) + n - active) % n;
                Some(ACT_PIG_START_V4 + rel)
            }
            Action::PigPlaceInDeck(None) => Some(ACT_PIG_TOON_DECK_V4),
            _ => None,
        },
    };

    if let Some(a) = candidate {
        if a < NUM_ACTIONS_V4 && mask[a] {
            return a;
        }
    }
    for (a, &ok) in mask.iter().enumerate() {
        if ok {
            return a;
        }
    }
    ACT_PASS_V4
}

/// Computes Rao-Blackwellized 32-Flip moments `[mean/30, std/15, p_ge_30, cond_mean_ge_30/30]`
/// AND the 25-bin `[0..50]` Fame PMF per active seat `0..N-1` (absolute seat order).
fn compute_after_flip_moments_and_pmf(
    state: &GameState,
    registry: &CardRegistry,
    k_flips: u32,
    seed: u64,
) -> (
    [[f32; AFTER_FLIP_MOMENTS_DIM]; MAX_PLAYERS],
    [[f32; NEXT_FLIP_PMF_BINS]; MAX_PLAYERS],
) {
    let n = state.num_players as usize;
    let k = k_flips.max(1);
    let inv_k = 1.0 / (k as f64);
    let mut moments = [[0.0f32; AFTER_FLIP_MOMENTS_DIM]; MAX_PLAYERS];
    let mut pmf = [[0.0f32; NEXT_FLIP_PMF_BINS]; MAX_PLAYERS];

    if final_flips_are_independent(state) {
        for seat in 0..n {
            let mut base_deck = state.players[seat].deck;
            for stack in &state.players[seat].grid.stacks {
                for gc in stack.as_slice() {
                    base_deck.push_bottom(gc.to_instance());
                }
            }
            base_deck.canonicalize();
            let base_dismissed = state.players[seat].dismissed;
            let cc_bonus = if state.is_final_flip && state.critics_choice == Some(seat as u8) {
                CRITICS_CHOICE_BONUS
            } else {
                0
            };

            let seat_seed = splitmix64(seed ^ ((seat as u64).wrapping_mul(0x9E3779B97F4A7C15)));
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seat_seed);

            let mut sum = 0.0f64;
            let mut sum_sq = 0.0f64;
            let mut ge_30_count = 0u32;
            let mut ge_30_sum = 0.0f64;
            let mut bins = [0.0f64; NEXT_FLIP_PMF_BINS];

            for _ in 0..k {
                let mut deck = base_deck;
                deck.shuffle(&mut rng);
                let mut grid = PlayerGrid::new();
                let mut dismissed = base_dismissed;
                let _ = execute_player_flip(registry, &mut deck, &mut grid, &mut dismissed, None);
                let ctx = ScoreContext {
                    market: &state.market,
                    other_grids: &[],
                    own_deck_remaining: deck.len(),
                    own_dismissed: &dismissed,
                };
                let score_i = score_player_grid(registry, &grid, &ctx) + cc_bonus;
                let score = score_i as f64;
                sum += score;
                sum_sq += score * score;
                if score_i >= 30 {
                    ge_30_count += 1;
                    ge_30_sum += score;
                }
                let bin = (score_i.clamp(0, 49) / 2) as usize;
                bins[bin] += inv_k;
            }

            let mean = sum * inv_k;
            let var = (sum_sq * inv_k - mean * mean).max(0.0);
            let std = var.sqrt();
            let p_ge_30 = (ge_30_count as f64) * inv_k;
            let cond_mean = if ge_30_count > 0 {
                ge_30_sum / (ge_30_count as f64)
            } else {
                0.0
            };
            moments[seat] = [
                (mean / 30.0) as f32,
                (std / 15.0) as f32,
                p_ge_30 as f32,
                (cond_mean / 30.0) as f32,
            ];
            for b in 0..NEXT_FLIP_PMF_BINS {
                pmf[seat][b] = bins[b] as f32;
            }
        }
    } else {
        let mut base_decks = [DeckBuf::new(); MAX_PLAYERS];
        let mut base_dismissed = [DismissedPile::new(); MAX_PLAYERS];
        for s in 0..n {
            let mut d = state.players[s].deck;
            for stack in &state.players[s].grid.stacks {
                for gc in stack.as_slice() {
                    d.push_bottom(gc.to_instance());
                }
            }
            d.canonicalize();
            base_decks[s] = d;
            base_dismissed[s] = state.players[s].dismissed;
        }
        let mut base_toon = state.toon_deck;
        base_toon.canonicalize();

        let mut sums = [0.0f64; MAX_PLAYERS];
        let mut sum_sqs = [0.0f64; MAX_PLAYERS];
        let mut ge_30_counts = [0u32; MAX_PLAYERS];
        let mut ge_30_sums = [0.0f64; MAX_PLAYERS];
        let mut bins = [[0.0f64; NEXT_FLIP_PMF_BINS]; MAX_PLAYERS];
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(splitmix64(seed ^ 0xA24BAED4963EE407));

        for _ in 0..k {
            let mut decks = base_decks;
            let mut dismissed = base_dismissed;
            let mut toon = base_toon;
            toon.shuffle(&mut rng);
            let mut grids = [PlayerGrid::new(); MAX_PLAYERS];

            for offset in 0..n {
                let seat = ((state.first_player as usize) + offset) % n;
                decks[seat].shuffle(&mut rng);
                let _ = execute_player_flip(
                    registry,
                    &mut decks[seat],
                    &mut grids[seat],
                    &mut dismissed[seat],
                    Some(&mut toon),
                );
            }

            for seat in 0..n {
                let mut others_buf: [&PlayerGrid; MAX_PLAYERS] = [&grids[0]; MAX_PLAYERS];
                let mut other_len = 0usize;
                for o in 0..n {
                    if o != seat {
                        others_buf[other_len] = &grids[o];
                        other_len += 1;
                    }
                }
                let ctx = ScoreContext {
                    market: &state.market,
                    other_grids: &others_buf[..other_len],
                    own_deck_remaining: decks[seat].len(),
                    own_dismissed: &dismissed[seat],
                };
                let mut score_i = score_player_grid(registry, &grids[seat], &ctx);
                if state.is_final_flip && state.critics_choice == Some(seat as u8) {
                    score_i += CRITICS_CHOICE_BONUS;
                }
                let sf = score_i as f64;
                sums[seat] += sf;
                sum_sqs[seat] += sf * sf;
                if score_i >= 30 {
                    ge_30_counts[seat] += 1;
                    ge_30_sums[seat] += sf;
                }
                let bin = (score_i.clamp(0, 49) / 2) as usize;
                bins[seat][bin] += inv_k;
            }
        }

        for seat in 0..n {
            let mean = sums[seat] * inv_k;
            let var = (sum_sqs[seat] * inv_k - mean * mean).max(0.0);
            let std = var.sqrt();
            let p_ge_30 = (ge_30_counts[seat] as f64) * inv_k;
            let cond_mean = if ge_30_counts[seat] > 0 {
                ge_30_sums[seat] / (ge_30_counts[seat] as f64)
            } else {
                0.0
            };
            moments[seat] = [
                (mean / 30.0) as f32,
                (std / 15.0) as f32,
                p_ge_30 as f32,
                (cond_mean / 30.0) as f32,
            ];
            for b in 0..NEXT_FLIP_PMF_BINS {
                pmf[seat][b] = bins[seat][b] as f32;
            }
        }
    }

    (moments, pmf)
}

struct EnvSlotV4 {
    rl: RlStateV4,
    rng: Xoshiro256PlusPlus,
    episode_idx: u64,
    mc_ev: McEvPersonality,
}

impl EnvSlotV4 {
    fn new(
        registry: &CardRegistry,
        mode_mix: [f64; 3],
        player_mix: [f64; 3],
        seed: u64,
    ) -> Self {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let cfg = sample_game_config(&mut rng, mode_mix, player_mix);
        let m_seed = rng.next_u64();
        let f_seed = rng.next_u64();
        let mut rl = RlStateV4::new(GameState::new_with_config(registry, cfg, m_seed, f_seed));
        rl.advance_to_decision_or_terminal(registry);
        let mc_ev = McEvPersonality::sample(&mut rng);
        Self {
            rl,
            rng,
            episode_idx: 0,
            mc_ev,
        }
    }

    fn reset(
        &mut self,
        registry: &CardRegistry,
        mode_mix: [f64; 3],
        player_mix: [f64; 3],
    ) {
        self.episode_idx = self.episode_idx.wrapping_add(1);
        let cfg = sample_game_config(&mut self.rng, mode_mix, player_mix);
        let m_seed = self.rng.next_u64();
        let f_seed = self.rng.next_u64();
        self.rl = RlStateV4::new(GameState::new_with_config(registry, cfg, m_seed, f_seed));
        self.rl.advance_to_decision_or_terminal(registry);
        self.mc_ev = McEvPersonality::sample(&mut self.rng);
    }
}

struct ObsV4Ptrs {
    seat_cards: SyncPtr<u8>,
    seat_scalars: SyncPtr<f32>,
    mkt_cards: SyncPtr<u8>,
    mkt_mask: SyncPtr<u8>,
    mkt_scalars: SyncPtr<f32>,
    unseen_cards: SyncPtr<u8>,
    global_scalars: SyncPtr<f32>,
    obs_dismiss: SyncPtr<f32>,
    active_seats: SyncPtr<u8>,
}

impl ObsV4Ptrs {
    #[inline]
    unsafe fn write_obs(&self, i: usize, obs: &ObsV4) {
        let sc_stride = MAX_PLAYERS * 4 * CARD_BINS_V4;
        self.seat_cards
            .slice_mut(i * sc_stride, sc_stride)
            .copy_from_slice(&obs.seat_cards);

        let ss_stride = MAX_PLAYERS * F_SEAT_SCALARS_V4;
        self.seat_scalars
            .slice_mut(i * ss_stride, ss_stride)
            .copy_from_slice(&obs.seat_scalars);

        self.mkt_cards
            .slice_mut(i * MARKET_SLOTS_V4, MARKET_SLOTS_V4)
            .copy_from_slice(&obs.mkt_cards);
        self.mkt_mask
            .slice_mut(i * MARKET_SLOTS_V4, MARKET_SLOTS_V4)
            .copy_from_slice(&obs.mkt_mask);

        let ms_stride = MARKET_SLOTS_V4 * F_MKT_SCALARS_V4;
        self.mkt_scalars
            .slice_mut(i * ms_stride, ms_stride)
            .copy_from_slice(&obs.mkt_scalars);

        self.unseen_cards
            .slice_mut(i * CARD_BINS_V4, CARD_BINS_V4)
            .copy_from_slice(&obs.unseen_cards);
        self.global_scalars
            .slice_mut(i * F_GLOBAL_SCALARS_V4, F_GLOBAL_SCALARS_V4)
            .copy_from_slice(&obs.global_scalars);

        let od_stride = CARD_BINS_V4 * F_DISMISS_V4;
        self.obs_dismiss
            .slice_mut(i * od_stride, od_stride)
            .copy_from_slice(&obs.obs_dismiss);

        self.active_seats.write(i, obs.active_seats);
    }

    #[inline]
    unsafe fn zero_obs(&self, i: usize) {
        let sc_stride = MAX_PLAYERS * 4 * CARD_BINS_V4;
        self.seat_cards.slice_mut(i * sc_stride, sc_stride).fill(0);
        let ss_stride = MAX_PLAYERS * F_SEAT_SCALARS_V4;
        self.seat_scalars
            .slice_mut(i * ss_stride, ss_stride)
            .fill(0.0);
        self.mkt_cards
            .slice_mut(i * MARKET_SLOTS_V4, MARKET_SLOTS_V4)
            .fill(EMPTY_CARD_ID_V4);
        self.mkt_mask
            .slice_mut(i * MARKET_SLOTS_V4, MARKET_SLOTS_V4)
            .fill(0);
        let ms_stride = MARKET_SLOTS_V4 * F_MKT_SCALARS_V4;
        self.mkt_scalars
            .slice_mut(i * ms_stride, ms_stride)
            .fill(0.0);
        self.unseen_cards
            .slice_mut(i * CARD_BINS_V4, CARD_BINS_V4)
            .fill(0);
        self.global_scalars
            .slice_mut(i * F_GLOBAL_SCALARS_V4, F_GLOBAL_SCALARS_V4)
            .fill(0.0);
        let od_stride = CARD_BINS_V4 * F_DISMISS_V4;
        self.obs_dismiss
            .slice_mut(i * od_stride, od_stride)
            .fill(0.0);
        self.active_seats.write(i, 0);
    }
}

fn normalize_mix3(a: f64, b: f64, c: f64, name: &str) -> PyResult<[f64; 3]> {
    let sum = a + b + c;
    if sum <= 0.0 || a < 0.0 || b < 0.0 || c < 0.0 || !sum.is_finite() {
        return Err(PyValueError::new_err(format!(
            "invalid {name} probabilities: ({a}, {b}, {c})"
        )));
    }
    Ok([a / sum, b / sum, c / sum])
}

#[pyclass]
pub struct VecEnvV4 {
    num_envs: usize,
    mode_mix: [f64; 3],
    player_mix: [f64; 3],
    structural_only: bool,
    m_flips_indep: u32,
    m_flips_coupled: u32,
    registry: CardRegistry,
    envs: Vec<EnvSlotV4>,
    pool: Option<rayon::ThreadPool>,

    // Current decision ObsV4 zero-copy NumPy buffers.
    seat_cards: Py<PyArray4<u8>>,
    seat_scalars: Py<PyArray3<f32>>,
    mkt_cards: Py<PyArray2<u8>>,
    mkt_mask: Py<PyArray2<u8>>,
    mkt_scalars: Py<PyArray3<f32>>,
    unseen_cards: Py<PyArray2<u8>>,
    global_scalars: Py<PyArray2<f32>>,
    obs_dismiss: Py<PyArray3<f32>>,
    active_seats: Py<PyArray1<u8>>,

    // Masks & per-step metadata.
    seat_mask: Py<PyArray2<bool>>,
    action_mask: Py<PyArray2<bool>>,
    subphase: Py<PyArray1<i32>>,
    same_turn_next: Py<PyArray1<bool>>,
    hidden_reveal_occurred: Py<PyArray1<bool>>,
    active_seat: Py<PyArray1<i32>>,
    num_players: Py<PyArray1<i32>>,
    env_mode: Py<PyArray1<i32>>,
    done: Py<PyArray1<bool>>,
    p_vec: Py<PyArray2<f32>>,
    next_flip_fame: Py<PyArray2<f32>>,
    flip_occurred: Py<PyArray1<bool>>,
    remaining_rounds: Py<PyArray1<f32>>,
    rem_rounds_bucket: Py<PyArray1<i32>>,
    round_number: Py<PyArray1<i32>>,
    final_fame_margin: Py<PyArray2<f32>>,

    // Pre-Flip canonical afterstate ObsV4 buffers & aux targets (100% of episodes).
    after_valid: Py<PyArray1<bool>>,
    after_first_player: Py<PyArray1<i32>>,
    after_seat_cards: Py<PyArray4<u8>>,
    after_seat_scalars: Py<PyArray3<f32>>,
    after_mkt_cards: Py<PyArray2<u8>>,
    after_mkt_mask: Py<PyArray2<u8>>,
    after_mkt_scalars: Py<PyArray3<f32>>,
    after_unseen_cards: Py<PyArray2<u8>>,
    after_global_scalars: Py<PyArray2<f32>>,
    after_obs_dismiss: Py<PyArray3<f32>>,
    after_active_seats: Py<PyArray1<u8>>,
    after_seat_mask: Py<PyArray2<bool>>,
    after_flip_moments: Py<PyArray3<f32>>,
    after_next_flip_pmf: Py<PyArray3<f32>>,
}

#[pymethods]
impl VecEnvV4 {
    #[new]
    #[pyo3(signature = (
        num_envs,
        seed=42,
        mode_mix=None,
        player_mix=None,
        structural_only=false,
        m_flips_indep=128,
        m_flips_coupled=64,
        num_threads=None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        py: Python<'_>,
        num_envs: usize,
        seed: u64,
        mode_mix: Option<(f64, f64, f64)>,
        player_mix: Option<(f64, f64, f64)>,
        structural_only: bool,
        m_flips_indep: u32,
        m_flips_coupled: u32,
        num_threads: Option<usize>,
    ) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be >= 1"));
        }
        let m_mix = match mode_mix {
            Some((comb, s2, s1)) => normalize_mix3(comb, s2, s1, "mode_mix")?,
            None => [0.40, 0.35, 0.25],
        };
        let p_mix = match player_mix {
            Some((p2, p3, p4)) => normalize_mix3(p2, p3, p4, "player_mix")?,
            None => [0.45, 0.30, 0.25],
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
        let envs: Vec<EnvSlotV4> = (0..num_envs)
            .into_par_iter()
            .map(|i| {
                let env_seed = splitmix64(seed ^ ((i as u64).wrapping_mul(0x9E3779B97F4A7C15)));
                EnvSlotV4::new(&registry, m_mix, p_mix, env_seed)
            })
            .collect();

        let seat_cards =
            PyArray4::<u8>::zeros(py, [num_envs, MAX_PLAYERS, 4, CARD_BINS_V4], false).unbind();
        let seat_scalars =
            PyArray3::<f32>::zeros(py, [num_envs, MAX_PLAYERS, F_SEAT_SCALARS_V4], false).unbind();
        let mkt_cards = PyArray2::<u8>::zeros(py, [num_envs, MARKET_SLOTS_V4], false).unbind();
        let mkt_mask = PyArray2::<u8>::zeros(py, [num_envs, MARKET_SLOTS_V4], false).unbind();
        let mkt_scalars =
            PyArray3::<f32>::zeros(py, [num_envs, MARKET_SLOTS_V4, F_MKT_SCALARS_V4], false)
                .unbind();
        let unseen_cards = PyArray2::<u8>::zeros(py, [num_envs, CARD_BINS_V4], false).unbind();
        let global_scalars =
            PyArray2::<f32>::zeros(py, [num_envs, F_GLOBAL_SCALARS_V4], false).unbind();
        let obs_dismiss =
            PyArray3::<f32>::zeros(py, [num_envs, CARD_BINS_V4, F_DISMISS_V4], false).unbind();
        let active_seats = PyArray1::<u8>::zeros(py, [num_envs], false).unbind();

        let seat_mask = PyArray2::<bool>::zeros(py, [num_envs, MAX_PLAYERS], false).unbind();
        let action_mask = PyArray2::<bool>::zeros(py, [num_envs, NUM_ACTIONS_V4], false).unbind();
        let subphase = PyArray1::<i32>::zeros(py, [num_envs], false).unbind();
        let same_turn_next = PyArray1::<bool>::zeros(py, [num_envs], false).unbind();
        let hidden_reveal_occurred = PyArray1::<bool>::zeros(py, [num_envs], false).unbind();
        let active_seat = PyArray1::<i32>::zeros(py, [num_envs], false).unbind();
        let num_players = PyArray1::<i32>::zeros(py, [num_envs], false).unbind();
        let env_mode = PyArray1::<i32>::zeros(py, [num_envs], false).unbind();
        let done = PyArray1::<bool>::zeros(py, [num_envs], false).unbind();
        let p_vec = PyArray2::<f32>::zeros(py, [num_envs, MAX_PLAYERS], false).unbind();
        let next_flip_fame = PyArray2::<f32>::zeros(py, [num_envs, MAX_PLAYERS], false).unbind();
        let flip_occurred = PyArray1::<bool>::zeros(py, [num_envs], false).unbind();
        let remaining_rounds = PyArray1::<f32>::zeros(py, [num_envs], false).unbind();
        let rem_rounds_bucket = PyArray1::<i32>::zeros(py, [num_envs], false).unbind();
        let round_number = PyArray1::<i32>::zeros(py, [num_envs], false).unbind();
        let final_fame_margin = PyArray2::<f32>::zeros(py, [num_envs, MAX_PLAYERS], false).unbind();

        let after_valid = PyArray1::<bool>::zeros(py, [num_envs], false).unbind();
        let after_first_player = PyArray1::<i32>::zeros(py, [num_envs], false).unbind();
        let after_seat_cards =
            PyArray4::<u8>::zeros(py, [num_envs, MAX_PLAYERS, 4, CARD_BINS_V4], false).unbind();
        let after_seat_scalars =
            PyArray3::<f32>::zeros(py, [num_envs, MAX_PLAYERS, F_SEAT_SCALARS_V4], false).unbind();
        let after_mkt_cards =
            PyArray2::<u8>::zeros(py, [num_envs, MARKET_SLOTS_V4], false).unbind();
        let after_mkt_mask = PyArray2::<u8>::zeros(py, [num_envs, MARKET_SLOTS_V4], false).unbind();
        let after_mkt_scalars =
            PyArray3::<f32>::zeros(py, [num_envs, MARKET_SLOTS_V4, F_MKT_SCALARS_V4], false)
                .unbind();
        let after_unseen_cards =
            PyArray2::<u8>::zeros(py, [num_envs, CARD_BINS_V4], false).unbind();
        let after_global_scalars =
            PyArray2::<f32>::zeros(py, [num_envs, F_GLOBAL_SCALARS_V4], false).unbind();
        let after_obs_dismiss =
            PyArray3::<f32>::zeros(py, [num_envs, CARD_BINS_V4, F_DISMISS_V4], false).unbind();
        let after_active_seats = PyArray1::<u8>::zeros(py, [num_envs], false).unbind();
        let after_seat_mask = PyArray2::<bool>::zeros(py, [num_envs, MAX_PLAYERS], false).unbind();
        let after_flip_moments =
            PyArray3::<f32>::zeros(py, [num_envs, MAX_PLAYERS, AFTER_FLIP_MOMENTS_DIM], false)
                .unbind();
        let after_next_flip_pmf =
            PyArray3::<f32>::zeros(py, [num_envs, MAX_PLAYERS, NEXT_FLIP_PMF_BINS], false).unbind();

        let mut vec_env = Self {
            num_envs,
            mode_mix: m_mix,
            player_mix: p_mix,
            structural_only,
            m_flips_indep: m_flips_indep.max(1),
            m_flips_coupled: m_flips_coupled.max(1),
            registry,
            envs,
            pool,
            seat_cards,
            seat_scalars,
            mkt_cards,
            mkt_mask,
            mkt_scalars,
            unseen_cards,
            global_scalars,
            obs_dismiss,
            active_seats,
            seat_mask,
            action_mask,
            subphase,
            same_turn_next,
            hidden_reveal_occurred,
            active_seat,
            num_players,
            env_mode,
            done,
            p_vec,
            next_flip_fame,
            flip_occurred,
            remaining_rounds,
            rem_rounds_bucket,
            round_number,
            final_fame_margin,
            after_valid,
            after_first_player,
            after_seat_cards,
            after_seat_scalars,
            after_mkt_cards,
            after_mkt_mask,
            after_mkt_scalars,
            after_unseen_cards,
            after_global_scalars,
            after_obs_dismiss,
            after_active_seats,
            after_seat_mask,
            after_flip_moments,
            after_next_flip_pmf,
        };
        vec_env.encode_all_current(py)?;
        Ok(vec_env)
    }

    #[getter]
    pub fn num_envs(&self) -> usize {
        self.num_envs
    }

    #[getter]
    pub fn structural_only(&self) -> bool {
        self.structural_only
    }

    #[getter]
    pub fn mode_mix(&self) -> (f64, f64, f64) {
        (self.mode_mix[0], self.mode_mix[1], self.mode_mix[2])
    }

    /// Updates `(combined, s2, s1)` episode sampling mix at runtime (e.g. Phase A -> Phase B).
    pub fn set_mode_mix(&mut self, combined: f64, s2: f64, s1: f64) -> PyResult<()> {
        self.mode_mix = normalize_mix3(combined, s2, s1, "mode_mix")?;
        Ok(())
    }

    /// Computes native Rust Randomized-Personality McEvBot canonical v4 actions (`0..147`)
    /// in parallel for the specified environment indices (zero GPU cost).
    pub fn select_mc_ev_actions<'py>(
        &mut self,
        py: Python<'py>,
        env_indices: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let req_slice = env_indices.as_slice()?;
        let mut req_indices = Vec::with_capacity(req_slice.len());
        for &idx in req_slice {
            if idx < 0 || (idx as usize) >= self.num_envs {
                return Err(PyValueError::new_err(format!(
                    "env index {idx} out of bounds for num_envs={}",
                    self.num_envs
                )));
            }
            req_indices.push(idx as usize);
        }

        let mut out_actions = vec![ACT_PASS_V4 as i64; req_indices.len()];
        let registry = &self.registry;
        let envs = &mut self.envs;
        let pool = &self.pool;

        let seeds: Vec<u64> = req_indices
            .iter()
            .map(|&ei| envs[ei].rng.next_u64())
            .collect();

        py.allow_threads(|| {
            let envs_ref: &[EnvSlotV4] = envs;
            let mut work = || {
                out_actions
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(k, out_act)| {
                        let ei = req_indices[k];
                        let slot = &envs_ref[ei];
                        let mut local_rng = Xoshiro256PlusPlus::seed_from_u64(seeds[k]);
                        let mut mask = [false; NUM_ACTIONS_V4];
                        slot.rl.fill_action_mask(registry, &mut mask);
                        let eng_act = slot.mc_ev.choose_engine_action(
                            &slot.rl.game,
                            registry,
                            &mut local_rng,
                        );
                        *out_act = engine_action_to_canonical_v4(&slot.rl, eng_act, &mask) as i64;
                    });
            };
            if let Some(p) = pool {
                p.install(work);
            } else {
                work();
            }
        });

        Ok(PyArray1::from_vec(py, out_actions))
    }

    /// Resets all parallel environments and returns a dict of zero-copy NumPy buffers.
    pub fn reset<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let obs_ptrs = self.obs_ptrs(py)?;
        let after_ptrs = self.after_obs_ptrs(py)?;

        let seat_mask_ptr = SyncPtr(unsafe { self.seat_mask.bind(py).as_slice_mut()? }.as_mut_ptr());
        let action_mask_ptr =
            SyncPtr(unsafe { self.action_mask.bind(py).as_slice_mut()? }.as_mut_ptr());
        let subphase_ptr = SyncPtr(unsafe { self.subphase.bind(py).as_slice_mut()? }.as_mut_ptr());
        let same_turn_ptr =
            SyncPtr(unsafe { self.same_turn_next.bind(py).as_slice_mut()? }.as_mut_ptr());
        let reveal_ptr =
            SyncPtr(unsafe { self.hidden_reveal_occurred.bind(py).as_slice_mut()? }.as_mut_ptr());
        let active_ptr = SyncPtr(unsafe { self.active_seat.bind(py).as_slice_mut()? }.as_mut_ptr());
        let n_players_ptr =
            SyncPtr(unsafe { self.num_players.bind(py).as_slice_mut()? }.as_mut_ptr());
        let mode_ptr = SyncPtr(unsafe { self.env_mode.bind(py).as_slice_mut()? }.as_mut_ptr());
        let done_ptr = SyncPtr(unsafe { self.done.bind(py).as_slice_mut()? }.as_mut_ptr());
        let p_vec_ptr = SyncPtr(unsafe { self.p_vec.bind(py).as_slice_mut()? }.as_mut_ptr());
        let nff_ptr =
            SyncPtr(unsafe { self.next_flip_fame.bind(py).as_slice_mut()? }.as_mut_ptr());
        let flip_ptr = SyncPtr(unsafe { self.flip_occurred.bind(py).as_slice_mut()? }.as_mut_ptr());
        let rem_ptr =
            SyncPtr(unsafe { self.remaining_rounds.bind(py).as_slice_mut()? }.as_mut_ptr());
        let rem_bkt_ptr =
            SyncPtr(unsafe { self.rem_rounds_bucket.bind(py).as_slice_mut()? }.as_mut_ptr());
        let round_ptr =
            SyncPtr(unsafe { self.round_number.bind(py).as_slice_mut()? }.as_mut_ptr());
        let margin_ptr =
            SyncPtr(unsafe { self.final_fame_margin.bind(py).as_slice_mut()? }.as_mut_ptr());

        let after_valid_ptr =
            SyncPtr(unsafe { self.after_valid.bind(py).as_slice_mut()? }.as_mut_ptr());
        let after_fp_ptr =
            SyncPtr(unsafe { self.after_first_player.bind(py).as_slice_mut()? }.as_mut_ptr());
        let after_sm_ptr =
            SyncPtr(unsafe { self.after_seat_mask.bind(py).as_slice_mut()? }.as_mut_ptr());
        let after_mom_ptr =
            SyncPtr(unsafe { self.after_flip_moments.bind(py).as_slice_mut()? }.as_mut_ptr());
        let after_pmf_ptr =
            SyncPtr(unsafe { self.after_next_flip_pmf.bind(py).as_slice_mut()? }.as_mut_ptr());

        let registry = &self.registry;
        let mode_mix = self.mode_mix;
        let player_mix = self.player_mix;
        let structural_only = self.structural_only;
        let envs = &mut self.envs;
        let pool = &self.pool;

        py.allow_threads(|| {
            let mut work = || {
                envs.par_iter_mut().enumerate().for_each(|(i, slot)| {
                    slot.reset(registry, mode_mix, player_mix);
                    write_env_obs_v4(
                        i,
                        &slot.rl,
                        registry,
                        structural_only,
                        &obs_ptrs,
                        &seat_mask_ptr,
                        &action_mask_ptr,
                        &subphase_ptr,
                        &active_ptr,
                        &n_players_ptr,
                        &mode_ptr,
                    );
                    unsafe {
                        same_turn_ptr.write(i, false);
                        reveal_ptr.write(i, false);
                        done_ptr.write(i, false);
                        flip_ptr.write(i, false);
                        rem_ptr.write(i, -1.0);
                        rem_bkt_ptr.write(i, -1);
                        round_ptr.write(i, slot.rl.game.round as i32);
                        p_vec_ptr.slice_mut(i * MAX_PLAYERS, MAX_PLAYERS).fill(0.0);
                        nff_ptr.slice_mut(i * MAX_PLAYERS, MAX_PLAYERS).fill(0.0);
                        margin_ptr.slice_mut(i * MAX_PLAYERS, MAX_PLAYERS).fill(0.0);

                        after_valid_ptr.write(i, false);
                        after_fp_ptr.write(i, 0);
                        after_ptrs.zero_obs(i);
                        after_sm_ptr
                            .slice_mut(i * MAX_PLAYERS, MAX_PLAYERS)
                            .fill(false);
                        after_mom_ptr
                            .slice_mut(
                                i * MAX_PLAYERS * AFTER_FLIP_MOMENTS_DIM,
                                MAX_PLAYERS * AFTER_FLIP_MOMENTS_DIM,
                            )
                            .fill(0.0);
                        after_pmf_ptr
                            .slice_mut(
                                i * MAX_PLAYERS * NEXT_FLIP_PMF_BINS,
                                MAX_PLAYERS * NEXT_FLIP_PMF_BINS,
                            )
                            .fill(0.0);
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

    /// Steps all `num_envs` environments in parallel with canonical v4 actions (`0..147`)
    /// (accepts `int64` or `int32` 1D NumPy array) and returns the zero-copy NumPy buffer dict.
    pub fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let act_vec: Vec<usize> = if let Ok(arr64) = actions.extract::<PyReadonlyArray1<'_, i64>>()
        {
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

        let obs_ptrs = self.obs_ptrs(py)?;
        let after_ptrs = self.after_obs_ptrs(py)?;

        let seat_mask_ptr = SyncPtr(unsafe { self.seat_mask.bind(py).as_slice_mut()? }.as_mut_ptr());
        let action_mask_ptr =
            SyncPtr(unsafe { self.action_mask.bind(py).as_slice_mut()? }.as_mut_ptr());
        let subphase_ptr = SyncPtr(unsafe { self.subphase.bind(py).as_slice_mut()? }.as_mut_ptr());
        let same_turn_ptr =
            SyncPtr(unsafe { self.same_turn_next.bind(py).as_slice_mut()? }.as_mut_ptr());
        let reveal_ptr =
            SyncPtr(unsafe { self.hidden_reveal_occurred.bind(py).as_slice_mut()? }.as_mut_ptr());
        let active_ptr = SyncPtr(unsafe { self.active_seat.bind(py).as_slice_mut()? }.as_mut_ptr());
        let n_players_ptr =
            SyncPtr(unsafe { self.num_players.bind(py).as_slice_mut()? }.as_mut_ptr());
        let mode_ptr = SyncPtr(unsafe { self.env_mode.bind(py).as_slice_mut()? }.as_mut_ptr());
        let done_ptr = SyncPtr(unsafe { self.done.bind(py).as_slice_mut()? }.as_mut_ptr());
        let p_vec_ptr = SyncPtr(unsafe { self.p_vec.bind(py).as_slice_mut()? }.as_mut_ptr());
        let nff_ptr =
            SyncPtr(unsafe { self.next_flip_fame.bind(py).as_slice_mut()? }.as_mut_ptr());
        let flip_ptr = SyncPtr(unsafe { self.flip_occurred.bind(py).as_slice_mut()? }.as_mut_ptr());
        let rem_ptr =
            SyncPtr(unsafe { self.remaining_rounds.bind(py).as_slice_mut()? }.as_mut_ptr());
        let rem_bkt_ptr =
            SyncPtr(unsafe { self.rem_rounds_bucket.bind(py).as_slice_mut()? }.as_mut_ptr());
        let round_ptr =
            SyncPtr(unsafe { self.round_number.bind(py).as_slice_mut()? }.as_mut_ptr());
        let margin_ptr =
            SyncPtr(unsafe { self.final_fame_margin.bind(py).as_slice_mut()? }.as_mut_ptr());

        let after_valid_ptr =
            SyncPtr(unsafe { self.after_valid.bind(py).as_slice_mut()? }.as_mut_ptr());
        let after_fp_ptr =
            SyncPtr(unsafe { self.after_first_player.bind(py).as_slice_mut()? }.as_mut_ptr());
        let after_sm_ptr =
            SyncPtr(unsafe { self.after_seat_mask.bind(py).as_slice_mut()? }.as_mut_ptr());
        let after_mom_ptr =
            SyncPtr(unsafe { self.after_flip_moments.bind(py).as_slice_mut()? }.as_mut_ptr());
        let after_pmf_ptr =
            SyncPtr(unsafe { self.after_next_flip_pmf.bind(py).as_slice_mut()? }.as_mut_ptr());

        let registry = &self.registry;
        let mode_mix = self.mode_mix;
        let player_mix = self.player_mix;
        let structural_only = self.structural_only;
        let m_indep = self.m_flips_indep;
        let m_coupled = self.m_flips_coupled;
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
                                    "illegal v4 action {act} in env {i} (subphase={:?}, reason={reason:?})",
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
                            let mut after_obs = ObsV4::zeroed();
                            encode_afterstate_observation_v4_into(
                                &s_after,
                                registry,
                                structural_only,
                                &mut after_obs,
                            );
                            let after_seed = slot.rng.next_u64();
                            let (moments, pmf) = compute_after_flip_moments_and_pmf(
                                &s_after,
                                registry,
                                AFTER_FLIP_K,
                                after_seed,
                            );
                            let after_n = s_after.num_players as usize;
                            let mut asm = [false; MAX_PLAYERS];
                            for s in 0..after_n {
                                asm[s] = true;
                            }

                            unsafe {
                                after_valid_ptr.write(i, true);
                                after_fp_ptr.write(i, s_after.first_player as i32);
                                after_ptrs.write_obs(i, &after_obs);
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
                                let pmf_slice = after_pmf_ptr.slice_mut(
                                    i * MAX_PLAYERS * NEXT_FLIP_PMF_BINS,
                                    MAX_PLAYERS * NEXT_FLIP_PMF_BINS,
                                );
                                for k in 0..MAX_PLAYERS {
                                    pmf_slice[k * NEXT_FLIP_PMF_BINS
                                        ..(k + 1) * NEXT_FLIP_PMF_BINS]
                                        .copy_from_slice(&pmf[k]);
                                }
                            }
                        } else {
                            unsafe {
                                after_valid_ptr.write(i, false);
                                after_fp_ptr.write(i, 0);
                                after_ptrs.zero_obs(i);
                                after_sm_ptr
                                    .slice_mut(i * MAX_PLAYERS, MAX_PLAYERS)
                                    .fill(false);
                                after_mom_ptr
                                    .slice_mut(
                                        i * MAX_PLAYERS * AFTER_FLIP_MOMENTS_DIM,
                                        MAX_PLAYERS * AFTER_FLIP_MOMENTS_DIM,
                                    )
                                    .fill(0.0);
                                after_pmf_ptr
                                    .slice_mut(
                                        i * MAX_PLAYERS * NEXT_FLIP_PMF_BINS,
                                        MAX_PLAYERS * NEXT_FLIP_PMF_BINS,
                                    )
                                    .fill(0.0);
                            }
                        }

                        if meta.done {
                            let eval_seed = slot.rng.next_u64();
                            let m_flips = if final_flips_are_independent(&slot.rl.game) {
                                m_indep
                            } else {
                                m_coupled
                            };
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
                                rem_bkt_ptr.write(i, 0);
                                round_ptr.write(i, term_round);
                            }
                            slot.reset(registry, mode_mix, player_mix);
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
                                rem_bkt_ptr.write(i, -1);
                                round_ptr.write(i, slot.rl.game.round as i32);
                            }
                        }

                        write_env_obs_v4(
                            i,
                            &slot.rl,
                            registry,
                            structural_only,
                            &obs_ptrs,
                            &seat_mask_ptr,
                            &action_mask_ptr,
                            &subphase_ptr,
                            &active_ptr,
                            &n_players_ptr,
                            &mode_ptr,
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

impl VecEnvV4 {
    fn obs_ptrs(&self, py: Python<'_>) -> PyResult<ObsV4Ptrs> {
        Ok(ObsV4Ptrs {
            seat_cards: SyncPtr(unsafe { self.seat_cards.bind(py).as_slice_mut()? }.as_mut_ptr()),
            seat_scalars: SyncPtr(
                unsafe { self.seat_scalars.bind(py).as_slice_mut()? }.as_mut_ptr(),
            ),
            mkt_cards: SyncPtr(unsafe { self.mkt_cards.bind(py).as_slice_mut()? }.as_mut_ptr()),
            mkt_mask: SyncPtr(unsafe { self.mkt_mask.bind(py).as_slice_mut()? }.as_mut_ptr()),
            mkt_scalars: SyncPtr(unsafe { self.mkt_scalars.bind(py).as_slice_mut()? }.as_mut_ptr()),
            unseen_cards: SyncPtr(
                unsafe { self.unseen_cards.bind(py).as_slice_mut()? }.as_mut_ptr(),
            ),
            global_scalars: SyncPtr(
                unsafe { self.global_scalars.bind(py).as_slice_mut()? }.as_mut_ptr(),
            ),
            obs_dismiss: SyncPtr(unsafe { self.obs_dismiss.bind(py).as_slice_mut()? }.as_mut_ptr()),
            active_seats: SyncPtr(
                unsafe { self.active_seats.bind(py).as_slice_mut()? }.as_mut_ptr(),
            ),
        })
    }

    fn after_obs_ptrs(&self, py: Python<'_>) -> PyResult<ObsV4Ptrs> {
        Ok(ObsV4Ptrs {
            seat_cards: SyncPtr(
                unsafe { self.after_seat_cards.bind(py).as_slice_mut()? }.as_mut_ptr(),
            ),
            seat_scalars: SyncPtr(
                unsafe { self.after_seat_scalars.bind(py).as_slice_mut()? }.as_mut_ptr(),
            ),
            mkt_cards: SyncPtr(
                unsafe { self.after_mkt_cards.bind(py).as_slice_mut()? }.as_mut_ptr(),
            ),
            mkt_mask: SyncPtr(unsafe { self.after_mkt_mask.bind(py).as_slice_mut()? }.as_mut_ptr()),
            mkt_scalars: SyncPtr(
                unsafe { self.after_mkt_scalars.bind(py).as_slice_mut()? }.as_mut_ptr(),
            ),
            unseen_cards: SyncPtr(
                unsafe { self.after_unseen_cards.bind(py).as_slice_mut()? }.as_mut_ptr(),
            ),
            global_scalars: SyncPtr(
                unsafe { self.after_global_scalars.bind(py).as_slice_mut()? }.as_mut_ptr(),
            ),
            obs_dismiss: SyncPtr(
                unsafe { self.after_obs_dismiss.bind(py).as_slice_mut()? }.as_mut_ptr(),
            ),
            active_seats: SyncPtr(
                unsafe { self.after_active_seats.bind(py).as_slice_mut()? }.as_mut_ptr(),
            ),
        })
    }

    fn encode_all_current(&mut self, py: Python<'_>) -> PyResult<()> {
        let obs_ptrs = self.obs_ptrs(py)?;
        let seat_mask_ptr = SyncPtr(unsafe { self.seat_mask.bind(py).as_slice_mut()? }.as_mut_ptr());
        let action_mask_ptr =
            SyncPtr(unsafe { self.action_mask.bind(py).as_slice_mut()? }.as_mut_ptr());
        let subphase_ptr = SyncPtr(unsafe { self.subphase.bind(py).as_slice_mut()? }.as_mut_ptr());
        let active_ptr = SyncPtr(unsafe { self.active_seat.bind(py).as_slice_mut()? }.as_mut_ptr());
        let n_players_ptr =
            SyncPtr(unsafe { self.num_players.bind(py).as_slice_mut()? }.as_mut_ptr());
        let mode_ptr = SyncPtr(unsafe { self.env_mode.bind(py).as_slice_mut()? }.as_mut_ptr());
        let rem_ptr =
            SyncPtr(unsafe { self.remaining_rounds.bind(py).as_slice_mut()? }.as_mut_ptr());
        let rem_bkt_ptr =
            SyncPtr(unsafe { self.rem_rounds_bucket.bind(py).as_slice_mut()? }.as_mut_ptr());
        let round_ptr =
            SyncPtr(unsafe { self.round_number.bind(py).as_slice_mut()? }.as_mut_ptr());

        let registry = &self.registry;
        let structural_only = self.structural_only;
        let envs = &self.envs;
        py.allow_threads(|| {
            envs.par_iter().enumerate().for_each(|(i, slot)| {
                write_env_obs_v4(
                    i,
                    &slot.rl,
                    registry,
                    structural_only,
                    &obs_ptrs,
                    &seat_mask_ptr,
                    &action_mask_ptr,
                    &subphase_ptr,
                    &active_ptr,
                    &n_players_ptr,
                    &mode_ptr,
                );
                unsafe {
                    rem_ptr.write(i, -1.0);
                    rem_bkt_ptr.write(i, -1);
                    round_ptr.write(i, slot.rl.game.round as i32);
                }
            });
        });
        Ok(())
    }

    fn build_output_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("seat_cards", self.seat_cards.bind(py))?;
        d.set_item("seat_scalars", self.seat_scalars.bind(py))?;
        d.set_item("mkt_cards", self.mkt_cards.bind(py))?;
        d.set_item("mkt_mask", self.mkt_mask.bind(py))?;
        d.set_item("mkt_scalars", self.mkt_scalars.bind(py))?;
        d.set_item("unseen_cards", self.unseen_cards.bind(py))?;
        d.set_item("global_scalars", self.global_scalars.bind(py))?;
        d.set_item("obs_dismiss", self.obs_dismiss.bind(py))?;
        d.set_item("active_seats", self.active_seats.bind(py))?;

        d.set_item("seat_mask", self.seat_mask.bind(py))?;
        d.set_item("action_mask", self.action_mask.bind(py))?;
        d.set_item("subphase", self.subphase.bind(py))?;
        d.set_item("same_turn_next", self.same_turn_next.bind(py))?;
        d.set_item(
            "hidden_reveal_occurred",
            self.hidden_reveal_occurred.bind(py),
        )?;
        d.set_item("active_seat", self.active_seat.bind(py))?;
        d.set_item("num_players", self.num_players.bind(py))?;
        d.set_item("env_num_players", self.num_players.bind(py))?;
        d.set_item("env_mode", self.env_mode.bind(py))?;
        d.set_item("done", self.done.bind(py))?;
        d.set_item("p_vec", self.p_vec.bind(py))?;
        d.set_item("next_flip_fame", self.next_flip_fame.bind(py))?;
        d.set_item("flip_occurred", self.flip_occurred.bind(py))?;
        d.set_item("remaining_rounds", self.remaining_rounds.bind(py))?;
        d.set_item("rem_rounds_bucket", self.rem_rounds_bucket.bind(py))?;
        d.set_item("round_number", self.round_number.bind(py))?;
        d.set_item("final_fame_margin", self.final_fame_margin.bind(py))?;

        d.set_item("after_valid", self.after_valid.bind(py))?;
        d.set_item("after_first_player", self.after_first_player.bind(py))?;
        d.set_item("after_seat_cards", self.after_seat_cards.bind(py))?;
        d.set_item("after_seat_scalars", self.after_seat_scalars.bind(py))?;
        d.set_item("after_mkt_cards", self.after_mkt_cards.bind(py))?;
        d.set_item("after_mkt_mask", self.after_mkt_mask.bind(py))?;
        d.set_item("after_mkt_scalars", self.after_mkt_scalars.bind(py))?;
        d.set_item("after_unseen_cards", self.after_unseen_cards.bind(py))?;
        d.set_item("after_global_scalars", self.after_global_scalars.bind(py))?;
        d.set_item("after_obs_dismiss", self.after_obs_dismiss.bind(py))?;
        d.set_item("after_active_seats", self.after_active_seats.bind(py))?;
        d.set_item("after_seat_mask", self.after_seat_mask.bind(py))?;
        d.set_item("after_flip_moments", self.after_flip_moments.bind(py))?;
        d.set_item("aux_flip_moments", self.after_flip_moments.bind(py))?;
        d.set_item("after_next_flip_pmf", self.after_next_flip_pmf.bind(py))?;
        d.set_item("aux_next_flip_pmf", self.after_next_flip_pmf.bind(py))?;
        Ok(d)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn write_env_obs_v4(
    i: usize,
    rl: &RlStateV4,
    registry: &CardRegistry,
    structural_only: bool,
    obs_ptrs: &ObsV4Ptrs,
    seat_mask_ptr: &SyncPtr<bool>,
    action_mask_ptr: &SyncPtr<bool>,
    subphase_ptr: &SyncPtr<i32>,
    active_ptr: &SyncPtr<i32>,
    n_players_ptr: &SyncPtr<i32>,
    mode_ptr: &SyncPtr<i32>,
) {
    let mut obs = ObsV4::zeroed();
    encode_observation_v4_with_raccoon_into(
        &rl.game,
        rl.game.active_player as usize,
        rl.raccoon_selected_pile,
        registry,
        structural_only,
        &mut obs,
    );
    let mut am = [false; NUM_ACTIONS_V4];
    rl.fill_action_mask(registry, &mut am);
    let n = rl.game.num_players as usize;
    let mut sm = [false; MAX_PLAYERS];
    for s in 0..n {
        sm[s] = true;
    }

    unsafe {
        obs_ptrs.write_obs(i, &obs);
        seat_mask_ptr
            .slice_mut(i * MAX_PLAYERS, MAX_PLAYERS)
            .copy_from_slice(&sm);
        action_mask_ptr
            .slice_mut(i * NUM_ACTIONS_V4, NUM_ACTIONS_V4)
            .copy_from_slice(&am);
        subphase_ptr.write(i, rl.rl_subphase() as i32);
        active_ptr.write(i, rl.game.active_player as i32);
        n_players_ptr.write(i, rl.game.num_players as i32);
        mode_ptr.write(i, season_to_mode_id(rl.game.season));
    }
}

/// Returns the static `[60, 14]` card property matrix from Rust so PyTorch uses identical metadata.
#[pyfunction]
pub fn get_static_card_props_v4(py: Python<'_>) -> PyResult<Py<PyArray2<f32>>> {
    let registry = CardRegistry::new();
    let props = static_card_props_v4(&registry);
    let rows: Vec<Vec<f32>> = props.iter().map(|r| r.to_vec()).collect();
    let arr = PyArray2::from_vec2(py, &rows)?;
    Ok(arr.unbind())
}

/// Loads an `FTN4` `.bin` weight file (from a filesystem path `str` or raw `bytes` blob)
/// in Rust and runs `PolicyValueNetV4::forward_batch` + `forward_v_after_batch` on a batch of
/// `ObsV4` NumPy arrays, returning `(logits, v_dec, v_after)`.
#[pyfunction]
#[pyo3(signature = (
    bin_or_path,
    seat_cards,
    seat_scalars,
    mkt_cards,
    mkt_mask,
    mkt_scalars,
    unseen_cards,
    global_scalars,
    obs_dismiss,
    active_seats,
    subphase = None,
))]
#[allow(clippy::too_many_arguments)]
pub fn eval_ftn4_bin_parity<'py>(
    py: Python<'py>,
    bin_or_path: &Bound<'py, PyAny>,
    seat_cards: PyReadonlyArray4<'py, u8>,
    seat_scalars: PyReadonlyArray3<'py, f32>,
    mkt_cards: PyReadonlyArray2<'py, u8>,
    mkt_mask: PyReadonlyArray2<'py, u8>,
    mkt_scalars: PyReadonlyArray3<'py, f32>,
    unseen_cards: PyReadonlyArray2<'py, u8>,
    global_scalars: PyReadonlyArray2<'py, f32>,
    obs_dismiss: PyReadonlyArray3<'py, f32>,
    active_seats: PyReadonlyArray1<'py, u8>,
    subphase: Option<PyReadonlyArray1<'py, i32>>,
) -> PyResult<(
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
)> {
    let owned_bytes: Vec<u8> = if let Ok(raw) = bin_or_path.extract::<&[u8]>() {
        raw.to_vec()
    } else if let Ok(bin_path) = bin_or_path.extract::<String>() {
        std::fs::read(&bin_path).map_err(|e| {
            PyValueError::new_err(format!("failed to read FTN4 bin '{bin_path}': {e}"))
        })?
    } else {
        return Err(PyValueError::new_err(
            "bin_or_path must be a filesystem path (str) or raw FTN4 bytes",
        ));
    };
    let net = PolicyValueNetV4::from_bytes(&owned_bytes).map_err(PyValueError::new_err)?;

    let b = active_seats.shape()[0];
    if seat_cards.shape() != [b, MAX_PLAYERS, 4, CARD_BINS_V4]
        || seat_scalars.shape() != [b, MAX_PLAYERS, F_SEAT_SCALARS_V4]
        || mkt_cards.shape() != [b, MARKET_SLOTS_V4]
        || mkt_mask.shape() != [b, MARKET_SLOTS_V4]
        || mkt_scalars.shape() != [b, MARKET_SLOTS_V4, F_MKT_SCALARS_V4]
        || unseen_cards.shape() != [b, CARD_BINS_V4]
        || global_scalars.shape() != [b, F_GLOBAL_SCALARS_V4]
        || obs_dismiss.shape() != [b, CARD_BINS_V4, F_DISMISS_V4]
    {
        return Err(PyValueError::new_err("ObsV4 input tensor shape mismatch"));
    }
    if let Some(ref sp_arr) = subphase {
        if sp_arr.shape() != [b] {
            return Err(PyValueError::new_err("subphase tensor shape mismatch"));
        }
        let sp_s = sp_arr.as_slice()?;
        for &v in sp_s {
            if RlSubphase::from_u8(v as u8).is_none() {
                return Err(PyValueError::new_err(format!("invalid subphase {v}")));
            }
        }
    }

    let sc_s = seat_cards.as_slice()?;
    let ss_s = seat_scalars.as_slice()?;
    let mc_s = mkt_cards.as_slice()?;
    let mm_s = mkt_mask.as_slice()?;
    let ms_s = mkt_scalars.as_slice()?;
    let uc_s = unseen_cards.as_slice()?;
    let gs_s = global_scalars.as_slice()?;
    let od_s = obs_dismiss.as_slice()?;
    let as_s = active_seats.as_slice()?;

    let sc_stride = MAX_PLAYERS * 4 * CARD_BINS_V4;
    let ss_stride = MAX_PLAYERS * F_SEAT_SCALARS_V4;
    let ms_stride = MARKET_SLOTS_V4 * F_MKT_SCALARS_V4;
    let od_stride = CARD_BINS_V4 * F_DISMISS_V4;

    let mut obs_batch = Vec::with_capacity(b);
    for i in 0..b {
        let mut obs = ObsV4::zeroed();
        obs.seat_cards
            .copy_from_slice(&sc_s[i * sc_stride..(i + 1) * sc_stride]);
        obs.seat_scalars
            .copy_from_slice(&ss_s[i * ss_stride..(i + 1) * ss_stride]);
        obs.mkt_cards
            .copy_from_slice(&mc_s[i * MARKET_SLOTS_V4..(i + 1) * MARKET_SLOTS_V4]);
        obs.mkt_mask
            .copy_from_slice(&mm_s[i * MARKET_SLOTS_V4..(i + 1) * MARKET_SLOTS_V4]);
        obs.mkt_scalars
            .copy_from_slice(&ms_s[i * ms_stride..(i + 1) * ms_stride]);
        obs.unseen_cards
            .copy_from_slice(&uc_s[i * CARD_BINS_V4..(i + 1) * CARD_BINS_V4]);
        obs.global_scalars
            .copy_from_slice(&gs_s[i * F_GLOBAL_SCALARS_V4..(i + 1) * F_GLOBAL_SCALARS_V4]);
        obs.obs_dismiss
            .copy_from_slice(&od_s[i * od_stride..(i + 1) * od_stride]);
        obs.active_seats = as_s[i];
        obs_batch.push(obs);
    }

    let mut scratch = NnScratchV4::new(b.max(1));
    let mut out_logits = vec![[0.0f32; NUM_ACTIONS_V4]; b];
    let mut out_v_dec = vec![[0.0f32; MAX_PLAYERS]; b];
    let mut out_v_after = vec![[0.0f32; MAX_PLAYERS]; b];

    py.allow_threads(|| {
        net.forward_batch(&obs_batch, &mut scratch, &mut out_logits, &mut out_v_dec);
        net.forward_v_after_batch(&obs_batch, &mut scratch, &mut out_v_after);
    });

    let logits_arr = PyArray2::from_vec2(
        py,
        &out_logits.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
    )?;
    let v_dec_arr = PyArray2::from_vec2(
        py,
        &out_v_dec.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
    )?;
    let v_after_arr = PyArray2::from_vec2(
        py,
        &out_v_after.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
    )?;
    Ok((logits_arr, v_dec_arr, v_after_arr))
}
