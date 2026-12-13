use crate::card::{CardId, CardRegistry};
use crate::deck::DeckBuf;
use crate::rng::{splitmix64, Xoshiro256PlusPlus};
use crate::solver::{
    enumerate_market_turn_candidates, evaluate_deck_flip_ev, solve_final_flip, TurnCandidate,
};
use crate::state::{Action, GameState, Phase, MAX_MARKET_SLOTS};

pub trait Bot {
    fn name(&self) -> &str;
    fn reset_for_game(&mut self) {}
    fn choose_action(
        &mut self,
        state: &GameState,
        registry: &CardRegistry,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Action;
}

/// Uniform-random legal action bot (excludes `UndoLast`).
#[derive(Clone, Debug, Default)]
pub struct RandomBot;

impl RandomBot {
    pub const fn new() -> Self {
        Self
    }
}

impl Bot for RandomBot {
    fn name(&self) -> &str {
        "random"
    }

    fn choose_action(
        &mut self,
        state: &GameState,
        registry: &CardRegistry,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Action {
        let actions = state.legal_actions(registry, false);
        debug_assert!(!actions.is_empty(), "No legal actions available");
        let idx = rng.gen_range_usize(actions.len());
        actions[idx]
    }
}

#[derive(Clone, Copy, Debug)]
pub struct McEvBotConfig {
    pub midgame_rollouts: u32,
    pub final_flip_rollouts: u32,
    pub max_candidates: usize,
}

impl Default for McEvBotConfig {
    fn default() -> Self {
        Self {
            midgame_rollouts: 64,
            final_flip_rollouts: 500,
            max_candidates: 128,
        }
    }
}

/// Variable-N (2P, 3P, 4P+) MC-EV Heuristic Bot with automatic handoff to the
/// Final-Flip Solver on the Final Market Turn.
#[derive(Clone, Debug)]
pub struct McEvBot {
    config: McEvBotConfig,
    cached_plan: Vec<Action>,
    plan_cursor: usize,
    plan_round: u32,
    plan_seat: u8,
    expected_market: [Option<CardId>; MAX_MARKET_SLOTS],
}

impl Default for McEvBot {
    fn default() -> Self {
        Self::new()
    }
}

impl McEvBot {
    pub fn new() -> Self {
        Self::with_config(McEvBotConfig::default())
    }

    pub fn with_config(config: McEvBotConfig) -> Self {
        Self {
            config,
            cached_plan: Vec::new(),
            plan_cursor: 0,
            plan_round: 0,
            plan_seat: 255,
            expected_market: [None; MAX_MARKET_SLOTS],
        }
    }

    fn market_ids(state: &GameState) -> [Option<CardId>; MAX_MARKET_SLOTS] {
        let mut out = [None; MAX_MARKET_SLOTS];
        for i in 0..state.market_slot_count() {
            out[i] = state.market[i].map(|c| c.card);
        }
        out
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
            self.config.midgame_rollouts,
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

        // Smooth endgame race pressure in [0.0, 1.0].
        let opp_pressure = ((max_opp_fame as f64 - 16.0) / 12.0).clamp(0.0, 1.0);
        let round_pressure = ((base_state.round as f64 - 2.0) / 5.0).clamp(0.0, 1.0);
        let depletion_pressure = if base_state.toon_deck.len() <= 8 {
            ((8.0 - base_state.toon_deck.len() as f64) / 8.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let race_pressure = opp_pressure.max(round_pressure).max(depletion_pressure);

        // 1. Core Flip EV (mean Fame drives both Market economy and Final Flip).
        let mut score = stats.mean_fame * (1.0 + 0.15 * race_pressure);

        // 2. Critic's Choice & 30-Fame endgame race awareness (scales with N).
        let cc_weight = 4.0 + 6.5 * race_pressure + 1.5 * ((n.saturating_sub(2)) as f64);
        score += cc_weight * stats.p_ge_30;

        // 3. Deck-thinning / consistency value (compounds on future rounds).
        let deck_size = cand.final_decks[hero].len() as f64;
        if !Self::deck_has_size_scaler(&cand.final_decks[hero]) {
            let bloat = (deck_size - 6.0).max(0.0);
            score -= 0.55 * bloat * (1.0 - 0.65 * race_pressure);
        }

        // 4. Variance preference: seek upside when behind, prefer consistency when ahead.
        let fame_gap = stats.mean_fame - (max_opp_fame as f64);
        if fame_gap < -2.0 {
            score += 0.12 * stats.std_fame;
        } else if fame_gap > 2.0 {
            score -= 0.08 * stats.std_fame;
        }

        // 5. Opponent disruption bonus (e.g. Pig placed into leading opponent's deck).
        for s in 0..n {
            if s != hero {
                let base_owned = base_state.players[s].total_owned_cards();
                let new_owned = cand.final_decks[s].len();
                if new_owned > base_owned {
                    let added = (new_owned - base_owned) as f64;
                    if s == leader_seat {
                        score += 2.2 * added;
                    } else {
                        score += 1.2 * added;
                    }
                }
            }
        }

        score
    }
}

impl Bot for McEvBot {
    fn name(&self) -> &str {
        "mc-ev"
    }

    fn reset_for_game(&mut self) {
        self.cached_plan.clear();
        self.plan_cursor = 0;
        self.plan_round = 0;
        self.plan_seat = 255;
        self.expected_market = [None; MAX_MARKET_SLOTS];
    }

    fn choose_action(
        &mut self,
        state: &GameState,
        registry: &CardRegistry,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Action {
        // Reuse cached multi-action plan if we're in the same turn and market hasn't changed unexpectedly.
        if self.plan_cursor < self.cached_plan.len()
            && self.plan_round == state.round
            && self.plan_seat == state.active_player
            && Self::market_ids(state) == self.expected_market
        {
            let next_act = self.cached_plan[self.plan_cursor];
            if state.is_action_legal(registry, next_act).is_ok() {
                self.plan_cursor += 1;
                let mut probe = *state;
                probe.toon_deck.clear();
                if probe.apply_action(registry, next_act).is_ok() {
                    if probe.market_count() != state.market_count()
                        && matches!(next_act, Action::CrowChoose(Some(_)) | Action::HorseDiscardSlot(_))
                    {
                        self.cached_plan.clear();
                        self.plan_cursor = 0;
                    } else {
                        self.expected_market = Self::market_ids(&probe);
                    }
                }
                return next_act;
            }
        }

        self.cached_plan.clear();
        self.plan_cursor = 0;

        let eval_seed = splitmix64(rng.next_u64() ^ ((state.round as u64) << 16) ^ (state.active_player as u64));

        // Sanitize hidden toon_deck, all players' hidden deck orders, and live RNG
        // so BFS refills and MC rollouts never leak hidden order into planning.
        let search_state = crate::solver::sanitize_search_state(state, eval_seed);

        // Automatic handoff to the Final-Flip Solver on the Final Market Turn.
        let is_final_market_turn =
            search_state.phase == Phase::Market && (search_state.final_flip_triggered || search_state.market_count() == 0);

        let chosen_seq: Vec<Action> = if is_final_market_turn {
            let sol = solve_final_flip(&search_state, registry, self.config.final_flip_rollouts, eval_seed);
            if let Some(best) = sol.candidates.first() {
                best.actions.clone()
            } else {
                vec![search_state.legal_actions(registry, false)[0]]
            }
        } else {
            let (candidates, _) =
                enumerate_market_turn_candidates(&search_state, registry, self.config.max_candidates);
            if candidates.is_empty() {
                vec![search_state.legal_actions(registry, false)[0]]
            } else {
                let mut best_idx = 0usize;
                let mut best_score = f64::NEG_INFINITY;
                for (i, cand) in candidates.iter().enumerate() {
                    let sc = self.score_midgame_candidate(&search_state, cand, registry, eval_seed);
                    if sc > best_score {
                        best_score = sc;
                        best_idx = i;
                    }
                }
                candidates[best_idx].actions.clone()
            }
        };

        let first = chosen_seq[0];
        if chosen_seq.len() > 1 {
            let mut probe = search_state;
            let pre_toon_len = probe.toon_deck.len();
            if probe.apply_action(registry, first).is_ok() && probe.toon_deck.len() == pre_toon_len {
                self.cached_plan = chosen_seq;
                self.plan_cursor = 1;
                self.plan_round = state.round;
                self.plan_seat = state.active_player;
                self.expected_market = Self::market_ids(&probe);
            }
        }
        first
    }
}

use std::sync::Arc;
use crate::nn::PolicyValueNet;
use crate::rl::{
    decode_canonical_action, encode_observation_with_raccoon, fill_action_mask_with_raccoon,
    rl_subphase_of, RlSubphase, ACT_PASS, ACT_RACCOON_PILE_START, F_GLOBAL, F_SEAT, NUM_ACTIONS,
};
use crate::state::MAX_PLAYERS;

#[derive(Clone, Copy, Debug)]
pub struct NnBotConfig {
    /// `<= 0.0` selects greedy argmax; `> 0.0` samples from `softmax(logits / temperature)`.
    pub temperature: f32,
    /// When true, hands off the Final Market Turn to the exact Final-Flip Solver.
    pub final_flip_solver: bool,
    pub final_flip_rollouts: u32,
}

impl Default for NnBotConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            final_flip_solver: false,
            final_flip_rollouts: 500,
        }
    }
}

/// Pure-Rust PolicyValueNet bot (greedy or sampled, with optional Final-Flip Solver handoff).
#[derive(Clone, Debug)]
pub struct NnBot {
    net: Arc<PolicyValueNet>,
    config: NnBotConfig,
    label: String,
    cached_plan: Vec<Action>,
    plan_cursor: usize,
    plan_round: u32,
    plan_seat: u8,
    expected_market: [Option<CardId>; MAX_MARKET_SLOTS],
}

impl NnBot {
    pub fn new(net: Arc<PolicyValueNet>, config: NnBotConfig, label: impl Into<String>) -> Self {
        Self {
            net,
            config,
            label: label.into(),
            cached_plan: Vec::new(),
            plan_cursor: 0,
            plan_round: 0,
            plan_seat: 255,
            expected_market: [None; MAX_MARKET_SLOTS],
        }
    }

    fn select_from_logits(
        &self,
        logits: &[f32; NUM_ACTIONS],
        mask: &[bool; NUM_ACTIONS],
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
        if self.config.temperature <= 0.0 {
            return best_idx;
        }
        let inv_t = 1.0f32 / self.config.temperature;
        let mut probs = [0.0f32; NUM_ACTIONS];
        let mut sum = 0.0f32;
        for i in 0..NUM_ACTIONS {
            if mask[i] {
                let p = ((logits[i] - best_val) * inv_t).exp();
                probs[i] = p;
                sum += p;
            }
        }
        if sum <= 0.0 || !sum.is_finite() {
            return best_idx;
        }
        let u = ((rng.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32)) * sum;
        let mut acc = 0.0f32;
        for i in 0..NUM_ACTIONS {
            if mask[i] {
                acc += probs[i];
                if acc >= u {
                    return i;
                }
            }
        }
        best_idx
    }

    fn choose_canonical_step(
        &self,
        state: &GameState,
        registry: &CardRegistry,
        raccoon_pile: Option<u8>,
        rng: &mut Xoshiro256PlusPlus,
    ) -> usize {
        let mut mask = [false; NUM_ACTIONS];
        fill_action_mask_with_raccoon(state, registry, raccoon_pile, &mut mask);

        let mut legal_count = 0usize;
        let mut sole = 0usize;
        for (i, &ok) in mask.iter().enumerate() {
            if ok {
                legal_count += 1;
                sole = i;
            }
        }
        if legal_count == 1 {
            return sole;
        }

        let mut x_seat = [[0.0f32; F_SEAT]; MAX_PLAYERS];
        let mut x_global = [0.0f32; F_GLOBAL];
        let mut seat_mask = [false; MAX_PLAYERS];
        encode_observation_with_raccoon(state, registry, raccoon_pile, &mut x_seat, &mut x_global, &mut seat_mask);

        let subphase = rl_subphase_of(state, raccoon_pile);
        let mut logits = [0.0f32; NUM_ACTIONS];
        let mut v_vec = [0.0f32; MAX_PLAYERS];
        self.net
            .forward_one(&x_seat, &x_global, &seat_mask, subphase, &mut logits, &mut v_vec);

        self.select_from_logits(&logits, &mask, rng)
    }
}

impl Bot for NnBot {
    fn name(&self) -> &str {
        &self.label
    }

    fn reset_for_game(&mut self) {
        self.cached_plan.clear();
        self.plan_cursor = 0;
        self.plan_round = 0;
        self.plan_seat = 255;
        self.expected_market = [None; MAX_MARKET_SLOTS];
    }

    fn choose_action(
        &mut self,
        state: &GameState,
        registry: &CardRegistry,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Action {
        if self.config.final_flip_solver {
            if self.plan_cursor < self.cached_plan.len()
                && self.plan_round == state.round
                && self.plan_seat == state.active_player
                && McEvBot::market_ids(state) == self.expected_market
            {
                let next_act = self.cached_plan[self.plan_cursor];
                if state.is_action_legal(registry, next_act).is_ok() {
                    self.plan_cursor += 1;
                    let mut probe = *state;
                    probe.toon_deck.clear();
                    if probe.apply_action(registry, next_act).is_ok() {
                        if probe.market_count() != state.market_count()
                            && matches!(next_act, Action::CrowChoose(Some(_)) | Action::HorseDiscardSlot(_))
                        {
                            self.cached_plan.clear();
                            self.plan_cursor = 0;
                        } else {
                            self.expected_market = McEvBot::market_ids(&probe);
                        }
                    }
                    return next_act;
                }
            }
            self.cached_plan.clear();
            self.plan_cursor = 0;

            let is_final_market_turn =
                state.phase == Phase::Market && (state.final_flip_triggered || state.market_count() == 0);
            if is_final_market_turn {
                let eval_seed = splitmix64(
                    rng.next_u64() ^ ((state.round as u64) << 16) ^ (state.active_player as u64),
                );
                let search_state = crate::solver::sanitize_search_state(state, eval_seed);
                let sol = solve_final_flip(
                    &search_state,
                    registry,
                    self.config.final_flip_rollouts,
                    eval_seed,
                );
                if let Some(best) = sol.candidates.first() {
                    let first = best.actions[0];
                    if best.actions.len() > 1 {
                        let mut probe = search_state;
                        let pre_toon_len = probe.toon_deck.len();
                        if probe.apply_action(registry, first).is_ok()
                            && probe.toon_deck.len() == pre_toon_len
                        {
                            self.cached_plan = best.actions.clone();
                            self.plan_cursor = 1;
                            self.plan_round = state.round;
                            self.plan_seat = state.active_player;
                            self.expected_market = McEvBot::market_ids(&probe);
                        }
                    }
                    return first;
                }
            }
        }

        // Handle 2-step RaccoonHire (RaccoonPile -> RaccoonCard) atomically for the engine Bot trait
        if rl_subphase_of(state, None) == RlSubphase::RaccoonPile {
            let pile_act = self.choose_canonical_step(state, registry, None, rng);
            if pile_act == ACT_PASS {
                return Action::RaccoonChoose(None);
            }
            let rel_seat = pile_act - ACT_RACCOON_PILE_START;
            let abs_pile = (((state.active_player as usize) + rel_seat) % (state.num_players as usize)) as u8;
            let card_act = self.choose_canonical_step(state, registry, Some(abs_pile), rng);
            return decode_canonical_action(state, registry, Some(abs_pile), card_act)
                .expect("NnBot RaccoonCard canonical action must decode cleanly");
        }

        let act_id = self.choose_canonical_step(state, registry, None, rng);
        decode_canonical_action(state, registry, None, act_id)
            .expect("NnBot canonical action must decode cleanly")
    }
}

#[cfg(test)]
mod nn_bot_tests {
    use super::*;
    use crate::card::Season;
    use crate::eval::{run_crn_tournament, CrnTournamentConfig};

    #[test]
    fn nn_bot_plays_complete_games_greedy_sampled_and_with_solver() {
        let registry = CardRegistry::new();
        let net = Arc::new(PolicyValueNet::new_deterministic(77));
        for &(temp, use_solver, n_players) in &[(0.0f32, false, 2u8), (0.5f32, false, 3u8), (0.0f32, true, 4u8)] {
            let cfg = CrnTournamentConfig {
                num_players: n_players,
                season: Season::Season2,
                verified_only: false,
                num_seeds: 1,
                base_seed: 100 + n_players as u64,
            };
            let res = run_crn_tournament(
                cfg,
                &registry,
                || {
                    Box::new(NnBot::new(
                        Arc::clone(&net),
                        NnBotConfig {
                            temperature: temp,
                            final_flip_solver: use_solver,
                            final_flip_rollouts: 32,
                        },
                        "nn:test",
                    )) as Box<dyn Bot>
                },
                || Box::new(RandomBot::new()) as Box<dyn Bot>,
            );
            assert_eq!(res.total_games, n_players as u64);
            assert!(res.total_rounds >= n_players as u64);
        }
    }
}
