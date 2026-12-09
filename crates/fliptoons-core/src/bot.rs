use crate::card::{CardId, CardRegistry};
use crate::deck::DeckBuf;
use crate::rng::{splitmix64, Xoshiro256PlusPlus};
use crate::solver::{
    enumerate_market_turn_candidates, evaluate_deck_flip_ev, solve_final_flip, TurnCandidate,
};
use crate::state::{Action, GameState, Phase, MARKET_SLOTS};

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
    expected_market: [Option<CardId>; MARKET_SLOTS],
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
            expected_market: [None; MARKET_SLOTS],
        }
    }

    fn market_ids(state: &GameState) -> [Option<CardId>; MARKET_SLOTS] {
        let mut out = [None; MARKET_SLOTS];
        for i in 0..MARKET_SLOTS {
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
        self.expected_market = [None; MARKET_SLOTS];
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

        // Canonicalize and shuffle a private toon_deck copy so Horse/Crow/Pass refills
        // never leak hidden draw order into planning.
        let mut search_state = *state;
        search_state.toon_deck.canonicalize();
        let mut toon_rng =
            Xoshiro256PlusPlus::seed_from_u64(splitmix64(eval_seed ^ 0x51A7_E234_9876_5432));
        search_state.toon_deck.shuffle(&mut toon_rng);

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
