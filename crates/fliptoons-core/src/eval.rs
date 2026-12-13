use crate::bot::Bot;
use crate::card::{CardRegistry, Season};
use crate::rng::{splitmix64, Xoshiro256PlusPlus};
use crate::state::{
    Action, GameConfig, GameState, Phase, StarterMode, SubPhase, MAX_PLAYERS,
    MIN_DECK_SIZE_FOR_MANUAL_DISMISS,
};
use crate::grid::NUM_GRID_SLOTS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GameOutcome {
    pub winner: u8,
    pub rounds: u32,
    pub actions: u32,
    pub final_fames: [i16; MAX_PLAYERS],
}

/// Plays a single complete game from `state` to `Phase::GameOver`.
pub fn play_game(
    state: &mut GameState,
    registry: &CardRegistry,
    bots: &mut [&mut dyn Bot],
    bot_rngs: &mut [Xoshiro256PlusPlus],
) -> GameOutcome {
    let n = state.num_players as usize;
    debug_assert_eq!(bots.len(), n);
    debug_assert_eq!(bot_rngs.len(), n);

    for b in bots.iter_mut() {
        b.reset_for_game();
    }

    let mut actions: u32 = 0;
    loop {
        state.advance_until_decision(registry);
        if state.phase == Phase::GameOver {
            break;
        }
        let seat = state.active_player as usize;
        let action = bots[seat].choose_action(state, registry, &mut bot_rngs[seat]);
        state
            .apply_action(registry, action)
            .expect("Bot returned illegal action");
        actions += 1;
        assert!(actions < 10_000, "Exceeded 10,000 actions in a single game");
    }

    let mut final_fames = [0i16; MAX_PLAYERS];
    for s in 0..n {
        final_fames[s] = state.players[s].final_flip_fame;
    }

    GameOutcome {
        winner: state.winner.expect("GameOver without winner"),
        rounds: state.round,
        actions,
        final_fames,
    }
}

/// Exact 95% Wilson score confidence interval for a binomial proportion.
pub fn wilson_ci_95(wins: u64, total: u64) -> (f64, f64) {
    if total == 0 {
        return (0.0, 1.0);
    }
    let z: f64 = 1.959_963_984_540_054;
    let z2 = z * z;
    let n = total as f64;
    let p = (wins as f64) / n;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let half = (z / denom) * ((p * (1.0 - p) / n) + (z2 / (4.0 * n * n))).sqrt();
    ((center - half).clamp(0.0, 1.0), (center + half).clamp(0.0, 1.0))
}

/// Multi-player Bradley-Terry Elo delta relative to an equal-strength baseline (`p = 1/N`).
/// Reduces to standard Elo `400 * log10(p / (1 - p))` when `num_players == 2`.
pub fn elo_delta(win_rate: f64, num_players: u8) -> f64 {
    let p = win_rate.clamp(1e-6, 1.0 - 1e-6);
    let opp_count = (num_players.saturating_sub(1)).max(1) as f64;
    400.0 * ((p / (1.0 - p)) * opp_count).log10()
}

#[derive(Clone, Copy, Debug)]
pub struct CrnTournamentConfig {
    pub num_players: u8,
    pub season: Season,
    pub verified_only: bool,
    pub num_seeds: u64,
    pub base_seed: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CrnTournamentResult {
    pub num_players: u8,
    pub num_seeds: u64,
    pub total_games: u64,
    pub hero_wins: u64,
    pub hero_win_rate: f64,
    pub wilson_low: f64,
    pub wilson_high: f64,
    pub elo_delta: f64,
    pub seat_wins: [u64; MAX_PLAYERS],
    pub total_rounds: u64,
    pub total_actions: u64,
    pub result_hash: u64,
}

/// Runs a Common Random Numbers (CRN) paired-seed tournament with full cyclic seat rotations.
/// For each seed `s in 0..num_seeds`, runs `N` games with identical `(market_seed, flip_seed)`
/// placing `hero` in seat `0, 1, ..., N-1` in turn while `opponents` occupy the remaining seats.
pub fn run_crn_tournament<H, O>(
    config: CrnTournamentConfig,
    registry: &CardRegistry,
    mut make_hero: H,
    mut make_opp: O,
) -> CrnTournamentResult
where
    H: FnMut() -> Box<dyn Bot>,
    O: FnMut() -> Box<dyn Bot>,
{
    let n = config.num_players as usize;
    assert!((2..=MAX_PLAYERS).contains(&n));

    let mut hero_bot = make_hero();
    let mut opp_bots: Vec<Box<dyn Bot>> = (0..(n - 1)).map(|_| make_opp()).collect();

    let mut hero_wins: u64 = 0;
    let mut seat_wins = [0u64; MAX_PLAYERS];
    let mut total_rounds: u64 = 0;
    let mut total_actions: u64 = 0;
    let mut result_hash: u64 = 0xcbf29ce484222325;

    for seed_idx in 0..config.num_seeds {
        let game_seed = splitmix64(config.base_seed ^ seed_idx.wrapping_mul(0x9e3779b97f4a7c15));
        let market_seed = splitmix64(game_seed ^ 0xA5A5_5A5A_F0F0_0F0F);
        let flip_seed = splitmix64(game_seed ^ 0x5A5A_A5A5_0F0F_F0F0);

        for hero_seat in 0..n {
            let mut state = GameState::new_with_options(
                registry,
                config.season,
                config.num_players,
                market_seed,
                flip_seed,
                config.verified_only,
            );

            let mut bot_rngs: Vec<Xoshiro256PlusPlus> = (0..n)
                .map(|s| {
                    let bseed = splitmix64(game_seed ^ ((s as u64) << 8) ^ 0x3C6E_F372_FE94_F82B);
                    Xoshiro256PlusPlus::seed_from_u64(bseed)
                })
                .collect();

            // Assemble mutable bot references with hero at `hero_seat`.
            let outcome = {
                let mut opp_iter = opp_bots.iter_mut();
                let mut hero_opt = Some(hero_bot.as_mut());
                let mut refs: Vec<&mut dyn Bot> = Vec::with_capacity(n);
                for s in 0..n {
                    if s == hero_seat {
                        refs.push(hero_opt.take().unwrap());
                    } else {
                        refs.push(opp_iter.next().unwrap().as_mut());
                    }
                }
                play_game(&mut state, registry, &mut refs, &mut bot_rngs)
            };

            if outcome.winner as usize == hero_seat {
                hero_wins += 1;
            }
            seat_wins[outcome.winner as usize] += 1;
            total_rounds += outcome.rounds as u64;
            total_actions += outcome.actions as u64;

            let step_sig = ((outcome.winner as u64) << 32)
                | ((outcome.rounds as u64) << 16)
                | (outcome.actions as u64);
            result_hash ^= step_sig;
            result_hash = result_hash.wrapping_mul(0x00000100000001B3);
        }
    }

    let total_games = config.num_seeds * (n as u64);
    let hero_win_rate = if total_games > 0 {
        (hero_wins as f64) / (total_games as f64)
    } else {
        0.0
    };
    let (wilson_low, wilson_high) = wilson_ci_95(hero_wins, total_games);
    let elo = elo_delta(hero_win_rate, config.num_players);

    CrnTournamentResult {
        num_players: config.num_players,
        num_seeds: config.num_seeds,
        total_games,
        hero_wins,
        hero_win_rate,
        wilson_low,
        wilson_high,
        elo_delta: elo,
        seat_wins,
        total_rounds,
        total_actions,
        result_hash,
    }
}

#[derive(Clone, Debug)]
pub struct FuzzResult {
    pub games_completed: u64,
    pub total_steps: u64,
    pub total_rounds: u64,
    pub max_rounds_in_game: u32,
    pub max_actions_in_game: u32,
    pub illegal_probes_verified: u64,
}

/// Runs randomized full games across 2P/3P/4P (Season 2 and verified Season 1 cards),
/// asserting zero panics, zero infinite loops, legal-mask consistency on every step,
/// and exact card-conservation invariants.
pub fn run_fuzz_suite(
    registry: &CardRegistry,
    num_games: u64,
    base_seed: u64,
) -> Result<FuzzResult, String> {
    let configs: [(u8, Season, StarterMode, bool); 9] = [
        (2, Season::Season2, StarterMode::Default, false),
        (3, Season::Season2, StarterMode::Default, false),
        (4, Season::Season2, StarterMode::Default, false),
        (2, Season::Season1, StarterMode::Default, false),
        (3, Season::Season1, StarterMode::Default, true),
        (4, Season::Season1, StarterMode::Default, false),
        (2, Season::Combined, StarterMode::RandomPerPlayer, false),
        (3, Season::Combined, StarterMode::RandomPerPlayer, true),
        (4, Season::Combined, StarterMode::Default, false),
    ];

    let mut total_steps: u64 = 0;
    let mut total_rounds: u64 = 0;
    let mut max_rounds_in_game: u32 = 0;
    let mut max_actions_in_game: u32 = 0;
    let mut illegal_probes_verified: u64 = 0;

    for g in 0..num_games {
        let (num_players, season, starter_mode, include_pig) = configs[(g as usize) % configs.len()];
        let gseed = splitmix64(base_seed ^ g.wrapping_mul(0x9e3779b97f4a7c15));
        let mseed = splitmix64(gseed ^ 0x1111_2222_3333_4444);
        let fseed = splitmix64(gseed ^ 0x5555_6666_7777_8888);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(splitmix64(gseed ^ 0x9999_AAAA_BBBB_CCCC));

        let mut cfg = GameConfig::new(season, num_players);
        cfg.starter_mode = starter_mode;
        cfg.include_pig = include_pig;
        let mut state = GameState::new_with_config(registry, cfg, mseed, fseed);
        let expected_cards = state.total_card_count();
        let mut game_actions: u32 = 0;

        loop {
            state.advance_until_decision(registry);
            let cur_cards = state.total_card_count();
            if cur_cards != expected_cards {
                return Err(format!(
                    "Card conservation violated in game {g} ({num_players}P {:?}): expected {expected_cards}, got {cur_cards} at phase={:?} subphase={:?}",
                    season, state.phase, state.subphase
                ));
            }

            if state.phase == Phase::GameOver {
                if state.winner.is_none() {
                    return Err(format!("Game {g} reached GameOver with winner=None"));
                }
                break;
            }

            if state.round > 200 || game_actions > 5_000 {
                let fames: Vec<i16> = (0..num_players as usize).map(|s| state.players[s].fame).collect();
                let decks: Vec<usize> = (0..num_players as usize).map(|s| state.players[s].total_owned_cards()).collect();
                return Err(format!(
                    "Infinite loop guard triggered in game {g} ({num_players}P {:?}): round={} actions={game_actions} toon_deck={} market_count={} fames={:?} owned={:?}",
                    season, state.round, state.toon_deck.len(), state.market_count(), fames, decks
                ));
            }

            let legal = state.legal_actions(registry, false);
            if legal.is_empty() {
                return Err(format!(
                    "Empty legal action list in game {g} at phase={:?} subphase={:?}",
                    state.phase, state.subphase
                ));
            }

            // Verify every enumerated action passes is_action_legal.
            for &a in &legal {
                if let Err(reason) = state.is_action_legal(registry, a) {
                    return Err(format!(
                        "legal_actions returned illegal action {a:?} ({reason:?}) in game {g}"
                    ));
                }
            }

            // Probe representative illegal actions for legal-mask consistency.
            if state.subphase == SubPhase::MarketAction {
                // Out-of-bounds market slot
                if state.is_action_legal(registry, Action::HireMarketSlot(state.market_slot_count())).is_ok() {
                    return Err(format!("Out-of-bounds HireMarketSlot accepted in game {g}"));
                }
                illegal_probes_verified += 1;

                // Out-of-bounds grid slot
                if state
                    .is_action_legal(
                        registry,
                        Action::DismissGridCard {
                            slot_idx: NUM_GRID_SLOTS,
                            depth: 0,
                        },
                    )
                    .is_ok()
                {
                    return Err(format!("Out-of-bounds DismissGridCard accepted in game {g}"));
                }
                illegal_probes_verified += 1;

                // Check unaffordable hires & undismissible grid cards
                let p = &state.players[state.active_player as usize];
                for slot in 0..state.market_slot_count() {
                    if state.market[slot].is_some()
                        && (p.actions_remaining == 0 || p.spendable_fame < state.market_price(slot))
                    {
                        if state.is_action_legal(registry, Action::HireMarketSlot(slot)).is_ok() {
                            return Err(format!(
                                "Unaffordable or zero-action HireMarketSlot({slot}) accepted in game {g}"
                            ));
                        }
                        illegal_probes_verified += 1;
                    }
                }
                if p.total_owned_cards() < MIN_DECK_SIZE_FOR_MANUAL_DISMISS {
                    for s_idx in 0..NUM_GRID_SLOTS {
                        if !p.grid.stacks[s_idx].is_empty() {
                            if state
                                .is_action_legal(
                                    registry,
                                    Action::DismissGridCard {
                                        slot_idx: s_idx,
                                        depth: 0,
                                    },
                                )
                                .is_ok()
                            {
                                return Err(format!(
                                    "Manual dismiss accepted with <4 owned cards in game {g}"
                                ));
                            }
                            illegal_probes_verified += 1;
                            break;
                        }
                    }
                }
            }

            let chosen = legal[rng.gen_range_usize(legal.len())];
            state
                .apply_action(registry, chosen)
                .map_err(|e| format!("apply_action failed on legal action {chosen:?}: {e:?}"))?;

            let post_cards = state.total_card_count();
            if post_cards != expected_cards {
                return Err(format!(
                    "Card conservation violated after {chosen:?} in game {g} ({num_players}P {:?}): expected {expected_cards}, got {post_cards}",
                    season
                ));
            }

            game_actions += 1;
            total_steps += 1;
        }

        total_rounds += state.round as u64;
        if state.round > max_rounds_in_game {
            max_rounds_in_game = state.round;
        }
        if game_actions > max_actions_in_game {
            max_actions_in_game = game_actions;
        }
    }

    Ok(FuzzResult {
        games_completed: num_games,
        total_steps,
        total_rounds,
        max_rounds_in_game,
        max_actions_in_game,
        illegal_probes_verified,
    })
}
