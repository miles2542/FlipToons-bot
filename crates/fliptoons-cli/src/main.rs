mod parity;

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use fliptoons_core::bot::{Bot, McEvBot, McEvBotConfig, NnBot, NnBotConfig, RandomBot};
use fliptoons_core::nn::PolicyValueNet;
use fliptoons_core::search::{ExpectimaxBot, SearchConfig};
use fliptoons_core::card::{CardId, CardRegistry, Season};
use fliptoons_core::deck::{CardInstance, DeckBuf, DismissedPile};
use fliptoons_core::eval::{run_crn_tournament, run_fuzz_suite, CrnTournamentConfig};
use fliptoons_core::flip::simulate_single_player_flip;
use fliptoons_core::grid::{GridCard, MAIN_SLOT_START};
use fliptoons_core::rng::Xoshiro256PlusPlus;
use fliptoons_core::solver::{
    enumerate_market_turn_candidates, evaluate_final_flip_candidates, DEFAULT_FINAL_FLIP_ROLLOUTS,
};
use fliptoons_core::state::{GameState, Phase, SubPhase};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        return ExitCode::FAILURE;
    }

    match args[0].as_str() {
        "parity" => run_parity(&args[1..]),
        "bench-flip" => run_bench_flip(&args[1..]),
        "bench" => run_bench(&args[1..]),
        "solve" => run_solve(&args[1..]),
        "fuzz" => run_fuzz(&args[1..]),
        other => {
            eprintln!("Unknown subcommand: {other}");
            print_usage();
            ExitCode::FAILURE
        }
    }
}

fn print_usage() {
    eprintln!(
        "Usage:\n  fliptoons-cli parity [fixture.json ...]\n  fliptoons-cli bench-flip [iterations]\n  fliptoons-cli bench [--hero random|mc-ev|nn:<path.bin>|expectimax:<path.bin>] [--opp random|mc-ev|nn:<path.bin>|expectimax:<path.bin>] [--players 2|3|4|all] [--games 1000] [--seed 42] [--season s2|s1|combined] [--mid-rollouts 64] [--final-rollouts 500] [--nn-temp 0.0] [--nn-final-solver]\n  fliptoons-cli solve [--rollouts 5000] [--target-candidates 40] [--players 2|3|4] [--seed 42]\n  fliptoons-cli fuzz [--games 6000] [--seed 42]"
    );
}

fn run_parity(paths: &[String]) -> ExitCode {
    let files: Vec<PathBuf> = if paths.is_empty() {
        vec![
            PathBuf::from("fixtures/games/fliptoons_play_table_960577811.json"),
            PathBuf::from("fixtures/games/fliptoons_play_table_960578538.json"),
        ]
    } else {
        paths.iter().map(PathBuf::from).collect()
    };

    let mut all_ok = true;
    let mut tot_fame = (0usize, 0usize);
    let mut tot_spend = (0usize, 0usize);
    let mut tot_cc = (0usize, 0usize);
    let mut tot_ff = (0usize, 0usize);
    let mut tot_mkt = (0usize, 0usize);
    let mut tot_act = (0usize, 0usize);
    let mut tot_undo = (0usize, 0usize);

    for f in &files {
        match parity::replay_fixture(f) {
            Ok(r) => {
                println!(
                    "[{}] fameChecked={}/{} iconFame={}/{} criticsChoice={}/{} finalFlip={}/{} marketSort={}/{} legalActions={}/{} undo={}/{}",
                    r.file,
                    r.fame_checked_matched, r.fame_checked_total,
                    r.spendable_fame_matched, r.spendable_fame_total,
                    r.critics_choice_matched, r.critics_choice_total,
                    r.final_flip_matched, r.final_flip_total,
                    r.market_sort_matched, r.market_sort_total,
                    r.legal_actions_matched, r.legal_actions_total,
                    r.undo_actions_matched, r.undo_actions_total,
                );
                for m in &r.mismatches {
                    eprintln!("  MISMATCH: {m}");
                }
                if !r.is_perfect() {
                    all_ok = false;
                }
                tot_fame.0 += r.fame_checked_matched;
                tot_fame.1 += r.fame_checked_total;
                tot_spend.0 += r.spendable_fame_matched;
                tot_spend.1 += r.spendable_fame_total;
                tot_cc.0 += r.critics_choice_matched;
                tot_cc.1 += r.critics_choice_total;
                tot_ff.0 += r.final_flip_matched;
                tot_ff.1 += r.final_flip_total;
                tot_mkt.0 += r.market_sort_matched;
                tot_mkt.1 += r.market_sort_total;
                tot_act.0 += r.legal_actions_matched;
                tot_act.1 += r.legal_actions_total;
                tot_undo.0 += r.undo_actions_matched;
                tot_undo.1 += r.undo_actions_total;
            }
            Err(e) => {
                eprintln!("ERROR replaying {}: {e}", f.display());
                all_ok = false;
            }
        }
    }

    println!(
        "TOTAL: fameChecked={}/{} iconFame={}/{} criticsChoice={}/{} finalFlip={}/{} marketSort={}/{} legalActions={}/{} undo={}/{}",
        tot_fame.0, tot_fame.1,
        tot_spend.0, tot_spend.1,
        tot_cc.0, tot_cc.1,
        tot_ff.0, tot_ff.1,
        tot_mkt.0, tot_mkt.1,
        tot_act.0, tot_act.1,
        tot_undo.0, tot_undo.1,
    );

    if all_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn run_bench_flip(args: &[String]) -> ExitCode {
    let iters: u64 = args
        .first()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1_000_000);

    let registry = CardRegistry::default();
    let cards = [
        CardId::LADYBUG,
        CardId::GRASSHOPPER,
        CardId::SPIDER,
        CardId::FIREFLY,
        CardId::RAT,
        CardId::GOLDFISH,
        CardId::MOLE,
        CardId::HEN,
        CardId::STARFISH,
        CardId::GORILLA,
        CardId::CLOWNFISH,
        CardId::SHARK,
    ];
    let mut base_deck = DeckBuf::new();
    for (i, &c) in cards.iter().enumerate() {
        base_deck.push_bottom(CardInstance::new(c, (i + 1) as u16));
    }
    let mut dismissed = DismissedPile::new();
    dismissed.push(CardInstance::new(CardId::MOSQUITO, 100));
    dismissed.push(CardInstance::new(CardId::MOSQUITO, 101));

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x1234_5678_9ABC_DEF0);

    let mut acc: i64 = 0;
    for _ in 0..10_000 {
        acc += simulate_single_player_flip(&registry, &mut base_deck, &dismissed, &mut rng) as i64;
    }

    let start = Instant::now();
    for _ in 0..iters {
        acc += simulate_single_player_flip(&registry, &mut base_deck, &dismissed, &mut rng) as i64;
    }
    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64();
    let flips_per_sec = (iters as f64) / secs;

    println!(
        "bench-flip: iters={iters} elapsed={:.3}s flips/sec={:.0} mean_fame={:.3} (checksum={acc})",
        secs,
        flips_per_sec,
        (acc as f64) / ((iters + 10_000) as f64)
    );

    if flips_per_sec >= 500_000.0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn parse_flag<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() {
            return Some(args[i + 1].as_str());
        }
    }
    None
}

fn parse_season(s: &str) -> (Season, bool) {
    match s.to_ascii_lowercase().as_str() {
        "s1" | "season1" => (Season::Season1, true),
        "combined" | "all" => (Season::Combined, false),
        _ => (Season::Season2, false),
    }
}

enum BotSpec {
    Random,
    McEv(McEvBotConfig),
    Nn {
        label: String,
        net: Arc<PolicyValueNet>,
        cfg: NnBotConfig,
    },
    Expectimax {
        label: String,
        net: Arc<PolicyValueNet>,
        cfg: SearchConfig,
    },
}

impl BotSpec {
    fn parse(spec: &str, mcev_cfg: McEvBotConfig, nn_cfg: NnBotConfig, search_cfg: SearchConfig) -> Result<Self, String> {
        if spec == "random" {
            Ok(Self::Random)
        } else if spec == "mc-ev" {
            Ok(Self::McEv(mcev_cfg))
        } else if let Some(path) = spec.strip_prefix("nn:") {
            let bytes = fs::read(path)
                .map_err(|e| format!("failed to read NN weights '{path}': {e}"))?;
            let net = PolicyValueNet::from_f16_bytes(&bytes)
                .map_err(|e| format!("failed to parse FTN2 weights '{path}': {e}"))?;
            Ok(Self::Nn {
                label: spec.to_string(),
                net: Arc::new(net),
                cfg: nn_cfg,
            })
        } else if let Some(path) = spec.strip_prefix("expectimax:") {
            let bytes = fs::read(path)
                .map_err(|e| format!("failed to read NN weights '{path}': {e}"))?;
            let net = PolicyValueNet::from_f16_bytes(&bytes)
                .map_err(|e| format!("failed to parse FTN2 weights '{path}': {e}"))?;
            Ok(Self::Expectimax {
                label: spec.to_string(),
                net: Arc::new(net),
                cfg: search_cfg,
            })
        } else {
            Err(format!("unknown bot spec '{spec}' (expected random, mc-ev, nn:<path.bin>, or expectimax:<path.bin>)"))
        }
    }

    fn label(&self) -> &str {
        match self {
            Self::Random => "random",
            Self::McEv(_) => "mc-ev",
            Self::Nn { label, .. } | Self::Expectimax { label, .. } => label.as_str(),
        }
    }

    fn make_bot(&self) -> Box<dyn Bot> {
        match self {
            Self::Random => Box::new(RandomBot::new()),
            Self::McEv(cfg) => Box::new(McEvBot::with_config(*cfg)),
            Self::Nn { label, net, cfg } => Box::new(NnBot::new(Arc::clone(net), *cfg, label.clone())),
            Self::Expectimax { label, net, cfg } => Box::new(ExpectimaxBot::new(Arc::clone(net), *cfg, label.clone())),
        }
    }
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn run_bench(args: &[String]) -> ExitCode {
    let hero_arg = parse_flag(args, "--hero").unwrap_or("mc-ev");
    let opp_arg = parse_flag(args, "--opp").unwrap_or("random");
    let players_arg = parse_flag(args, "--players").unwrap_or("all");
    let games_target: u64 = parse_flag(args, "--games")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1_000);
    let base_seed: u64 = parse_flag(args, "--seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(42);
    let (season, verified_only) = parse_season(parse_flag(args, "--season").unwrap_or("s2"));
    let mid_rollouts: u32 = parse_flag(args, "--mid-rollouts")
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let final_rollouts: u32 = parse_flag(args, "--final-rollouts")
        .and_then(|s| s.parse().ok())
        .unwrap_or(500);
    let nn_temp: f32 = parse_flag(args, "--nn-temp")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.0);
    let nn_final_solver = has_flag(args, "--nn-final-solver");

    let player_counts: Vec<u8> = match players_arg {
        "all" => vec![2, 3, 4],
        other => match other.parse::<u8>() {
            Ok(n) if (2..=8).contains(&n) => vec![n],
            _ => {
                eprintln!("Invalid --players value: {other}");
                return ExitCode::FAILURE;
            }
        },
    };

    let registry = CardRegistry::default();
    let mcev_cfg = McEvBotConfig {
        midgame_rollouts: mid_rollouts,
        final_flip_rollouts: final_rollouts,
        max_candidates: 128,
    };
    let nn_cfg = NnBotConfig {
        temperature: nn_temp,
        final_flip_solver: nn_final_solver,
        final_flip_rollouts: final_rollouts,
    };

    let search_cfg = if has_flag(args, "--full-search") {
        SearchConfig::default()
    } else {
        SearchConfig::fast_bench()
    };
    let hero_spec = match BotSpec::parse(hero_arg, mcev_cfg, nn_cfg, search_cfg) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let opp_spec = match BotSpec::parse(opp_arg, mcev_cfg, nn_cfg, search_cfg) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Error: {e}");
            return ExitCode::FAILURE;
        }
    };

    for &n in &player_counts {
        let num_seeds = (games_target + (n as u64) - 1) / (n as u64);
        let cfg = CrnTournamentConfig {
            num_players: n,
            season,
            verified_only,
            num_seeds,
            base_seed,
        };

        let start = Instant::now();
        let res = run_crn_tournament(
            cfg,
            &registry,
            || hero_spec.make_bot(),
            || opp_spec.make_bot(),
        );
        let secs = start.elapsed().as_secs_f64();
        let gps = (res.total_games as f64) / secs.max(1e-9);

        println!(
            "bench [{n}P {:?}]: games={} ({} seeds x {} seats) hero={} vs opp={} wins={}/{} ({:.2}%) 95%_Wilson_CI=[{:.2}%, {:.2}%] elo={:+.1} elapsed={:.3}s games/sec={:.1} hash=0x{:016x}",
            season,
            res.total_games,
            res.num_seeds,
            n,
            hero_spec.label(),
            opp_spec.label(),
            res.hero_wins,
            res.total_games,
            res.hero_win_rate * 100.0,
            res.wilson_low * 100.0,
            res.wilson_high * 100.0,
            res.elo_delta,
            secs,
            gps,
            res.result_hash,
        );
    }

    ExitCode::SUCCESS
}

fn build_final_market_benchmark_state(
    registry: &CardRegistry,
    num_players: u8,
    seed: u64,
) -> GameState {
    let mut state = GameState::new(registry, Season::Season2, num_players, seed, seed ^ 0x55AA);
    state.round = 7;
    state.final_flip_triggered = true;
    state.critics_choice = Some(0);
    state.phase = Phase::Market;
    state.subphase = SubPhase::MarketAction;
    state.active_player = 0;
    state.first_player = 0;

    let hero_grid_cards = [
        CardId::MOSQUITO,
        CardId::LADYBUG,
        CardId::GRASSHOPPER,
        CardId::RAT,
        CardId::GOLDFISH,
        CardId::STARFISH,
    ];
    let hero_deck_cards = [
        CardId::SPIDER,
        CardId::FIREFLY,
        CardId::HEN,
        CardId::GORILLA,
        CardId::CLOWNFISH,
        CardId::SHARK,
    ];
    let opp_deck_cards = [
        CardId::LADYBUG,
        CardId::GRASSHOPPER,
        CardId::SPIDER,
        CardId::RAT,
        CardId::GOLDFISH,
        CardId::MOLE,
        CardId::HEN,
        CardId::STARFISH,
        CardId::GORILLA,
        CardId::SLOTH,
    ];

    let mut inst_id: u16 = 500;
    for s in 0..num_players as usize {
        state.players[s].deck.clear();
        state.players[s].grid.clear();
        state.players[s].dismissed.clear();
        if s == 0 {
            for (slot, &c) in hero_grid_cards.iter().enumerate() {
                state.players[0].grid.stacks[MAIN_SLOT_START + slot]
                    .push(GridCard::new(c, inst_id));
                inst_id += 1;
            }
            for &c in &hero_deck_cards {
                state.players[0].deck.push_bottom(CardInstance::new(c, inst_id));
                inst_id += 1;
            }
            state.players[0].dismissed.push(CardInstance::new(CardId::MOSQUITO, inst_id));
            inst_id += 1;
            state.players[0].fame = 31;
            state.players[0].spendable_fame = 31;
            state.players[0].actions_remaining = 2;
            state.players[0].total_actions = 2;
        } else {
            for &c in &opp_deck_cards {
                state.players[s].deck.push_bottom(CardInstance::new(c, inst_id));
                inst_id += 1;
            }
            state.players[s].fame = 28;
            state.players[s].spendable_fame = 0;
            state.players[s].acted_this_market = true;
        }
    }

    let market_cards = [
        CardId::SALAMANDER,
        CardId::GOLDFISH,
        CardId::MOLE,
        CardId::GORILLA,
        CardId::SHARK,
    ];
    for (slot, &c) in market_cards.iter().enumerate() {
        state.market[slot] = Some(CardInstance::new(c, inst_id));
        inst_id += 1;
    }

    state
}

fn run_solve(args: &[String]) -> ExitCode {
    let rollouts: u32 = parse_flag(args, "--rollouts")
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_FINAL_FLIP_ROLLOUTS);
    let target_candidates: usize = parse_flag(args, "--target-candidates")
        .and_then(|s| s.parse().ok())
        .unwrap_or(40);
    let num_players: u8 = parse_flag(args, "--players")
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let seed: u64 = parse_flag(args, "--seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(42);

    let registry = CardRegistry::default();
    let state = build_final_market_benchmark_state(&registry, num_players, seed);

    let t_enum = Instant::now();
    let (mut candidates, total_explored) = enumerate_market_turn_candidates(&state, &registry, 512);
    let enum_ms = t_enum.elapsed().as_secs_f64() * 1000.0;
    let total_unique = candidates.len();

    let eval_count = target_candidates.min(candidates.len());
    candidates.truncate(eval_count);

    let t_eval = Instant::now();
    let ranked = evaluate_final_flip_candidates(&state, &candidates, &registry, rollouts, seed);
    let eval_ms = t_eval.elapsed().as_secs_f64() * 1000.0;
    let total_ms = enum_ms + eval_ms;

    let cands_per_sec = (eval_count as f64) / (eval_ms / 1000.0).max(1e-9);
    let total_rollouts = (eval_count as u64) * (rollouts as u64);
    let rollouts_per_sec = (total_rollouts as f64) / (eval_ms / 1000.0).max(1e-9);

    println!(
        "solve [{num_players}P]: explored={total_explored} unique={total_unique} evaluated={eval_count} rollouts={rollouts} enum_ms={enum_ms:.2} eval_ms={eval_ms:.2} total_ms={total_ms:.2} cands/sec={cands_per_sec:.1} rollouts/sec={rollouts_per_sec:.0}"
    );
    for (i, c) in ranked.iter().take(5).enumerate() {
        println!(
            "  #{}: win_prob={:.2}% E[margin]={:+.2} E[fame]={:.2} std={:.2} P(>=30)={:.1}% actions={:?}",
            i + 1,
            c.win_prob * 100.0,
            c.expected_margin,
            c.expected_fame,
            c.fame_std,
            c.p_ge_30 * 100.0,
            c.actions
        );
    }

    if total_ms < 250.0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn run_fuzz(args: &[String]) -> ExitCode {
    let num_games: u64 = parse_flag(args, "--games")
        .and_then(|s| s.parse().ok())
        .unwrap_or(6_000);
    let base_seed: u64 = parse_flag(args, "--seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(42);

    let registry = CardRegistry::default();
    let start = Instant::now();
    match run_fuzz_suite(&registry, num_games, base_seed) {
        Ok(res) => {
            let secs = start.elapsed().as_secs_f64();
            let gps = (res.games_completed as f64) / secs.max(1e-9);
            println!(
                "fuzz: PASS games={} steps={} avg_rounds={:.2} max_rounds={} max_actions={} illegal_probes={} elapsed={:.3}s games/sec={:.1}",
                res.games_completed,
                res.total_steps,
                (res.total_rounds as f64) / (res.games_completed.max(1) as f64),
                res.max_rounds_in_game,
                res.max_actions_in_game,
                res.illegal_probes_verified,
                secs,
                gps
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("fuzz: FAIL: {err}");
            ExitCode::FAILURE
        }
    }
}
