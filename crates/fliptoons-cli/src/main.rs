mod analyze_replays;
mod diag_disagree;
mod diag_f1;
mod diag_f3;
mod diag_f6;
mod parity;

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use fliptoons_core::bot::{Bot, McEvBot, McEvBotConfig, NnBot, NnBotConfig, RandomBot};
use fliptoons_core::card::{CardId, CardRegistry, Season};
use fliptoons_core::deck::{CardInstance, DeckBuf, DismissedPile};
use fliptoons_core::eval::{elo_delta, run_crn_tournament, run_fuzz_suite, CrnTournamentConfig};
use fliptoons_core::flip::simulate_single_player_flip;
use fliptoons_core::grid::{GridCard, MAIN_SLOT_START};
use fliptoons_core::nn::PolicyValueNet;
use fliptoons_core::nn_v4::{NnScratchV4, PolicyValueNetV4, FTN4_MAGIC};
use fliptoons_core::rl::{
    encode_afterstate_observation, evaluate_terminal_win_probs, rl_subphase_of, RlState,
    RlSubphase, F_GLOBAL, F_SEAT, NUM_ACTIONS,
};
use fliptoons_core::rl_v4::{
    encode_observation_v4_with_raccoon_into, fill_legal_action_mask_v4,
    index_to_action_v4_with_raccoon, ObsV4, ACT_PASS_V4, ACT_RACCOON_PILE_START_V4,
    NUM_ACTIONS_V4,
};
use fliptoons_core::rng::{splitmix64, SplitRng, Xoshiro256PlusPlus};
use fliptoons_core::state::MAX_PLAYERS;
use fliptoons_core::search::{advise_search, SearchConfig};
use fliptoons_core::search_v3::{
    advise_search_v3, advise_search_v3_v4, run_flip_phase_priority_key, DeepAlgo, SearchV3Config,
};
use fliptoons_core::solver::{
    enumerate_market_turn_candidates, evaluate_final_flip_candidates, solve_final_flip,
    DEFAULT_FINAL_FLIP_ROLLOUTS,
};
use fliptoons_core::state::{Action, GameState, Phase, SubPhase, MAX_MARKET_SLOTS};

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
        "diag-b2" => run_diag_b2(&args[1..]),
        "diag-b5" => run_diag_b5(&args[1..]),
        "diag-disagree" => diag_disagree::run_diag_disagree(&args[1..]),
        "analyze-replays" => analyze_replays::run_analyze_replays(&args[1..]),
        "diag-f1" => run_wave0_diag("diag-f1", &args[1..]),
        "diag-f3" => run_wave0_diag("diag-f3", &args[1..]),
        "diag-f6" => run_wave0_diag("diag-f6", &args[1..]),
        other => {
            eprintln!("Unknown subcommand: {other}");
            print_usage();
            ExitCode::FAILURE
        }
    }
}

fn print_usage() {
    eprintln!(
        "Usage:\n  fliptoons-cli parity [fixture.json ...]\n  fliptoons-cli bench-flip [iterations]\n  fliptoons-cli bench [--hero random|mc-ev|nn:<path.bin>|expectimax:<path.bin>] [--opp random|mc-ev|nn:<path.bin>|expectimax:<path.bin>] [--players 2|3|4|all] [--games 1000] [--seed 42] [--season s2|s1|combined] [--search-preset fast|default|wide2x|wide4x|wide8x] [--hero-search-preset <preset>] [--opp-search-preset <preset>] [--mid-rollouts 64] [--final-rollouts 500] [--nn-temp 0.0] [--nn-final-solver] [--hero-c-prior <f64>] [--opp-c-prior <f64>] [--hero-opp-tau <f32>] [--opp-opp-tau <f32>]\n  fliptoons-cli diag-b2 [--weights <path.bin>] [--states 500] [--flips 256] [--players 2] [--seed 202602]\n  fliptoons-cli diag-disagree --hero <bot> --opp <bot> [--players 2|3|4|all] [--games 24] [--seed 202612] [--threads 2] [--cf-rollouts 8] [--v3-preset fast|mid|deep] [--hero-v3-preset <preset>] [--opp-v3-preset <preset>] [--json-out <path>]\n  fliptoons-cli diag-b5 [--weights <path.bin>] [--states 200] [--rollouts 64] [--seat0-games-t1 2000] [--seat0-games-t0 1000] [--seed 202605] [--threads 2] [--part all|1|2]\n  fliptoons-cli solve [--rollouts 5000] [--target-candidates 40] [--players 2|3|4] [--seed 42]\n  fliptoons-cli fuzz [--games 6000] [--seed 42]\n  fliptoons-cli analyze-replays <dir> [--min-elo <u32>] [--players 2|3|4|all] [--mode s2|combined|all] [--bots <specs>] [--top-blindspots <N>] [--seed <u64>] [--json-out <path>]"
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

pub(crate) fn parse_flag<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() {
            return Some(args[i + 1].as_str());
        }
    }
    None
}

pub(crate) fn parse_season(s: &str) -> (Season, bool) {
    match s.to_ascii_lowercase().as_str() {
        "s1" | "season1" => (Season::Season1, false),
        "combined" | "all" => (Season::Combined, false),
        _ => (Season::Season2, false),
    }
}

pub(crate) fn parse_search_preset(name: &str) -> Result<(&'static str, SearchConfig), String> {
    match name.to_ascii_lowercase().as_str() {
        "fast" | "fast_bench" => Ok(("fast", SearchConfig::fast_bench())),
        "default" | "full" => Ok(("default", SearchConfig::default())),
        "wide2x" => Ok((
            "wide2x",
            SearchConfig {
                root_k: 12,
                halving_schedule: [32, 64, 128],
                max_prefix_candidates: 144,
                final_hero_pmf_flips: 4_000,
                final_opp_pmf_flips: 15_000,
                final_joint_flips: 1_024,
                leaf_final_flips: 48,
                max_final_candidates: 64,
                ..SearchConfig::default()
            },
        )),
        "wide4x" => Ok((
            "wide4x",
            SearchConfig {
                root_k: 16,
                halving_schedule: [64, 128, 256],
                max_prefix_candidates: 192,
                final_hero_pmf_flips: 8_000,
                final_opp_pmf_flips: 20_000,
                final_joint_flips: 2_048,
                leaf_final_flips: 64,
                max_final_candidates: 80,
                ..SearchConfig::default()
            },
        )),
        "wide8x" => Ok((
            "wide8x",
            SearchConfig {
                root_k: 24,
                halving_schedule: [128, 256, 512],
                max_prefix_candidates: 256,
                final_hero_pmf_flips: 16_000,
                final_opp_pmf_flips: 30_000,
                final_joint_flips: 4_096,
                leaf_final_flips: 96,
                max_final_candidates: 96,
                ..SearchConfig::default()
            },
        )),
        other => Err(format!(
            "unknown search preset '{other}' (expected fast, default, wide2x, wide4x, or wide8x)"
        )),
    }
}

pub(crate) fn parse_v3_preset(name: &str) -> Result<(&'static str, SearchV3Config), String> {
    match name.to_ascii_lowercase().as_str() {
        // Production WASM-equivalent budgets (~2.5-3.0x native-to-WASM SIMD128 factor):
        //   fast:   ~0.4s WASM (~130-160 ms native)
        //   mid:    ~2.5s WASM (~800-1000 ms native)
        //   deep:   ~10-15s WASM (~3.5-5.5 s native)
        "regime-r4-w48" => Ok(("regime-r4-w48", SearchV3Config::regime_split_r4_w48())),
        "regime-r4-w64" => Ok(("regime-r4-w64", SearchV3Config::regime_split_r4_w64())),
        "regime-r3-w48" => Ok(("regime-r3-w48", SearchV3Config::regime_split_r3_w48())),
        "regime-r4-2r-w64" => Ok(("regime-r4-2r-w64", SearchV3Config::regime_split_r4_2r_w64())),
        "regime-r4-2r-w96" => Ok(("regime-r4-2r-w96", SearchV3Config::regime_split_r4_2r_w96())),
        "regime-r4-puct-w64-s48" => Ok(("regime-r4-puct-w64-s48", SearchV3Config::regime_split_r4_puct_w64_s48())),
        "regime-r4-hybrid" => Ok(("regime-r4-hybrid", SearchV3Config::regime_split_r4_hybrid())),
        "regime-r4-hybrid-max" => Ok(("regime-r4-hybrid-max", SearchV3Config::regime_split_r4_hybrid_max())),
        "regime-r4-hybrid-deep" => Ok(("regime-r4-hybrid-deep", SearchV3Config::regime_split_r4_hybrid_deep())),
        "regime-r4-puct-all" => Ok(("regime-r4-puct-all", SearchV3Config::regime_split_r4_puct_all())),
        "regime-r4-teacher-max" => Ok(("regime-r4-teacher-max", SearchV3Config::regime_split_r4_teacher_max())),
        "fast" => Ok((
            "fast",
            SearchV3Config {
                fast_budget_ms: 400.0,
                max_budget_ms: 400.0,
                fast_worlds: 24,
                max_deep_worlds: 0,
                m0_crn: 8.0,
                tau_phase: 0.005,
                ..SearchV3Config::default()
            },
        )),
        "fast16" => Ok((
            "fast16",
            SearchV3Config {
                fast_budget_ms: 400.0,
                max_budget_ms: 400.0,
                fast_worlds: 16,
                max_deep_worlds: 0,
                m0_crn: 8.0,
                tau_phase: 0.005,
                ..SearchV3Config::default()
            },
        )),
        "mid" => Ok((
            "mid",
            SearchV3Config {
                fast_budget_ms: 400.0,
                max_budget_ms: 2_500.0,
                fast_worlds: 16,
                max_deep_worlds: 64,
                m0_crn: 8.0,
                tau_phase: 0.005,
                ..SearchV3Config::default()
            },
        )),
        "deep" => Ok((
            "deep",
            SearchV3Config {
                fast_budget_ms: 400.0,
                max_budget_ms: 15_000.0,
                fast_worlds: 24,
                max_deep_worlds: 256,
                m0_crn: 8.0,
                tau_phase: 0.005,
                ..SearchV3Config::default()
            },
        )),
        "deep32" => Ok((
            "deep32",
            SearchV3Config {
                fast_budget_ms: 400.0,
                max_budget_ms: 2_500.0,
                fast_worlds: 16,
                max_deep_worlds: 32,
                m0_crn: 8.0,
                tau_phase: 0.005,
                ..SearchV3Config::default()
            },
        )),
        "mid-puct" => Ok((
            "mid-puct",
            SearchV3Config {
                fast_budget_ms: 400.0,
                max_budget_ms: 2_500.0,
                fast_worlds: 16,
                max_deep_worlds: 64,
                deep_algo: DeepAlgo::Puct,
                puct_worlds: 16,
                puct_sims: 48,
                puct_c: 0.65,
                puct_fpu_penalty: 0.03,
                m0_crn: 8.0,
                tau_phase: 0.005,
                ..SearchV3Config::default()
            },
        )),
        "deep-puct" => Ok((
            "deep-puct",
            SearchV3Config {
                fast_budget_ms: 400.0,
                max_budget_ms: 15_000.0,
                fast_worlds: 24,
                max_deep_worlds: 256,
                deep_algo: DeepAlgo::Puct,
                puct_worlds: 32,
                puct_sims: 80,
                puct_c: 0.65,
                puct_fpu_penalty: 0.03,
                m0_crn: 8.0,
                tau_phase: 0.005,
                ..SearchV3Config::default()
            },
        )),
        "default" => Ok(("default", SearchV3Config::default())),
        other => Err(format!(
            "unknown v3 preset '{other}' (expected fast, fast16, mid, deep, deep32, mid-puct, deep-puct, or default)"
        )),
    }
}

pub(crate) fn parse_v3_config_from_args(args: &[String], role: &str) -> Result<SearchV3Config, String> {
    let base_preset = parse_flag(args, "--v3-preset");
    let role_preset_flag = format!("--{role}-v3-preset");
    let preset_opt = parse_flag(args, &role_preset_flag).or(base_preset);
    let mut cfg = if let Some(p) = preset_opt {
        parse_v3_preset(p)?.1
    } else {
        SearchV3Config::default()
    };

    let worlds_flag = format!("--{role}-v3-worlds");
    if let Some(s) = parse_flag(args, &worlds_flag) {
        let w = s
            .parse::<u32>()
            .map_err(|_| format!("Invalid {worlds_flag} value: {s}"))?;
        cfg.max_deep_worlds = w;
        if w == 0 {
            cfg.max_budget_ms = cfg.fast_budget_ms;
        } else if cfg.max_budget_ms <= cfg.fast_budget_ms {
            cfg.max_budget_ms = 15_000.0;
        }
    }
    let fast_worlds_flag = format!("--{role}-v3-fast-worlds");
    if let Some(s) = parse_flag(args, &fast_worlds_flag) {
        let w = s
            .parse::<u32>()
            .map_err(|_| format!("Invalid {fast_worlds_flag} value: {s}"))?;
        cfg.fast_worlds = w.max(1);
    }
    let fast_only_flag = format!("--{role}-v3-fast-only");
    if has_flag(args, &fast_only_flag) {
        cfg.max_deep_worlds = 0;
        cfg.max_budget_ms = cfg.fast_budget_ms;
    }
    let m0_flag = format!("--{role}-v3-m0");
    if let Some(s) = parse_flag(args, &m0_flag).or_else(|| parse_flag(args, "--v3-m0")) {
        cfg.m0_crn = s
            .parse::<f64>()
            .map_err(|_| format!("Invalid {m0_flag} value: {s}"))?;
    }
    let tau_flag = format!("--{role}-v3-tau-phase");
    if let Some(s) = parse_flag(args, &tau_flag).or_else(|| parse_flag(args, "--v3-tau-phase")) {
        cfg.tau_phase = s
            .parse::<f64>()
            .map_err(|_| format!("Invalid {tau_flag} value: {s}"))?;
    }
    let cv_flag = format!("--{role}-v3-cv-mode");
    if let Some(s) = parse_flag(args, &cv_flag).or_else(|| parse_flag(args, "--v3-cv-mode")) {
        cfg.cv_fixed = match s.to_ascii_lowercase().as_str() {
            "fixed" => true,
            "legacy" => false,
            _ => return Err(format!("Invalid {cv_flag} value: {s} (expected fixed|legacy)")),
        };
    }
    let ft_flag = format!("--{role}-v3-deep-full-turn");
    if let Some(s) = parse_flag(args, &ft_flag).or_else(|| parse_flag(args, "--v3-deep-full-turn")) {
        cfg.deep_full_turn = s
            .parse::<bool>()
            .map_err(|_| format!("Invalid {ft_flag} value: {s} (expected true|false)"))?;
    }
    let halv_flag = format!("--{role}-v3-deep-halving");
    if let Some(s) = parse_flag(args, &halv_flag).or_else(|| parse_flag(args, "--v3-deep-halving")) {
        cfg.deep_halving = s
            .parse::<bool>()
            .map_err(|_| format!("Invalid {halv_flag} value: {s} (expected true|false)"))?;
    }
    let algo_flag = format!("--{role}-v3-deep-algo");
    if let Some(s) = parse_flag(args, &algo_flag).or_else(|| parse_flag(args, "--v3-deep-algo")) {
        cfg.deep_algo = match s.to_ascii_lowercase().as_str() {
            "2round" => DeepAlgo::TwoRound,
            "puct" => {
                if cfg.max_budget_ms <= cfg.fast_budget_ms {
                    cfg.max_budget_ms = 2_500.0;
                }
                DeepAlgo::Puct
            }
            _ => {
                return Err(format!(
                    "Invalid {algo_flag} value: {s} (expected 2round|puct)"
                ))
            }
        };
    }
    let puct_c_flag = format!("--{role}-v3-puct-c");
    if let Some(s) = parse_flag(args, &puct_c_flag).or_else(|| parse_flag(args, "--v3-puct-c")) {
        cfg.puct_c = s
            .parse::<f64>()
            .map_err(|_| format!("Invalid {puct_c_flag} value: {s}"))?;
    }
    let puct_w_flag = format!("--{role}-v3-puct-worlds");
    if let Some(s) =
        parse_flag(args, &puct_w_flag).or_else(|| parse_flag(args, "--v3-puct-worlds"))
    {
        cfg.puct_worlds = s
            .parse::<u32>()
            .map_err(|_| format!("Invalid {puct_w_flag} value: {s}"))?;
    }
    let puct_s_flag = format!("--{role}-v3-puct-sims");
    if let Some(s) = parse_flag(args, &puct_s_flag).or_else(|| parse_flag(args, "--v3-puct-sims")) {
        cfg.puct_sims = s
            .parse::<u32>()
            .map_err(|_| format!("Invalid {puct_s_flag} value: {s}"))?;
    }
    let puct_fpu_flag = format!("--{role}-v3-puct-fpu-penalty");
    if let Some(s) =
        parse_flag(args, &puct_fpu_flag).or_else(|| parse_flag(args, "--v3-puct-fpu-penalty"))
    {
        cfg.puct_fpu_penalty = s
            .parse::<f64>()
            .map_err(|_| format!("Invalid {puct_fpu_flag} value: {s}"))?;
    }
    Ok(cfg)
}


#[derive(Default)]
pub(crate) struct SearchTelemetry {
    pub(crate) durations_ms: Vec<f64>,
    pub(crate) nn_evals: Vec<u32>,
    pub(crate) rollouts: Vec<u32>,
    pub(crate) cache_hits: u64,
}

impl SearchTelemetry {
    pub(crate) fn clear(&mut self) {
        self.durations_ms.clear();
        self.nn_evals.clear();
        self.rollouts.clear();
        self.cache_hits = 0;
    }

    pub(crate) fn search_calls(&self) -> usize {
        self.durations_ms.len()
    }

    pub(crate) fn summary_line(&self, role: &str, label: &str) -> Option<String> {
        if self.durations_ms.is_empty() {
            return None;
        }
        let mut sorted = self.durations_ms.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let n = self.search_calls();
        let total_decs = (n as u64) + self.cache_hits;
        let hit_pct = if total_decs > 0 {
            (self.cache_hits as f64) * 100.0 / (total_decs as f64)
        } else {
            0.0
        };
        let mean_ms = sorted.iter().sum::<f64>() / (n as f64);
        let p50_ms = sorted[(n - 1) / 2];
        let p95_ms = sorted[((n - 1) as f64 * 0.95).floor() as usize];
        let max_ms = sorted[n - 1];
        // ~2.5-3.0x native-to-WASM SIMD128 factor (2.75x midpoint).
        const WASM_FACTOR: f64 = 2.75;
        let wasm_mean = mean_ms * WASM_FACTOR;
        let wasm_p95 = p95_ms * WASM_FACTOR;
        let mean_nn = self.nn_evals.iter().map(|&x| x as f64).sum::<f64>() / (n as f64);
        let mean_ro = self.rollouts.iter().map(|&x| x as f64).sum::<f64>() / (n as f64);
        Some(format!(
            "  telemetry [{role} {label}]: search_calls={n} cache_hits={} ({hit_pct:.1}%) native_ms(mean={mean_ms:.2}, p50={p50_ms:.2}, p95={p95_ms:.2}, max={max_ms:.2}) est_wasm_ms_2.75x(mean={wasm_mean:.1}, p95={wasm_p95:.1}) mean_nn_evals={mean_nn:.1} mean_rollouts={mean_ro:.1}",
            self.cache_hits
        ))
    }
}

struct TelemetryExpectimaxBot {
    net: Arc<PolicyValueNet>,
    config: SearchConfig,
    label: String,
    telemetry: Arc<Mutex<SearchTelemetry>>,
    cached_plan: Vec<Action>,
    plan_cursor: usize,
    plan_round: u32,
    plan_seat: u8,
    expected_market: [Option<CardId>; MAX_MARKET_SLOTS],
}

impl TelemetryExpectimaxBot {
    fn new(
        net: Arc<PolicyValueNet>,
        config: SearchConfig,
        label: String,
        telemetry: Arc<Mutex<SearchTelemetry>>,
    ) -> Self {
        Self {
            net,
            config,
            label,
            telemetry,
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
}

impl Bot for TelemetryExpectimaxBot {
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
        if self.plan_cursor < self.cached_plan.len()
            && self.plan_round == state.round
            && self.plan_seat == state.active_player
            && Self::market_ids(state) == self.expected_market
        {
            let next_act = self.cached_plan[self.plan_cursor];
            if state.is_action_legal(registry, next_act).is_ok() {
                self.plan_cursor += 1;
                if let Ok(mut t) = self.telemetry.lock() {
                    t.cache_hits += 1;
                }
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

        let search_seed = splitmix64(
            rng.next_u64() ^ ((state.round as u64) << 16) ^ (state.active_player as u64),
        );
        let t0 = Instant::now();
        let advice = advise_search(state, registry, &self.net, &self.config, search_seed, None);
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Ok(mut t) = self.telemetry.lock() {
            t.durations_ms.push(dt_ms);
            t.nn_evals.push(advice.nn_evals);
            t.rollouts.push(advice.total_rollouts);
        }

        if let Some(best) = advice.candidates.first() {
            if let Some(&first) = best.actions.first() {
                if best.actions.len() > 1 && !best.truncated_at_reveal {
                    let mut probe = *state;
                    let pre_toon = probe.toon_deck.len();
                    if probe.apply_action(registry, first).is_ok() && probe.toon_deck.len() == pre_toon {
                        self.cached_plan = best.actions.clone();
                        self.plan_cursor = 1;
                        self.plan_round = state.round;
                        self.plan_seat = state.active_player;
                        self.expected_market = Self::market_ids(&probe);
                    }
                }
                return first;
            }
        }
        state.legal_actions(registry, false)[0]
    }
}

/// Probes whether applying `action` to `state` is non-revealing and stays within the same
/// `(round, active_player, phase)` turn. Returns `Some(next_state)` if caching subsequent planned
/// actions is valid, or `None` if the action reveals hidden `toon_deck` state, shuffles `toon_deck`,
/// ends the turn/phase, or is illegal.
pub(crate) fn probe_non_revealing_same_turn(
    state: &GameState,
    action: Action,
    registry: &CardRegistry,
) -> Option<GameState> {
    if matches!(action, Action::PigPlaceInDeck(None) | Action::UndoLast) {
        return None;
    }
    let mut probe = *state;
    let pre_toon = probe.toon_deck.len();
    if probe.apply_action(registry, action).is_err() {
        return None;
    }
    if probe.toon_deck.len() != pre_toon {
        return None;
    }
    if probe.round != state.round
        || probe.active_player != state.active_player
        || probe.phase != state.phase
    {
        return None;
    }
    Some(probe)
}

enum V3BotNet {
    V23(Arc<PolicyValueNet>),
    V4(Arc<PolicyValueNetV4>),
}

pub(crate) struct TelemetryV3Bot {
    net: V3BotNet,
    config: SearchV3Config,
    label: String,
    telemetry: Arc<Mutex<SearchTelemetry>>,
    cached_plan: Vec<Action>,
    plan_cursor: usize,
    plan_round: u32,
    plan_seat: u8,
    plan_phase: Option<Phase>,
    expected_market: [Option<CardId>; MAX_MARKET_SLOTS],
}

impl TelemetryV3Bot {
    pub(crate) fn new(
        net: Arc<PolicyValueNet>,
        config: SearchV3Config,
        label: String,
        telemetry: Arc<Mutex<SearchTelemetry>>,
    ) -> Self {
        Self {
            net: V3BotNet::V23(net),
            config,
            label,
            telemetry,
            cached_plan: Vec::new(),
            plan_cursor: 0,
            plan_round: 0,
            plan_seat: 255,
            plan_phase: None,
            expected_market: [None; MAX_MARKET_SLOTS],
        }
    }

    pub(crate) fn new_v4(
        net: Arc<PolicyValueNetV4>,
        config: SearchV3Config,
        label: String,
        telemetry: Arc<Mutex<SearchTelemetry>>,
    ) -> Self {
        Self {
            net: V3BotNet::V4(net),
            config,
            label,
            telemetry,
            cached_plan: Vec::new(),
            plan_cursor: 0,
            plan_round: 0,
            plan_seat: 255,
            plan_phase: None,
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

    fn clear_cache(&mut self) {
        self.cached_plan.clear();
        self.plan_cursor = 0;
        self.plan_round = 0;
        self.plan_seat = 255;
        self.plan_phase = None;
        self.expected_market = [None; MAX_MARKET_SLOTS];
    }
}

impl Bot for TelemetryV3Bot {
    fn name(&self) -> &str {
        &self.label
    }

    fn reset_for_game(&mut self) {
        self.clear_cache();
    }

    fn choose_action(
        &mut self,
        state: &GameState,
        registry: &CardRegistry,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Action {
        if self.plan_cursor < self.cached_plan.len()
            && self.plan_round == state.round
            && self.plan_seat == state.active_player
            && self.plan_phase == Some(state.phase)
            && Self::market_ids(state) == self.expected_market
        {
            let next_act = self.cached_plan[self.plan_cursor];
            if state.is_action_legal(registry, next_act).is_ok() {
                self.plan_cursor += 1;
                if let Ok(mut t) = self.telemetry.lock() {
                    t.cache_hits += 1;
                }
                if let Some(probe) = probe_non_revealing_same_turn(state, next_act, registry) {
                    self.expected_market = Self::market_ids(&probe);
                } else {
                    self.clear_cache();
                }
                return next_act;
            }
        }

        self.clear_cache();

        let search_seed = splitmix64(
            rng.next_u64() ^ ((state.round as u64) << 16) ^ (state.active_player as u64),
        );
        let t0 = Instant::now();
        let advice = match &self.net {
            V3BotNet::V23(net) => {
                advise_search_v3(state, registry, net, &self.config, search_seed)
            }
            V3BotNet::V4(net) => {
                advise_search_v3_v4(state, registry, net, &self.config, search_seed)
            }
        };
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Ok(mut t) = self.telemetry.lock() {
            t.durations_ms.push(dt_ms);
            t.nn_evals.push(advice.nn_evals);
            t.rollouts.push(advice.total_rollouts);
        }
        if let Some(best) = advice.candidates.first() {
            if let Some(&first) = best.actions.first() {
                if state.is_action_legal(registry, first).is_ok() {
                    if best.actions.len() > 1 {
                        if let Some(probe) = probe_non_revealing_same_turn(state, first, registry) {
                            self.cached_plan = best.actions.clone();
                            self.plan_cursor = 1;
                            self.plan_round = state.round;
                            self.plan_seat = state.active_player;
                            self.plan_phase = Some(state.phase);
                            self.expected_market = Self::market_ids(&probe);
                        }
                    }
                    return first;
                }
            }
        }
        state.legal_actions(registry, false)[0]
    }
}

pub(crate) struct NnV4Bot {
    net: Arc<PolicyValueNetV4>,
    config: NnBotConfig,
    structural_only: bool,
    label: String,
    scratch: NnScratchV4,
    obs: ObsV4,
    cached_plan: Vec<Action>,
    plan_cursor: usize,
    plan_round: u32,
    plan_seat: u8,
    expected_market: [Option<CardId>; MAX_MARKET_SLOTS],
}

impl NnV4Bot {
    pub(crate) fn new(
        net: Arc<PolicyValueNetV4>,
        config: NnBotConfig,
        structural_only: bool,
        label: impl Into<String>,
    ) -> Self {
        Self {
            net,
            config,
            structural_only,
            label: label.into(),
            scratch: NnScratchV4::new(1),
            obs: ObsV4::zeroed(),
            cached_plan: Vec::new(),
            plan_cursor: 0,
            plan_round: 0,
            plan_seat: 255,
            expected_market: [None; MAX_MARKET_SLOTS],
        }
    }

    fn market_ids(state: &GameState) -> [Option<CardId>; MAX_MARKET_SLOTS] {
        let mut ids = [None; MAX_MARKET_SLOTS];
        for (i, slot) in state.market.iter().enumerate() {
            ids[i] = slot.map(|c| c.card);
        }
        ids
    }

    fn select_from_logits(
        &self,
        logits: &[f32; NUM_ACTIONS_V4],
        mask: &[bool; NUM_ACTIONS_V4],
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
        if self.config.temperature <= 0.0 {
            return best_idx;
        }
        let inv_t = 1.0f32 / self.config.temperature;
        let mut probs = [0.0f32; NUM_ACTIONS_V4];
        let mut sum = 0.0f32;
        for i in 0..NUM_ACTIONS_V4 {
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
        for i in 0..NUM_ACTIONS_V4 {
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
        &mut self,
        state: &GameState,
        registry: &CardRegistry,
        raccoon_pile: Option<u8>,
        rng: &mut Xoshiro256PlusPlus,
    ) -> usize {
        let mut mask = [false; NUM_ACTIONS_V4];
        fill_legal_action_mask_v4(state, raccoon_pile, registry, &mut mask);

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

        encode_observation_v4_with_raccoon_into(
            state,
            state.active_player as usize,
            raccoon_pile,
            registry,
            self.structural_only,
            &mut self.obs,
        );
        let (logits, _v_dec) = self.net.forward(&self.obs, &mut self.scratch);
        self.select_from_logits(&logits, &mask, rng)
    }
}

impl Bot for NnV4Bot {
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
                && Self::market_ids(state) == self.expected_market
            {
                let next_act = self.cached_plan[self.plan_cursor];
                if state.is_action_legal(registry, next_act).is_ok() {
                    self.plan_cursor += 1;
                    let mut probe = *state;
                    probe.toon_deck.clear();
                    if probe.apply_action(registry, next_act).is_ok() {
                        if probe.market_count() != state.market_count()
                            && matches!(
                                next_act,
                                Action::CrowChoose(Some(_)) | Action::HorseDiscardSlot(_)
                            )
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

            let is_final_market_turn = state.phase == Phase::Market
                && (state.final_flip_triggered || state.market_count() == 0);
            if is_final_market_turn {
                let eval_seed = splitmix64(
                    rng.next_u64() ^ ((state.round as u64) << 16) ^ (state.active_player as u64),
                );
                let search_state = fliptoons_core::solver::sanitize_search_state(state, eval_seed);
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
                            self.expected_market = Self::market_ids(&probe);
                        }
                    }
                    return first;
                }
            }
        }

        let persp = state.active_player as usize;
        if rl_subphase_of(state, None) == RlSubphase::RaccoonPile {
            let pile_act = self.choose_canonical_step(state, registry, None, rng);
            if pile_act == ACT_PASS_V4 {
                return Action::RaccoonChoose(None);
            }
            let rel_seat = pile_act - ACT_RACCOON_PILE_START_V4;
            let abs_pile = ((persp + rel_seat) % (state.num_players as usize)) as u8;
            let card_act = self.choose_canonical_step(state, registry, Some(abs_pile), rng);
            return index_to_action_v4_with_raccoon(
                state,
                card_act,
                persp,
                Some(abs_pile),
                registry,
            )
            .expect("NnV4Bot RaccoonCard canonical action must decode cleanly");
        }

        let act_id = self.choose_canonical_step(state, registry, None, rng);
        index_to_action_v4_with_raccoon(state, act_id, persp, None, registry)
            .expect("NnV4Bot canonical action must decode cleanly")
    }
}

pub(crate) enum BotSpec {
    Random,
    McEv(McEvBotConfig),
    Nn {
        label: String,
        net: Arc<PolicyValueNet>,
        cfg: NnBotConfig,
    },
    NnV4 {
        label: String,
        net: Arc<PolicyValueNetV4>,
        cfg: NnBotConfig,
        structural_only: bool,
    },
    Expectimax {
        label: String,
        net: Arc<PolicyValueNet>,
        cfg: SearchConfig,
        telemetry: Arc<Mutex<SearchTelemetry>>,
    },
    V3Search {
        label: String,
        net: Arc<PolicyValueNet>,
        cfg: SearchV3Config,
        telemetry: Arc<Mutex<SearchTelemetry>>,
    },
}

impl BotSpec {
    pub(crate) fn parse(
        spec: &str,
        mcev_cfg: McEvBotConfig,
        nn_cfg: NnBotConfig,
        search_preset_name: &str,
        search_cfg: SearchConfig,
        v3_cfg: SearchV3Config,
    ) -> Result<Self, String> {
        if spec == "random" {
            Ok(Self::Random)
        } else if spec == "mc-ev" {
            Ok(Self::McEv(mcev_cfg))
        } else if let Some(path) = spec.strip_prefix("nn:") {
            let bytes = fs::read(path)
                .map_err(|e| format!("failed to read NN weights '{path}': {e}"))?;
            if bytes.len() >= 4 && bytes[..4] == FTN4_MAGIC {
                let net = PolicyValueNetV4::from_bytes(&bytes)
                    .map_err(|e| format!("failed to parse FTN4 weights '{path}': {e}"))?;
                Ok(Self::NnV4 {
                    label: spec.to_string(),
                    net: Arc::new(net),
                    cfg: nn_cfg,
                    structural_only: false,
                })
            } else {
                let net = PolicyValueNet::from_f16_bytes(&bytes)
                    .map_err(|e| format!("failed to parse FTN2/FTN3 weights '{path}': {e}"))?;
                Ok(Self::Nn {
                    label: spec.to_string(),
                    net: Arc::new(net),
                    cfg: nn_cfg,
                })
            }
        } else if let Some(path) = spec.strip_prefix("nn-structural:") {
            let bytes = fs::read(path)
                .map_err(|e| format!("failed to read NN weights '{path}': {e}"))?;
            if bytes.len() < 4 || bytes[..4] != FTN4_MAGIC {
                return Err(format!(
                    "nn-structural: requires FTN4 weights, but '{path}' does not start with FTN4 magic"
                ));
            }
            let net = PolicyValueNetV4::from_bytes(&bytes)
                .map_err(|e| format!("failed to parse FTN4 weights '{path}': {e}"))?;
            Ok(Self::NnV4 {
                label: spec.to_string(),
                net: Arc::new(net),
                cfg: nn_cfg,
                structural_only: true,
            })
        } else if let Some(path) = spec.strip_prefix("expectimax:") {
            let bytes = fs::read(path)
                .map_err(|e| format!("failed to read NN weights '{path}': {e}"))?;
            let net = PolicyValueNet::from_f16_bytes(&bytes)
                .map_err(|e| format!("failed to parse FTN2 weights '{path}': {e}"))?;
            let def_cfg = SearchConfig::default();
            let label = if (search_cfg.c_prior - def_cfg.c_prior).abs() > 1e-12
                || (search_cfg.opp_tau - def_cfg.opp_tau).abs() > 1e-6
            {
                format!(
                    "expectimax[{search_preset_name},cp={:.3},tau={:.2}]:{path}",
                    search_cfg.c_prior, search_cfg.opp_tau
                )
            } else {
                format!("expectimax[{search_preset_name}]:{path}")
            };
            Ok(Self::Expectimax {
                label,
                net: Arc::new(net),
                cfg: search_cfg,
                telemetry: Arc::new(Mutex::new(SearchTelemetry::default())),
            })
        } else if let Some(parsed) = parse_v3search_prefix(spec, v3_cfg) {
            let (preset_name, cfg, path) = parsed?;
            let bytes = fs::read(path)
                .map_err(|e| format!("failed to read NN weights '{path}': {e}"))?;
            let net = PolicyValueNet::from_f16_bytes(&bytes)
                .map_err(|e| format!("failed to parse FTN2/FTN3 weights '{path}': {e}"))?;
            Ok(Self::V3Search {
                label: format_v3search_label(preset_name, &cfg, path, false),
                net: Arc::new(net),
                cfg,
                telemetry: Arc::new(Mutex::new(SearchTelemetry::default())),
            })
        } else {
            Err(format!("unknown bot spec '{spec}' (expected random, mc-ev, nn:<path.bin>, expectimax:<path.bin>, v3search:<path.bin>, or v3search[<preset>]:<path.bin>)"))
        }
    }

    pub(crate) fn label(&self) -> &str {
        match self {
            Self::Random => "random",
            Self::McEv(_) => "mc-ev",
            Self::Nn { label, .. }
            | Self::NnV4 { label, .. }
            | Self::Expectimax { label, .. }
            | Self::V3Search { label, .. } => label.as_str(),
        }
    }

    pub(crate) fn clear_telemetry(&self) {
        match self {
            Self::Expectimax { telemetry, .. } | Self::V3Search { telemetry, .. } => {
                if let Ok(mut t) = telemetry.lock() {
                    t.clear();
                }
            }
            _ => {}
        }
    }

    pub(crate) fn telemetry_summary(&self, role: &str) -> Option<String> {
        match self {
            Self::Expectimax { label, telemetry, .. } | Self::V3Search { label, telemetry, .. } => {
                telemetry.lock().ok().and_then(|t| t.summary_line(role, label))
            }
            _ => None,
        }
    }

    pub(crate) fn make_bot(&self) -> Box<dyn Bot> {
        match self {
            Self::Random => Box::new(RandomBot::new()),
            Self::McEv(cfg) => Box::new(McEvBot::with_config(*cfg)),
            Self::Nn { label, net, cfg } => Box::new(NnBot::new(Arc::clone(net), *cfg, label.clone())),
            Self::NnV4 {
                label,
                net,
                cfg,
                structural_only,
            } => Box::new(NnV4Bot::new(
                Arc::clone(net),
                *cfg,
                *structural_only,
                label.clone(),
            )),
            Self::Expectimax { label, net, cfg, telemetry } => Box::new(TelemetryExpectimaxBot::new(
                Arc::clone(net),
                *cfg,
                label.clone(),
                Arc::clone(telemetry),
            )),
            Self::V3Search { label, net, cfg, telemetry } => Box::new(TelemetryV3Bot::new(
                Arc::clone(net),
                *cfg,
                label.clone(),
                Arc::clone(telemetry),
            )),
        }
    }

    pub(crate) fn policy_net(&self) -> Option<Arc<PolicyValueNet>> {
        match self {
            Self::Nn { net, .. } | Self::Expectimax { net, .. } | Self::V3Search { net, .. } => {
                Some(Arc::clone(net))
            }
            _ => None,
        }
    }
}

fn parse_v3search_prefix<'a>(
    spec: &'a str,
    default_cfg: SearchV3Config,
) -> Option<Result<(Option<&'static str>, SearchV3Config, &'a str), String>> {
    if let Some(path) = spec.strip_prefix("v3search:") {
        return Some(Ok((None, default_cfg, path)));
    }
    if let Some(rest) = spec.strip_prefix("v3search[") {
        let Some((preset_str, path)) = rest.split_once("]:") else {
            return Some(Err(format!(
                "invalid v3search spec '{spec}' (expected v3search[<preset>]:<path.bin>)"
            )));
        };
        return Some(
            parse_v3_preset(preset_str)
                .map(|(canon, cfg)| (Some(canon), cfg, path)),
        );
    }
    None
}

fn format_v3search_label(
    preset_name: Option<&str>,
    cfg: &SearchV3Config,
    path: &str,
    is_v4: bool,
) -> String {
    let base_tag = if let Some(preset) = preset_name {
        preset.to_string()
    } else if cfg.regime_split {
        format!(
            "regime(r{}+,w={},mp={}x{})",
            cfg.deep_min_round,
            cfg.regime2_2p_worlds,
            cfg.regime2_mp_puct_worlds,
            cfg.regime2_mp_puct_sims
        )
    } else if cfg.allows_deep() {
        match cfg.deep_algo {
            DeepAlgo::Puct => format!(
                "puct(w={},s={}),fw={},m0={:.1},tp={:.3}",
                cfg.puct_worlds, cfg.puct_sims, cfg.fast_worlds, cfg.m0_crn, cfg.tau_phase
            ),
            DeepAlgo::TwoRound => format!(
                "w={},m0={:.1},tp={:.3}",
                cfg.max_deep_worlds, cfg.m0_crn, cfg.tau_phase
            ),
        }
    } else {
        format!("fast={},tp={:.3}", cfg.fast_worlds, cfg.tau_phase)
    };
    if is_v4 {
        format!("v3search[{base_tag},ftn4]:{path}")
    } else {
        format!("v3search[{base_tag}]:{path}")
    }
}

enum BenchBotSpec {
    Standard(BotSpec),
    V3SearchV4 {
        label: String,
        net: Arc<PolicyValueNetV4>,
        cfg: SearchV3Config,
        telemetry: Arc<Mutex<SearchTelemetry>>,
    },
}

impl BenchBotSpec {
    fn parse(
        spec: &str,
        mcev_cfg: McEvBotConfig,
        nn_cfg: NnBotConfig,
        search_preset_name: &str,
        search_cfg: SearchConfig,
        v3_cfg: SearchV3Config,
    ) -> Result<Self, String> {
        if let Some(parsed) = parse_v3search_prefix(spec, v3_cfg) {
            let (preset_name, cfg, path) = parsed?;
            let bytes = fs::read(path)
                .map_err(|e| format!("failed to read NN weights '{path}': {e}"))?;
            if bytes.len() >= 4 && bytes[..4] == FTN4_MAGIC {
                let net = PolicyValueNetV4::from_bytes(&bytes)
                    .map_err(|e| format!("failed to parse FTN4 weights '{path}': {e}"))?;
                return Ok(Self::V3SearchV4 {
                    label: format_v3search_label(preset_name, &cfg, path, true),
                    net: Arc::new(net),
                    cfg,
                    telemetry: Arc::new(Mutex::new(SearchTelemetry::default())),
                });
            }
            let net = PolicyValueNet::from_f16_bytes(&bytes)
                .map_err(|e| format!("failed to parse FTN2/FTN3 weights '{path}': {e}"))?;
            return Ok(Self::Standard(BotSpec::V3Search {
                label: format_v3search_label(preset_name, &cfg, path, false),
                net: Arc::new(net),
                cfg,
                telemetry: Arc::new(Mutex::new(SearchTelemetry::default())),
            }));
        }
        BotSpec::parse(spec, mcev_cfg, nn_cfg, search_preset_name, search_cfg, v3_cfg)
            .map(Self::Standard)
    }

    fn label(&self) -> &str {
        match self {
            Self::Standard(s) => s.label(),
            Self::V3SearchV4 { label, .. } => label.as_str(),
        }
    }

    fn clear_telemetry(&self) {
        match self {
            Self::Standard(s) => s.clear_telemetry(),
            Self::V3SearchV4 { telemetry, .. } => {
                if let Ok(mut t) = telemetry.lock() {
                    t.clear();
                }
            }
        }
    }

    fn telemetry_summary(&self, role: &str) -> Option<String> {
        match self {
            Self::Standard(s) => s.telemetry_summary(role),
            Self::V3SearchV4 {
                label, telemetry, ..
            } => telemetry.lock().ok().and_then(|t| t.summary_line(role, label)),
        }
    }

    fn make_bot(&self) -> Box<dyn Bot> {
        match self {
            Self::Standard(s) => s.make_bot(),
            Self::V3SearchV4 {
                label,
                net,
                cfg,
                telemetry,
            } => Box::new(TelemetryV3Bot::new_v4(
                Arc::clone(net),
                *cfg,
                label.clone(),
                Arc::clone(telemetry),
            )),
        }
    }
}

pub(crate) fn has_flag(args: &[String], flag: &str) -> bool {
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

    let base_preset = parse_flag(args, "--search-preset").unwrap_or_else(|| {
        if has_flag(args, "--full-search") {
            "default"
        } else {
            "fast"
        }
    });
    let hero_preset_arg = parse_flag(args, "--hero-search-preset").unwrap_or(base_preset);
    let opp_preset_arg = parse_flag(args, "--opp-search-preset").unwrap_or(base_preset);

    let (hero_preset_name, mut hero_search_cfg) = match parse_search_preset(hero_preset_arg) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let (opp_preset_name, mut opp_search_cfg) = match parse_search_preset(opp_preset_arg) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Error: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Some(s) = parse_flag(args, "--hero-c-prior") {
        match s.parse::<f64>() {
            Ok(v) => hero_search_cfg.c_prior = v,
            Err(_) => {
                eprintln!("Invalid --hero-c-prior value: {s}");
                return ExitCode::FAILURE;
            }
        }
    }
    if let Some(s) = parse_flag(args, "--opp-c-prior") {
        match s.parse::<f64>() {
            Ok(v) => opp_search_cfg.c_prior = v,
            Err(_) => {
                eprintln!("Invalid --opp-c-prior value: {s}");
                return ExitCode::FAILURE;
            }
        }
    }
    if let Some(s) = parse_flag(args, "--hero-opp-tau") {
        match s.parse::<f32>() {
            Ok(v) => hero_search_cfg.opp_tau = v,
            Err(_) => {
                eprintln!("Invalid --hero-opp-tau value: {s}");
                return ExitCode::FAILURE;
            }
        }
    }
    if let Some(s) = parse_flag(args, "--opp-opp-tau") {
        match s.parse::<f32>() {
            Ok(v) => opp_search_cfg.opp_tau = v,
            Err(_) => {
                eprintln!("Invalid --opp-opp-tau value: {s}");
                return ExitCode::FAILURE;
            }
        }
    }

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

    let hero_v3_cfg = match parse_v3_config_from_args(args, "hero") {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let opp_v3_cfg = match parse_v3_config_from_args(args, "opp") {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let hero_spec = match BenchBotSpec::parse(
        hero_arg,
        mcev_cfg,
        nn_cfg,
        hero_preset_name,
        hero_search_cfg,
        hero_v3_cfg,
    ) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let opp_spec = match BenchBotSpec::parse(
        opp_arg,
        mcev_cfg,
        nn_cfg,
        opp_preset_name,
        opp_search_cfg,
        opp_v3_cfg,
    ) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Error: {e}");
            return ExitCode::FAILURE;
        }
    };

    for &n in &player_counts {
        hero_spec.clear_telemetry();
        opp_spec.clear_telemetry();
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
        let elo_lo = elo_delta(res.wilson_low, n);
        let elo_hi = elo_delta(res.wilson_high, n);

        println!(
            "bench [{n}P {:?}]: games={} ({} seeds x {} seats) hero={} vs opp={} wins={}/{} ({:.2}%) 95%_Wilson_CI=[{:.2}%, {:.2}%] elo={:+.1} 95%_Elo_CI=[{:+.1}, {:+.1}] elapsed={:.3}s games/sec={:.2} hash=0x{:016x}",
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
            elo_lo,
            elo_hi,
            secs,
            gps,
            res.result_hash,
        );
        if let Some(line) = hero_spec.telemetry_summary("hero") {
            println!("{line}");
        }
        if let Some(line) = opp_spec.telemetry_summary("opp") {
            println!("{line}");
        }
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

fn eval_rl_state(
    net: &PolicyValueNet,
    registry: &CardRegistry,
    rl: &RlState,
) -> ([f32; NUM_ACTIONS], [f64; MAX_PLAYERS], [bool; NUM_ACTIONS]) {
    let mut x_seat = [[0.0f32; F_SEAT]; MAX_PLAYERS];
    let mut x_global = [0.0f32; F_GLOBAL];
    let mut seat_mask = [false; MAX_PLAYERS];
    rl.encode_observation(registry, &mut x_seat, &mut x_global, &mut seat_mask);
    let mut mask = [false; NUM_ACTIONS];
    rl.fill_action_mask(registry, &mut mask);
    let mut logits = [0.0f32; NUM_ACTIONS];
    let mut rel_v = [0.0f32; MAX_PLAYERS];
    net.forward_one(
        &x_seat,
        &x_global,
        &seat_mask,
        rl.rl_subphase(),
        &mut logits,
        &mut rel_v,
    );
    let mut abs_v = [0.0f64; MAX_PLAYERS];
    let n = rl.game.num_players as usize;
    let active = rl.game.active_player as usize;
    for k in 0..n {
        abs_v[(active + k) % n] = rel_v[k] as f64;
    }
    (logits, abs_v, mask)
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

fn entropy_nats(p: &[f64], n: usize) -> f64 {
    let mut h = 0.0f64;
    for &pi in &p[..n] {
        if pi > 1e-12 {
            h -= pi * pi.ln();
        }
    }
    h
}

fn cross_entropy_nats(p: &[f64], q: &[f64], n: usize) -> f64 {
    let mut ce = 0.0f64;
    for i in 0..n {
        if p[i] > 0.0 {
            ce -= p[i] * q[i].max(1e-7).ln();
        }
    }
    ce
}

pub(crate) fn mean_and_ci95(xs: &[f64]) -> (f64, f64) {
    let m = xs.len();
    if m == 0 {
        return (0.0, 0.0);
    }
    let mean = xs.iter().sum::<f64>() / (m as f64);
    if m < 2 {
        return (mean, 0.0);
    }
    let var = xs.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / ((m - 1) as f64);
    let se = (var / (m as f64)).sqrt();
    (mean, 1.96 * se)
}

#[derive(Clone, Copy)]
struct B5StateMetrics {
    round: u32,
    h_raw: f64,
    h_corr: f64,
    v_ce: f64,
    kl_raw: f64,
    kl_corr: f64,
    var_z: f64,
    sig_var_unbiased: f64,
    mse_model_bayes_unbiased: f64,
    mse_model_z: f64,
    mae_model_pstar: f64,
}

fn print_b5_subset_row(label: &str, n: usize, rows: &[B5StateMetrics]) {
    let m = rows.len();
    if m == 0 {
        return;
    }
    let (h_raw, h_raw_ci) = mean_and_ci95(&rows.iter().map(|r| r.h_raw).collect::<Vec<_>>());
    let (h_corr, h_corr_ci) = mean_and_ci95(&rows.iter().map(|r| r.h_corr).collect::<Vec<_>>());
    let (v_ce, v_ce_ci) = mean_and_ci95(&rows.iter().map(|r| r.v_ce).collect::<Vec<_>>());
    let (kl_raw, kl_raw_ci) = mean_and_ci95(&rows.iter().map(|r| r.kl_raw).collect::<Vec<_>>());
    let (kl_corr, kl_corr_ci) = mean_and_ci95(&rows.iter().map(|r| r.kl_corr).collect::<Vec<_>>());
    let (mae, mae_ci) = mean_and_ci95(&rows.iter().map(|r| r.mae_model_pstar).collect::<Vec<_>>());

    let var_z_mean = rows.iter().map(|r| r.var_z).sum::<f64>() / (m as f64);
    let sig_var_mean = rows.iter().map(|r| r.sig_var_unbiased).sum::<f64>() / (m as f64);
    let mse_mb_mean = rows.iter().map(|r| r.mse_model_bayes_unbiased).sum::<f64>() / (m as f64);
    let mse_mz_mean = rows.iter().map(|r| r.mse_model_z).sum::<f64>() / (m as f64);

    let bin_var = (1.0 / (n as f64)) * (1.0 - 1.0 / (n as f64));
    let r2_bayes = sig_var_mean / var_z_mean.max(1e-12);
    let r2_model = 1.0 - mse_mz_mean / var_z_mean.max(1e-12);
    let r2_bayes_bin = sig_var_mean / bin_var;
    let r2_model_bin = (sig_var_mean - mse_mb_mean) / bin_var;
    let frac_captured = if sig_var_mean > 1e-12 {
        (sig_var_mean - mse_mb_mean) / sig_var_mean
    } else {
        0.0
    };

    // Bootstrap 95% CI (2000 deterministic resamples) for ratio metrics r2_bayes, r2_model, frac_captured.
    let mut b_rng = Xoshiro256PlusPlus::seed_from_u64(0xB5_B007_574A ^ (m as u64) ^ ((n as u64) << 16));
    let n_boot = 2000usize;
    let mut boot_r2b = Vec::with_capacity(n_boot);
    let mut boot_r2m = Vec::with_capacity(n_boot);
    let mut boot_cap = Vec::with_capacity(n_boot);
    for _ in 0..n_boot {
        let mut vz = 0.0f64;
        let mut sv = 0.0f64;
        let mut mb = 0.0f64;
        let mut mz = 0.0f64;
        for _ in 0..m {
            let r = &rows[b_rng.gen_range_usize(m)];
            vz += r.var_z;
            sv += r.sig_var_unbiased;
            mb += r.mse_model_bayes_unbiased;
            mz += r.mse_model_z;
        }
        boot_r2b.push(sv / vz.max(1e-12));
        boot_r2m.push(1.0 - mz / vz.max(1e-12));
        boot_cap.push(if sv > 1e-12 { (sv - mb) / sv } else { 0.0 });
    }
    boot_r2b.sort_by(|a, b| a.total_cmp(b));
    boot_r2m.sort_by(|a, b| a.total_cmp(b));
    boot_cap.sort_by(|a, b| a.total_cmp(b));
    let lo = (n_boot as f64 * 0.025) as usize;
    let hi = (n_boot as f64 * 0.975) as usize;

    println!(
        "  [{label:7} m={m:3}] H_raw={h_raw:.4}±{h_raw_ci:.4} H_corr={h_corr:.4}±{h_corr_ci:.4} V_ce={v_ce:.4}±{v_ce_ci:.4} KL_raw={kl_raw:.4}±{kl_raw_ci:.4} KL_corr={kl_corr:.4}±{kl_corr_ci:.4} | R2_Bayes={r2_bayes:.4} [{:.4},{:.4}] R2_model={r2_model:.4} [{:.4},{:.4}] Cap={:.1}% [{:.1}%,{:.1}%] | R2_bin(B/M)={r2_bayes_bin:.4}/{r2_model_bin:.4} | sigVar={sig_var_mean:.5} mse(V,p*)={mse_mb_mean:.5} MAE={mae:.4}±{mae_ci:.4}",
        boot_r2b[lo],
        boot_r2b[hi],
        boot_r2m[lo],
        boot_r2m[hi],
        frac_captured * 100.0,
        boot_cap[lo] * 100.0,
        boot_cap[hi] * 100.0,
    );
}

fn run_diag_b5(args: &[String]) -> ExitCode {
    let weights_path =
        parse_flag(args, "--weights").unwrap_or("crates/fliptoons-wasm/weights/default.bin");
    let num_states: usize = parse_flag(args, "--states")
        .and_then(|s| s.parse().ok())
        .unwrap_or(200);
    let num_rollouts: usize = parse_flag(args, "--rollouts")
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let seat0_games_t1: usize = parse_flag(args, "--seat0-games-t1")
        .and_then(|s| s.parse().ok())
        .unwrap_or(2000);
    let seat0_games_t0: usize = parse_flag(args, "--seat0-games-t0")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1000);
    let base_seed: u64 = parse_flag(args, "--seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(202605);
    let threads: usize = parse_flag(args, "--threads")
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(2)
        })
        .max(1);
    let part = parse_flag(args, "--part").unwrap_or("all");

    if num_rollouts < 2 || num_rollouts % 2 != 0 {
        eprintln!("Error: --rollouts must be an even integer >= 2");
        return ExitCode::FAILURE;
    }

    let bytes = match fs::read(weights_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Error reading weights '{weights_path}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let net = match PolicyValueNet::from_f16_bytes(&bytes) {
        Ok(n) => Arc::new(n),
        Err(e) => {
            eprintln!("Error parsing FTN2 weights '{weights_path}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let registry = CardRegistry::default();

    println!(
        "diag-b5: weights={weights_path} states={num_states} rollouts={num_rollouts} threads={threads} seed={base_seed}"
    );

    // Part 1: Empirical Bayes R^2 / v_ce ceiling on R1-R3
    if part == "all" || part == "1" {
        let half = num_rollouts / 2;
        for &n_u8 in &[2u8, 3u8, 4u8] {
            let n = n_u8 as usize;
            let t0 = Instant::now();

            // Collect `num_states` independent states (1 per game, evenly split R1/R2/R3).
            let mut collected: Vec<(RlState, u32, [f64; MAX_PLAYERS])> =
                Vec::with_capacity(num_states);
            let mut game_counter = 0u64;
            for idx in 0..num_states {
                let target_round = (idx % 3) as u32 + 1;
                loop {
                    game_counter += 1;
                    let g_seed = splitmix64(
                        base_seed
                            ^ ((n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                            ^ game_counter.wrapping_mul(0xBF58_476D_1CE4_E5B9),
                    );
                    let m_seed = splitmix64(g_seed ^ 0xA5A5_5A5A_F0F0_0F0F);
                    let f_seed = splitmix64(g_seed ^ 0x5A5A_A5A5_0F0F_F0F0);
                    let mut p_rng = Xoshiro256PlusPlus::seed_from_u64(splitmix64(g_seed ^ 0x1234));
                    let mut rl = RlState::new(GameState::new(
                        &registry,
                        Season::Season2,
                        n_u8,
                        m_seed,
                        f_seed,
                    ));
                    rl.advance_to_decision_or_terminal(&registry);
                    let mut round_cands: Vec<(RlState, [f64; MAX_PLAYERS])> = Vec::new();
                    while !rl.is_terminal() && rl.game.round <= target_round {
                        let (logits, abs_v, mask) = eval_rl_state(&net, &registry, &rl);
                        if rl.game.round == target_round {
                            round_cands.push((rl.clone(), abs_v));
                        }
                        let act = sample_policy_action(&logits, &mask, 1.0, &mut p_rng);
                        rl.step_until_decision_or_terminal(&registry, act)
                            .expect("legal action in diag-b5 state collection");
                    }
                    if !round_cands.is_empty() {
                        let pick = p_rng.gen_range_usize(round_cands.len());
                        let (st, v_pred) = round_cands.swap_remove(pick);
                        collected.push((st, target_round, v_pred));
                        break;
                    }
                }
            }

            // Evaluate 64 independent mirror rollouts per collected state across worker threads.
            let chunk_size = (collected.len() + threads - 1) / threads;
            let metrics_all: Vec<B5StateMetrics> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for (t_idx, chunk) in collected.chunks(chunk_size).enumerate() {
                    let net_ref = Arc::clone(&net);
                    let reg_ref = &registry;
                    let start_idx = t_idx * chunk_size;
                    handles.push(scope.spawn(move || {
                        let mut out = Vec::with_capacity(chunk.len());
                        let p_bar = 1.0 / (n as f64);
                        for (local_i, (base_rl, round, v_pred)) in chunk.iter().enumerate() {
                            let s_idx = start_idx + local_i;
                            let mut sum_a = [0.0f64; MAX_PLAYERS];
                            let mut sum_b = [0.0f64; MAX_PLAYERS];
                            let mut var_z_acc = 0.0f64;
                            let mut mse_mz_acc = 0.0f64;

                            for k in 0..num_rollouts {
                                let r_seed = splitmix64(
                                    base_seed
                                        ^ ((n as u64) << 40)
                                        ^ ((s_idx as u64) << 16)
                                        ^ (k as u64)
                                        ^ 0xB5B5_0001_0000_0000,
                                );
                                let m_seed = splitmix64(r_seed ^ 0xA5A5_5A5A_F0F0_0F0F);
                                let f_seed = splitmix64(r_seed ^ 0x5A5A_A5A5_0F0F_F0F0);
                                let mut p_rng = Xoshiro256PlusPlus::seed_from_u64(splitmix64(
                                    r_seed ^ 0x1357_9BDF_2468_ACE0,
                                ));
                                let term_seed = splitmix64(r_seed ^ 0xCAFE_BABE_DEAD_BEEF);

                                let mut st = base_rl.clone();
                                st.game.rng = SplitRng::new(m_seed, f_seed);
                                st.game.toon_deck.shuffle(&mut st.game.rng.market_rng);
                                for seat in 0..n {
                                    let mut d_rng = Xoshiro256PlusPlus::seed_from_u64(splitmix64(
                                        f_seed
                                            ^ ((seat as u64 + 1)
                                                .wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                                    ));
                                    st.game.players[seat].deck.shuffle(&mut d_rng);
                                }

                                while !st.is_terminal() {
                                    let (logits, _, mask) = eval_rl_state(&net_ref, reg_ref, &st);
                                    let act =
                                        sample_policy_action(&logits, &mask, 1.0, &mut p_rng);
                                    st.step_until_decision_or_terminal(reg_ref, act)
                                        .expect("legal action in diag-b5 rollout");
                                }

                                let (z_f32, _) = evaluate_terminal_win_probs(
                                    &st.game, reg_ref, 256, term_seed,
                                );
                                for seat in 0..n {
                                    let z = z_f32[seat] as f64;
                                    if k < half {
                                        sum_a[seat] += z;
                                    } else {
                                        sum_b[seat] += z;
                                    }
                                    var_z_acc += (z - p_bar) * (z - p_bar);
                                    mse_mz_acc += (z - v_pred[seat]) * (z - v_pred[seat]);
                                }
                            }

                            let mut p_a = [0.0f64; MAX_PLAYERS];
                            let mut p_b = [0.0f64; MAX_PLAYERS];
                            let mut p_star = [0.0f64; MAX_PLAYERS];
                            let inv_half = 1.0 / (half as f64);
                            let mut sig_var = 0.0f64;
                            let mut mse_mb = 0.0f64;
                            let mut mae = 0.0f64;
                            for seat in 0..n {
                                p_a[seat] = sum_a[seat] * inv_half;
                                p_b[seat] = sum_b[seat] * inv_half;
                                p_star[seat] = 0.5 * (p_a[seat] + p_b[seat]);
                                sig_var += (p_a[seat] - p_bar) * (p_b[seat] - p_bar);
                                mse_mb +=
                                    (v_pred[seat] - p_a[seat]) * (v_pred[seat] - p_b[seat]);
                                mae += (v_pred[seat] - p_star[seat]).abs();
                            }
                            let inv_n = 1.0 / (n as f64);
                            let inv_nk = 1.0 / ((n * num_rollouts) as f64);
                            let h_raw = entropy_nats(&p_star, n);
                            let h_half_avg =
                                0.5 * (entropy_nats(&p_a, n) + entropy_nats(&p_b, n));
                            let h_corr = 2.0 * h_raw - h_half_avg;
                            let v_ce = cross_entropy_nats(&p_star, v_pred, n);

                            out.push(B5StateMetrics {
                                round: *round,
                                h_raw,
                                h_corr,
                                v_ce,
                                kl_raw: v_ce - h_raw,
                                kl_corr: v_ce - h_corr,
                                var_z: var_z_acc * inv_nk,
                                sig_var_unbiased: sig_var * inv_n,
                                mse_model_bayes_unbiased: mse_mb * inv_n,
                                mse_model_z: mse_mz_acc * inv_nk,
                                mae_model_pstar: mae * inv_n,
                            });
                        }
                        out
                    }));
                }
                let mut merged = Vec::with_capacity(collected.len());
                for h in handles {
                    merged.extend(h.join().expect("diag-b5 worker panicked"));
                }
                merged
            });

            let secs = t0.elapsed().as_secs_f64();
            let uniform_ce = (n as f64).ln();
            println!(
                "\n=== B5 Part 1 [{n}P Season2] states={num_states} rollouts={num_rollouts} (uniform_H={uniform_ce:.4} nats) elapsed={secs:.2}s ==="
            );
            print_b5_subset_row("R1-R3", n, &metrics_all);
            for r in 1..=3u32 {
                let sub: Vec<B5StateMetrics> =
                    metrics_all.iter().copied().filter(|x| x.round == r).collect();
                print_b5_subset_row(&format!("R{r}"), n, &sub);
            }
        }
    }

    // Part 2: 4P Seat-0 True Edge vs Calibration Residual Audit
    if part == "all" || part == "2" {
        let configs = [
            ("temp=1.0", 1.0f32, seat0_games_t1),
            ("temp=0.0", 0.0f32, seat0_games_t0),
        ];
        for (label, temp, n_games) in configs {
            if n_games == 0 {
                continue;
            }
            let t0 = Instant::now();
            let chunk_size = (n_games + threads - 1) / threads;
            let game_results: Vec<([f64; 4], [f64; 4], [f64; 4], u64)> =
                std::thread::scope(|scope| {
                    let mut handles = Vec::new();
                    for t_idx in 0..threads {
                        let start = t_idx * chunk_size;
                        let end = ((t_idx + 1) * chunk_size).min(n_games);
                        if start >= end {
                            continue;
                        }
                        let net_ref = Arc::clone(&net);
                        let reg_ref = &registry;
                        handles.push(scope.spawn(move || {
                            let mut out = Vec::with_capacity(end - start);
                            for g in start..end {
                                let g_seed = splitmix64(
                                    base_seed
                                        ^ 0x4F50_5330_0000_0000
                                        ^ ((temp.to_bits() as u64) << 24)
                                        ^ (g as u64),
                                );
                                let m_seed = splitmix64(g_seed ^ 0xA5A5_5A5A_F0F0_0F0F);
                                let f_seed = splitmix64(g_seed ^ 0x5A5A_A5A5_0F0F_F0F0);
                                let mut p_rng = Xoshiro256PlusPlus::seed_from_u64(splitmix64(
                                    g_seed ^ 0x2468_ACE0_1357_9BDF,
                                ));
                                let term_seed = splitmix64(g_seed ^ 0xFACE_B00C_1234_5678);

                                let mut rl = RlState::new(GameState::new(
                                    reg_ref,
                                    Season::Season2,
                                    4,
                                    m_seed,
                                    f_seed,
                                ));
                                rl.advance_to_decision_or_terminal(reg_ref);

                                let mut v_r1 = [0.0f64; 4];
                                let mut got_r1 = false;
                                let mut v_sum = [0.0f64; 4];
                                let mut dec_cnt = 0u64;

                                while !rl.is_terminal() {
                                    let (logits, abs_v, mask) =
                                        eval_rl_state(&net_ref, reg_ref, &rl);
                                    if !got_r1 && rl.game.round == 1 {
                                        for s in 0..4 {
                                            v_r1[s] = abs_v[s];
                                        }
                                        got_r1 = true;
                                    }
                                    for s in 0..4 {
                                        v_sum[s] += abs_v[s];
                                    }
                                    dec_cnt += 1;
                                    let act =
                                        sample_policy_action(&logits, &mask, temp, &mut p_rng);
                                    rl.step_until_decision_or_terminal(reg_ref, act)
                                        .expect("legal action in diag-b5 part 2");
                                }

                                let (z_f32, _) = evaluate_terminal_win_probs(
                                    &rl.game, reg_ref, 256, term_seed,
                                );
                                let mut z = [0.0f64; 4];
                                let mut v_mean = [0.0f64; 4];
                                for s in 0..4 {
                                    z[s] = z_f32[s] as f64;
                                    v_mean[s] = if dec_cnt > 0 {
                                        v_sum[s] / (dec_cnt as f64)
                                    } else {
                                        0.25
                                    };
                                }
                                out.push((z, v_r1, v_mean, dec_cnt));
                            }
                            out
                        }));
                    }
                    let mut merged = Vec::with_capacity(n_games);
                    for h in handles {
                        merged.extend(h.join().expect("diag-b5 part 2 worker panicked"));
                    }
                    merged
                });

            let secs = t0.elapsed().as_secs_f64();
            let total_decisions: u64 = game_results.iter().map(|r| r.3).sum();
            println!(
                "\n=== B5 Part 2 [4P Seat-0 Audit, {label}] games={n_games} total_decisions={total_decisions} elapsed={secs:.2}s ==="
            );
            for seat in 0..4usize {
                let zs: Vec<f64> = game_results.iter().map(|r| r.0[seat]).collect();
                let vr1s: Vec<f64> = game_results.iter().map(|r| r.1[seat]).collect();
                let valls: Vec<f64> = game_results.iter().map(|r| r.2[seat]).collect();
                let res_r1: Vec<f64> = game_results.iter().map(|r| r.1[seat] - r.0[seat]).collect();
                let res_all: Vec<f64> =
                    game_results.iter().map(|r| r.2[seat] - r.0[seat]).collect();

                let (zm, zci) = mean_and_ci95(&zs);
                let (r1m, r1ci) = mean_and_ci95(&vr1s);
                let (am, aci) = mean_and_ci95(&valls);
                let (rr1m, rr1ci) = mean_and_ci95(&res_r1);
                let (ram, raci) = mean_and_ci95(&res_all);
                let z_elo = elo_delta(zm, 4);
                println!(
                    "  seat {seat}: win_rate={:.2}% ± {:.2}% (elo={:+.1}) | V_r1={:.2}% ± {:.2}% | V_all={:.2}% ± {:.2}% | resid(V_r1-z)={:+.2}% ± {:.2}% | resid(V_all-z)={:+.2}% ± {:.2}%",
                    zm * 100.0,
                    zci * 100.0,
                    z_elo,
                    r1m * 100.0,
                    r1ci * 100.0,
                    am * 100.0,
                    aci * 100.0,
                    rr1m * 100.0,
                    rr1ci * 100.0,
                    ram * 100.0,
                    raci * 100.0,
                );
            }
        }
    }

    ExitCode::SUCCESS
}

/// Diagnostic B2: Measures 1-round `V_after(s_after)` accuracy vs `M`-Flip `mean(V_dec(s'))`
/// across rounds R1-R7 and fits empirical `M_0^CRN = Var(Delta X) / E[(Delta b)^2]`.
fn run_diag_b2(args: &[String]) -> ExitCode {
    let weights_path = parse_flag(args, "--weights")
        .unwrap_or("crates/fliptoons-wasm/weights/default.bin");
    let target_states: usize = parse_flag(args, "--states")
        .and_then(|s| s.parse().ok())
        .unwrap_or(500);
    let num_flips: u32 = parse_flag(args, "--flips")
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    let num_players: u8 = parse_flag(args, "--players")
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let base_seed: u64 = parse_flag(args, "--seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(202602);

    let bytes = match fs::read(weights_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Failed to read weights '{weights_path}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let net = match PolicyValueNet::from_f16_bytes(&bytes) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("Failed to parse weights '{weights_path}': {e}");
            return ExitCode::FAILURE;
        }
    };

    let reg = CardRegistry::default();
    let t0 = Instant::now();

    // Sample pre-Flip Afterstates (s_after) and sibling pairs (s_after_1, s_after_2) across R1-R7.
    let mut afterstates: Vec<(u32, GameState)> = Vec::with_capacity(target_states);
    let mut sibling_pairs: Vec<(u32, GameState, GameState)> = Vec::with_capacity(target_states / 2);

    let mut game_idx = 0u64;
    while afterstates.len() < target_states && game_idx < (target_states as u64) * 10 {
        let g_seed = splitmix64(base_seed ^ game_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        game_idx += 1;
        let mut rl = RlState::new(GameState::new(
            &reg,
            Season::Season2,
            num_players,
            g_seed,
            g_seed ^ 0x55AA,
        ));
        let mut meta = rl.advance_to_decision_or_terminal(&reg);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(g_seed ^ 0xCAFE);
        let mut captured_pair_this_round = false;
        let mut last_round = 0u32;

        while !meta.done && afterstates.len() < target_states {
            if rl.game.round != last_round {
                last_round = rl.game.round;
                captured_pair_this_round = false;
            }
            let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
            let mut xg = [0.0f32; F_GLOBAL];
            let mut sm = [false; MAX_PLAYERS];
            rl.encode_observation(&reg, &mut xs, &mut xg, &mut sm);
            let mut logits = [0.0f32; NUM_ACTIONS];
            let mut vv = [0.0f32; MAX_PLAYERS];
            net.forward_one(&xs, &xg, &sm, rl.rl_subphase(), &mut logits, &mut vv);
            let mut mask = [false; NUM_ACTIONS];
            rl.fill_action_mask(&reg, &mut mask);

            // Top-2 legal actions for sibling CRN pair capture
            let mut legal: Vec<(usize, f32)> = (0..NUM_ACTIONS)
                .filter(|&a| mask[a])
                .map(|a| (a, logits[a]))
                .collect();
            legal.sort_by(|a, b| b.1.total_cmp(&a.1));
            if legal.is_empty() {
                break;
            }

            if !captured_pair_this_round
                && legal.len() >= 2
                && rl.game.phase == Phase::Market
                && rl.game.active_player == 0
                && rl.game.round >= 1
                && rl.game.round <= 7
            {
                // Roll both top-1 and top-2 greedily to s_after under identical refill order
                let roll_to_after = |act_id: usize| -> Option<GameState> {
                    let mut sim = rl.clone();
                    let (_, after_opt) = sim.step_with_afterstate(&reg, act_id).ok()?;
                    if let Some(sa) = after_opt {
                        if sa.phase == Phase::Flip {
                            return Some(sa);
                        }
                    }
                    let mut guard = 0usize;
                    while !sim.is_terminal() && guard < 32 {
                        guard += 1;
                        let mut xs2 = [[0.0f32; F_SEAT]; MAX_PLAYERS];
                        let mut xg2 = [0.0f32; F_GLOBAL];
                        let mut sm2 = [false; MAX_PLAYERS];
                        sim.encode_observation(&reg, &mut xs2, &mut xg2, &mut sm2);
                        let mut l2 = [0.0f32; NUM_ACTIONS];
                        let mut v2 = [0.0f32; MAX_PLAYERS];
                        net.forward_one(&xs2, &xg2, &sm2, sim.rl_subphase(), &mut l2, &mut v2);
                        let mut m2 = [false; NUM_ACTIONS];
                        sim.fill_action_mask(&reg, &mut m2);
                        let best = (0..NUM_ACTIONS)
                            .filter(|&a| m2[a])
                            .max_by(|&a, &b| l2[a].total_cmp(&l2[b]))?;
                        let (_, after_opt) = sim.step_with_afterstate(&reg, best).ok()?;
                        if let Some(sa) = after_opt {
                            if sa.phase == Phase::Flip {
                                return Some(sa);
                            }
                            return None;
                        }
                    }
                    None
                };
                if let (Some(sa1), Some(sa2)) = (roll_to_after(legal[0].0), roll_to_after(legal[1].0)) {
                    sibling_pairs.push((rl.game.round, sa1, sa2));
                    captured_pair_this_round = true;
                }
            }

            // Sample with temperature 1.0 to diversify states across R1-R7
            let max_l = legal[0].1;
            let mut sum_e = 0.0f64;
            let weights: Vec<f64> = legal
                .iter()
                .map(|&(_, l)| {
                    let e = ((l - max_l) as f64).exp();
                    sum_e += e;
                    e
                })
                .collect();
            let u = (((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))) * sum_e;
            let mut acc = 0.0f64;
            let mut chosen = legal[0].0;
            for (idx, &(a, _)) in legal.iter().enumerate() {
                acc += weights[idx];
                if acc >= u {
                    chosen = a;
                    break;
                }
            }

            match rl.step_with_afterstate(&reg, chosen) {
                Ok((m, after_opt)) => {
                    if let Some(sa) = after_opt {
                        if sa.phase == Phase::Flip && sa.round >= 1 && sa.round <= 7 {
                            afterstates.push((sa.round, sa));
                        }
                    }
                    meta = m;
                }
                Err(_) => break,
            }
        }
    }

    // Helper: evaluate V_after(s_after) for seat 0 and M Priority-Key Flips -> V_dec(s')
    let eval_state_flips = |sa: &GameState, flip_seed: u64| -> (f64, Vec<f64>) {
        let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
        let mut xg = [0.0f32; F_GLOBAL];
        let mut sm = [false; MAX_PLAYERS];
        encode_afterstate_observation(sa, &reg, &mut xs, &mut xg, &mut sm);
        let v_after = net.forward_v_after(&xs, &xg, &sm)[0] as f64;

        let mut v_decs = vec![0.0f64; num_flips as usize];
        let mut pending_idx = Vec::with_capacity(num_flips as usize);
        let mut pending_rls = Vec::with_capacity(num_flips as usize);

        for f in 0..num_flips {
            let mut st = *sa;
            run_flip_phase_priority_key(&mut st, &reg, flip_seed, f);
            st.resolve_check_fame(&reg);
            let mut rl_p = RlState::new(st);
            let m = rl_p.advance_to_decision_or_terminal(&reg);
            if m.done || matches!(rl_p.game.phase, Phase::FinalFlip | Phase::GameOver) {
                let (pv, _) = evaluate_terminal_win_probs(
                    &rl_p.game,
                    &reg,
                    64,
                    splitmix64(flip_seed ^ (f as u64)),
                );
                v_decs[f as usize] = pv[0] as f64;
            } else {
                pending_idx.push(f as usize);
                pending_rls.push(rl_p);
            }
        }

        let n_p = sa.num_players as usize;
        for chunk in (0..pending_rls.len()).collect::<Vec<_>>().chunks(64) {
            let b = chunk.len();
            let mut bxs = vec![0.0f32; b * MAX_PLAYERS * F_SEAT];
            let mut bxg = vec![0.0f32; b * F_GLOBAL];
            let mut bsm = vec![false; b * MAX_PLAYERS];
            let mut bsubs = Vec::with_capacity(b);
            for (bi, &pi) in chunk.iter().enumerate() {
                let mut x1 = [[0.0f32; F_SEAT]; MAX_PLAYERS];
                let mut g1 = [0.0f32; F_GLOBAL];
                let mut m1 = [false; MAX_PLAYERS];
                pending_rls[pi].encode_observation(&reg, &mut x1, &mut g1, &mut m1);
                let flat = &mut bxs[bi * MAX_PLAYERS * F_SEAT..(bi + 1) * MAX_PLAYERS * F_SEAT];
                for s in 0..MAX_PLAYERS {
                    flat[s * F_SEAT..(s + 1) * F_SEAT].copy_from_slice(&x1[s]);
                }
                bxg[bi * F_GLOBAL..(bi + 1) * F_GLOBAL].copy_from_slice(&g1);
                bsm[bi * MAX_PLAYERS..(bi + 1) * MAX_PLAYERS].copy_from_slice(&m1);
                bsubs.push(pending_rls[pi].rl_subphase());
            }
            let mut out_l = vec![0.0f32; b * NUM_ACTIONS];
            let mut out_v = vec![0.0f32; b * MAX_PLAYERS];
            net.forward_batch(&bxs, &bxg, &bsm, &bsubs, b, &mut out_l, &mut out_v);
            for (bi, &pi) in chunk.iter().enumerate() {
                let ap = pending_rls[pi].game.active_player as usize;
                let rel_idx = (n_p - ap) % n_p;
                v_decs[pending_idx[pi]] = out_v[bi * MAX_PLAYERS + rel_idx] as f64;
            }
        }

        (v_after, v_decs)
    };

    // Per-round single-state stats (rounds 1..=7)
    let mut round_va: [Vec<f64>; 8] = Default::default();
    let mut round_vmean: [Vec<f64>; 8] = Default::default();
    let mut round_var_x: [Vec<f64>; 8] = Default::default();

    for (idx, &(r, ref sa)) in afterstates.iter().enumerate() {
        let fseed = splitmix64(base_seed ^ 0xB200_0001 ^ (idx as u64));
        let (va, vdecs) = eval_state_flips(sa, fseed);
        let mean_v = vdecs.iter().sum::<f64>() / (vdecs.len().max(1) as f64);
        let var_v = vdecs
            .iter()
            .map(|&x| (x - mean_v) * (x - mean_v))
            .sum::<f64>()
            / ((vdecs.len().saturating_sub(1)).max(1) as f64);
        let rb = (r as usize).clamp(1, 7);
        round_va[rb].push(va);
        round_vmean[rb].push(mean_v);
        round_var_x[rb].push(var_v);
    }

    // Paired sibling CRN stats for M_0^CRN = Var(Delta X) / E[(Delta b)^2]
    let mut pair_var_dx_sum = 0.0f64;
    let mut pair_db_sq_sum = 0.0f64;
    let mut pair_count = 0usize;
    let mut round_pair_vdx = [0.0f64; 8];
    let mut round_pair_dbsq = [0.0f64; 8];
    let mut round_pair_cnt = [0usize; 8];

    for (idx, &(r, ref sa1, ref sa2)) in sibling_pairs.iter().enumerate() {
        let shared_seed = splitmix64(base_seed ^ 0xB200_0002 ^ (idx as u64));
        let (va1, vd1) = eval_state_flips(sa1, shared_seed);
        let (va2, vd2) = eval_state_flips(sa2, shared_seed);
        let m = vd1.len().min(vd2.len());
        if m < 2 {
            continue;
        }
        let mean1 = vd1[..m].iter().sum::<f64>() / (m as f64);
        let mean2 = vd2[..m].iter().sum::<f64>() / (m as f64);
        let mean_dx = mean1 - mean2;
        let var_dx = (0..m)
            .map(|i| {
                let d = (vd1[i] - vd2[i]) - mean_dx;
                d * d
            })
            .sum::<f64>()
            / ((m - 1) as f64);
        let b1 = va1 - mean1;
        let b2 = va2 - mean2;
        let db = b1 - b2;
        let rb = (r as usize).clamp(1, 7);
        pair_var_dx_sum += var_dx;
        pair_db_sq_sum += db * db;
        pair_count += 1;
        round_pair_vdx[rb] += var_dx;
        round_pair_dbsq[rb] += db * db;
        round_pair_cnt[rb] += 1;
    }

    println!(
        "
=== B2 Diagnostic: V_after(s_after) vs {num_flips}-Flip mean(V_dec(s')) | weights={weights_path} | players={num_players}P | states={} | pairs={} | elapsed={:.2}s ===",
        afterstates.len(),
        pair_count,
        t0.elapsed().as_secs_f64()
    );
    println!("Round |   N |    MAE |   RMSE |    R^2 | Var(X)  | Pairs | Var(dX) | E[db^2] | M0_CRN");

    let mut all_va = Vec::new();
    let mut all_vm = Vec::new();
    let mut all_vx = Vec::new();

    for r in 1..=7 {
        let n_r = round_va[r].len();
        if n_r == 0 {
            continue;
        }
        all_va.extend_from_slice(&round_va[r]);
        all_vm.extend_from_slice(&round_vmean[r]);
        all_vx.extend_from_slice(&round_var_x[r]);

        let mae = round_va[r]
            .iter()
            .zip(round_vmean[r].iter())
            .map(|(&a, &b)| (a - b).abs())
            .sum::<f64>()
            / (n_r as f64);
        let mse = round_va[r]
            .iter()
            .zip(round_vmean[r].iter())
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum::<f64>()
            / (n_r as f64);
        let mean_y = round_vmean[r].iter().sum::<f64>() / (n_r as f64);
        let var_y = round_vmean[r]
            .iter()
            .map(|&y| (y - mean_y) * (y - mean_y))
            .sum::<f64>()
            / (n_r as f64);
        let r2 = if var_y > 1e-12 { 1.0 - mse / var_y } else { 0.0 };
        let mean_vx = round_var_x[r].iter().sum::<f64>() / (n_r as f64);
        let pc = round_pair_cnt[r];
        let (vdx, dbsq, m0) = if pc > 0 {
            let v = round_pair_vdx[r] / (pc as f64);
            let d = round_pair_dbsq[r] / (pc as f64);
            (v, d, v / d.max(1e-12))
        } else {
            (0.0, 0.0, 0.0)
        };
        println!(
            "  R{r}  | {:3} | {:.4} | {:.4} | {:+.3} | {:.5} | {:5} | {:.5} | {:.5} | {:6.2}",
            n_r,
            mae,
            mse.sqrt(),
            r2,
            mean_vx,
            pc,
            vdx,
            dbsq,
            m0
        );
    }

    if !all_va.is_empty() {
        let n_all = all_va.len() as f64;
        let mae = all_va
            .iter()
            .zip(all_vm.iter())
            .map(|(&a, &b)| (a - b).abs())
            .sum::<f64>()
            / n_all;
        let mse = all_va
            .iter()
            .zip(all_vm.iter())
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum::<f64>()
            / n_all;
        let mean_y = all_vm.iter().sum::<f64>() / n_all;
        let var_y = all_vm
            .iter()
            .map(|&y| (y - mean_y) * (y - mean_y))
            .sum::<f64>()
            / n_all;
        let r2 = if var_y > 1e-12 { 1.0 - mse / var_y } else { 0.0 };
        let mean_vx = all_vx.iter().sum::<f64>() / n_all;
        let (vdx, dbsq, m0) = if pair_count > 0 {
            let v = pair_var_dx_sum / (pair_count as f64);
            let d = pair_db_sq_sum / (pair_count as f64);
            (v, d, v / d.max(1e-12))
        } else {
            (0.0, 0.0, 0.0)
        };
        println!(
            "  ALL | {:3} | {:.4} | {:.4} | {:+.3} | {:.5} | {:5} | {:.5} | {:.5} | {:6.2}",
            all_va.len(),
            mae,
            mse.sqrt(),
            r2,
            mean_vx,
            pair_count,
            vdx,
            dbsq,
            m0
        );
    }

    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diag_disagree::{
        actions_canonically_equal, classify_action, classify_round_bucket, transition_pair_label,
        ActionClass, RoundBucket,
    };

    #[test]
    fn telemetry_v3_bot_caches_non_revealing_steps_and_invalidates_on_reveal_and_reset() {
        let registry = CardRegistry::default();
        let net = Arc::new(PolicyValueNet::new_v3_deterministic(42));
        let tel = Arc::new(Mutex::new(SearchTelemetry::default()));
        let cfg = SearchV3Config::fast_only(4);
        let mut bot = TelemetryV3Bot::new(net, cfg, "test-v3".to_string(), Arc::clone(&tel));
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(12345);

        // Build a 2-action MarketAction state with a non-revealing first action.
        let mut state = GameState::new(&registry, Season::Season2, 2, 101, 202);
        state.advance_until_decision(&registry);
        assert_eq!(state.phase, Phase::Market);
        assert_eq!(state.subphase, SubPhase::MarketAction);
        state.players[state.active_player as usize].spendable_fame = 20;
        state.players[state.active_player as usize].actions_remaining = 2;

        // First call populates the plan cache if best.actions has >= 2 steps.
        let a1 = bot.choose_action(&state, &registry, &mut rng);
        assert!(state.is_action_legal(&registry, a1).is_ok());
        let calls_after_1 = tel.lock().unwrap().search_calls();
        assert_eq!(calls_after_1, 1);

        // Inject a known deterministic 2-step non-revealing plan to verify exact hit behavior.
        let non_rev_act = Action::HireMarketSlot(0);
        let next_state = probe_non_revealing_same_turn(&state, non_rev_act, &registry)
            .expect("normal market hire must be non-revealing");
        bot.cached_plan = vec![non_rev_act, Action::PassMarketTurn];
        bot.plan_cursor = 1;
        bot.plan_round = next_state.round;
        bot.plan_seat = next_state.active_player;
        bot.plan_phase = Some(next_state.phase);
        bot.expected_market = TelemetryV3Bot::market_ids(&next_state);

        let a2 = bot.choose_action(&next_state, &registry, &mut rng);
        assert_eq!(a2, Action::PassMarketTurn);
        assert_eq!(tel.lock().unwrap().search_calls(), 1);
        assert_eq!(tel.lock().unwrap().cache_hits, 1);
        // PassMarketTurn ends the turn, so cache must be cleared afterwards.
        assert!(bot.cached_plan.is_empty());

        // Revealing action: CrowChoose(Some(0)) with non-empty toon_deck must invalidate.
        let mut crow_state = state;
        crow_state.subphase = SubPhase::CrowHire {
            seat: crow_state.active_player,
            during_after_flip: false,
        };
        assert!(!crow_state.toon_deck.is_empty());
        assert!(
            probe_non_revealing_same_turn(&crow_state, Action::CrowChoose(Some(0)), &registry)
                .is_none(),
            "CrowChoose(Some) refills from toon_deck and must be revealing"
        );
        assert!(
            probe_non_revealing_same_turn(&crow_state, Action::CrowChoose(None), &registry)
                .is_some(),
            "CrowChoose(None) does not draw from toon_deck"
        );

        // Revealing action: HorseDiscardSlot on slot 4 (last slot) refills empty market slot.
        let mut horse_state = state;
        horse_state.market[0] = None;
        horse_state.subphase = SubPhase::HorseMarketCycle {
            seat: horse_state.active_player,
            market_slot: 0,
        };
        assert!(
            probe_non_revealing_same_turn(&horse_state, Action::HorseDiscardSlot(false), &registry)
                .is_some(),
            "Horse slot 0 is non-revealing"
        );
        horse_state.subphase = SubPhase::HorseMarketCycle {
            seat: horse_state.active_player,
            market_slot: (MAX_MARKET_SLOTS - 1) as u8,
        };
        assert!(
            probe_non_revealing_same_turn(&horse_state, Action::HorseDiscardSlot(false), &registry)
                .is_none(),
            "Horse final slot triggers market refill and must be revealing"
        );

        // Revealing action: PigPlaceInDeck(None) shuffles toon_deck; PigPlaceInDeck(Some(0)) does not.
        let mut pig_state = state;
        pig_state.subphase = SubPhase::PigPlacement {
            seat: pig_state.active_player,
            card: CardInstance::new(CardId::PIG, 999),
        };
        assert!(
            probe_non_revealing_same_turn(&pig_state, Action::PigPlaceInDeck(None), &registry)
                .is_none(),
            "PigPlaceInDeck(None) shuffles toon_deck and must invalidate"
        );
        assert!(
            probe_non_revealing_same_turn(&pig_state, Action::PigPlaceInDeck(Some(0)), &registry)
                .is_some(),
            "PigPlaceInDeck(Some(seat)) is non-revealing"
        );

        // Cache invalidates on reset_for_game and on round change.
        bot.cached_plan = vec![Action::PassMarketTurn, Action::PassMarketTurn];
        bot.plan_cursor = 1;
        bot.plan_round = state.round;
        bot.plan_seat = state.active_player;
        bot.plan_phase = Some(state.phase);
        bot.expected_market = TelemetryV3Bot::market_ids(&state);
        bot.reset_for_game();
        assert!(bot.cached_plan.is_empty());
    }

    #[test]
    fn v3_turn_plan_cache_replays_searched_second_and_researches_nontrivial_third() {
        let registry = CardRegistry::default();
        let net = Arc::new(PolicyValueNet::new_v3_deterministic(42));
        let cfg = SearchV3Config::fast_only(4);
        let tel = Arc::new(Mutex::new(SearchTelemetry::default()));
        let mut bot = TelemetryV3Bot::new(Arc::clone(&net), cfg, "v3-cache-searched".into(), Arc::clone(&tel));
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(314159);

        let mut state = GameState::new(&registry, Season::Season2, 2, 505, 606);
        state.advance_until_decision(&registry);
        assert_eq!(state.phase, Phase::Market);
        assert_eq!(state.subphase, SubPhase::MarketAction);
        let hero = state.active_player as usize;
        state.players[hero].spendable_fame = 30;
        state.players[hero].actions_remaining = 3;

        // First call searches action #1 and (if non-revealing) caches ONLY the searched 2nd action,
        // never an unsearched nontrivial 3rd action.
        let a1 = bot.choose_action(&state, &registry, &mut rng);
        assert!(state.is_action_legal(&registry, a1).is_ok());
        assert_eq!(tel.lock().unwrap().search_calls(), 1);

        if let Some(s2) = probe_non_revealing_same_turn(&state, a1, &registry) {
            assert!(
                bot.cached_plan.len() <= 2,
                "nontrivial 3rd action must not be pre-filled with unsearched NN argmax, got len={}",
                bot.cached_plan.len()
            );
            if bot.cached_plan.len() == 2 {
                let expected_a2 = bot.cached_plan[1];
                let a2 = bot.choose_action(&s2, &registry, &mut rng);
                assert_eq!(a2, expected_a2);
                assert_eq!(tel.lock().unwrap().cache_hits, 1);
                if let Some(s3) = probe_non_revealing_same_turn(&s2, a2, &registry) {
                    // Action #3 has multiple legal choices and must trigger a fresh search.
                    let a3 = bot.choose_action(&s3, &registry, &mut rng);
                    assert!(s3.is_action_legal(&registry, a3).is_ok());
                    assert_eq!(
                        tel.lock().unwrap().search_calls(),
                        2,
                        "nontrivial 3rd action must re-search instead of hitting unsearched cache"
                    );
                }
            }
        }
    }

    #[test]
    fn round_bucket_and_action_class_classification() {
        let registry = CardRegistry::default();
        let mut state = GameState::new(&registry, Season::Season2, 2, 11, 22);
        state.advance_until_decision(&registry);

        state.round = 1;
        state.final_flip_triggered = false;
        assert_eq!(classify_round_bucket(&state), RoundBucket::R1To3);

        state.round = 3;
        assert_eq!(classify_round_bucket(&state), RoundBucket::R1To3);

        state.round = 4;
        assert_eq!(classify_round_bucket(&state), RoundBucket::R4To6);

        state.round = 6;
        assert_eq!(classify_round_bucket(&state), RoundBucket::R4To6);

        state.round = 3;
        state.final_flip_triggered = true;
        assert_eq!(classify_round_bucket(&state), RoundBucket::FinalMarket);

        assert_eq!(classify_action(Action::HireMarketSlot(2)), ActionClass::Hire);
        assert_eq!(
            classify_action(Action::DismissGridCard {
                slot_idx: 1,
                depth: 0
            }),
            ActionClass::Dismiss
        );
        assert_eq!(
            classify_action(Action::TargetGridCard(Some((1, 0)))),
            ActionClass::Dismiss
        );
        assert_eq!(classify_action(Action::PassMarketTurn), ActionClass::Pass);
        assert_eq!(classify_action(Action::CrowChoose(None)), ActionClass::Pass);
        assert_eq!(
            classify_action(Action::CrowChoose(Some(1))),
            ActionClass::Special
        );
        assert_eq!(
            classify_action(Action::RaccoonChoose(Some((0, 0)))),
            ActionClass::Special
        );
        assert_eq!(
            classify_action(Action::PigPlaceInDeck(Some(1))),
            ActionClass::Special
        );
        assert_eq!(
            classify_action(Action::HorseDiscardSlot(true)),
            ActionClass::Special
        );

        assert_eq!(
            transition_pair_label(Action::HireMarketSlot(0), Action::HireMarketSlot(3)),
            "Hire(A)->Hire(B)"
        );
        assert_eq!(
            transition_pair_label(
                Action::HireMarketSlot(0),
                Action::DismissGridCard {
                    slot_idx: 1,
                    depth: 0
                }
            ),
            "Hire->Dismiss"
        );
        assert_eq!(
            transition_pair_label(Action::PassMarketTurn, Action::HireMarketSlot(1)),
            "Pass->Hire"
        );

        // Duplicate identical grid cards are canonically equal; distinct slots/prices are not.
        let hero = state.active_player as usize;
        state.players[hero].grid.clear();
        state.players[hero].grid.stacks[MAIN_SLOT_START]
            .push(GridCard::new(CardId::MOSQUITO, 801));
        state.players[hero].grid.stacks[MAIN_SLOT_START + 1]
            .push(GridCard::new(CardId::MOSQUITO, 802));
        assert!(actions_canonically_equal(
            &state,
            &registry,
            Action::DismissGridCard {
                slot_idx: MAIN_SLOT_START,
                depth: 0
            },
            Action::DismissGridCard {
                slot_idx: MAIN_SLOT_START + 1,
                depth: 0
            }
        ));
        assert!(!actions_canonically_equal(
            &state,
            &registry,
            Action::HireMarketSlot(0),
            Action::HireMarketSlot(4)
        ));
    }

    #[test]
    fn v3_presets_match_wasm_budget_tiers() {
        let (_, fast) = parse_v3_preset("fast").unwrap();
        assert!(!fast.allows_deep());
        assert_eq!(fast.fast_worlds, 24);

        let (_, mid) = parse_v3_preset("mid").unwrap();
        assert!(mid.allows_deep());
        assert_eq!(mid.max_deep_worlds, 64);
        assert_eq!(mid.deep_algo, DeepAlgo::TwoRound);

        let (_, mid_puct) = parse_v3_preset("mid-puct").unwrap();
        assert!(mid_puct.allows_deep());
        assert_eq!(mid_puct.deep_algo, DeepAlgo::Puct);
        assert_eq!(mid_puct.max_deep_worlds, 64);
        assert_eq!(mid_puct.puct_worlds, 16);
        assert_eq!(mid_puct.puct_sims, 48);

        let (_, deep_puct) = parse_v3_preset("deep-puct").unwrap();
        assert!(deep_puct.allows_deep());
        assert_eq!(deep_puct.deep_algo, DeepAlgo::Puct);
        assert_eq!(deep_puct.puct_worlds, 32);
        assert_eq!(deep_puct.puct_sims, 80);

        let (_, deep) = parse_v3_preset("deep").unwrap();
        assert!(deep.allows_deep());
        assert_eq!(deep.max_deep_worlds, 256);

        assert!(parse_v3_preset("nonexistent").is_err());
    }

    #[test]
    fn telemetry_v3_bot_real_game_achieves_cache_hits_and_legal_play() {
        let registry = CardRegistry::default();
        let net = Arc::new(PolicyValueNet::new_v3_deterministic(7));
        let tel = Arc::new(Mutex::new(SearchTelemetry::default()));
        let cfg = SearchV3Config::fast_only(4);
        let mut bot0 = TelemetryV3Bot::new(Arc::clone(&net), cfg, "v3-0".to_string(), Arc::clone(&tel));
        let mut bot1 = NnBot::new(
            net,
            NnBotConfig {
                temperature: 0.0,
                final_flip_solver: false,
                final_flip_rollouts: 0,
            },
            "nn-1".to_string(),
        );
        let mut state = GameState::new(&registry, Season::Season2, 2, 701, 702);
        let mut rngs = [
            Xoshiro256PlusPlus::seed_from_u64(11),
            Xoshiro256PlusPlus::seed_from_u64(22),
        ];
        let mut bots: [&mut dyn Bot; 2] = [&mut bot0, &mut bot1];
        let outcome = fliptoons_core::eval::play_game(&mut state, &registry, &mut bots, &mut rngs);
        assert!(outcome.winner < 2);
        let t = tel.lock().unwrap();
        assert!(t.search_calls() > 0, "expected search calls during game");
        assert!(
            t.cache_hits > 0,
            "expected non-revealing turn-plan cache hits during multi-action turns (search_calls={})",
            t.search_calls()
        );
    }
    #[test]
    fn nn_v4_bot_plays_complete_games_across_all_seasons_and_player_counts() {
        let registry = CardRegistry::default();
        for &arch in &[0u32, 1u32] {
            let net = Arc::new(PolicyValueNetV4::new_deterministic(42 + arch as u64, arch).unwrap());
            for &(season, n_players, temp, structural_only) in &[
                (Season::Season1, 2u8, 0.0f32, false),
                (Season::Season2, 3u8, 0.5f32, true),
                (Season::Combined, 4u8, 0.0f32, false),
            ] {
                let cfg = CrnTournamentConfig {
                    num_players: n_players,
                    season,
                    verified_only: false,
                    num_seeds: 1,
                    base_seed: 900 + n_players as u64,
                };
                let res = run_crn_tournament(
                    cfg,
                    &registry,
                    || {
                        Box::new(NnV4Bot::new(
                            Arc::clone(&net),
                            NnBotConfig {
                                temperature: temp,
                                final_flip_solver: false,
                                final_flip_rollouts: 0,
                            },
                            structural_only,
                            "nn:v4-test",
                        )) as Box<dyn Bot>
                    },
                    || Box::new(RandomBot::new()) as Box<dyn Bot>,
                );
                assert_eq!(res.total_games, n_players as u64);
                assert!(res.total_rounds >= n_players as u64);
            }
        }
    }

    #[test]
    fn bot_spec_parse_autodetects_ftn4_magic() {
        let net = PolicyValueNetV4::new_deterministic(123, 1).unwrap();
        let bytes = net.to_bytes();
        let tmp_path = std::env::temp_dir().join("fliptoons_cli_test_ftn4_v1.bin");
        fs::write(&tmp_path, &bytes).unwrap();
        let path_str = tmp_path.to_str().unwrap();

        let parsed = BotSpec::parse(
            &format!("nn:{path_str}"),
            McEvBotConfig::default(),
            NnBotConfig::default(),
            "fast",
            SearchConfig::fast_bench(),
            SearchV3Config::default(),
        )
        .unwrap();
        match parsed {
            BotSpec::NnV4 {
                net: loaded,
                structural_only,
                ..
            } => {
                assert_eq!(loaded.arch_variant(), 1);
                assert!(!structural_only);
            }
            _ => panic!("expected BotSpec::NnV4 for FTN4 bytes"),
        }

        let parsed_struct = BotSpec::parse(
            &format!("nn-structural:{path_str}"),
            McEvBotConfig::default(),
            NnBotConfig::default(),
            "fast",
            SearchConfig::fast_bench(),
            SearchV3Config::default(),
        )
        .unwrap();
        match parsed_struct {
            BotSpec::NnV4 {
                structural_only, ..
            } => assert!(structural_only),
            _ => panic!("expected BotSpec::NnV4 for nn-structural:"),
        }

        let _ = fs::remove_file(&tmp_path);
    }

    #[test]
    fn bench_bot_spec_autodetects_ftn4_v3search_presets() {
        let net = PolicyValueNetV4::new_deterministic(789, 0).unwrap();
        let bytes = net.to_bytes();
        let tmp_path = std::env::temp_dir().join("fliptoons_test_v3search_ftn4.bin");
        fs::write(&tmp_path, &bytes).unwrap();
        let path_str = tmp_path.to_str().unwrap();

        let parsed_preset = BenchBotSpec::parse(
            &format!("v3search[regime-r4-w48]:{path_str}"),
            McEvBotConfig::default(),
            NnBotConfig::default(),
            "fast",
            SearchConfig::fast_bench(),
            SearchV3Config::default(),
        )
        .unwrap();
        match &parsed_preset {
            BenchBotSpec::V3SearchV4 { label, cfg, .. } => {
                assert!(label.contains("regime-r4-w48"));
                assert!(label.contains("ftn4"));
                assert!(cfg.regime_split);
                assert_eq!(cfg.deep_min_round, 4);
                assert_eq!(cfg.regime2_2p_worlds, 48);
            }
            _ => panic!("expected BenchBotSpec::V3SearchV4 for v3search[regime-r4-w48]:<ftn4>"),
        }

        let parsed_plain = BenchBotSpec::parse(
            &format!("v3search:{path_str}"),
            McEvBotConfig::default(),
            NnBotConfig::default(),
            "fast",
            SearchConfig::fast_bench(),
            SearchV3Config::fast_only(4),
        )
        .unwrap();
        assert!(matches!(parsed_plain, BenchBotSpec::V3SearchV4 { .. }));

        let _ = fs::remove_file(&tmp_path);
    }
}

fn run_wave0_diag(cmd: &str, args: &[String]) -> ExitCode {
    let mut weights = ".scratch/kaggle/out_v3_stage2_gen2/fliptoons_v3_stage2_gen2/stage2_gen2_polished.bin".to_string();
    let mut seed: u64 = 202601;
    let mut games_per_seat: usize = 0;
    let mut structural_only = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" if i + 1 < args.len() => {
                weights = args[i + 1].clone();
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().unwrap_or(seed);
                i += 2;
            }
            "--games-per-seat" if i + 1 < args.len() => {
                games_per_seat = args[i + 1].parse().unwrap_or(games_per_seat);
                i += 2;
            }
            "--structural-only" => {
                structural_only = true;
                i += 1;
            }
            other => {
                eprintln!("{cmd}: unknown arg {other}");
                return ExitCode::FAILURE;
            }
        }
    }
    let res = match cmd {
        "diag-f1" => diag_f1::run_diag_f1(&weights, seed),
        "diag-f3" => diag_f3::run_diag_f3(&weights, seed, structural_only),
        "diag-f6" => diag_f6::run_diag_f6(&weights, seed, games_per_seat),
        _ => Err(format!("unknown wave0 cmd: {cmd}")),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{cmd} error: {e}");
            ExitCode::FAILURE
        }
    }
}
