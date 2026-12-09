mod parity;

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use fliptoons_core::card::{CardId, CardRegistry};
use fliptoons_core::deck::{CardInstance, DeckBuf, DismissedPile};
use fliptoons_core::flip::simulate_single_player_flip;
use fliptoons_core::rng::Xoshiro256PlusPlus;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("Usage:\n  fliptoons-cli parity [fixture.json ...]\n  fliptoons-cli bench-flip [iterations]");
        return ExitCode::FAILURE;
    }

    match args[0].as_str() {
        "parity" => run_parity(&args[1..]),
        "bench-flip" => run_bench_flip(&args[1..]),
        other => {
            eprintln!("Unknown subcommand: {other}");
            ExitCode::FAILURE
        }
    }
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
    // Representative mid-to-late-game Season 2 deck (12 cards with stackers, movers, fish, column scorers).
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

    // Warmup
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
