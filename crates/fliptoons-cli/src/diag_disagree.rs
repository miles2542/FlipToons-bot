use std::collections::BTreeMap;
use std::fs;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use fliptoons_core::bot::{Bot, McEvBotConfig, NnBot, NnBotConfig};
use fliptoons_core::card::CardRegistry;
use fliptoons_core::eval::{elo_delta, play_game, wilson_ci_95};
use fliptoons_core::grid::is_lower_row;
use fliptoons_core::nn::PolicyValueNet;
use fliptoons_core::rng::{splitmix64, SplitRng, Xoshiro256PlusPlus};
use fliptoons_core::search::is_final_market_turn;
use fliptoons_core::state::{Action, GameState, Phase, MARKET_PRICES};

use crate::{
    has_flag, mean_and_ci95, parse_flag, parse_search_preset, parse_season,
    parse_v3_config_from_args, BotSpec,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum RoundBucket {
    R1To3,
    R4To6,
    FinalMarket,
}

impl RoundBucket {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::R1To3 => "R1-R3",
            Self::R4To6 => "R4-R6",
            Self::FinalMarket => "Final Market",
        }
    }

    pub(crate) const ALL: [Self; 3] = [Self::R1To3, Self::R4To6, Self::FinalMarket];
}

pub(crate) fn classify_round_bucket(state: &GameState) -> RoundBucket {
    if is_final_market_turn(state) {
        RoundBucket::FinalMarket
    } else if state.round <= 3 {
        RoundBucket::R1To3
    } else {
        RoundBucket::R4To6
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum ActionClass {
    Hire,
    Dismiss,
    Pass,
    Special,
}

impl ActionClass {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Hire => "Hire",
            Self::Dismiss => "Dismiss",
            Self::Pass => "Pass",
            Self::Special => "Crow/Raccoon/Pig",
        }
    }

    pub(crate) fn short_label(self) -> &'static str {
        match self {
            Self::Hire => "Hire",
            Self::Dismiss => "Dismiss",
            Self::Pass => "Pass",
            Self::Special => "Special",
        }
    }

    pub(crate) const ALL: [Self; 4] = [Self::Hire, Self::Dismiss, Self::Pass, Self::Special];
}

pub(crate) fn classify_action(action: Action) -> ActionClass {
    match action {
        Action::HireMarketSlot(_) => ActionClass::Hire,
        Action::DismissGridCard { .. } | Action::TargetGridCard(Some(_)) => ActionClass::Dismiss,
        Action::PassMarketTurn
        | Action::CrowChoose(None)
        | Action::TargetGridCard(None)
        | Action::RaccoonChoose(None)
        | Action::UndoLast => ActionClass::Pass,
        Action::CrowChoose(Some(_))
        | Action::RaccoonChoose(Some(_))
        | Action::PigPlaceInDeck(_)
        | Action::HorseDiscardSlot(_) => ActionClass::Special,
    }
}

pub(crate) fn transition_pair_label(opp_act: Action, hero_act: Action) -> String {
    let oc = classify_action(opp_act);
    let hc = classify_action(hero_act);
    if oc == hc {
        format!("{}(A)->{}(B)", oc.short_label(), hc.short_label())
    } else {
        format!("{}->{}", oc.short_label(), hc.short_label())
    }
}

pub(crate) fn actions_canonically_equal(
    state: &GameState,
    registry: &CardRegistry,
    a: Action,
    b: Action,
) -> bool {
    if a == b {
        return true;
    }
    let hero = state.active_player as usize;
    match (a, b) {
        (
            Action::DismissGridCard {
                slot_idx: s1,
                depth: d1,
            },
            Action::DismissGridCard {
                slot_idx: s2,
                depth: d2,
            },
        ) => {
            let g = &state.players[hero].grid;
            let (Some(c1), Some(c2)) = (g.stacks[s1].get(d1), g.stacks[s2].get(d2)) else {
                return false;
            };
            let cost1 = g.dismiss_cost(registry, s1, d1);
            let cost2 = g.dismiss_cost(registry, s2, d2);
            let auto1 = matches!(
                registry.get(c1.card).after_market,
                fliptoons_core::card::AfterMarketKind::DismissSelfIfLowerRow
            ) && is_lower_row(s1);
            let auto2 = matches!(
                registry.get(c2.card).after_market,
                fliptoons_core::card::AfterMarketKind::DismissSelfIfLowerRow
            ) && is_lower_row(s2);
            c1.card == c2.card && cost1 == cost2 && auto1 == auto2
        }
        (
            Action::TargetGridCard(Some((s1, d1))),
            Action::TargetGridCard(Some((s2, d2))),
        ) => {
            let g = &state.players[hero].grid;
            let (Some(c1), Some(c2)) = (g.stacks[s1].get(d1), g.stacks[s2].get(d2)) else {
                return false;
            };
            let auto1 = matches!(
                registry.get(c1.card).after_market,
                fliptoons_core::card::AfterMarketKind::DismissSelfIfLowerRow
            ) && is_lower_row(s1);
            let auto2 = matches!(
                registry.get(c2.card).after_market,
                fliptoons_core::card::AfterMarketKind::DismissSelfIfLowerRow
            ) && is_lower_row(s2);
            c1.card == c2.card && auto1 == auto2
        }
        (Action::HireMarketSlot(s1), Action::HireMarketSlot(s2)) => {
            let (Some(c1), Some(c2)) = (state.market[s1], state.market[s2]) else {
                return false;
            };
            c1.card == c2.card && MARKET_PRICES[s1] == MARKET_PRICES[s2]
        }
        (Action::CrowChoose(Some(s1)), Action::CrowChoose(Some(s2))) => {
            let (Some(c1), Some(c2)) = (state.market[s1], state.market[s2]) else {
                return false;
            };
            c1.card == c2.card
        }
        (Action::RaccoonChoose(Some((o1, i1))), Action::RaccoonChoose(Some((o2, i2)))) => {
            if o1 != o2 {
                return false;
            }
            let d = state.players[o1 as usize].dismissed.as_slice();
            match (d.get(i1), d.get(i2)) {
                (Some(c1), Some(c2)) => c1.card == c2.card,
                _ => false,
            }
        }
        _ => false,
    }
}

#[derive(Default, Clone)]
struct BucketStats {
    decisions: u64,
    disagreements: u64,
    cf_deltas: Vec<f64>,
}

impl BucketStats {
    fn merge(&mut self, other: &BucketStats) {
        self.decisions += other.decisions;
        self.disagreements += other.disagreements;
        self.cf_deltas.extend_from_slice(&other.cf_deltas);
    }

    fn disagree_rate(&self) -> f64 {
        if self.decisions == 0 {
            0.0
        } else {
            (self.disagreements as f64) / (self.decisions as f64)
        }
    }

    fn mean_and_ci(&self) -> (f64, f64) {
        mean_and_ci95(&self.cf_deltas)
    }

    fn sum_delta(&self) -> f64 {
        self.cf_deltas.iter().sum()
    }
}

#[derive(Default)]
struct PerPlayerDiag {
    num_seeds: u64,
    total_games: u64,
    hero_wins: u64,
    total_hero_decisions: u64,
    overall: BucketStats,
    by_round: BTreeMap<RoundBucket, BucketStats>,
    by_opp_class: BTreeMap<ActionClass, BucketStats>,
    by_transition: BTreeMap<String, BucketStats>,
}

impl PerPlayerDiag {
    fn new(num_players: u8, num_seeds: u64) -> Self {
        Self {
            num_seeds,
            total_games: num_seeds * (num_players as u64),
            ..Self::default()
        }
    }

    fn merge(&mut self, other: &PerPlayerDiag) {
        self.hero_wins += other.hero_wins;
        self.total_hero_decisions += other.total_hero_decisions;
        self.overall.merge(&other.overall);
        for (&k, v) in &other.by_round {
            self.by_round.entry(k).or_default().merge(v);
        }
        for (&k, v) in &other.by_opp_class {
            self.by_opp_class.entry(k).or_default().merge(v);
        }
        for (k, v) in &other.by_transition {
            self.by_transition.entry(k.clone()).or_default().merge(v);
        }
    }
}

fn eval_counterfactual_delta(
    state: &GameState,
    registry: &CardRegistry,
    hero_seat: usize,
    hero_act: Action,
    opp_act: Action,
    cf_rollouts: u32,
    cf_seed: u64,
    cf_bots: &mut [Box<dyn Bot>],
) -> f64 {
    if cf_rollouts == 0 {
        return 0.0;
    }
    let n = state.num_players as usize;
    let mut hero_wins = 0.0f64;
    let mut opp_wins = 0.0f64;

    for k in 0..cf_rollouts {
        let w_seed = splitmix64(cf_seed ^ ((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let m_seed = splitmix64(w_seed ^ 0xA5A5_5A5A_F0F0_0F0F);
        let f_seed = splitmix64(w_seed ^ 0x5A5A_A5A5_0F0F_F0F0);

        let mut base = *state;
        base.toon_deck.shuffle_by_crn_key(w_seed, 0);
        for s in 0..n {
            let s_seed = splitmix64(w_seed ^ ((s as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)));
            base.players[s].deck.shuffle_by_crn_key(s_seed, 0);
        }
        base.rng = SplitRng::new(m_seed, f_seed);

        let make_bot_rngs = || -> Vec<Xoshiro256PlusPlus> {
            (0..n)
                .map(|s| {
                    let bseed = splitmix64(w_seed ^ ((s as u64) << 8) ^ 0x3C6E_F372_FE94_F82B);
                    Xoshiro256PlusPlus::seed_from_u64(bseed)
                })
                .collect()
        };

        let mut s_hero = base;
        if s_hero.apply_action(registry, hero_act).is_ok() {
            let mut rngs_h = make_bot_rngs();
            let mut refs: Vec<&mut dyn Bot> = Vec::with_capacity(n);
            for b in cf_bots.iter_mut() {
                refs.push(b.as_mut());
            }
            let out_h = play_game(&mut s_hero, registry, &mut refs, &mut rngs_h);
            if out_h.winner as usize == hero_seat {
                hero_wins += 1.0;
            }
        }

        let mut s_opp = base;
        if s_opp.apply_action(registry, opp_act).is_ok() {
            let mut rngs_o = make_bot_rngs();
            let mut refs: Vec<&mut dyn Bot> = Vec::with_capacity(n);
            for b in cf_bots.iter_mut() {
                refs.push(b.as_mut());
            }
            let out_o = play_game(&mut s_opp, registry, &mut refs, &mut rngs_o);
            if out_o.winner as usize == hero_seat {
                opp_wins += 1.0;
            }
        }
    }

    (hero_wins - opp_wins) / (cf_rollouts as f64)
}

fn make_cf_rollout_bot(
    cf_net: Option<&Arc<PolicyValueNet>>,
    opp_spec: &BotSpec,
) -> Box<dyn Bot> {
    if let Some(net) = cf_net {
        Box::new(NnBot::new(
            Arc::clone(net),
            NnBotConfig {
                temperature: 0.0,
                final_flip_solver: false,
                final_flip_rollouts: 0,
            },
            "cf-nn".to_string(),
        ))
    } else {
        opp_spec.make_bot()
    }
}

fn print_bucket_table(title: &str, rows: &[(&str, &BucketStats)], total_games: u64) {
    println!("  {title}:");
    println!(
        "    {:<22} | {:>7} | {:>7} | {:>7} | {:>18} | {:>10}",
        "Bucket", "Decs", "Disagr", "Rate%", "CF dWR (95% CI)", "Net pp/gm"
    );
    let denom = total_games.max(1) as f64;
    for (label, st) in rows {
        if st.decisions == 0 && st.disagreements == 0 {
            continue;
        }
        let (mean, ci) = st.mean_and_ci();
        let net_pp = (st.sum_delta() / denom) * 100.0;
        let rate_str = if st.decisions > 0 {
            format!("{:6.2}%", st.disagree_rate() * 100.0)
        } else {
            "    -  ".to_string()
        };
        let cf_str = if st.disagreements > 0 {
            format!("{:+6.2}% ± {:5.2}%", mean * 100.0, ci * 100.0)
        } else {
            "         -        ".to_string()
        };
        println!(
            "    {:<22} | {:>7} | {:>7} | {:>7} | {:>18} | {:>+9.3}pp",
            label, st.decisions, st.disagreements, rate_str, cf_str, net_pp
        );
    }
}

fn bucket_to_json(st: &BucketStats, total_games: u64) -> serde_json::Value {
    let (mean, ci) = st.mean_and_ci();
    let net_pp = (st.sum_delta() / (total_games.max(1) as f64)) * 100.0;
    serde_json::json!({
        "decisions": st.decisions,
        "disagreements": st.disagreements,
        "disagree_rate": st.disagree_rate(),
        "mean_cf_delta": mean,
        "ci95_cf_delta": ci,
        "sum_cf_delta": st.sum_delta(),
        "net_wr_pp_per_game": net_pp,
    })
}

pub(crate) fn run_diag_disagree(args: &[String]) -> ExitCode {
    let hero_arg = match parse_flag(args, "--hero") {
        Some(v) => v,
        None => {
            eprintln!("Error: --hero is required for diag-disagree");
            return ExitCode::FAILURE;
        }
    };
    let opp_arg = match parse_flag(args, "--opp") {
        Some(v) => v,
        None => {
            eprintln!("Error: --opp is required for diag-disagree");
            return ExitCode::FAILURE;
        }
    };
    let players_arg = parse_flag(args, "--players").unwrap_or("all");
    let games_target: u64 = parse_flag(args, "--games")
        .and_then(|s| s.parse().ok())
        .unwrap_or(24);
    let base_seed: u64 = parse_flag(args, "--seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(202612);
    let threads: usize = parse_flag(args, "--threads")
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(2)
        })
        .max(1);
    let cf_rollouts: u32 = parse_flag(args, "--cf-rollouts")
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let json_out = parse_flag(args, "--json-out");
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

    let base_preset = parse_flag(args, "--search-preset").unwrap_or("fast");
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
        if let Ok(v) = s.parse::<f64>() {
            hero_search_cfg.c_prior = v;
        }
    }
    if let Some(s) = parse_flag(args, "--opp-c-prior") {
        if let Ok(v) = s.parse::<f64>() {
            opp_search_cfg.c_prior = v;
        }
    }
    if let Some(s) = parse_flag(args, "--hero-opp-tau") {
        if let Ok(v) = s.parse::<f32>() {
            hero_search_cfg.opp_tau = v;
        }
    }
    if let Some(s) = parse_flag(args, "--opp-opp-tau") {
        if let Ok(v) = s.parse::<f32>() {
            opp_search_cfg.opp_tau = v;
        }
    }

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

    let hero_spec = match BotSpec::parse(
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
    let opp_spec = match BotSpec::parse(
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

    let cf_net: Option<Arc<PolicyValueNet>> = opp_spec.policy_net().or_else(|| hero_spec.policy_net());
    let registry = CardRegistry::default();

    println!(
        "=== diag-disagree | hero={} vs opp={} | players={players_arg} | target_games={games_target} | cf_rollouts={cf_rollouts} | threads={threads} | seed={base_seed} ===",
        hero_spec.label(),
        opp_spec.label()
    );

    let mut combined_all = PerPlayerDiag::new(0, 0);
    let mut json_per_player = Vec::new();
    let total_start = Instant::now();

    for &n in &player_counts {
        hero_spec.clear_telemetry();
        opp_spec.clear_telemetry();

        let num_seeds = (games_target + (n as u64) - 1) / (n as u64);
        let total_jobs = (num_seeds as usize) * (n as usize);
        let n_workers = threads.min(total_jobs.max(1));
        let t0 = Instant::now();

        let worker_results: Vec<PerPlayerDiag> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_workers);
            for w in 0..n_workers {
                let hero_ref = &hero_spec;
                let opp_ref = &opp_spec;
                let cf_net_ref = cf_net.as_ref();
                let reg_ref = &registry;
                handles.push(scope.spawn(move || {
                    let mut local = PerPlayerDiag::new(n, num_seeds);
                    let mut hero_bot = hero_ref.make_bot();
                    let mut opp_bots: Vec<Box<dyn Bot>> =
                        (0..(n as usize - 1)).map(|_| opp_ref.make_bot()).collect();
                    let mut baseline_probe = opp_ref.make_bot();
                    let mut cf_bots: Vec<Box<dyn Bot>> = (0..(n as usize))
                        .map(|_| make_cf_rollout_bot(cf_net_ref, opp_ref))
                        .collect();

                    for job_idx in (w..total_jobs).step_by(n_workers) {
                        let seed_idx = (job_idx / (n as usize)) as u64;
                        let hero_seat = job_idx % (n as usize);

                        let game_seed = splitmix64(
                            base_seed ^ seed_idx.wrapping_mul(0x9e3779b97f4a7c15),
                        );
                        let market_seed = splitmix64(game_seed ^ 0xA5A5_5A5A_F0F0_0F0F);
                        let flip_seed = splitmix64(game_seed ^ 0x5A5A_A5A5_0F0F_F0F0);

                        let mut state = GameState::new_with_options(
                            reg_ref,
                            season,
                            n,
                            market_seed,
                            flip_seed,
                            verified_only,
                        );
                        let mut bot_rngs: Vec<Xoshiro256PlusPlus> = (0..(n as usize))
                            .map(|s| {
                                let bseed = splitmix64(
                                    game_seed ^ ((s as u64) << 8) ^ 0x3C6E_F372_FE94_F82B,
                                );
                                Xoshiro256PlusPlus::seed_from_u64(bseed)
                            })
                            .collect();

                        hero_bot.reset_for_game();
                        baseline_probe.reset_for_game();
                        for ob in &mut opp_bots {
                            ob.reset_for_game();
                        }

                        let mut step_idx: u64 = 0;
                        loop {
                            state.advance_until_decision(reg_ref);
                            if state.phase == Phase::GameOver {
                                break;
                            }
                            let seat = state.active_player as usize;
                            let action = if seat == hero_seat {
                                local.total_hero_decisions += 1;
                                let legal = state.legal_actions(reg_ref, false);
                                if legal.len() <= 1 {
                                    hero_bot.choose_action(&state, reg_ref, &mut bot_rngs[seat])
                                } else {
                                    let mut probe_rng = bot_rngs[seat].clone();
                                    let h_act = hero_bot.choose_action(
                                        &state,
                                        reg_ref,
                                        &mut bot_rngs[seat],
                                    );
                                    let o_act = baseline_probe.choose_action(
                                        &state,
                                        reg_ref,
                                        &mut probe_rng,
                                    );
                                    let rb = classify_round_bucket(&state);
                                    let oc = classify_action(o_act);
                                    local.overall.decisions += 1;
                                    local.by_round.entry(rb).or_default().decisions += 1;
                                    local.by_opp_class.entry(oc).or_default().decisions += 1;

                                    if !actions_canonically_equal(&state, reg_ref, h_act, o_act) {
                                        let cf_seed = splitmix64(
                                            game_seed
                                                ^ ((hero_seat as u64) << 40)
                                                ^ (step_idx.wrapping_mul(0xBF58_476D_1CE4_E5B9))
                                                ^ 0x243F_6A88_85A3_08D3,
                                        );
                                        let delta = eval_counterfactual_delta(
                                            &state,
                                            reg_ref,
                                            hero_seat,
                                            h_act,
                                            o_act,
                                            cf_rollouts,
                                            cf_seed,
                                            &mut cf_bots,
                                        );
                                        local.overall.disagreements += 1;
                                        local.overall.cf_deltas.push(delta);

                                        let rb_st = local.by_round.entry(rb).or_default();
                                        rb_st.disagreements += 1;
                                        rb_st.cf_deltas.push(delta);

                                        let oc_st = local.by_opp_class.entry(oc).or_default();
                                        oc_st.disagreements += 1;
                                        oc_st.cf_deltas.push(delta);

                                        let trans = transition_pair_label(o_act, h_act);
                                        let tr_st = local.by_transition.entry(trans).or_default();
                                        tr_st.disagreements += 1;
                                        tr_st.cf_deltas.push(delta);
                                    }
                                    h_act
                                }
                            } else {
                                let opp_idx = if seat < hero_seat { seat } else { seat - 1 };
                                opp_bots[opp_idx].choose_action(
                                    &state,
                                    reg_ref,
                                    &mut bot_rngs[seat],
                                )
                            };
                            state
                                .apply_action(reg_ref, action)
                                .expect("Bot returned illegal action in diag-disagree");
                            step_idx += 1;
                            assert!(step_idx < 10_000, "Exceeded 10,000 actions in diag-disagree");
                        }

                        if state.winner.expect("GameOver without winner") as usize == hero_seat {
                            local.hero_wins += 1;
                        }
                    }

                    local
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut agg = PerPlayerDiag::new(n, num_seeds);
        for wr in &worker_results {
            agg.merge(wr);
        }
        let elapsed = t0.elapsed().as_secs_f64();

        let wr = if agg.total_games > 0 {
            (agg.hero_wins as f64) / (agg.total_games as f64)
        } else {
            0.0
        };
        let (w_lo, w_hi) = wilson_ci_95(agg.hero_wins, agg.total_games);
        let elo = elo_delta(wr, n);
        let elo_lo = elo_delta(w_lo, n);
        let elo_hi = elo_delta(w_hi, n);
        let (ov_mean, ov_ci) = agg.overall.mean_and_ci();
        let ov_net_pp = (agg.overall.sum_delta() / (agg.total_games.max(1) as f64)) * 100.0;

        println!(
            "\n[{n}P {:?}] games={} ({} seeds x {} seats) H2H={}/{} ({:.2}%, 95% CI [{:.2}%, {:.2}%]) Elo={:+.1} [{:+.1}, {:+.1}] elapsed={:.2}s",
            season,
            agg.total_games,
            agg.num_seeds,
            n,
            agg.hero_wins,
            agg.total_games,
            wr * 100.0,
            w_lo * 100.0,
            w_hi * 100.0,
            elo,
            elo_lo,
            elo_hi,
            elapsed
        );
        println!(
            "  Disagreements: {}/{} nontrivial ({:.2}%, total_hero_decs={}) | mean_cf_dWR={:+.2}% ± {:.2}% | net_cf_WR={:+.3}pp/gm",
            agg.overall.disagreements,
            agg.overall.decisions,
            agg.overall.disagree_rate() * 100.0,
            agg.total_hero_decisions,
            ov_mean * 100.0,
            ov_ci * 100.0,
            ov_net_pp
        );
        if let Some(line) = hero_spec.telemetry_summary("hero") {
            println!("{line}");
        }
        if let Some(line) = opp_spec.telemetry_summary("opp") {
            println!("{line}");
        }

        let round_rows: Vec<(&str, &BucketStats)> = RoundBucket::ALL
            .iter()
            .filter_map(|rb| agg.by_round.get(rb).map(|st| (rb.as_str(), st)))
            .collect();
        print_bucket_table("By Round Bucket", &round_rows, agg.total_games);

        let class_rows: Vec<(&str, &BucketStats)> = ActionClass::ALL
            .iter()
            .filter_map(|ac| agg.by_opp_class.get(ac).map(|st| (ac.as_str(), st)))
            .collect();
        print_bucket_table("By Baseline Action Class", &class_rows, agg.total_games);

        let mut trans_vec: Vec<(&str, &BucketStats)> = agg
            .by_transition
            .iter()
            .map(|(k, v)| (k.as_str(), v))
            .collect();
        trans_vec.sort_by(|a, b| b.1.disagreements.cmp(&a.1.disagreements).then(a.0.cmp(b.0)));
        if !trans_vec.is_empty() {
            print_bucket_table("By Transition Pair (opp -> hero)", &trans_vec, agg.total_games);
        }

        let round_json: serde_json::Map<String, serde_json::Value> = RoundBucket::ALL
            .iter()
            .filter_map(|rb| {
                agg.by_round
                    .get(rb)
                    .map(|st| (rb.as_str().to_string(), bucket_to_json(st, agg.total_games)))
            })
            .collect();
        let class_json: serde_json::Map<String, serde_json::Value> = ActionClass::ALL
            .iter()
            .filter_map(|ac| {
                agg.by_opp_class
                    .get(ac)
                    .map(|st| (ac.as_str().to_string(), bucket_to_json(st, agg.total_games)))
            })
            .collect();
        let trans_json: serde_json::Map<String, serde_json::Value> = trans_vec
            .iter()
            .map(|(k, st)| ((*k).to_string(), bucket_to_json(st, agg.total_games)))
            .collect();

        json_per_player.push(serde_json::json!({
            "num_players": n,
            "num_seeds": agg.num_seeds,
            "total_games": agg.total_games,
            "hero_wins": agg.hero_wins,
            "hero_win_rate": wr,
            "wilson_ci95": [w_lo, w_hi],
            "elo_delta": elo,
            "elo_ci95": [elo_lo, elo_hi],
            "elapsed_sec": elapsed,
            "total_hero_decisions": agg.total_hero_decisions,
            "overall": bucket_to_json(&agg.overall, agg.total_games),
            "by_round": round_json,
            "by_opp_class": class_json,
            "by_transition": trans_json,
        }));

        combined_all.total_games += agg.total_games;
        combined_all.merge(&agg);
    }

    if player_counts.len() > 1 {
        let (all_mean, all_ci) = combined_all.overall.mean_and_ci();
        let all_net_pp =
            (combined_all.overall.sum_delta() / (combined_all.total_games.max(1) as f64)) * 100.0;
        println!(
            "\n[ALL {} games | elapsed={:.2}s] Disagreements={}/{} ({:.2}%) | mean_cf_dWR={:+.2}% ± {:.2}% | net_cf_WR={:+.3}pp/gm",
            combined_all.total_games,
            total_start.elapsed().as_secs_f64(),
            combined_all.overall.disagreements,
            combined_all.overall.decisions,
            combined_all.overall.disagree_rate() * 100.0,
            all_mean * 100.0,
            all_ci * 100.0,
            all_net_pp
        );
        let round_rows: Vec<(&str, &BucketStats)> = RoundBucket::ALL
            .iter()
            .filter_map(|rb| combined_all.by_round.get(rb).map(|st| (rb.as_str(), st)))
            .collect();
        print_bucket_table("ALL By Round Bucket", &round_rows, combined_all.total_games);

        let class_rows: Vec<(&str, &BucketStats)> = ActionClass::ALL
            .iter()
            .filter_map(|ac| combined_all.by_opp_class.get(ac).map(|st| (ac.as_str(), st)))
            .collect();
        print_bucket_table("ALL By Baseline Action Class", &class_rows, combined_all.total_games);

        let mut trans_vec: Vec<(&str, &BucketStats)> = combined_all
            .by_transition
            .iter()
            .map(|(k, v)| (k.as_str(), v))
            .collect();
        trans_vec.sort_by(|a, b| b.1.disagreements.cmp(&a.1.disagreements).then(a.0.cmp(b.0)));
        if !trans_vec.is_empty() {
            print_bucket_table(
                "ALL By Transition Pair (opp -> hero)",
                &trans_vec,
                combined_all.total_games,
            );
        }
    }

    if let Some(path) = json_out {
        let out_json = serde_json::json!({
            "hero": hero_spec.label(),
            "opp": opp_spec.label(),
            "season": format!("{season:?}"),
            "base_seed": base_seed,
            "cf_rollouts": cf_rollouts,
            "threads": threads,
            "total_elapsed_sec": total_start.elapsed().as_secs_f64(),
            "per_player": json_per_player,
            "combined_overall": bucket_to_json(&combined_all.overall, combined_all.total_games),
        });
        if let Some(parent) = std::path::Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        match serde_json::to_string_pretty(&out_json) {
            Ok(s) => {
                if let Err(e) = fs::write(path, s) {
                    eprintln!("Error writing JSON to '{path}': {e}");
                    return ExitCode::FAILURE;
                }
                println!("Saved diag-disagree JSON to {path}");
            }
            Err(e) => {
                eprintln!("Error serializing JSON: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    ExitCode::SUCCESS
}
