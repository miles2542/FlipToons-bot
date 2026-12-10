use std::cell::RefCell;

use fliptoons_core::card::{CardId, CardRegistry, Season};
use fliptoons_core::deck::CardInstance;
use fliptoons_core::grid::{bga_slot_to_idx, idx_to_bga_slot, GridCard};
use fliptoons_core::nn::PolicyValueNet;
use fliptoons_core::search::{advise_instant as core_advise_instant, advise_search as core_advise_search, SearchConfig, SearchMode};
use fliptoons_core::state::{Action, GameState, Phase, SubPhase, MARKET_PRICES, MARKET_SLOTS, MAX_PLAYERS};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

static DEFAULT_WEIGHTS: &[u8] = include_bytes!("../weights/default.bin");

struct EngineRuntime {
    registry: CardRegistry,
    net: PolicyValueNet,
}

thread_local! {
    static RUNTIME: RefCell<Option<EngineRuntime>> = const { RefCell::new(None) };
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = performance, js_name = now)]
    fn perf_now() -> f64;
}

#[cfg(not(target_arch = "wasm32"))]
fn perf_now() -> f64 {
    0.0
}

#[derive(Deserialize)]
struct CardRefInput {
    type_arg: u16,
    #[serde(default)]
    id: Option<u16>,
}

#[derive(Deserialize)]
struct GridCardInput {
    bga_slot: i8,
    #[serde(default = "default_depth")]
    depth: usize,
    type_arg: u16,
    #[serde(default)]
    id: Option<u16>,
    #[serde(default)]
    face_down: bool,
}

fn default_depth() -> usize {
    1
}

#[derive(Deserialize)]
struct PlayerInput {
    #[serde(default)]
    fame: i16,
    #[serde(default)]
    spendable_fame: i16,
    #[serde(default)]
    actions_remaining: u8,
    #[serde(default = "default_total_actions")]
    total_actions: u8,
    #[serde(default)]
    acted_this_market: bool,
    #[serde(default)]
    deck: Vec<u16>,
    #[serde(default)]
    dismissed: Vec<CardRefInput>,
    #[serde(default)]
    grid: Vec<GridCardInput>,
}

fn default_total_actions() -> u8 {
    2
}

#[derive(Deserialize)]
struct AdvisorStateInput {
    #[serde(default = "default_season")]
    season: String,
    #[serde(default = "default_round")]
    round: u32,
    #[serde(default = "default_phase")]
    phase: String,
    #[serde(default = "default_subphase")]
    subphase: String,
    active_player: u8,
    #[serde(default)]
    first_player: u8,
    #[serde(default)]
    critics_choice: Option<u8>,
    #[serde(default)]
    final_flip_triggered: bool,
    #[serde(default)]
    horse_slot: Option<u8>,
    #[serde(default)]
    horse_discard_mask: Option<u8>,
    #[serde(default)]
    pig_card_type_arg: Option<u16>,
    #[serde(default)]
    alligator_target_slot: Option<u8>,
    #[serde(default)]
    market: Vec<Option<CardRefInput>>,
    #[serde(default)]
    toon_deck: Vec<u16>,
    players: Vec<PlayerInput>,
    #[serde(default = "default_seed")]
    seed: u64,
}

fn default_season() -> String {
    "s2".to_string()
}
fn default_round() -> u32 {
    1
}
fn default_phase() -> String {
    "market".to_string()
}
fn default_subphase() -> String {
    "market_action".to_string()
}
fn default_seed() -> u64 {
    42
}

#[derive(Serialize)]
struct InitInfo {
    ok: bool,
    params: usize,
    weights_bytes: usize,
    simd128: bool,
}

#[derive(Serialize)]
struct FlipEvOut {
    mean_fame: f64,
    std_fame: f64,
    p_ge_30: f64,
}

#[derive(Serialize)]
struct ActionOut {
    kind: &'static str,
    label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    slot: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    bga_slot: Option<i8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    depth: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    type_arg: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    card_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    target_seat: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    discard: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cost: Option<u8>,
}

#[derive(Serialize)]
struct InstantRecOut {
    canonical_action: usize,
    policy_prob: f32,
    action: ActionOut,
}

#[derive(Serialize)]
struct InstantResponse {
    active_player: u8,
    num_players: u8,
    is_final_market_turn: bool,
    v_vec: Vec<f32>,
    hero_win_prob: f32,
    flip_ev: FlipEvOut,
    top_actions: Vec<InstantRecOut>,
    elapsed_ms: f64,
}

#[derive(Serialize)]
struct SearchCandidateOut {
    actions: Vec<ActionOut>,
    summary: String,
    win_prob: f64,
    score: f64,
    log_prior: f32,
    rollouts: u32,
    truncated_at_reveal: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    flip_ev: Option<FlipEvOut>,
}

#[derive(Serialize)]
struct SearchResponse {
    mode: &'static str,
    active_player: u8,
    num_players: u8,
    is_final_market_turn: bool,
    num_opponents_yet_to_act: usize,
    v_vec: Vec<f32>,
    current_flip_ev: FlipEvOut,
    total_rollouts: u32,
    nn_evals: u32,
    stopped_early: bool,
    candidates: Vec<SearchCandidateOut>,
    elapsed_ms: f64,
}

#[derive(Serialize)]
struct ValidationResponse {
    all_legal: bool,
    checked: usize,
    illegal_reason: Option<String>,
}

fn parse_season(s: &str) -> Season {
    match s.to_ascii_lowercase().as_str() {
        "s1" | "season1" => Season::Season1,
        "combined" | "all" => Season::Combined,
        _ => Season::Season2,
    }
}

fn build_game_state(input: &AdvisorStateInput, registry: &CardRegistry) -> Result<GameState, String> {
    let n = input.players.len();
    if !(2..=MAX_PLAYERS).contains(&n) {
        return Err(format!("invalid player count: {n} (expected 2..={MAX_PLAYERS})"));
    }
    if (input.active_player as usize) >= n {
        return Err(format!("active_player {} out of range for {n} players", input.active_player));
    }

    let season = parse_season(&input.season);
    let mut state = GameState::new(registry, season, n as u8, input.seed, input.seed ^ 0x55AA);
    state.round = input.round.max(1);
    state.active_player = input.active_player;
    state.first_player = input.first_player % (n as u8);
    state.critics_choice = input.critics_choice.filter(|&c| (c as usize) < n);
    state.final_flip_triggered = input.final_flip_triggered;
    state.market = [None; MARKET_SLOTS];
    state.toon_deck.clear();

    let mut next_synth_id: u16 = 10_000;
    let mut alloc_id = |given: Option<u16>| -> u16 {
        if let Some(id) = given {
            id
        } else {
            let id = next_synth_id;
            next_synth_id = next_synth_id.wrapping_add(1);
            id
        }
    };

    for (slot, maybe_card) in input.market.iter().take(MARKET_SLOTS).enumerate() {
        if let Some(cref) = maybe_card {
            let cid = CardId::from_type_arg(cref.type_arg)
                .ok_or_else(|| format!("unknown market card type_arg {}", cref.type_arg))?;
            state.market[slot] = Some(CardInstance::new(cid, alloc_id(cref.id)));
        }
    }

    for &ta in &input.toon_deck {
        if let Some(cid) = CardId::from_type_arg(ta) {
            state.toon_deck.push(CardInstance::new(cid, alloc_id(None)));
        }
    }

    for (seat, pin) in input.players.iter().enumerate() {
        let p = &mut state.players[seat];
        p.deck.clear();
        p.grid.clear();
        p.dismissed.clear();
        p.fame = pin.fame;
        p.spendable_fame = pin.spendable_fame;
        p.actions_remaining = pin.actions_remaining;
        p.total_actions = pin.total_actions;
        p.actions_performed = pin.total_actions.saturating_sub(pin.actions_remaining);
        p.acted_this_market = pin.acted_this_market;

        for &ta in &pin.deck {
            if let Some(cid) = CardId::from_type_arg(ta) {
                p.deck.push_bottom(CardInstance::new(cid, alloc_id(None)));
            }
        }
        for d in &pin.dismissed {
            if let Some(cid) = CardId::from_type_arg(d.type_arg) {
                p.dismissed.push(CardInstance::new(cid, alloc_id(d.id)));
            }
        }

        let mut grid_cards: Vec<(usize, usize, GridCard)> = Vec::with_capacity(pin.grid.len());
        for g in &pin.grid {
            let cid = CardId::from_type_arg(g.type_arg)
                .ok_or_else(|| format!("unknown grid card type_arg {}", g.type_arg))?;
            let slot_idx = bga_slot_to_idx(g.bga_slot)
                .ok_or_else(|| format!("invalid bga_slot {}", g.bga_slot))?;
            let mut gc = GridCard::new(cid, alloc_id(g.id));
            gc.face_down = g.face_down;
            grid_cards.push((slot_idx, g.depth, gc));
        }
        grid_cards.sort_by_key(|&(s, d, _)| (s, d));
        for (slot_idx, _, gc) in grid_cards {
            p.grid.stacks[slot_idx].push(gc);
        }
    }

    state.phase = match input.phase.to_ascii_lowercase().as_str() {
        "after_flip" | "afterflip" => Phase::AfterFlip,
        _ => Phase::Market,
    };
    let ap = state.active_player;
    state.subphase = match input.subphase.to_ascii_lowercase().as_str() {
        "crow_hire" | "crowhire" => SubPhase::CrowHire {
            seat: ap,
            during_after_flip: state.phase == Phase::AfterFlip,
        },
        "panther_dismiss" | "pantherdismiss" => SubPhase::PantherDismiss { seat: ap },
        "raccoon_hire" | "raccoonhire" => SubPhase::RaccoonHire { seat: ap },
        "butterfly_dismiss" | "butterflydismiss" => SubPhase::ButterflyDismiss { seat: ap },
        "skunk_dismiss" | "skunkdismiss" => SubPhase::SkunkDismiss { seat: ap },
        "horse_market_cycle" | "horsemarketcycle" => {
            state.horse_discard_mask = input.horse_discard_mask.unwrap_or(0);
            SubPhase::HorseMarketCycle {
                seat: ap,
                market_slot: input.horse_slot.unwrap_or(0).min((MARKET_SLOTS - 1) as u8),
            }
        }
        "pig_placement" | "pigplacement" => {
            let cid = input
                .pig_card_type_arg
                .and_then(CardId::from_type_arg)
                .unwrap_or(CardId::PIG);
            SubPhase::PigPlacement {
                seat: ap,
                card: CardInstance::new(cid, alloc_id(None)),
            }
        }
        "alligator_dismiss" | "alligatordismiss" => {
            let target_slot = input.alligator_target_slot.unwrap_or(0);
            if (target_slot as usize) >= fliptoons_core::grid::NUM_GRID_SLOTS {
                return Err(format!(
                    "alligator_target_slot {target_slot} out of range (expected 0..{})",
                    fliptoons_core::grid::NUM_GRID_SLOTS
                ));
            }
            SubPhase::AlligatorDismiss { seat: ap, target_slot }
        }
        _ => SubPhase::MarketAction,
    };

    Ok(state)
}

fn format_action(state: &GameState, registry: &CardRegistry, action: Action) -> ActionOut {
    match action {
        Action::HireMarketSlot(slot) => {
            let card = state.market[slot].map(|c| c.card);
            let name = card.map(|c| registry.get(c).name.to_string());
            let ta = card.map(|c| registry.get(c).type_arg);
            let price = MARKET_PRICES[slot];
            let label = format!(
                "Hire {} (slot {}, {} Fame)",
                name.as_deref().unwrap_or("Card"),
                slot + 1,
                price
            );
            ActionOut {
                kind: "hire",
                label,
                slot: Some(slot),
                bga_slot: None,
                depth: None,
                type_arg: ta,
                card_name: name,
                target_seat: None,
                discard: None,
                cost: Some(price as u8),
            }
        }
        Action::DismissGridCard { slot_idx, depth } => {
            let gc = state.players[state.active_player as usize].grid.stacks[slot_idx].get(depth);
            let name = gc.map(|c| registry.get(c.card).name.to_string());
            let ta = gc.map(|c| registry.get(c.card).type_arg);
            let bga_slot = idx_to_bga_slot(slot_idx);
            let label = format!(
                "Dismiss {} (slot {})",
                name.as_deref().unwrap_or("Card"),
                bga_slot
            );
            ActionOut {
                kind: "dismiss",
                label,
                slot: None,
                bga_slot: Some(bga_slot),
                depth: Some(depth + 1),
                type_arg: ta,
                card_name: name,
                target_seat: None,
                discard: None,
                cost: None,
            }
        }
        Action::PassMarketTurn => ActionOut {
            kind: "pass",
            label: "Pass Market Turn".to_string(),
            slot: None,
            bga_slot: None,
            depth: None,
            type_arg: None,
            card_name: None,
            target_seat: None,
            discard: None,
            cost: None,
        },
        Action::CrowChoose(Some(slot)) => {
            let card = state.market[slot].map(|c| c.card);
            let name = card.map(|c| registry.get(c).name.to_string());
            let ta = card.map(|c| registry.get(c).type_arg);
            ActionOut {
                kind: "crow_hire",
                label: format!("Crow Free Hire {} (slot {})", name.as_deref().unwrap_or("Card"), slot + 1),
                slot: Some(slot),
                bga_slot: None,
                depth: None,
                type_arg: ta,
                card_name: name,
                target_seat: None,
                discard: None,
                cost: Some(0),
            }
        }
        Action::CrowChoose(None) => ActionOut {
            kind: "skip",
            label: "Skip Crow Hire".to_string(),
            slot: None,
            bga_slot: None,
            depth: None,
            type_arg: None,
            card_name: None,
            target_seat: None,
            discard: None,
            cost: None,
        },
        Action::TargetGridCard(Some((slot_idx, depth))) => {
            let gc = state.players[state.active_player as usize].grid.stacks[slot_idx].get(depth);
            let name = gc.map(|c| registry.get(c.card).name.to_string());
            let ta = gc.map(|c| registry.get(c.card).type_arg);
            let bga_slot = idx_to_bga_slot(slot_idx);
            ActionOut {
                kind: "target_dismiss",
                label: format!("Dismiss {} (slot {})", name.as_deref().unwrap_or("Card"), bga_slot),
                slot: None,
                bga_slot: Some(bga_slot),
                depth: Some(depth + 1),
                type_arg: ta,
                card_name: name,
                target_seat: None,
                discard: None,
                cost: None,
            }
        }
        Action::TargetGridCard(None) => ActionOut {
            kind: "skip",
            label: "Skip Dismiss".to_string(),
            slot: None,
            bga_slot: None,
            depth: None,
            type_arg: None,
            card_name: None,
            target_seat: None,
            discard: None,
            cost: None,
        },
        Action::RaccoonChoose(Some((owner, idx))) => {
            let ci = state.players[owner as usize].dismissed.as_slice().get(idx);
            let name = ci.map(|c| registry.get(c.card).name.to_string());
            let ta = ci.map(|c| registry.get(c.card).type_arg);
            ActionOut {
                kind: "raccoon_hire",
                label: format!("Raccoon Hire {} (P{})", name.as_deref().unwrap_or("Card"), owner + 1),
                slot: None,
                bga_slot: None,
                depth: None,
                type_arg: ta,
                card_name: name,
                target_seat: Some(owner),
                discard: None,
                cost: Some(0),
            }
        }
        Action::RaccoonChoose(None) => ActionOut {
            kind: "skip",
            label: "Skip Raccoon".to_string(),
            slot: None,
            bga_slot: None,
            depth: None,
            type_arg: None,
            card_name: None,
            target_seat: None,
            discard: None,
            cost: None,
        },
        Action::HorseDiscardSlot(discard) => ActionOut {
            kind: "horse_cycle",
            label: if discard { "Horse: Discard Slot".to_string() } else { "Horse: Keep Slot".to_string() },
            slot: None,
            bga_slot: None,
            depth: None,
            type_arg: None,
            card_name: None,
            target_seat: None,
            discard: Some(discard),
            cost: None,
        },
        Action::PigPlaceInDeck(Some(seat)) => ActionOut {
            kind: "pig_place",
            label: format!("Place Pig in P{} Deck", seat + 1),
            slot: None,
            bga_slot: None,
            depth: None,
            type_arg: None,
            card_name: None,
            target_seat: Some(seat),
            discard: None,
            cost: None,
        },
        Action::PigPlaceInDeck(None) => ActionOut {
            kind: "pig_place",
            label: "Place Pig in Toon Deck".to_string(),
            slot: None,
            bga_slot: None,
            depth: None,
            type_arg: None,
            card_name: None,
            target_seat: None,
            discard: None,
            cost: None,
        },
        Action::UndoLast => ActionOut {
            kind: "undo",
            label: "Undo".to_string(),
            slot: None,
            bga_slot: None,
            depth: None,
            type_arg: None,
            card_name: None,
            target_seat: None,
            discard: None,
            cost: None,
        },
    }
}

fn format_sequence(state: &GameState, registry: &CardRegistry, actions: &[Action]) -> (Vec<ActionOut>, String) {
    let mut cur = *state;
    let mut out = Vec::with_capacity(actions.len());
    let mut labels = Vec::with_capacity(actions.len());
    for &act in actions {
        let ao = format_action(&cur, registry, act);
        labels.push(ao.label.clone());
        out.push(ao);
        let _ = cur.apply_action(registry, act);
    }
    (out, labels.join(" -> "))
}

fn with_runtime<T>(f: impl FnOnce(&EngineRuntime) -> Result<T, String>) -> Result<T, String> {
    RUNTIME.with(|cell| {
        let mut borrow = cell.borrow_mut();
        if borrow.is_none() {
            let net = PolicyValueNet::from_f16_bytes(DEFAULT_WEIGHTS)?;
            *borrow = Some(EngineRuntime {
                registry: CardRegistry::new(),
                net,
            });
        }
        f(borrow.as_ref().unwrap())
    })
}

/// Unpacks embedded `f16` weights once to `f32` at Worker init.
#[wasm_bindgen]
pub fn init() -> Result<String, JsValue> {
    init_with_weights(DEFAULT_WEIGHTS)
}

/// Optional entry point to load custom `FTN2` `f16` weight bytes dynamically.
#[wasm_bindgen]
pub fn init_with_weights(bytes: &[u8]) -> Result<String, JsValue> {
    let net = PolicyValueNet::from_f16_bytes(bytes).map_err(|e| JsValue::from_str(&e))?;
    let params = net.param_count();
    let weights_bytes = bytes.len();
    RUNTIME.with(|cell| {
        *cell.borrow_mut() = Some(EngineRuntime {
            registry: CardRegistry::new(),
            net,
        });
    });
    let info = InitInfo {
        ok: true,
        params,
        weights_bytes,
        simd128: cfg!(target_feature = "simd128"),
    };
    serde_json::to_string(&info).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Instant pass (`< 20 ms`): single-pass NN policy top-K + `V_vec` + current deck Flip EV.
#[wasm_bindgen]
pub fn advise_instant(state_json: &str) -> Result<String, JsValue> {
    let t0 = perf_now();
    let input: AdvisorStateInput =
        serde_json::from_str(state_json).map_err(|e| JsValue::from_str(&format!("invalid state JSON: {e}")))?;

    let resp = with_runtime(|rt| {
        let state = build_game_state(&input, &rt.registry)?;
        let cfg = SearchConfig::default();
        let adv = core_advise_instant(&state, &rt.registry, &rt.net, &cfg, 5, input.seed);
        let top_actions: Vec<InstantRecOut> = adv
            .top_actions
            .iter()
            .map(|r| InstantRecOut {
                canonical_action: r.canonical_action,
                policy_prob: r.policy_prob,
                action: format_action(&state, &rt.registry, r.action),
            })
            .collect();
        Ok(InstantResponse {
            active_player: adv.active_player,
            num_players: adv.num_players,
            is_final_market_turn: adv.is_final_market_turn,
            v_vec: adv.v_vec[..adv.num_players as usize].to_vec(),
            hero_win_prob: adv.hero_win_prob,
            flip_ev: FlipEvOut {
                mean_fame: adv.flip_stats.mean_fame,
                std_fame: adv.flip_stats.std_fame,
                p_ge_30: adv.flip_stats.p_ge_30,
            },
            top_actions,
            elapsed_ms: (perf_now() - t0).max(0.0),
        })
    })
    .map_err(|e| JsValue::from_str(&e))?;

    serde_json::to_string(&resp).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Full Expectimax / Final-Flip search pass bounded by `budget_ms` (default 350 ms).
#[wasm_bindgen]
pub fn advise_search(state_json: &str, budget_ms: f64) -> Result<String, JsValue> {
    let t0 = perf_now();
    let budget = if budget_ms.is_finite() && budget_ms > 0.0 {
        budget_ms
    } else {
        350.0
    };
    let deadline = t0 + budget;
    let input: AdvisorStateInput =
        serde_json::from_str(state_json).map_err(|e| JsValue::from_str(&format!("invalid state JSON: {e}")))?;

    let resp = with_runtime(|rt| {
        let state = build_game_state(&input, &rt.registry)?;
        let cfg = SearchConfig::default();
        let stop_fn = || perf_now() >= deadline;
        let stop_ref: Option<&dyn Fn() -> bool> = if cfg!(target_arch = "wasm32") {
            Some(&stop_fn)
        } else {
            None
        };
        let adv = core_advise_search(&state, &rt.registry, &rt.net, &cfg, input.seed, stop_ref);
        let mode_str = match adv.mode {
            SearchMode::FinalMarketExactPmf => "final_market_exact_pmf",
            SearchMode::FinalMarketOpponentRollout => "final_market_opponent_rollout",
            SearchMode::Expectimax1Ply => "expectimax_1ply",
            SearchMode::SingleLegalAction => "single_legal_action",
        };
        let candidates: Vec<SearchCandidateOut> = adv
            .candidates
            .iter()
            .take(5)
            .map(|c| {
                let (actions, summary) = format_sequence(&state, &rt.registry, &c.actions);
                SearchCandidateOut {
                    actions,
                    summary,
                    win_prob: c.win_prob,
                    score: c.score,
                    log_prior: c.log_prior,
                    rollouts: c.rollouts,
                    truncated_at_reveal: c.truncated_at_reveal,
                    flip_ev: c.flip_stats.map(|fs| FlipEvOut {
                        mean_fame: fs.mean_fame,
                        std_fame: fs.std_fame,
                        p_ge_30: fs.p_ge_30,
                    }),
                }
            })
            .collect();

        Ok(SearchResponse {
            mode: mode_str,
            active_player: adv.active_player,
            num_players: adv.num_players,
            is_final_market_turn: adv.is_final_market_turn,
            num_opponents_yet_to_act: adv.num_opponents_yet_to_act,
            v_vec: adv.v_vec[..adv.num_players as usize].to_vec(),
            current_flip_ev: FlipEvOut {
                mean_fame: adv.current_flip_stats.mean_fame,
                std_fame: adv.current_flip_stats.std_fame,
                p_ge_30: adv.current_flip_stats.p_ge_30,
            },
            total_rollouts: adv.total_rollouts,
            nn_evals: adv.nn_evals,
            stopped_early: adv.stopped_early,
            candidates,
            elapsed_ms: (perf_now() - t0).max(0.0),
        })
    })
    .map_err(|e| JsValue::from_str(&e))?;

    serde_json::to_string(&resp).map_err(|e| JsValue::from_str(&e.to_string()))
}

#[derive(Deserialize)]
struct ActionVerifyInput {
    kind: String,
    slot: Option<usize>,
    bga_slot: Option<i8>,
    depth: Option<usize>,
    target_seat: Option<u8>,
    type_arg: Option<u16>,
    discard: Option<bool>,
}

/// Independently verifies that a recommended action sequence is 100% legal in `GameState`.
#[wasm_bindgen]
pub fn verify_actions_legal(state_json: &str, actions_json: &str) -> Result<String, JsValue> {
    let input: AdvisorStateInput =
        serde_json::from_str(state_json).map_err(|e| JsValue::from_str(&format!("invalid state JSON: {e}")))?;
    let actions: Vec<ActionVerifyInput> =
        serde_json::from_str(actions_json).map_err(|e| JsValue::from_str(&format!("invalid actions JSON: {e}")))?;

    let resp = with_runtime(|rt| {
        let mut state = build_game_state(&input, &rt.registry)?;
        let mut checked = 0usize;
        for a in &actions {
            let eng = match a.kind.as_str() {
                "hire" => Action::HireMarketSlot(a.slot.ok_or("missing slot")?),
                "dismiss" => {
                    let sidx = bga_slot_to_idx(a.bga_slot.ok_or("missing bga_slot")?)
                        .ok_or("bad bga_slot")?;
                    let depth = a.depth.ok_or("missing depth")?.saturating_sub(1);
                    Action::DismissGridCard { slot_idx: sidx, depth }
                }
                "pass" => Action::PassMarketTurn,
                "crow_hire" => Action::CrowChoose(Some(a.slot.ok_or("missing slot")?)),
                "target_dismiss" => {
                    let sidx = bga_slot_to_idx(a.bga_slot.ok_or("missing bga_slot")?)
                        .ok_or("bad bga_slot")?;
                    let depth = a.depth.ok_or("missing depth")?.saturating_sub(1);
                    Action::TargetGridCard(Some((sidx, depth)))
                }
                "raccoon_hire" => {
                    let owner = a.target_seat.ok_or("missing target_seat")?;
                    if (owner as usize) >= (state.num_players as usize) {
                        return Err(format!("target_seat {owner} out of range"));
                    }
                    let ta = a.type_arg.ok_or("missing type_arg")?;
                    let cid = CardId::from_type_arg(ta).ok_or("bad type_arg")?;
                    let idx = state.players[owner as usize]
                        .dismissed
                        .as_slice()
                        .iter()
                        .position(|c| c.card == cid)
                        .ok_or("raccoon card not found in dismissed pile")?;
                    Action::RaccoonChoose(Some((owner, idx)))
                }
                "horse_cycle" => Action::HorseDiscardSlot(a.discard.ok_or("missing discard")?),
                "pig_place" => Action::PigPlaceInDeck(a.target_seat),
                "skip" => match state.subphase {
                    SubPhase::CrowHire { .. } => Action::CrowChoose(None),
                    SubPhase::RaccoonHire { .. } => Action::RaccoonChoose(None),
                    _ => Action::TargetGridCard(None),
                },
                other => return Err(format!("unknown action kind: {other}")),
            };
            if let Err(reason) = state.is_action_legal(&rt.registry, eng) {
                return Ok(ValidationResponse {
                    all_legal: false,
                    checked,
                    illegal_reason: Some(format!("{reason:?}")),
                });
            }
            if let Err(reason) = state.apply_action(&rt.registry, eng) {
                return Ok(ValidationResponse {
                    all_legal: false,
                    checked,
                    illegal_reason: Some(format!("{reason:?}")),
                });
            }
            checked += 1;
        }
        Ok(ValidationResponse {
            all_legal: checked > 0,
            checked,
            illegal_reason: None,
        })
    })
    .map_err(|e| JsValue::from_str(&e))?;

    serde_json::to_string(&resp).map_err(|e| JsValue::from_str(&e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_player() -> PlayerInput {
        PlayerInput {
            fame: 10,
            spendable_fame: 10,
            actions_remaining: 2,
            total_actions: 2,
            acted_this_market: false,
            deck: vec![101, 102, 102, 103, 104, 105],
            dismissed: vec![],
            grid: vec![],
        }
    }

    #[test]
    fn build_game_state_rejects_out_of_bounds_alligator_slot() {
        let reg = CardRegistry::new();
        let inp = AdvisorStateInput {
            season: "s1".to_string(),
            round: 2,
            phase: "market".to_string(),
            subphase: "alligator_dismiss".to_string(),
            active_player: 0,
            first_player: 0,
            critics_choice: None,
            final_flip_triggered: false,
            market: vec![None, None, None, None, None],
            toon_deck: vec![],
            players: vec![minimal_player(), minimal_player()],
            horse_slot: None,
            horse_discard_mask: None,
            pig_card_type_arg: None,
            alligator_target_slot: Some(99),
            seed: 42,
        };
        let err = build_game_state(&inp, &reg).unwrap_err();
        assert!(err.contains("alligator_target_slot"));
    }

    #[test]
    fn build_game_state_sets_actions_performed_and_handles_peacock_and_4p() {
        let reg = CardRegistry::new();
        let mut p0 = minimal_player();
        p0.total_actions = 3;
        p0.actions_remaining = 1;
        let inp = AdvisorStateInput {
            season: "s2".to_string(),
            round: 3,
            phase: "market".to_string(),
            subphase: "market_action".to_string(),
            active_player: 0,
            first_player: 2,
            critics_choice: Some(1),
            final_flip_triggered: false,
            market: vec![None, None, None, None, None],
            toon_deck: vec![],
            players: vec![p0, minimal_player(), minimal_player(), minimal_player()],
            horse_slot: None,
            horse_discard_mask: None,
            pig_card_type_arg: None,
            alligator_target_slot: None,
            seed: 99,
        };
        let st = build_game_state(&inp, &reg).expect("valid 4P state");
        assert_eq!(st.players[0].actions_performed, 2);
        assert_eq!(st.num_players, 4);
    }

    #[test]
    fn action_out_cost_serialization() {
        use fliptoons_core::grid::MAIN_SLOT_START;

        let reg = CardRegistry::new();
        let mut st = GameState::new(&reg, Season::Season2, 2, 11, 22);
        st.phase = Phase::Market;
        st.subphase = SubPhase::MarketAction;
        st.active_player = 0;
        st.players[0].grid.stacks[MAIN_SLOT_START].push(GridCard::new(CardId::MOSQUITO, 501));
        st.players[0].dismissed.push(CardInstance::new(CardId::FIREFLY, 502));

        let hire0 = format_action(&st, &reg, Action::HireMarketSlot(0));
        assert_eq!(hire0.cost, Some(3));
        let hire0_json: serde_json::Value = serde_json::to_value(&hire0).unwrap();
        assert_eq!(hire0_json["cost"], 3);

        let hire4 = format_action(&st, &reg, Action::HireMarketSlot(4));
        assert_eq!(hire4.cost, Some(15));
        let hire4_json: serde_json::Value = serde_json::to_value(&hire4).unwrap();
        assert_eq!(hire4_json["cost"], 15);

        let crow = format_action(&st, &reg, Action::CrowChoose(Some(2)));
        assert_eq!(crow.cost, Some(0));
        let crow_json: serde_json::Value = serde_json::to_value(&crow).unwrap();
        assert_eq!(crow_json["cost"], 0);

        let raccoon = format_action(&st, &reg, Action::RaccoonChoose(Some((0, 0))));
        assert_eq!(raccoon.cost, Some(0));
        let raccoon_json: serde_json::Value = serde_json::to_value(&raccoon).unwrap();
        assert_eq!(raccoon_json["cost"], 0);

        let pass = format_action(&st, &reg, Action::PassMarketTurn);
        assert_eq!(pass.cost, None);
        let pass_json: serde_json::Value = serde_json::to_value(&pass).unwrap();
        assert!(pass_json.get("cost").is_none());

        let dismiss = format_action(
            &st,
            &reg,
            Action::DismissGridCard {
                slot_idx: MAIN_SLOT_START,
                depth: 0,
            },
        );
        assert_eq!(dismiss.cost, None);
        let dismiss_json: serde_json::Value = serde_json::to_value(&dismiss).unwrap();
        assert!(dismiss_json.get("cost").is_none());
    }
}
