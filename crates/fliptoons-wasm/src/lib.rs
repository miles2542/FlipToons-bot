use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use fliptoons_core::card::{CardId, CardRegistry, Season};
use fliptoons_core::deck::{CardInstance, DeckBuf};
use fliptoons_core::grid::{bga_slot_to_idx, idx_to_bga_slot, GridCard};
use fliptoons_core::nn::PolicyValueNet;
use fliptoons_core::nn_v4::{NnScratchV4, PolicyValueNetV4, FTN4_MAGIC};
use fliptoons_core::rl_v4::{
    encode_observation_v4_into, encode_observation_v4_with_raccoon_into,
    fill_legal_action_mask_v4, index_to_action_v4_with_raccoon, ObsV4, ACT_HORSE_KEEP_V4,
    ACT_PASS_V4, ACT_RACCOON_PILE_START_V4, NUM_ACTIONS_V4,
};
use fliptoons_core::rng::splitmix64;
use fliptoons_core::search::{
    advise_instant as core_advise_instant, advise_search as core_advise_search,
    is_final_market_turn, InstantActionAdvice, InstantAdvice, SearchAdvice, SearchConfig,
    SearchMode,
};
#[cfg(not(target_arch = "wasm32"))]
use fliptoons_core::search_v3::advise_search_v3_v4;
use fliptoons_core::search_v3::{SearchSessionV3, SearchV3Config};
use fliptoons_core::solver::evaluate_deck_flip_ev;
use fliptoons_core::state::{Action, GameState, Phase, SubPhase, MAX_MARKET_SLOTS, MAX_PLAYERS};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

static DEFAULT_WEIGHTS: &[u8] = include_bytes!("../weights/default.bin");

enum WasmNet {
    V23(PolicyValueNet),
    V4 {
        net: PolicyValueNetV4,
        scratch: RefCell<NnScratchV4>,
        obs_buf: RefCell<ObsV4>,
    },
}

impl WasmNet {
    fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() >= 4 && bytes[..4] == FTN4_MAGIC {
            let net = PolicyValueNetV4::from_bytes(bytes)?;
            let scratch = NnScratchV4::new_for_net(&net, 1);
            Ok(Self::V4 {
                net,
                scratch: RefCell::new(scratch),
                obs_buf: RefCell::new(ObsV4::zeroed()),
            })
        } else {
            let net = PolicyValueNet::from_f16_bytes(bytes)?;
            Ok(Self::V23(net))
        }
    }

    fn param_count(&self) -> usize {
        match self {
            Self::V23(net) => net.param_count(),
            Self::V4 { net, .. } => net.param_count(),
        }
    }
}

struct EngineRuntime {
    registry: CardRegistry,
    net: WasmNet,
}

struct ActiveSearchSession {
    state: GameState,
    session: SearchSessionV3,
    started_at_ms: f64,
    emitted_fast: bool,
    last_emit_worlds: u32,
}

thread_local! {
    static RUNTIME: RefCell<Option<EngineRuntime>> = const { RefCell::new(None) };
    static SESSIONS: RefCell<HashMap<u32, ActiveSearchSession>> = RefCell::new(HashMap::new());
    static NEXT_SESSION_ID: Cell<u32> = const { Cell::new(1) };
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

#[derive(Clone, Serialize)]
struct FlipEvOut {
    mean_fame: f64,
    std_fame: f64,
    p_ge_30: f64,
}

#[derive(Clone, Serialize)]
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

#[derive(Clone, Serialize)]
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

#[derive(Clone, Serialize)]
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
    state.market = [None; MAX_MARKET_SLOTS];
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

    for (slot, maybe_card) in input.market.iter().take(state.market_slot_count()).enumerate() {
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
        "after_market" | "aftermarket" => Phase::AfterMarket,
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
                market_slot: input.horse_slot.unwrap_or(0).min((state.market_slot_count() - 1) as u8),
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
            let price = state.market_price(slot);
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

#[inline]
fn build_owned_deck(state: &GameState, seat: usize) -> DeckBuf {
    let mut d = state.players[seat].deck;
    for stack in &state.players[seat].grid.stacks {
        for gc in stack.as_slice() {
            d.push_bottom(gc.to_instance());
        }
    }
    d.canonicalize();
    d
}

#[inline]
fn rotate_v_vec_to_absolute(
    rel_v: &[f32; MAX_PLAYERS],
    active_player: u8,
    num_players: u8,
) -> [f32; MAX_PLAYERS] {
    let mut abs_v = [0.0f32; MAX_PLAYERS];
    let n = num_players as usize;
    let active = active_player as usize;
    for k in 0..n {
        abs_v[(active + k) % n] = rel_v[k];
    }
    abs_v
}

#[inline]
fn legal_softmax_v4(
    logits: &[f32; NUM_ACTIONS_V4],
    mask: &[bool; NUM_ACTIONS_V4],
) -> [f32; NUM_ACTIONS_V4] {
    let mut max_l = f32::NEG_INFINITY;
    for i in 0..NUM_ACTIONS_V4 {
        if mask[i] && logits[i] > max_l {
            max_l = logits[i];
        }
    }
    let mut probs = [0.0f32; NUM_ACTIONS_V4];
    if !max_l.is_finite() {
        return probs;
    }
    let mut sum = 0.0f32;
    for i in 0..NUM_ACTIONS_V4 {
        if mask[i] {
            let e = (logits[i] - max_l).exp();
            probs[i] = e;
            sum += e;
        }
    }
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for i in 0..NUM_ACTIONS_V4 {
            if mask[i] {
                probs[i] *= inv;
            }
        }
    }
    probs
}

fn advise_instant_v4(
    state: &GameState,
    registry: &CardRegistry,
    net: &PolicyValueNetV4,
    scratch: &mut NnScratchV4,
    obs: &mut ObsV4,
    config: &SearchConfig,
    top_k: usize,
    seed: u64,
) -> InstantAdvice {
    let hero = state.active_player as usize;
    let n = state.num_players;

    encode_observation_v4_into(state, hero, registry, false, obs);
    let (logits, rel_v) = net.forward_with_scratch(obs, scratch);
    let v_vec = rotate_v_vec_to_absolute(&rel_v, state.active_player, n);

    let mut mask = [false; NUM_ACTIONS_V4];
    fill_legal_action_mask_v4(state, None, registry, &mut mask);
    let probs = legal_softmax_v4(&logits, &mask);

    let mut scored: Vec<(usize, f32, f32)> = Vec::new();
    for i in 0..NUM_ACTIONS_V4 {
        if mask[i] {
            scored.push((i, probs[i], logits[i]));
        }
    }
    scored.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| b.2.total_cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    let is_raccoon_hire = matches!(state.subphase, SubPhase::RaccoonHire { .. });
    let mut top_actions = Vec::with_capacity(top_k.min(scored.len()));
    for (act_id, prob, logit) in scored.into_iter().take(top_k.max(1)) {
        let engine_act = if is_raccoon_hire
            && (ACT_RACCOON_PILE_START_V4..ACT_HORSE_KEEP_V4).contains(&act_id)
        {
            let rel_seat = act_id - ACT_RACCOON_PILE_START_V4;
            let abs_pile = ((hero + rel_seat) % (n as usize)) as u8;
            let mut cmask = [false; NUM_ACTIONS_V4];
            fill_legal_action_mask_v4(state, Some(abs_pile), registry, &mut cmask);
            encode_observation_v4_with_raccoon_into(
                state,
                hero,
                Some(abs_pile),
                registry,
                false,
                obs,
            );
            let (clogits, _cv) = net.forward_with_scratch(obs, scratch);
            let mut best_c = ACT_PASS_V4;
            let mut best_cl = f32::NEG_INFINITY;
            for i in 0..NUM_ACTIONS_V4 {
                if cmask[i] && clogits[i] > best_cl {
                    best_cl = clogits[i];
                    best_c = i;
                }
            }
            index_to_action_v4_with_raccoon(state, best_c, hero, Some(abs_pile), registry)
        } else {
            index_to_action_v4_with_raccoon(state, act_id, hero, None, registry)
        };
        if let Some(action) = engine_act {
            top_actions.push(InstantActionAdvice {
                canonical_action: act_id,
                action,
                policy_prob: prob,
                logit,
            });
        }
    }

    let owned_deck = build_owned_deck(state, hero);
    let mut toon_copy = state.toon_deck;
    toon_copy.canonicalize();
    let flip_stats = evaluate_deck_flip_ev(
        registry,
        &owned_deck,
        &state.players[hero].dismissed,
        &state.market,
        Some(&toon_copy),
        config.instant_flip_rollouts,
        splitmix64(seed ^ 0xF11D_E000_0000_0001 ^ (hero as u64)),
    );

    InstantAdvice {
        active_player: state.active_player,
        num_players: n,
        is_final_market_turn: is_final_market_turn(state),
        v_vec,
        hero_win_prob: v_vec[hero],
        flip_stats,
        top_actions,
    }
}

fn with_runtime<T>(f: impl FnOnce(&EngineRuntime) -> Result<T, String>) -> Result<T, String> {
    RUNTIME.with(|cell| {
        let mut borrow = cell.borrow_mut();
        if borrow.is_none() {
            let net = WasmNet::from_bytes(DEFAULT_WEIGHTS)?;
            *borrow = Some(EngineRuntime {
                registry: CardRegistry::new(),
                net,
            });
        }
        f(borrow.as_ref().unwrap())
    })
}

fn init_with_weights_inner(bytes: &[u8]) -> Result<String, String> {
    let net = WasmNet::from_bytes(bytes)?;
    let params = net.param_count();
    let weights_bytes = bytes.len();
    // Clear active search sessions so no stale session mismatches the newly loaded architecture.
    SESSIONS.with(|map| {
        map.borrow_mut().clear();
    });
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
    serde_json::to_string(&info).map_err(|e| e.to_string())
}

/// Unpacks embedded `f16` weights once to `f32` at Worker init.
#[wasm_bindgen]
pub fn init() -> Result<String, JsValue> {
    init_with_weights(DEFAULT_WEIGHTS)
}

/// Optional entry point to load custom `FTN2`/`FTN3`/`FTN4` `f16` weight bytes dynamically.
#[wasm_bindgen]
pub fn init_with_weights(bytes: &[u8]) -> Result<String, JsValue> {
    init_with_weights_inner(bytes).map_err(|e| JsValue::from_str(&e))
}

fn advise_instant_inner(state_json: &str) -> Result<String, String> {
    let t0 = perf_now();
    let input: AdvisorStateInput =
        serde_json::from_str(state_json).map_err(|e| format!("invalid state JSON: {e}"))?;

    let resp = with_runtime(|rt| {
        let state = build_game_state(&input, &rt.registry)?;
        let cfg = SearchConfig::default();
        let adv = match &rt.net {
            WasmNet::V23(net) => core_advise_instant(&state, &rt.registry, net, &cfg, 5, input.seed),
            WasmNet::V4 {
                net,
                scratch,
                obs_buf,
            } => {
                let mut scratch = scratch.borrow_mut();
                let mut obs = obs_buf.borrow_mut();
                advise_instant_v4(
                    &state,
                    &rt.registry,
                    net,
                    &mut scratch,
                    &mut obs,
                    &cfg,
                    5,
                    input.seed,
                )
            }
        };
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
    })?;

    serde_json::to_string(&resp).map_err(|e| e.to_string())
}

/// Instant pass (`< 20 ms`): single-pass NN policy top-K + `V_vec` + current deck Flip EV.
#[wasm_bindgen]
pub fn advise_instant(state_json: &str) -> Result<String, JsValue> {
    advise_instant_inner(state_json).map_err(|e| JsValue::from_str(&e))
}

fn advise_search_inner(state_json: &str, budget_ms: f64) -> Result<String, String> {
    let t0 = perf_now();
    let budget = if budget_ms.is_finite() && budget_ms > 0.0 {
        budget_ms
    } else {
        350.0
    };
    let deadline = t0 + budget;
    let input: AdvisorStateInput =
        serde_json::from_str(state_json).map_err(|e| format!("invalid state JSON: {e}"))?;

    let resp = with_runtime(|rt| {
        let state = build_game_state(&input, &rt.registry)?;
        let adv = match &rt.net {
            WasmNet::V23(net) => {
                let cfg = SearchConfig::default();
                let stop_fn = || perf_now() >= deadline;
                let stop_ref: Option<&dyn Fn() -> bool> = if cfg!(target_arch = "wasm32") {
                    Some(&stop_fn)
                } else {
                    None
                };
                core_advise_search(&state, &rt.registry, net, &cfg, input.seed, stop_ref)
            }
            WasmNet::V4 { net, .. } => {
                let v3_cfg = if budget <= 400.0 {
                    SearchV3Config {
                        fast_budget_ms: budget,
                        max_budget_ms: budget,
                        ..SearchV3Config::fast_only(16)
                    }
                } else {
                    SearchV3Config {
                        fast_budget_ms: 400.0,
                        max_budget_ms: budget,
                        ..SearchV3Config::regime_split_r4_hybrid_max()
                    }
                };
                #[cfg(target_arch = "wasm32")]
                {
                    let mut sess =
                        SearchSessionV3::new_v4(&state, &rt.registry, net, v3_cfg, input.seed);
                    while !sess.is_done() {
                        sess.step_with_budget_v4(&rt.registry, net, perf_now, budget, t0);
                        if perf_now() >= deadline {
                            break;
                        }
                    }
                    sess.snapshot()
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    advise_search_v3_v4(&state, &rt.registry, net, &v3_cfg, input.seed)
                }
            }
        };
        Ok(build_search_response(
            &state,
            &rt.registry,
            &adv,
            (perf_now() - t0).max(0.0),
        ))
    })?;

    serde_json::to_string(&resp).map_err(|e| e.to_string())
}

/// Full Expectimax / Final-Flip search pass bounded by `budget_ms` (default 350 ms).
#[wasm_bindgen]
pub fn advise_search(state_json: &str, budget_ms: f64) -> Result<String, JsValue> {
    advise_search_inner(state_json, budget_ms).map_err(|e| JsValue::from_str(&e))
}

#[derive(Deserialize, Default)]
struct SearchStartConfigInput {
    #[serde(default)]
    preset: Option<String>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    fast_budget_ms: Option<f64>,
    #[serde(default)]
    max_budget_ms: Option<f64>,
    #[serde(default)]
    total_budget_ms: Option<f64>,
    #[serde(default)]
    deep_budget_ms: Option<f64>,
    #[serde(default)]
    fast_worlds: Option<u32>,
    #[serde(default)]
    max_deep_worlds: Option<u32>,
    #[serde(default)]
    m0_crn: Option<f64>,
    #[serde(default)]
    tau_phase: Option<f64>,
    #[serde(default)]
    tau_soft: Option<f64>,
}

#[derive(Serialize)]
struct SearchStepResponse {
    session_id: u32,
    done: bool,
    phase: &'static str,
    progress: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    response: Option<SearchResponse>,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<SearchResponse>,
}

fn build_search_response(
    state: &GameState,
    registry: &CardRegistry,
    adv: &SearchAdvice,
    elapsed_ms: f64,
) -> SearchResponse {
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
            let (actions, summary) = format_sequence(state, registry, &c.actions);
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

    SearchResponse {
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
        elapsed_ms: elapsed_ms.max(0.0),
    }
}

fn preset_v3_config(name: &str) -> Option<SearchV3Config> {
    match name.to_ascii_lowercase().as_str() {
        "regime-r4-hybrid" => Some(SearchV3Config::regime_split_r4_hybrid()),
        "regime-r4-hybrid-max" => Some(SearchV3Config::regime_split_r4_hybrid_max()),
        "regime-r4-hybrid-deep" => Some(SearchV3Config::regime_split_r4_hybrid_deep()),
        "regime-r4-puct-all" => Some(SearchV3Config::regime_split_r4_puct_all()),
        "regime-r4-teacher-max" => Some(SearchV3Config::regime_split_r4_teacher_max()),
        "regime-r4-2r-w64" => Some(SearchV3Config::regime_split_r4_2r_w64()),
        "regime-r4-2r-w96" => Some(SearchV3Config::regime_split_r4_2r_w96()),
        "regime-r4-puct-w64-s48" => Some(SearchV3Config::regime_split_r4_puct_w64_s48()),
        "regime-r4-w48" => Some(SearchV3Config::regime_split_r4_w48()),
        "regime-r4-w64" => Some(SearchV3Config::regime_split_r4_w64()),
        "regime-r3-w48" => Some(SearchV3Config::regime_split_r3_w48()),
        "fast" => Some(SearchV3Config {
            fast_budget_ms: 400.0,
            max_budget_ms: 400.0,
            fast_worlds: 24,
            max_deep_worlds: 0,
            m0_crn: 8.0,
            tau_phase: 0.005,
            ..SearchV3Config::default()
        }),
        "mid" => Some(SearchV3Config {
            fast_budget_ms: 400.0,
            max_budget_ms: 2_500.0,
            fast_worlds: 16,
            max_deep_worlds: 64,
            m0_crn: 8.0,
            tau_phase: 0.005,
            ..SearchV3Config::default()
        }),
        "deep" => Some(SearchV3Config {
            fast_budget_ms: 400.0,
            max_budget_ms: 15_000.0,
            fast_worlds: 24,
            max_deep_worlds: 256,
            m0_crn: 8.0,
            tau_phase: 0.005,
            ..SearchV3Config::default()
        }),
        _ => None,
    }
}

fn parse_v3_config(config_json: &str, is_v4: bool) -> Result<SearchV3Config, String> {
    let trimmed = config_json.trim();
    let inp: SearchStartConfigInput = if trimmed.is_empty() {
        SearchStartConfigInput::default()
    } else {
        serde_json::from_str(trimmed).map_err(|e| format!("invalid config JSON: {e}"))?
    };

    let mut cfg = if let Some(preset_name) = inp.preset.as_deref() {
        preset_v3_config(preset_name).unwrap_or_default()
    } else if is_v4 && inp.mode.as_deref().map_or(true, |m| m.eq_ignore_ascii_case("deep")) {
        SearchV3Config::regime_split_r4_hybrid_max()
    } else {
        inp.mode
            .as_deref()
            .and_then(preset_v3_config)
            .unwrap_or_default()
    };

    if let Some(fb) = inp.fast_budget_ms {
        if fb.is_finite() && fb > 0.0 {
            cfg.fast_budget_ms = fb;
        }
    }
    if let Some(mb) = inp.max_budget_ms.or(inp.total_budget_ms) {
        if mb.is_finite() {
            cfg.max_budget_ms = mb.max(0.0);
        }
    } else if let Some(db) = inp.deep_budget_ms {
        if db.is_finite() {
            if db <= 0.0 {
                cfg.max_budget_ms = cfg.fast_budget_ms;
                cfg.max_deep_worlds = 0;
                cfg.regime_split = false;
            } else {
                cfg.max_budget_ms = cfg.fast_budget_ms.max(db);
            }
        }
    }
    if let Some(mode) = inp.mode.as_deref() {
        if mode.eq_ignore_ascii_case("instant")
            || (mode.eq_ignore_ascii_case("fast") && inp.preset.is_none())
        {
            cfg.max_budget_ms = cfg.fast_budget_ms;
            cfg.max_deep_worlds = 0;
            cfg.regime_split = false;
        }
    }
    if let Some(fw) = inp.fast_worlds {
        let fw = fw.max(1);
        cfg.fast_worlds = fw;
        if cfg.regime_split {
            cfg.regime1_worlds = fw;
        }
    }
    if let Some(mdw) = inp.max_deep_worlds {
        cfg.max_deep_worlds = mdw;
        if cfg.regime_split {
            cfg.regime2_2p_worlds = cfg.regime2_2p_worlds.min(mdw);
            cfg.regime2_mp_puct_worlds = cfg.regime2_mp_puct_worlds.min(mdw);
            cfg.final_opp_worlds = cfg.final_opp_worlds.min(mdw);
        }
    }
    if let Some(m0) = inp.m0_crn {
        if m0.is_finite() && m0 >= 0.0 {
            cfg.m0_crn = m0;
        }
    }
    if let Some(tp) = inp.tau_phase {
        if tp.is_finite() && tp >= 0.0 {
            cfg.tau_phase = tp;
        }
    }
    if let Some(ts) = inp.tau_soft {
        if ts.is_finite() && ts > 0.0 {
            cfg.tau_soft = ts;
        }
    }
    Ok(cfg)
}

fn search_start_inner(state_json: &str, config_json: &str) -> Result<u32, String> {
    let input: AdvisorStateInput =
        serde_json::from_str(state_json).map_err(|e| format!("invalid state JSON: {e}"))?;
    let (state, session) = with_runtime(|rt| {
        let is_v4 = matches!(&rt.net, WasmNet::V4 { .. });
        let cfg = parse_v3_config(config_json, is_v4)?;
        let state = build_game_state(&input, &rt.registry)?;
        let session = match &rt.net {
            WasmNet::V23(net) => SearchSessionV3::new(&state, &rt.registry, net, cfg, input.seed),
            WasmNet::V4 { net, .. } => {
                SearchSessionV3::new_v4(&state, &rt.registry, net, cfg, input.seed)
            }
        };
        Ok((state, session))
    })?;

    let session_id = NEXT_SESSION_ID.with(|cell| {
        let id = cell.get();
        cell.set(id.wrapping_add(1).max(1));
        id
    });

    let active = ActiveSearchSession {
        state,
        session,
        started_at_ms: perf_now(),
        emitted_fast: false,
        last_emit_worlds: 0,
    };

    SESSIONS.with(|map| {
        map.borrow_mut().insert(session_id, active);
    });

    Ok(session_id)
}

fn search_step_inner(session_id: u32, slice_ms: f64) -> Result<String, String> {
    let step_resp = with_runtime(|rt| {
        SESSIONS.with(|map| {
            let mut borrow = map.borrow_mut();
            let active = borrow
                .get_mut(&session_id)
                .ok_or_else(|| format!("unknown search session_id {session_id}"))?;

            let out = match &rt.net {
                WasmNet::V23(net) => active.session.step_with_budget(
                    &rt.registry,
                    net,
                    perf_now,
                    slice_ms,
                    active.started_at_ms,
                ),
                WasmNet::V4 { net, .. } => active.session.step_with_budget_v4(
                    &rt.registry,
                    net,
                    perf_now,
                    slice_ms,
                    active.started_at_ms,
                ),
            };

            let should_emit = out.done
                || (out.fast_just_finished && !active.emitted_fast)
                || (out.deep_worlds >= active.last_emit_worlds + 2);

            let response = if should_emit {
                if out.fast_just_finished || active.session.fast_complete() {
                    active.emitted_fast = true;
                }
                active.last_emit_worlds = out.deep_worlds;
                let adv = active.session.snapshot();
                let elapsed = (perf_now() - active.started_at_ms).max(0.0);
                Some(build_search_response(&active.state, &rt.registry, &adv, elapsed))
            } else {
                None
            };

            let done = out.done;
            let resp = SearchStepResponse {
                session_id,
                done,
                phase: out.phase.as_str(),
                progress: out.progress,
                data: response.clone(),
                response,
            };

            if done {
                borrow.remove(&session_id);
            }

            Ok(resp)
        })
    })?;

    serde_json::to_string(&step_resp).map_err(|e| e.to_string())
}

fn search_cancel_inner(session_id: u32) {
    SESSIONS.with(|map| {
        map.borrow_mut().remove(&session_id);
    });
}

/// Starts a chunked Pillar 1 v3 anytime search session and returns a monotonic `session_id`.
#[wasm_bindgen]
pub fn search_start(state_json: &str, config_json: &str) -> Result<u32, JsValue> {
    search_start_inner(state_json, config_json).map_err(|e| JsValue::from_str(&e))
}

/// Advances an active search session for up to `slice_ms`, emitting snapshots at Fast/Deep boundaries.
#[wasm_bindgen]
pub fn search_step(session_id: u32, slice_ms: f64) -> Result<String, JsValue> {
    search_step_inner(session_id, slice_ms).map_err(|e| JsValue::from_str(&e))
}

/// Immediately cancels and frees an active search session (no-op if unknown).
#[wasm_bindgen]
pub fn search_cancel(session_id: u32) {
    search_cancel_inner(session_id);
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

fn verify_actions_legal_inner(state_json: &str, actions_json: &str) -> Result<String, String> {
    let input: AdvisorStateInput =
        serde_json::from_str(state_json).map_err(|e| format!("invalid state JSON: {e}"))?;
    let actions: Vec<ActionVerifyInput> =
        serde_json::from_str(actions_json).map_err(|e| format!("invalid actions JSON: {e}"))?;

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
    })?;

    serde_json::to_string(&resp).map_err(|e| e.to_string())
}

/// Independently verifies that a recommended action sequence is 100% legal in `GameState`.
#[wasm_bindgen]
pub fn verify_actions_legal(state_json: &str, actions_json: &str) -> Result<String, JsValue> {
    verify_actions_legal_inner(state_json, actions_json).map_err(|e| JsValue::from_str(&e))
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

    fn sample_state_json() -> String {
        serde_json::json!({
            "season": "s2",
            "round": 2,
            "phase": "market",
            "subphase": "market_action",
            "active_player": 0,
            "first_player": 0,
            "critics_choice": null,
            "final_flip_triggered": false,
            "market": [
                {"type_arg": 114, "id": 10},
                {"type_arg": 115, "id": 11},
                {"type_arg": 116, "id": 12},
                {"type_arg": 117, "id": 13},
                {"type_arg": 118, "id": 14}
            ],
            "toon_deck": [119, 120, 121, 122, 123, 124, 125, 126],
            "players": [
                {
                    "fame": 12,
                    "spendable_fame": 12,
                    "actions_remaining": 2,
                    "total_actions": 2,
                    "acted_this_market": false,
                    "deck": [101, 102, 102, 103, 104, 105],
                    "dismissed": [],
                    "grid": [
                        {"bga_slot": 0, "depth": 1, "type_arg": 101, "id": 201},
                        {"bga_slot": 1, "depth": 1, "type_arg": 102, "id": 202},
                        {"bga_slot": 2, "depth": 1, "type_arg": 102, "id": 203},
                        {"bga_slot": 3, "depth": 1, "type_arg": 103, "id": 204},
                        {"bga_slot": 4, "depth": 1, "type_arg": 104, "id": 205},
                        {"bga_slot": 5, "depth": 1, "type_arg": 105, "id": 206}
                    ]
                },
                {
                    "fame": 10,
                    "spendable_fame": 10,
                    "actions_remaining": 2,
                    "total_actions": 2,
                    "acted_this_market": false,
                    "deck": [101, 102, 102, 103, 104, 105],
                    "dismissed": [],
                    "grid": []
                }
            ],
            "seed": 42
        })
        .to_string()
    }

    #[test]
    fn chunked_search_session_runs_fast_to_deep_and_cleans_up() {
        let state_json = sample_state_json();
        let cfg_json = r#"{"mode":"deep","fast_budget_ms":500,"max_budget_ms":15000,"fast_worlds":4,"max_deep_worlds":4}"#;
        let sid = search_start_inner(&state_json, cfg_json).expect("search_start");
        assert!(sid >= 1);

        let mut saw_fast_resp = false;
        let mut saw_done = false;
        let mut prev_prog = 0.0f64;

        for _ in 0..32 {
            let raw = search_step_inner(sid, 40.0).expect("search_step");
            let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
            assert_eq!(v["session_id"].as_u64().unwrap() as u32, sid);
            let prog = v["progress"].as_f64().unwrap();
            assert!(prog >= prev_prog - 1e-12 && prog <= 1.0);
            prev_prog = prog;

            if v["phase"] == "fast" && v.get("response").is_some() {
                saw_fast_resp = true;
                assert!(!v["response"]["candidates"].as_array().unwrap().is_empty());
                assert!(v.get("data").is_some());
            }
            if v["done"].as_bool().unwrap() {
                saw_done = true;
                assert!(v.get("response").is_some());
                assert!(!v["response"]["candidates"].as_array().unwrap().is_empty());
                break;
            }
        }
        assert!(saw_fast_resp, "expected fast pass response snapshot");
        assert!(saw_done, "expected session to finish");
        // Auto-cleaned up after done:
        assert!(search_step_inner(sid, 40.0).is_err());
    }

    #[test]
    fn chunked_search_cancel_drops_session_and_instant_mode_stops_after_fast() {
        let state_json = sample_state_json();
        let sid1 = search_start_inner(&state_json, r#"{"mode":"deep","fast_worlds":8,"max_deep_worlds":16}"#).unwrap();
        search_cancel_inner(sid1);
        search_cancel_inner(999_999); // unknown id is a no-op
        assert!(search_step_inner(sid1, 40.0).is_err());

        let sid2 = search_start_inner(&state_json, r#"{"mode":"instant","fast_worlds":4}"#).unwrap();
        let raw = search_step_inner(sid2, 40.0).unwrap();
        let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(v["phase"], "fast");
        assert_eq!(v["done"], true);
        assert!(v.get("response").is_some());
    }

    struct ResetRuntimeGuard;

    impl Drop for ResetRuntimeGuard {
        fn drop(&mut self) {
            SESSIONS.with(|map| map.borrow_mut().clear());
            RUNTIME.with(|cell| *cell.borrow_mut() = None);
        }
    }

    fn season_state_json(season: &str, round: u32) -> String {
        match season {
            "s1" => serde_json::json!({
                "season": "s1",
                "round": round,
                "phase": "market",
                "subphase": "market_action",
                "active_player": 0,
                "first_player": 0,
                "critics_choice": null,
                "final_flip_triggered": false,
                "market": [
                    {"type_arg": 6, "id": 10},
                    {"type_arg": 7, "id": 11},
                    {"type_arg": 8, "id": 12},
                    {"type_arg": 9, "id": 13},
                    {"type_arg": 10, "id": 14}
                ],
                "toon_deck": [11, 12, 13, 14, 15, 16, 17, 18],
                "players": [
                    {
                        "fame": 15,
                        "spendable_fame": 15,
                        "actions_remaining": 2,
                        "total_actions": 2,
                        "acted_this_market": false,
                        "deck": [1, 1, 2, 3, 4, 5],
                        "dismissed": [],
                        "grid": [
                            {"bga_slot": 0, "depth": 1, "type_arg": 1, "id": 201},
                            {"bga_slot": 1, "depth": 1, "type_arg": 1, "id": 202},
                            {"bga_slot": 2, "depth": 1, "type_arg": 2, "id": 203},
                            {"bga_slot": 3, "depth": 1, "type_arg": 3, "id": 204},
                            {"bga_slot": 4, "depth": 1, "type_arg": 4, "id": 205},
                            {"bga_slot": 5, "depth": 1, "type_arg": 5, "id": 206}
                        ]
                    },
                    {
                        "fame": 12,
                        "spendable_fame": 12,
                        "actions_remaining": 2,
                        "total_actions": 2,
                        "acted_this_market": false,
                        "deck": [1, 1, 2, 3, 4, 5],
                        "dismissed": [],
                        "grid": []
                    }
                ],
                "seed": 101
            })
            .to_string(),
            "combined" => serde_json::json!({
                "season": "combined",
                "round": round,
                "phase": "market",
                "subphase": "market_action",
                "active_player": 0,
                "first_player": 0,
                "critics_choice": null,
                "final_flip_triggered": false,
                "market": [
                    {"type_arg": 6, "id": 10},
                    {"type_arg": 114, "id": 11},
                    {"type_arg": 8, "id": 12},
                    {"type_arg": 116, "id": 13},
                    {"type_arg": 10, "id": 14},
                    {"type_arg": 118, "id": 15},
                    {"type_arg": 12, "id": 16}
                ],
                "toon_deck": [13, 14, 119, 120, 15, 16, 121, 122],
                "players": [
                    {
                        "fame": 22,
                        "spendable_fame": 22,
                        "actions_remaining": 2,
                        "total_actions": 2,
                        "acted_this_market": false,
                        "deck": [101, 102, 102, 103, 104, 105],
                        "dismissed": [],
                        "grid": [
                            {"bga_slot": 0, "depth": 1, "type_arg": 101, "id": 201},
                            {"bga_slot": 1, "depth": 1, "type_arg": 102, "id": 202},
                            {"bga_slot": 2, "depth": 1, "type_arg": 102, "id": 203},
                            {"bga_slot": 3, "depth": 1, "type_arg": 103, "id": 204},
                            {"bga_slot": 4, "depth": 1, "type_arg": 104, "id": 205},
                            {"bga_slot": 5, "depth": 1, "type_arg": 105, "id": 206}
                        ]
                    },
                    {
                        "fame": 14,
                        "spendable_fame": 14,
                        "actions_remaining": 2,
                        "total_actions": 2,
                        "acted_this_market": false,
                        "deck": [101, 102, 102, 103, 104, 105],
                        "dismissed": [],
                        "grid": []
                    }
                ],
                "seed": 303
            })
            .to_string(),
            _ => sample_state_json(),
        }
    }

    #[test]
    fn ftn4_loads_base_and_large_weights_via_magic() {
        use fliptoons_core::nn_v4::{Ftn4Config, FTN4_ARCH_STANDARD, FTN4_EXPECTED_PARAMS_V0};

        let _guard = ResetRuntimeGuard;

        let base_net =
            PolicyValueNetV4::new_deterministic_with_config(7, FTN4_ARCH_STANDARD, Ftn4Config::base())
                .expect("base FTN4");
        let base_bytes = base_net.to_bytes();
        assert_eq!(&base_bytes[..4], &FTN4_MAGIC);

        let raw_base = init_with_weights_inner(&base_bytes).expect("load FTN4 base");
        let info_base: serde_json::Value = serde_json::from_str(&raw_base).unwrap();
        assert_eq!(info_base["ok"], true);
        assert_eq!(info_base["params"].as_u64().unwrap() as usize, FTN4_EXPECTED_PARAMS_V0);
        assert_eq!(info_base["weights_bytes"].as_u64().unwrap() as usize, base_bytes.len());
        with_runtime(|rt| {
            assert!(matches!(rt.net, WasmNet::V4 { .. }));
            Ok(())
        })
        .unwrap();

        let large_net =
            PolicyValueNetV4::new_deterministic_with_config(11, FTN4_ARCH_STANDARD, Ftn4Config::large())
                .expect("large FTN4");
        let large_params = large_net.param_count();
        assert!(large_params > 2_500_000, "expected ~2.64M params, got {large_params}");
        let large_bytes = large_net.to_bytes();
        assert_eq!(&large_bytes[..4], &FTN4_MAGIC);

        let raw_large = init_with_weights_inner(&large_bytes).expect("load FTN4 large");
        let info_large: serde_json::Value = serde_json::from_str(&raw_large).unwrap();
        assert_eq!(info_large["ok"], true);
        assert_eq!(info_large["params"].as_u64().unwrap() as usize, large_params);
        assert_eq!(info_large["weights_bytes"].as_u64().unwrap() as usize, large_bytes.len());
        with_runtime(|rt| {
            assert!(matches!(rt.net, WasmNet::V4 { .. }));
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn ftn4_advise_instant_and_chunked_search_across_s1_s2_combined_7slot() {
        use fliptoons_core::nn_v4::{Ftn4Config, FTN4_ARCH_STANDARD};

        let _guard = ResetRuntimeGuard;

        let base_net =
            PolicyValueNetV4::new_deterministic_with_config(42, FTN4_ARCH_STANDARD, Ftn4Config::base())
                .expect("base FTN4");
        let base_bytes = base_net.to_bytes();
        init_with_weights_inner(&base_bytes).expect("init FTN4 base");

        let cfg_json = r#"{"preset":"regime-r4-w48","fast_worlds":2,"max_deep_worlds":2}"#;

        for season in ["s1", "s2", "combined"] {
            let state_json = season_state_json(season, 4);

            // 1) advise_instant
            let raw_inst = advise_instant_inner(&state_json).expect("advise_instant V4");
            let inst: serde_json::Value = serde_json::from_str(&raw_inst).unwrap();
            assert_eq!(inst["num_players"], 2);
            assert_eq!(inst["v_vec"].as_array().unwrap().len(), 2);
            let top = inst["top_actions"].as_array().unwrap();
            assert!(!top.is_empty(), "expected legal top_actions for {season}");
            let prob_sum: f64 = top.iter().map(|a| a["policy_prob"].as_f64().unwrap()).sum();
            assert!(prob_sum > 0.0 && prob_sum <= 1.001, "invalid prob_sum {prob_sum} for {season}");

            for rec in top {
                let act_arr = serde_json::to_string(&vec![&rec["action"]]).unwrap();
                let raw_val = verify_actions_legal_inner(&state_json, &act_arr).unwrap();
                let val: serde_json::Value = serde_json::from_str(&raw_val).unwrap();
                assert_eq!(
                    val["all_legal"], true,
                    "illegal instant action for {season}: {rec} -> {val}"
                );
            }

            // 2) chunked search_start -> search_step -> done
            let sid = search_start_inner(&state_json, cfg_json).expect("search_start V4");
            let mut final_resp: Option<serde_json::Value> = None;
            for _ in 0..64 {
                let raw_step = search_step_inner(sid, 40.0).expect("search_step V4");
                let step: serde_json::Value = serde_json::from_str(&raw_step).unwrap();
                if step["done"].as_bool().unwrap() {
                    final_resp = step.get("response").cloned();
                    break;
                }
            }
            let resp = final_resp.unwrap_or_else(|| panic!("V4 search did not finish for {season}"));
            let cands = resp["candidates"].as_array().unwrap();
            assert!(!cands.is_empty(), "expected search candidates for {season}");

            let best_actions = serde_json::to_string(&cands[0]["actions"]).unwrap();
            let raw_val = verify_actions_legal_inner(&state_json, &best_actions).unwrap();
            let val: serde_json::Value = serde_json::from_str(&raw_val).unwrap();
            assert_eq!(
                val["all_legal"], true,
                "illegal search candidate for {season}: {} -> {val}",
                cands[0]
            );
        }

        // Verify 7th market slot (index 6) formatting in Combined season.
        let reg = CardRegistry::new();
        let comb_inp: AdvisorStateInput =
            serde_json::from_str(&season_state_json("combined", 4)).unwrap();
        let comb_state = build_game_state(&comb_inp, &reg).unwrap();
        assert_eq!(comb_state.market_slot_count(), 7);
        let hire6 = format_action(&comb_state, &reg, Action::HireMarketSlot(6));
        assert_eq!(hire6.slot, Some(6));
        assert_eq!(hire6.cost, Some(comb_state.market_price(6) as u8));

        // Verify 2-step RaccoonPile -> RaccoonCard resolution in advise_instant_v4.
        let raccoon_state = serde_json::json!({
            "season": "s2",
            "round": 3,
            "phase": "market",
            "subphase": "raccoon_hire",
            "active_player": 0,
            "first_player": 0,
            "market": [
                {"type_arg": 114, "id": 10},
                {"type_arg": 115, "id": 11},
                {"type_arg": 116, "id": 12},
                {"type_arg": 117, "id": 13},
                {"type_arg": 118, "id": 14}
            ],
            "toon_deck": [119, 120, 121],
            "players": [
                {
                    "fame": 10,
                    "spendable_fame": 10,
                    "actions_remaining": 1,
                    "total_actions": 2,
                    "deck": [101, 102, 103, 104, 105],
                    "dismissed": [{"type_arg": 101, "id": 301}, {"type_arg": 114, "id": 302}],
                    "grid": []
                },
                {
                    "fame": 10,
                    "spendable_fame": 10,
                    "actions_remaining": 2,
                    "total_actions": 2,
                    "deck": [101, 102, 103, 104, 105],
                    "dismissed": [{"type_arg": 115, "id": 303}],
                    "grid": []
                }
            ],
            "seed": 77
        })
        .to_string();
        let raw_rac = advise_instant_inner(&raccoon_state).expect("advise_instant V4 raccoon");
        let rac: serde_json::Value = serde_json::from_str(&raw_rac).unwrap();
        let rac_top = rac["top_actions"].as_array().unwrap();
        assert!(!rac_top.is_empty());
        for rec in rac_top {
            let act_arr = serde_json::to_string(&vec![&rec["action"]]).unwrap();
            let raw_val = verify_actions_legal_inner(&raccoon_state, &act_arr).unwrap();
            let val: serde_json::Value = serde_json::from_str(&raw_val).unwrap();
            assert_eq!(val["all_legal"], true, "illegal raccoon action: {rec} -> {val}");
        }
    }

    #[test]
    fn ftn4_presets_and_large_model_combined_search() {
        use fliptoons_core::nn_v4::{Ftn4Config, FTN4_ARCH_STANDARD};

        let _guard = ResetRuntimeGuard;

        // Verify all required presets parse with expected semantics.
        let r4_48 = parse_v3_config(r#"{"preset":"regime-r4-w48"}"#, true).unwrap();
        assert!(r4_48.regime_split && r4_48.deep_min_round == 4 && r4_48.regime2_2p_worlds == 48);

        let r4_64 = parse_v3_config(r#"{"preset":"regime-r4-w64"}"#, true).unwrap();
        assert!(r4_64.regime_split && r4_64.deep_min_round == 4 && r4_64.regime2_2p_worlds == 64);

        let r3_48 = parse_v3_config(r#"{"preset":"regime-r3-w48"}"#, true).unwrap();
        assert!(r3_48.regime_split && r3_48.deep_min_round == 3 && r3_48.regime2_2p_worlds == 48);

        let hybrid = parse_v3_config(r#"{"preset":"regime-r4-hybrid"}"#, true).unwrap();
        assert!(
            hybrid.regime_split
                && hybrid.regime2_2p_worlds == 64
                && hybrid.regime2_3p_use_puct
                && !hybrid.regime2_4p_use_puct
                && hybrid.regime2_mp_puct_worlds == 48
                && hybrid.regime2_mp_puct_sims == 48
        );

        let hybrid_max = parse_v3_config(r#"{"preset":"regime-r4-hybrid-max"}"#, true).unwrap();
        assert!(
            hybrid_max.regime_split
                && hybrid_max.regime2_2p_worlds == 96
                && hybrid_max.regime2_3p_use_puct
                && hybrid_max.regime2_4p_use_puct
                && hybrid_max.regime2_4p_puct_worlds == 48
                && hybrid_max.regime2_4p_puct_sims == 16
                && hybrid_max.regime2_mp_puct_worlds == 64
                && hybrid_max.regime2_mp_puct_sims == 48
        );

        let mid = parse_v3_config(r#"{"mode":"mid"}"#, false).unwrap();
        assert!(!mid.regime_split && mid.max_deep_worlds == 64 && mid.max_budget_ms == 2_500.0);

        let deep_v23 = parse_v3_config(r#"{"mode":"deep"}"#, false).unwrap();
        assert!(!deep_v23.regime_split && deep_v23.max_deep_worlds == 256 && deep_v23.max_budget_ms == 15_000.0);

        let deep_v4 = parse_v3_config(r#"{"mode":"deep","fast_budget_ms":350,"max_budget_ms":14000}"#, true).unwrap();
        assert!(
            deep_v4.regime_split
                && deep_v4.regime2_3p_use_puct
                && deep_v4.regime2_4p_use_puct
                && deep_v4.fast_budget_ms == 350.0
                && deep_v4.max_budget_ms == 14_000.0
        );

        let fast = parse_v3_config(r#"{"mode":"fast"}"#, true).unwrap();
        assert!(!fast.regime_split && fast.max_deep_worlds == 0 && fast.max_budget_ms == fast.fast_budget_ms);

        // Verify FTN4 large model runs advise_instant and advise_search on Combined 7-slot market.
        let large_net =
            PolicyValueNetV4::new_deterministic_with_config(99, FTN4_ARCH_STANDARD, Ftn4Config::large())
                .expect("large FTN4");
        let large_bytes = large_net.to_bytes();
        init_with_weights_inner(&large_bytes).expect("init FTN4 large");

        let state_json = season_state_json("combined", 2);
        let raw_inst = advise_instant_inner(&state_json).expect("advise_instant V4 large");
        let inst: serde_json::Value = serde_json::from_str(&raw_inst).unwrap();
        assert!(!inst["top_actions"].as_array().unwrap().is_empty());

        let raw_search = advise_search_inner(&state_json, 350.0).expect("advise_search V4 large");
        let search: serde_json::Value = serde_json::from_str(&raw_search).unwrap();
        let cands = search["candidates"].as_array().unwrap();
        assert!(!cands.is_empty());
        let best_actions = serde_json::to_string(&cands[0]["actions"]).unwrap();
        let raw_val = verify_actions_legal_inner(&state_json, &best_actions).unwrap();
        let val: serde_json::Value = serde_json::from_str(&raw_val).unwrap();
        assert_eq!(val["all_legal"], true, "illegal large-model search candidate: {val}");
    }
}
