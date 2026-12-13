use std::collections::{HashSet, VecDeque};
use std::fs;
use std::sync::Arc;
use std::time::Instant;

use fliptoons_core::bot::{Bot, McEvBot, McEvBotConfig, NnBot, NnBotConfig};
use fliptoons_core::card::{AfterMarketKind, CardId, CardRegistry, Season, NUM_CARDS};
use fliptoons_core::deck::{DeckBuf, DismissedPile};
use fliptoons_core::eval::{elo_delta, play_game, wilson_ci_95};
use fliptoons_core::grid::{is_lower_row, MAIN_SLOT_START, NUM_GRID_SLOTS};
use fliptoons_core::nn::PolicyValueNet;
use fliptoons_core::rl::{
    advance_phases_capturing_afterstate, decode_canonical_action, encode_afterstate_observation,
    encode_observation_with_raccoon, fill_action_mask_with_raccoon, rl_subphase_of, RlState,
    RlSubphase, ACT_PASS, ACT_RACCOON_PILE_START, F_GLOBAL, F_SEAT, NUM_ACTIONS,
};
use fliptoons_core::rng::{splitmix64, SplitRng, Xoshiro256PlusPlus};
use fliptoons_core::state::{
    Action, GameConfig, GameState, Phase, StarterMode, SubPhase, MAX_MARKET_SLOTS, MAX_PLAYERS,
};

const MAX_NN_BATCH: usize = 64;
const PART1_TARGET_STATES: usize = 5_000;
const PART1_MAX_BUNDLES: usize = 512;
const PART2_MAX_BUNDLES: usize = 48;

#[derive(Clone)]
struct TurnBundle {
    actions: Vec<Action>,
    post_state: GameState,
    stopped_at_reveal: bool,
}

#[inline]
fn fnv_mix(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(0x0000_0100_0000_01B3)
}

fn deck_multiset_counts(deck: &DeckBuf) -> [u8; NUM_CARDS] {
    let mut counts = [0u8; NUM_CARDS];
    for i in 0..deck.len() {
        if let Some(ci) = deck.get(i) {
            if ci.card.is_valid() {
                counts[ci.card.index()] += 1;
            }
        }
    }
    counts
}

fn dismissed_multiset_counts(dismissed: &DismissedPile) -> [u8; NUM_CARDS] {
    let mut counts = [0u8; NUM_CARDS];
    for ci in dismissed.as_slice() {
        if ci.card.is_valid() {
            counts[ci.card.index()] += 1;
        }
    }
    counts
}

fn hash_counts(mut h: u64, counts: &[u8; NUM_CARDS]) -> u64 {
    for (idx, &c) in counts.iter().enumerate() {
        if c != 0 {
            h = fnv_mix(h, ((idx as u64) << 8) | (c as u64));
        }
    }
    h
}

fn pre_pass_turn_hash(state: &GameState, hero: usize) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for seat in 0..state.num_players as usize {
        h = fnv_mix(h, 0x100 + seat as u64);
        h = hash_counts(h, &deck_multiset_counts(&state.players[seat].deck));
        h = fnv_mix(h, 0x200 + seat as u64);
        h = hash_counts(h, &dismissed_multiset_counts(&state.players[seat].dismissed));
    }
    let p = &state.players[hero];
    for (s_idx, stack) in p.grid.stacks.iter().enumerate() {
        for (d_idx, gc) in stack.as_slice().iter().enumerate() {
            let v = ((s_idx as u64) << 16)
                | ((d_idx as u64) << 12)
                | ((gc.face_down as u64) << 8)
                | (gc.card.0 as u64);
            h = fnv_mix(h, v);
        }
    }
    for (slot, m) in state.active_market().iter().enumerate() {
        let cid = m.map(|c| c.card.0 as u64).unwrap_or(255);
        h = fnv_mix(h, 0x300 | ((slot as u64) << 8) | cid);
    }
    h
}

fn intermediate_state_hash(state: &GameState, hero: usize) -> u64 {
    let mut h = pre_pass_turn_hash(state, hero);
    let sub_tag: u64 = match state.subphase {
        SubPhase::None => 0,
        SubPhase::MarketAction => 1,
        SubPhase::CrowHire {
            seat,
            during_after_flip,
        } => 2 | ((seat as u64) << 8) | ((during_after_flip as u64) << 16),
        SubPhase::PantherDismiss { seat } => 3 | ((seat as u64) << 8),
        SubPhase::RaccoonHire { seat } => 4 | ((seat as u64) << 8),
        SubPhase::ButterflyDismiss { seat } => 5 | ((seat as u64) << 8),
        SubPhase::SkunkDismiss { seat } => 6 | ((seat as u64) << 8),
        SubPhase::HorseMarketCycle { seat, market_slot } => {
            7 | ((seat as u64) << 8)
                | ((market_slot as u64) << 16)
                | ((state.horse_discard_mask as u64) << 24)
        }
        SubPhase::PigPlacement { seat, card } => {
            8 | ((seat as u64) << 8) | ((card.card.0 as u64) << 16)
        }
        SubPhase::AlligatorDismiss { seat, target_slot } => {
            9 | ((seat as u64) << 8) | ((target_slot as u64) << 16)
        }
    };
    let p = &state.players[hero];
    h = fnv_mix(h, sub_tag);
    h = fnv_mix(h, p.actions_remaining as u64);
    h = fnv_mix(h, p.spendable_fame as u16 as u64);
    h
}

#[inline]
fn action_tag(action: Action) -> u64 {
    match action {
        Action::HireMarketSlot(s) => 0x0100 | (s as u64),
        Action::DismissGridCard { slot_idx, depth } => {
            0x0200 | ((slot_idx as u64) << 4) | (depth as u64)
        }
        Action::PassMarketTurn => 0x0300,
        Action::UndoLast => 0x0400,
        Action::CrowChoose(opt) => 0x0500 | opt.map(|s| s as u64 + 1).unwrap_or(0),
        Action::TargetGridCard(opt) => {
            0x0600
                | opt
                    .map(|(s, d)| ((s as u64 + 1) << 4) | (d as u64))
                    .unwrap_or(0)
        }
        Action::RaccoonChoose(opt) => {
            0x0700
                | opt
                    .map(|(o, i)| ((o as u64 + 1) << 8) | (i as u64))
                    .unwrap_or(0)
        }
        Action::HorseDiscardSlot(b) => 0x0800 | (b as u64),
        Action::PigPlaceInDeck(opt) => 0x0900 | opt.map(|s| s as u64 + 1).unwrap_or(0),
    }
}

#[inline]
fn auto_dismiss_priority(registry: &CardRegistry, card: CardId, slot_idx: usize) -> u8 {
    match registry.get(card).after_market {
        AfterMarketKind::DismissSelfIfLowerRow => {
            if is_lower_row(slot_idx) {
                1
            } else {
                0
            }
        }
        AfterMarketKind::DismissSelfIfFirstOrLastSlot => {
            if slot_idx == MAIN_SLOT_START || slot_idx == NUM_GRID_SLOTS - 1 {
                1
            } else {
                0
            }
        }
        _ => 0,
    }
}

/// Deduplicates grid targets by `CardId` (keeping min-cost non-auto-dismissing copy) and
/// Raccoon targets by `(owner_seat, CardId)`, working across all 60 Combined S1+S2 cards.
fn deduplicated_legal_actions(state: &GameState, registry: &CardRegistry) -> Vec<Action> {
    let hero = state.active_player as usize;
    let mut legal = state.legal_actions(registry, false);
    legal.sort_by_key(|&act| match act {
        Action::DismissGridCard { slot_idx, depth } => {
            let grid = &state.players[hero].grid;
            let cost = grid
                .dismiss_cost(registry, slot_idx, depth)
                .unwrap_or(i16::MAX);
            let prio = grid.stacks[slot_idx]
                .get(depth)
                .map(|gc| auto_dismiss_priority(registry, gc.card, slot_idx))
                .unwrap_or(0);
            (0u8, cost, prio, slot_idx, depth)
        }
        Action::TargetGridCard(Some((slot_idx, depth))) => {
            let grid = &state.players[hero].grid;
            let prio = grid.stacks[slot_idx]
                .get(depth)
                .map(|gc| auto_dismiss_priority(registry, gc.card, slot_idx))
                .unwrap_or(0);
            (0u8, 0i16, prio, slot_idx, depth)
        }
        _ => (1u8, 0i16, 0u8, 0usize, 0usize),
    });

    let mut seen_grid = [false; NUM_CARDS];
    let mut seen_raccoon: HashSet<(u8, u8)> = HashSet::new();
    let mut out = Vec::with_capacity(legal.len());
    for act in legal {
        match act {
            Action::DismissGridCard { slot_idx, depth }
            | Action::TargetGridCard(Some((slot_idx, depth))) => {
                if let Some(gc) = state.players[hero].grid.stacks[slot_idx].get(depth) {
                    if gc.card.is_valid() {
                        let idx = gc.card.index();
                        if !seen_grid[idx] {
                            seen_grid[idx] = true;
                            out.push(act);
                        }
                    }
                }
            }
            Action::RaccoonChoose(Some((owner, idx))) => {
                if let Some(ci) = state.players[owner as usize].dismissed.as_slice().get(idx) {
                    if seen_raccoon.insert((owner, ci.card.0)) {
                        out.push(act);
                    }
                }
            }
            other => out.push(other),
        }
    }
    out
}

/// Enumerates distinct non-revealing (Pass-terminated) and scoped 1-reveal prefix turn bundles
/// for Hero within a single `MarketAction` turn, deduplicating order-independent commutative paths.
fn enumerate_scoped_turn_bundles(
    state: &GameState,
    registry: &CardRegistry,
    max_bundles: usize,
) -> Vec<TurnBundle> {
    let hero = state.active_player;
    let mut bundles: Vec<TurnBundle> = Vec::with_capacity(32);

    if state.phase != Phase::Market || state.subphase != SubPhase::MarketAction {
        for act in deduplicated_legal_actions(state, registry) {
            let mut next = *state;
            if next.apply_action(registry, act).is_ok() {
                let reveals = next.toon_deck.len() < state.toon_deck.len()
                    || matches!(act, Action::PigPlaceInDeck(None));
                bundles.push(TurnBundle {
                    actions: vec![act],
                    post_state: next,
                    stopped_at_reveal: reveals,
                });
            }
        }
        return bundles;
    }

    let mut seen_intermediate: HashSet<u64> = HashSet::with_capacity(64);
    let mut seen_pass_leaves: HashSet<u64> = HashSet::with_capacity(64);
    let mut seen_reveal_leaves: HashSet<u64> = HashSet::with_capacity(16);
    let mut queue: VecDeque<(GameState, Vec<Action>)> = VecDeque::with_capacity(64);
    queue.push_back((*state, Vec::new()));

    while let Some((cur, path)) = queue.pop_front() {
        if bundles.len() >= max_bundles {
            break;
        }
        let ihash = intermediate_state_hash(&cur, hero as usize);
        if !seen_intermediate.insert(ihash) {
            continue;
        }

        let actions = deduplicated_legal_actions(&cur, registry);
        for act in actions {
            if bundles.len() >= max_bundles {
                break;
            }
            match (cur.subphase, act) {
                (SubPhase::MarketAction, Action::PassMarketTurn) => {
                    let lhash = pre_pass_turn_hash(&cur, hero as usize);
                    if seen_pass_leaves.insert(lhash) {
                        let mut next = cur;
                        if next.apply_action(registry, act).is_ok() {
                            let mut next_path = Vec::with_capacity(path.len() + 1);
                            next_path.extend_from_slice(&path);
                            next_path.push(act);
                            bundles.push(TurnBundle {
                                actions: next_path,
                                post_state: next,
                                stopped_at_reveal: false,
                            });
                        }
                    }
                }
                (SubPhase::CrowHire { .. }, Action::CrowChoose(Some(_))) => {
                    let mut next = cur;
                    if next.apply_action(registry, act).is_ok() {
                        let mut next_path = Vec::with_capacity(path.len() + 1);
                        next_path.extend_from_slice(&path);
                        next_path.push(act);
                        if next.toon_deck.len() < cur.toon_deck.len() {
                            let rhash = fnv_mix(ihash, action_tag(act));
                            if seen_reveal_leaves.insert(rhash) {
                                bundles.push(TurnBundle {
                                    actions: next_path,
                                    post_state: next,
                                    stopped_at_reveal: true,
                                });
                            }
                        } else if next.phase == Phase::Market && next.active_player == hero {
                            queue.push_back((next, next_path));
                        }
                    }
                }
                (SubPhase::PigPlacement { .. }, Action::PigPlaceInDeck(None)) => {
                    let rhash = fnv_mix(ihash, action_tag(act));
                    if seen_reveal_leaves.insert(rhash) {
                        let mut next = cur;
                        if next.apply_action(registry, act).is_ok() {
                            let mut next_path = Vec::with_capacity(path.len() + 1);
                            next_path.extend_from_slice(&path);
                            next_path.push(act);
                            bundles.push(TurnBundle {
                                actions: next_path,
                                post_state: next,
                                stopped_at_reveal: true,
                            });
                        }
                    }
                }
                _ => {
                    let mut next = cur;
                    if next.apply_action(registry, act).is_ok() {
                        let mut next_path = Vec::with_capacity(path.len() + 1);
                        next_path.extend_from_slice(&path);
                        next_path.push(act);

                        // HorseMarketCycle can discard any subset of 7 market slots (2^7 masks)
                        // and refill from toon_deck. Scope cleanly: emit 1 reveal-stopped bundle
                        // at Horse entry (for discard/refill), and fast-forward the non-revealing
                        // keep-all branch.
                        if matches!(next.subphase, SubPhase::HorseMarketCycle { .. }) {
                            let rhash = fnv_mix(ihash, action_tag(act));
                            if seen_reveal_leaves.insert(rhash) {
                                bundles.push(TurnBundle {
                                    actions: next_path.clone(),
                                    post_state: next,
                                    stopped_at_reveal: true,
                                });
                            }
                            let mut keep_state = next;
                            let mut keep_path = next_path;
                            let mut ok = true;
                            while matches!(keep_state.subphase, SubPhase::HorseMarketCycle { .. }) {
                                if keep_state
                                    .apply_action(registry, Action::HorseDiscardSlot(false))
                                    .is_err()
                                {
                                    ok = false;
                                    break;
                                }
                                keep_path.push(Action::HorseDiscardSlot(false));
                            }
                            if ok
                                && keep_state.phase == Phase::Market
                                && keep_state.active_player == hero
                            {
                                queue.push_back((keep_state, keep_path));
                            }
                        } else if next.phase == Phase::Market && next.active_player == hero {
                            queue.push_back((next, next_path));
                        }
                    }
                }
            }
        }
    }

    bundles
}

fn sanitize_state(state: &GameState, seed: u64) -> GameState {
    let mut s = *state;
    s.toon_deck.canonicalize();
    let mut toon_rng =
        Xoshiro256PlusPlus::seed_from_u64(splitmix64(seed ^ 0x51A7_E234_9876_5432));
    s.toon_deck.shuffle(&mut toon_rng);
    for seat in 0..s.num_players as usize {
        s.players[seat].deck.canonicalize();
    }
    s.rng = SplitRng::new(
        splitmix64(seed ^ 0xA11C_E551_0000_0001),
        splitmix64(seed ^ 0xA11C_E551_0000_0002),
    );
    s
}

#[inline]
fn market_ids(state: &GameState) -> [Option<CardId>; MAX_MARKET_SLOTS] {
    let mut out = [None; MAX_MARKET_SLOTS];
    for i in 0..state.market_slot_count() {
        out[i] = state.market[i].map(|c| c.card);
    }
    out
}

#[inline]
fn argmax_legal(logits: &[f32; NUM_ACTIONS], mask: &[bool; NUM_ACTIONS]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for i in 0..NUM_ACTIONS {
        if mask[i] && logits[i] > best_val {
            best_val = logits[i];
            best_idx = i;
        }
    }
    best_idx
}

fn choose_nn_greedy_canonical(
    net: &PolicyValueNet,
    state: &GameState,
    registry: &CardRegistry,
    raccoon_pile: Option<u8>,
    nn_evals: &mut u64,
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

    let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
    let mut xg = [0.0f32; F_GLOBAL];
    let mut sm = [false; MAX_PLAYERS];
    encode_observation_with_raccoon(state, registry, raccoon_pile, &mut xs, &mut xg, &mut sm);
    let sub = rl_subphase_of(state, raccoon_pile);
    let mut logits = [0.0f32; NUM_ACTIONS];
    let mut v_vec = [0.0f32; MAX_PLAYERS];
    net.forward_one(&xs, &xg, &sm, sub, &mut logits, &mut v_vec);
    *nn_evals += 1;
    argmax_legal(&logits, &mask)
}

fn choose_nn_greedy_action(
    net: &PolicyValueNet,
    state: &GameState,
    registry: &CardRegistry,
    nn_evals: &mut u64,
) -> Action {
    if rl_subphase_of(state, None) == RlSubphase::RaccoonPile {
        let pile_act = choose_nn_greedy_canonical(net, state, registry, None, nn_evals);
        if pile_act == ACT_PASS {
            return Action::RaccoonChoose(None);
        }
        let rel_seat = pile_act - ACT_RACCOON_PILE_START;
        let abs_pile =
            (((state.active_player as usize) + rel_seat) % (state.num_players as usize)) as u8;
        let card_act = choose_nn_greedy_canonical(net, state, registry, Some(abs_pile), nn_evals);
        return decode_canonical_action(state, registry, Some(abs_pile), card_act)
            .expect("greedy RaccoonCard action must decode cleanly");
    }
    let act_id = choose_nn_greedy_canonical(net, state, registry, None, nn_evals);
    decode_canonical_action(state, registry, None, act_id)
        .expect("greedy canonical action must decode cleanly")
}

/// Advances `rl` through automatic phases and forced 1-action decisions, returning `Some(s_after)`
/// immediately if `Phase::Cleanup` completes or terminal (`FinalFlip`/`GameOver`) is reached.
fn advance_rl_capturing_afterstate(rl: &mut RlState, registry: &CardRegistry) -> Option<GameState> {
    loop {
        let (_, _, after) = advance_phases_capturing_afterstate(&mut rl.game, registry);
        if after.is_some() {
            return after;
        }
        if rl.is_terminal() {
            rl.raccoon_selected_pile = None;
            return Some(rl.game);
        }
        if !matches!(rl.game.subphase, SubPhase::RaccoonHire { .. }) {
            rl.raccoon_selected_pile = None;
        }
        let mut mask = [false; NUM_ACTIONS];
        rl.fill_action_mask(registry, &mut mask);
        let mut count = 0usize;
        let mut sole = 0usize;
        for (i, &ok) in mask.iter().enumerate() {
            if ok {
                count += 1;
                sole = i;
            }
        }
        if count == 1 {
            if let Ok((_, step_after)) = rl.step_with_afterstate(registry, sole) {
                if step_after.is_some() {
                    return step_after;
                }
                if rl.is_terminal() {
                    return Some(rl.game);
                }
                continue;
            }
            return Some(rl.game);
        }
        return None;
    }
}

struct ZeroSearchVAfterBot {
    net: Arc<PolicyValueNet>,
    cached_plan: Vec<Action>,
    plan_cursor: usize,
    plan_round: u32,
    plan_seat: u8,
    expected_market: [Option<CardId>; MAX_MARKET_SLOTS],
    turns: u64,
    nn_evals: u64,
    total_ns: u64,
    latencies_ms: Vec<f64>,
}

impl ZeroSearchVAfterBot {
    fn new(net: Arc<PolicyValueNet>) -> Self {
        Self {
            net,
            cached_plan: Vec::new(),
            plan_cursor: 0,
            plan_round: 0,
            plan_seat: 255,
            expected_market: [None; MAX_MARKET_SLOTS],
            turns: 0,
            nn_evals: 0,
            total_ns: 0,
            latencies_ms: Vec::with_capacity(512),
        }
    }

    fn select_best_bundle(
        &mut self,
        search_state: &GameState,
        registry: &CardRegistry,
        bundles: &[TurnBundle],
    ) -> usize {
        let hero = search_state.active_player as usize;
        let num_b = bundles.len();
        let mut afterstates: Vec<Option<GameState>> = vec![None; num_b];
        let mut active: Vec<(usize, RlState)> = Vec::with_capacity(num_b);

        for (i, b) in bundles.iter().enumerate() {
            let mut rl = RlState::new(b.post_state);
            if let Some(after) = advance_rl_capturing_afterstate(&mut rl, registry) {
                afterstates[i] = Some(after);
            } else {
                active.push((i, rl));
            }
        }

        // Batched greedy NN rollout for remaining opponents (and any post-reveal Hero actions)
        // until every bundle reaches its pre-Flip Afterstate.
        let mut guard = 0u32;
        while !active.is_empty() && guard < 64 {
            guard += 1;
            let mut next_active: Vec<(usize, RlState)> = Vec::with_capacity(active.len());

            for chunk in active.chunks_mut(MAX_NN_BATCH) {
                let b = chunk.len();
                let mut batch_xs = vec![0.0f32; b * MAX_PLAYERS * F_SEAT];
                let mut batch_xg = vec![0.0f32; b * F_GLOBAL];
                let mut batch_sm = vec![false; b * MAX_PLAYERS];
                let mut batch_subs = Vec::with_capacity(b);
                let mut masks = vec![[false; NUM_ACTIONS]; b];

                for (bi, (_, rl)) in chunk.iter().enumerate() {
                    let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
                    let mut xg = [0.0f32; F_GLOBAL];
                    let mut sm = [false; MAX_PLAYERS];
                    rl.encode_observation(registry, &mut xs, &mut xg, &mut sm);
                    let flat_s =
                        &mut batch_xs[bi * MAX_PLAYERS * F_SEAT..(bi + 1) * MAX_PLAYERS * F_SEAT];
                    for s in 0..MAX_PLAYERS {
                        flat_s[s * F_SEAT..(s + 1) * F_SEAT].copy_from_slice(&xs[s]);
                    }
                    batch_xg[bi * F_GLOBAL..(bi + 1) * F_GLOBAL].copy_from_slice(&xg);
                    batch_sm[bi * MAX_PLAYERS..(bi + 1) * MAX_PLAYERS].copy_from_slice(&sm);
                    batch_subs.push(rl.rl_subphase());
                    rl.fill_action_mask(registry, &mut masks[bi]);
                }

                let mut out_logits = vec![0.0f32; b * NUM_ACTIONS];
                let mut out_v = vec![0.0f32; b * MAX_PLAYERS];
                self.net.forward_batch(
                    &batch_xs,
                    &batch_xg,
                    &batch_sm,
                    &batch_subs,
                    b,
                    &mut out_logits,
                    &mut out_v,
                );
                self.nn_evals += b as u64;

                for (bi, (idx, rl)) in chunk.iter_mut().enumerate() {
                    let mut logits = [0.0f32; NUM_ACTIONS];
                    logits.copy_from_slice(&out_logits[bi * NUM_ACTIONS..(bi + 1) * NUM_ACTIONS]);
                    let act_id = argmax_legal(&logits, &masks[bi]);
                    match rl.step_with_afterstate(registry, act_id) {
                        Ok((_, Some(after))) => {
                            afterstates[*idx] = Some(after);
                        }
                        Ok((_, None)) => {
                            if rl.is_terminal() {
                                afterstates[*idx] = Some(rl.game);
                            } else {
                                next_active.push((*idx, *rl));
                            }
                        }
                        Err(_) => {
                            afterstates[*idx] = Some(rl.game);
                        }
                    }
                }
            }
            active = next_active;
        }
        for (idx, rl) in active {
            afterstates[idx] = Some(rl.game);
        }

        // Evaluate all B candidate afterstates in batched `forward_v_after_batch` calls.
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        let indices: Vec<usize> = (0..num_b).collect();
        for chunk in indices.chunks(MAX_NN_BATCH) {
            let b = chunk.len();
            let mut batch_xs = vec![0.0f32; b * MAX_PLAYERS * F_SEAT];
            let mut batch_xg = vec![0.0f32; b * F_GLOBAL];
            let mut batch_sm = vec![false; b * MAX_PLAYERS];

            for (bi, &idx) in chunk.iter().enumerate() {
                let st = afterstates[idx].as_ref().unwrap_or(&bundles[idx].post_state);
                let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
                let mut xg = [0.0f32; F_GLOBAL];
                let mut sm = [false; MAX_PLAYERS];
                encode_afterstate_observation(st, registry, &mut xs, &mut xg, &mut sm);
                let flat_s =
                    &mut batch_xs[bi * MAX_PLAYERS * F_SEAT..(bi + 1) * MAX_PLAYERS * F_SEAT];
                for s in 0..MAX_PLAYERS {
                    flat_s[s * F_SEAT..(s + 1) * F_SEAT].copy_from_slice(&xs[s]);
                }
                batch_xg[bi * F_GLOBAL..(bi + 1) * F_GLOBAL].copy_from_slice(&xg);
                batch_sm[bi * MAX_PLAYERS..(bi + 1) * MAX_PLAYERS].copy_from_slice(&sm);
            }

            let mut out_v_after = vec![0.0f32; b * MAX_PLAYERS];
            self.net
                .forward_v_after_batch(&batch_xs, &batch_xg, &batch_sm, b, &mut out_v_after);
            self.nn_evals += b as u64;

            for (bi, &idx) in chunk.iter().enumerate() {
                let v_hero = out_v_after[bi * MAX_PLAYERS + hero];
                if v_hero > best_val {
                    best_val = v_hero;
                    best_idx = idx;
                }
            }
        }

        best_idx
    }
}

impl Bot for ZeroSearchVAfterBot {
    fn name(&self) -> &str {
        "zero-search-v-after"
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
            && market_ids(state) == self.expected_market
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
                        self.expected_market = market_ids(&probe);
                    }
                }
                return next_act;
            }
        }

        self.cached_plan.clear();
        self.plan_cursor = 0;

        if state.phase != Phase::Market || state.subphase != SubPhase::MarketAction {
            return choose_nn_greedy_action(&self.net, state, registry, &mut self.nn_evals);
        }

        let t0 = Instant::now();
        let eval_seed = splitmix64(
            rng.next_u64() ^ ((state.round as u64) << 16) ^ (state.active_player as u64),
        );
        let search_state = sanitize_state(state, eval_seed);
        let bundles = enumerate_scoped_turn_bundles(&search_state, registry, PART2_MAX_BUNDLES);

        let chosen_seq = if bundles.is_empty() {
            vec![state.legal_actions(registry, false)[0]]
        } else if bundles.len() == 1 {
            bundles[0].actions.clone()
        } else {
            let best_idx = self.select_best_bundle(&search_state, registry, &bundles);
            bundles[best_idx].actions.clone()
        };

        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        self.turns += 1;
        self.total_ns += elapsed_ns;
        self.latencies_ms.push((elapsed_ns as f64) / 1_000_000.0);

        let first = chosen_seq[0];
        if chosen_seq.len() > 1 {
            let mut probe = search_state;
            let pre_toon = probe.toon_deck.len();
            if probe.apply_action(registry, first).is_ok() && probe.toon_deck.len() == pre_toon {
                self.cached_plan = chosen_seq;
                self.plan_cursor = 1;
                self.plan_round = state.round;
                self.plan_seat = state.active_player;
                self.expected_market = market_ids(&probe);
            }
        }
        first
    }
}

struct DistStats {
    mean: f64,
    p50: usize,
    p90: usize,
    p95: usize,
    p99: usize,
    max: usize,
    pct_le_48: f64,
}

fn summarize_counts(values: &[usize]) -> DistStats {
    if values.is_empty() {
        return DistStats {
            mean: 0.0,
            p50: 0,
            p90: 0,
            p95: 0,
            p99: 0,
            max: 0,
            pct_le_48: 100.0,
        };
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let n = sorted.len();
    let pct = |q: f64| -> usize {
        let idx = ((n as f64 * q).ceil() as usize).saturating_sub(1).min(n - 1);
        sorted[idx]
    };
    let sum: usize = sorted.iter().sum();
    let le_48 = sorted.iter().filter(|&&v| v <= 48).count();
    DistStats {
        mean: (sum as f64) / (n as f64),
        p50: pct(0.50),
        p90: pct(0.90),
        p95: pct(0.95),
        p99: pct(0.99),
        max: sorted[n - 1],
        pct_le_48: (le_48 as f64) * 100.0 / (n as f64),
    }
}

fn percentile_f64(values: &[f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let idx = ((n as f64 * q).ceil() as usize).saturating_sub(1).min(n - 1);
    sorted[idx]
}

fn run_part1_bundle_enumeration(registry: &CardRegistry, seed: u64) -> bool {
    println!("=== Gate F6 Part 1: Scoped Turn-Bundle Enumeration ({PART1_TARGET_STATES} Combined S1+S2 States) ===");
    let targets: [(u8, usize); 3] = [(2, 1_667), (3, 1_667), (4, 1_666)];

    let mut all_non_rev: Vec<usize> = Vec::with_capacity(PART1_TARGET_STATES);
    let mut all_scoped: Vec<usize> = Vec::with_capacity(PART1_TARGET_STATES);
    let mut all_us: Vec<f64> = Vec::with_capacity(PART1_TARGET_STATES);

    let mc_cfg = McEvBotConfig {
        midgame_rollouts: 8,
        final_flip_rollouts: 32,
        max_candidates: 32,
    };

    for &(n_u8, target_n) in &targets {
        let n = n_u8 as usize;
        let mut non_rev_counts: Vec<usize> = Vec::with_capacity(target_n);
        let mut scoped_counts: Vec<usize> = Vec::with_capacity(target_n);
        let mut times_us: Vec<f64> = Vec::with_capacity(target_n);
        let mut game_idx = 0u64;

        let mut bots: Vec<McEvBot> = (0..n).map(|_| McEvBot::with_config(mc_cfg)).collect();

        while scoped_counts.len() < target_n {
            game_idx += 1;
            let gseed = splitmix64(
                seed ^ ((n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ game_idx.wrapping_mul(0xBF58_476D_1CE4_E5B9),
            );
            let mseed = splitmix64(gseed ^ 0xA5A5_5A5A_F0F0_0F0F);
            let fseed = splitmix64(gseed ^ 0x5A5A_A5A5_0F0F_F0F0);

            let mut cfg = GameConfig::new(Season::Combined, n_u8);
            cfg.starter_mode = StarterMode::RandomPerPlayer;
            cfg.include_pig = (game_idx % 20) < 17;
            let mut state = GameState::new_with_config(registry, cfg, mseed, fseed);

            let mut bot_rngs: Vec<Xoshiro256PlusPlus> = (0..n)
                .map(|s| {
                    Xoshiro256PlusPlus::seed_from_u64(splitmix64(
                        gseed ^ ((s as u64) << 8) ^ 0x3C6E_F372_FE94_F82B,
                    ))
                })
                .collect();
            for b in &mut bots {
                b.reset_for_game();
            }

            let mut steps = 0u32;
            while scoped_counts.len() < target_n && steps < 4_000 {
                state.advance_until_decision(registry);
                if state.phase == Phase::GameOver {
                    break;
                }
                let seat = state.active_player as usize;
                if state.phase == Phase::Market
                    && state.subphase == SubPhase::MarketAction
                    && state.players[seat].actions_performed == 0
                    && state.round >= 2
                {
                    let t0 = Instant::now();
                    let bundles =
                        enumerate_scoped_turn_bundles(&state, registry, PART1_MAX_BUNDLES);
                    let elapsed_us = (t0.elapsed().as_nanos() as f64) / 1_000.0;
                    let non_rev = bundles.iter().filter(|b| !b.stopped_at_reveal).count();
                    non_rev_counts.push(non_rev);
                    scoped_counts.push(bundles.len());
                    times_us.push(elapsed_us);
                }
                let act = bots[seat].choose_action(&state, registry, &mut bot_rngs[seat]);
                state
                    .apply_action(registry, act)
                    .expect("McEvBot returned illegal action in Part 1");
                steps += 1;
            }
        }

        let nr_stats = summarize_counts(&non_rev_counts);
        let sc_stats = summarize_counts(&scoped_counts);
        let mean_us = times_us.iter().sum::<f64>() / (times_us.len().max(1) as f64);
        println!(
            "  [{n_u8}P Combined n={}] Scoped: mean={:.2} p50={} p90={} p95={} p99={} max={} <=48:{:.2}% | NonRev: mean={:.2} p95={} max={} | enum={:.1} us",
            scoped_counts.len(),
            sc_stats.mean,
            sc_stats.p50,
            sc_stats.p90,
            sc_stats.p95,
            sc_stats.p99,
            sc_stats.max,
            sc_stats.pct_le_48,
            nr_stats.mean,
            nr_stats.p95,
            nr_stats.max,
            mean_us,
        );

        all_non_rev.extend_from_slice(&non_rev_counts);
        all_scoped.extend_from_slice(&scoped_counts);
        all_us.extend_from_slice(&times_us);
    }

    let ov_nr = summarize_counts(&all_non_rev);
    let ov_sc = summarize_counts(&all_scoped);
    let ov_us = all_us.iter().sum::<f64>() / (all_us.len().max(1) as f64);
    let p95_us = percentile_f64(&all_us, 0.95);
    let pass = ov_sc.p95 <= 48;
    println!(
        "  [OVERALL   n={}] Scoped: mean={:.2} p50={} p90={} p95={} p99={} max={} <=48:{:.2}% | NonRev: mean={:.2} p95={} max={} | enum={:.1} us (p95={:.1} us)",
        all_scoped.len(),
        ov_sc.mean,
        ov_sc.p50,
        ov_sc.p90,
        ov_sc.p95,
        ov_sc.p99,
        ov_sc.max,
        ov_sc.pct_le_48,
        ov_nr.mean,
        ov_nr.p95,
        ov_nr.max,
        ov_us,
        p95_us,
    );
    println!(
        "  -> Part 1 Gate (p95 <= 48): {} (p95={})",
        if pass { "PASS" } else { "FAIL" },
        ov_sc.p95
    );
    pass
}

fn paired_bootstrap_elo_ci(seed_wins: &[u64], num_players: u8, boot_seed: u64) -> (f64, f64) {
    let m = seed_wins.len();
    if m == 0 {
        return (0.0, 0.0);
    }
    let n_boot = 2_000usize;
    let total_games = (m * (num_players as usize)) as f64;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(boot_seed);
    let mut elos = Vec::with_capacity(n_boot);
    for _ in 0..n_boot {
        let mut wins = 0u64;
        for _ in 0..m {
            wins += seed_wins[rng.gen_range_usize(m)];
        }
        let wr = (wins as f64) / total_games;
        elos.push(elo_delta(wr, num_players));
    }
    elos.sort_by(|a, b| a.total_cmp(b));
    let lo = ((n_boot as f64) * 0.025) as usize;
    let hi = ((n_boot as f64) * 0.975) as usize;
    (elos[lo], elos[hi])
}

fn run_part2_zero_search_match(
    net: &Arc<PolicyValueNet>,
    registry: &CardRegistry,
    seed: u64,
    games_per_seat: usize,
) -> (f64, f64) {
    let threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(2)
        .max(1);
    println!(
        "\n=== Gate F6 Part 2: 0-Search V_after Bundle Selector vs v3-Gen2 Pure NN (Pure S2, threads={threads}) ==="
    );

    let mut elo_sum = 0.0f64;
    let mut total_turns_all = 0u64;
    let mut total_ns_all = 0u64;
    let mut total_evals_all = 0u64;

    for &n_u8 in &[2u8, 3u8, 4u8] {
        let n = n_u8 as usize;
        let num_seeds = if games_per_seat == 0 {
            match n_u8 {
                2 => 120,
                3 => 90,
                _ => 80,
            }
        } else {
            games_per_seat
        };
        let t0 = Instant::now();
        let seed_indices: Vec<u64> = (0..num_seeds as u64).collect();
        let chunk_size = (seed_indices.len() + threads - 1) / threads;

        let worker_results: Vec<(Vec<u64>, u64, u64, u64, Vec<f64>)> =
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for chunk in seed_indices.chunks(chunk_size.max(1)) {
                    let net_ref = Arc::clone(net);
                    let reg_ref = registry;
                    handles.push(scope.spawn(move || {
                        let mut hero_bot = ZeroSearchVAfterBot::new(Arc::clone(&net_ref));
                        let mut opp_bots: Vec<NnBot> = (0..(n - 1))
                            .map(|_| {
                                NnBot::new(
                                    Arc::clone(&net_ref),
                                    NnBotConfig {
                                        temperature: 0.0,
                                        final_flip_solver: false,
                                        final_flip_rollouts: 0,
                                    },
                                    "v3-gen2-nn",
                                )
                            })
                            .collect();
                        let mut per_seed_wins = Vec::with_capacity(chunk.len());

                        for &seed_idx in chunk {
                            let game_seed = splitmix64(
                                seed ^ ((n as u64) << 40)
                                    ^ seed_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                            );
                            let market_seed = splitmix64(game_seed ^ 0xA5A5_5A5A_F0F0_0F0F);
                            let flip_seed = splitmix64(game_seed ^ 0x5A5A_A5A5_0F0F_F0F0);
                            let mut s_wins = 0u64;

                            for hero_seat in 0..n {
                                let mut state = GameState::new(
                                    reg_ref,
                                    Season::Season2,
                                    n_u8,
                                    market_seed,
                                    flip_seed,
                                );
                                let mut bot_rngs: Vec<Xoshiro256PlusPlus> = (0..n)
                                    .map(|s| {
                                        let bseed = splitmix64(
                                            game_seed ^ ((s as u64) << 8) ^ 0x3C6E_F372_FE94_F82B,
                                        );
                                        Xoshiro256PlusPlus::seed_from_u64(bseed)
                                    })
                                    .collect();
                                let outcome = {
                                    let mut opp_iter = opp_bots.iter_mut();
                                    let mut hero_opt = Some(&mut hero_bot as &mut dyn Bot);
                                    let mut refs: Vec<&mut dyn Bot> = Vec::with_capacity(n);
                                    for s in 0..n {
                                        if s == hero_seat {
                                            refs.push(hero_opt.take().unwrap());
                                        } else {
                                            refs.push(opp_iter.next().unwrap() as &mut dyn Bot);
                                        }
                                    }
                                    play_game(&mut state, reg_ref, &mut refs, &mut bot_rngs)
                                };
                                if outcome.winner as usize == hero_seat {
                                    s_wins += 1;
                                }
                            }
                            per_seed_wins.push(s_wins);
                        }

                        (
                            per_seed_wins,
                            hero_bot.turns,
                            hero_bot.nn_evals,
                            hero_bot.total_ns,
                            hero_bot.latencies_ms,
                        )
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("diag-f6 worker panicked"))
                    .collect()
            });

        let mut all_seed_wins: Vec<u64> = Vec::with_capacity(num_seeds);
        let mut turns = 0u64;
        let mut nn_evals = 0u64;
        let mut total_ns = 0u64;
        let mut latencies_ms: Vec<f64> = Vec::new();
        for (sw, t, ev, ns, lats) in worker_results {
            all_seed_wins.extend(sw);
            turns += t;
            nn_evals += ev;
            total_ns += ns;
            latencies_ms.extend(lats);
        }

        let hero_wins: u64 = all_seed_wins.iter().sum();
        let total_games = (num_seeds * n) as u64;
        let wr = (hero_wins as f64) / (total_games.max(1) as f64);
        let (w_lo, w_hi) = wilson_ci_95(hero_wins, total_games);
        let elo = elo_delta(wr, n_u8);
        let elo_w_lo = elo_delta(w_lo, n_u8);
        let elo_w_hi = elo_delta(w_hi, n_u8);
        let (elo_b_lo, elo_b_hi) = paired_bootstrap_elo_ci(
            &all_seed_wins,
            n_u8,
            splitmix64(seed ^ 0xF6_B007_0000 ^ (n as u64)),
        );
        let mean_evals = (nn_evals as f64) / (turns.max(1) as f64);
        let mean_ms = ((total_ns as f64) / 1_000_000.0) / (turns.max(1) as f64);
        let p95_ms = percentile_f64(&latencies_ms, 0.95);
        let wall_s = t0.elapsed().as_secs_f64();

        println!(
            "  [{n_u8}P S2 g={total_games:3} ({num_seeds}x{n_u8})] WR={:.2}% ({hero_wins}/{total_games}) | Elo={:+.1} (Wilson [{:+.1}, {:+.1}], Boot [{:+.1}, {:+.1}]) | evals/turn={:.1} | lat={:.2} ms (p95={:.2} ms) | wall={:.1}s",
            wr * 100.0,
            elo,
            elo_w_lo,
            elo_w_hi,
            elo_b_lo,
            elo_b_hi,
            mean_evals,
            mean_ms,
            p95_ms,
            wall_s,
        );

        elo_sum += elo;
        total_turns_all += turns;
        total_ns_all += total_ns;
        total_evals_all += nn_evals;
    }

    let mean_elo = elo_sum / 3.0;
    let mean_ms_all = ((total_ns_all as f64) / 1_000_000.0) / (total_turns_all.max(1) as f64);
    let mean_evals_all = (total_evals_all as f64) / (total_turns_all.max(1) as f64);
    let pass = mean_elo >= 20.0 && mean_ms_all < 15.0;
    println!(
        "  [OVERALL 2P/3P/4P] Mean Elo={:+.1} | Mean evals/turn={:.1} | Mean lat={:.2} ms",
        mean_elo, mean_evals_all, mean_ms_all
    );
    println!(
        "  -> Part 2 Gate (>= +20.0 Elo at < 15.0 ms): {}",
        if pass {
            "GREENLIGHT 30M Turn-ExIt"
        } else {
            "NO-GO"
        }
    );
    (mean_elo, mean_ms_all)
}

pub fn run_diag_f6(weights_path: &str, seed: u64, games_per_seat: usize) -> Result<(), String> {
    let bytes = fs::read(weights_path)
        .map_err(|e| format!("failed to read weights '{weights_path}': {e}"))?;
    let net = Arc::new(
        PolicyValueNet::from_f16_bytes(&bytes)
            .map_err(|e| format!("failed to parse weights '{weights_path}': {e}"))?,
    );
    let registry = CardRegistry::default();

    println!(
        "diag-f6: weights={weights_path} seed={seed} games_per_seat={} (0=auto 120/90/80)",
        games_per_seat
    );

    let part1_pass = run_part1_bundle_enumeration(&registry, seed);
    let (mean_elo, mean_ms) = run_part2_zero_search_match(&net, &registry, seed, games_per_seat);

    let overall_pass = part1_pass && mean_elo >= 20.0 && mean_ms < 15.0;
    println!(
        "\n=== Gate F6 Verdict: {} ===",
        if overall_pass {
            "PASS (GREENLIGHT 30M Turn-ExIt)"
        } else {
            "FAIL / NO-GO"
        }
    );
    Ok(())
}
