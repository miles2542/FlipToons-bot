use std::collections::{HashSet, VecDeque};

use crate::card::{CardId, CardRegistry, NUM_CARDS};
use crate::deck::{CardInstance, DeckBuf, DismissedPile, ToonDeck};
use crate::flip::{execute_player_flip, score_player_grid, ScoreContext};
use crate::grid::PlayerGrid;
use crate::rng::{splitmix64, SplitRng, Xoshiro256PlusPlus};
use crate::state::{
    Action, GameState, Phase, SubPhase, CRITICS_CHOICE_BONUS, FINAL_FLIP_THRESHOLD, MAX_MARKET_SLOTS,
    MAX_PLAYERS,
};

pub const DEFAULT_FINAL_FLIP_ROLLOUTS: u32 = 5_000;
const MAX_TIEBREAKER_REFLIPS: u8 = 16;

#[derive(Clone, Copy, Debug, Default)]
pub struct FlipStats {
    pub mean_fame: f64,
    pub std_fame: f64,
    pub p_ge_30: f64,
}

#[derive(Clone, Debug)]
pub struct TurnCandidate {
    pub actions: Vec<Action>,
    pub post_turn_state: GameState,
    pub final_decks: [DeckBuf; MAX_PLAYERS],
    pub final_dismissed: [DismissedPile; MAX_PLAYERS],
    pub final_market: [Option<CardInstance>; MAX_MARKET_SLOTS],
    pub final_toon_deck: ToonDeck,
}

#[derive(Clone, Debug)]
pub struct CandidateEval {
    pub actions: Vec<Action>,
    pub win_prob: f64,
    pub expected_fame: f64,
    pub expected_margin: f64,
    pub fame_std: f64,
    pub p_ge_30: f64,
}

#[derive(Clone, Debug)]
pub struct FinalFlipSolution {
    pub candidates: Vec<CandidateEval>,
    pub total_sequences_explored: usize,
    pub unique_candidates: usize,
    pub rollouts_per_candidate: u32,
}

/// Evaluates a single player's deck Flip EV (`E[Fame]`, `Std`, `P(>=30)`) with zero heap allocations.
pub fn evaluate_deck_flip_ev(
    registry: &CardRegistry,
    deck: &DeckBuf,
    dismissed: &DismissedPile,
    market: &[Option<CardInstance>],
    toon_deck: Option<&ToonDeck>,
    rollouts: u32,
    seed: u64,
) -> FlipStats {
    if rollouts == 0 {
        return FlipStats::default();
    }
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sum: f64 = 0.0;
    let mut sum_sq: f64 = 0.0;
    let mut ge_30: u32 = 0;

    let mut base_deck = *deck;
    base_deck.canonicalize();
    let needs_toon = toon_deck.is_some() && deck_uses_toon_deck(&base_deck);
    let base_toon = if needs_toon {
        let mut t = *toon_deck.unwrap();
        t.canonicalize();
        Some(t)
    } else {
        None
    };
    for _ in 0..rollouts {
        let mut scratch_deck = base_deck;
        scratch_deck.shuffle(&mut rng);
        let mut grid = PlayerGrid::new();
        let mut scratch_dismissed = *dismissed;
        let mut scratch_toon = if let Some(mut t) = base_toon {
            t.shuffle(&mut rng);
            Some(t)
        } else {
            None
        };
        let _ = execute_player_flip(
            registry,
            &mut scratch_deck,
            &mut grid,
            &mut scratch_dismissed,
            scratch_toon.as_mut(),
        );
        let ctx = ScoreContext {
            market,
            other_grids: &[],
            own_deck_remaining: scratch_deck.len(),
            own_dismissed: &scratch_dismissed,
        };
        let fame = score_player_grid(registry, &grid, &ctx);
        let f = fame as f64;
        sum += f;
        sum_sq += f * f;
        if fame >= FINAL_FLIP_THRESHOLD {
            ge_30 += 1;
        }
    }

    let n = rollouts as f64;
    let mean = sum / n;
    let var = (sum_sq / n - mean * mean).max(0.0);
    FlipStats {
        mean_fame: mean,
        std_fame: var.sqrt(),
        p_ge_30: (ge_30 as f64) / n,
    }
}

#[inline]
fn fnv_mix(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(0x00000100000001B3)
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

fn intermediate_state_hash(state: &GameState, hero: usize) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let sub_tag: u64 = match state.subphase {
        SubPhase::None => 0,
        SubPhase::MarketAction => 1,
        SubPhase::CrowHire { seat, during_after_flip } => {
            2 | ((seat as u64) << 8) | ((during_after_flip as u64) << 16)
        }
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
    h = fnv_mix(h, sub_tag);

    let p = &state.players[hero];
    h = fnv_mix(h, p.actions_remaining as u64);
    h = fnv_mix(h, p.spendable_fame as u16 as u64);

    // Hash all players' deck & dismissed multisets (handles Pig/Raccoon interactions).
    for seat in 0..state.num_players as usize {
        h = fnv_mix(h, seat as u64);
        h = hash_counts(h, &deck_multiset_counts(&state.players[seat].deck));
        h = hash_counts(h, &dismissed_multiset_counts(&state.players[seat].dismissed));
    }

    // Hash hero's grid (slot-sensitive because dismiss cost / after_market depend on slot).
    for (s_idx, stack) in p.grid.stacks.iter().enumerate() {
        for (d_idx, gc) in stack.as_slice().iter().enumerate() {
            let v = ((s_idx as u64) << 16)
                | ((d_idx as u64) << 12)
                | ((gc.face_down as u64) << 8)
                | (gc.card.0 as u64);
            h = fnv_mix(h, v);
        }
    }

    // Hash market slots.
    for (slot, m) in state.market.iter().enumerate() {
        let cid = m.map(|c| c.card.0 as u64).unwrap_or(255);
        h = fnv_mix(h, ((slot as u64) << 8) | cid);
    }
    h
}

fn leaf_state_hash(
    num_players: usize,
    decks: &[DeckBuf; MAX_PLAYERS],
    dismissed: &[DismissedPile; MAX_PLAYERS],
    market: &[Option<CardInstance>],
) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for seat in 0..num_players {
        h = fnv_mix(h, 0x100 + seat as u64);
        h = hash_counts(h, &deck_multiset_counts(&decks[seat]));
        h = fnv_mix(h, 0x200 + seat as u64);
        h = hash_counts(h, &dismissed_multiset_counts(&dismissed[seat]));
    }
    for (slot, m) in market.iter().enumerate() {
        let cid = m.map(|c| c.card.0 as u64).unwrap_or(255);
        h = fnv_mix(h, 0x300 | ((slot as u64) << 8) | cid);
    }
    h
}

fn has_market_scoring_card(state: &GameState) -> bool {
    for seat in 0..state.num_players as usize {
        let p = &state.players[seat];
        for i in 0..p.deck.len() {
            if let Some(c) = p.deck.get(i) {
                if matches!(c.card, CardId::DOG | CardId::CAMEL | CardId::FOX) {
                    return true;
                }
            }
        }
        for stack in &p.grid.stacks {
            for gc in stack.as_slice() {
                if matches!(gc.card, CardId::DOG | CardId::CAMEL | CardId::FOX) {
                    return true;
                }
            }
        }
    }
    false
}

fn build_post_cleanup_snapshot(
    state_after_turn: &GameState,
    registry: &CardRegistry,
) -> (
    [DeckBuf; MAX_PLAYERS],
    [DismissedPile; MAX_PLAYERS],
    [Option<CardInstance>; MAX_MARKET_SLOTS],
    ToonDeck,
) {
    let mut snap = *state_after_turn;
    snap.resolve_after_market(registry);
    let n = snap.num_players as usize;
    let mut decks = [DeckBuf::new(); MAX_PLAYERS];
    let mut dismissed = [DismissedPile::new(); MAX_PLAYERS];
    for seat in 0..n {
        let mut d = snap.players[seat].deck;
        for stack in &snap.players[seat].grid.stacks {
            for gc in stack.as_slice() {
                d.push_bottom(gc.to_instance());
            }
        }
        d.canonicalize();
        decks[seat] = d;
        dismissed[seat] = snap.players[seat].dismissed;
    }
    snap.toon_deck.canonicalize();
    (decks, dismissed, snap.market, snap.toon_deck)
}

/// Returns a private search clone with hidden `toon_deck`, all players' hidden `deck`
/// orders, and live `SplitRng` sanitized so BFS/MC search cannot leak hidden order.
pub(crate) fn sanitize_search_state(state: &GameState, seed: u64) -> GameState {
    let mut search_state = *state;
    search_state.toon_deck.canonicalize();
    let mut toon_rng =
        Xoshiro256PlusPlus::seed_from_u64(splitmix64(seed ^ 0x51A7_E234_9876_5432));
    search_state.toon_deck.shuffle(&mut toon_rng);
    for seat in 0..search_state.num_players as usize {
        search_state.players[seat].deck.canonicalize();
    }
    search_state.rng = SplitRng::new(
        splitmix64(seed ^ 0xA11C_E551_0000_0001),
        splitmix64(seed ^ 0xA11C_E551_0000_0002),
    );
    search_state
}

/// Enumerates all legal full-turn action sequences for the currently active player,
/// deduplicating equivalent post-turn deck/dismissed/market states.
pub fn enumerate_market_turn_candidates(
    state: &GameState,
    registry: &CardRegistry,
    max_candidates: usize,
) -> (Vec<TurnCandidate>, usize) {
    let hero = state.active_player;
    let mut candidates: Vec<TurnCandidate> = Vec::new();
    let mut seen_leaves: HashSet<u64> = HashSet::new();
    let mut seen_intermediate: HashSet<u64> = HashSet::new();
    let mut total_explored: usize = 0;

    // Handle standalone non-MarketAction subphases (e.g., AfterFlip::CrowHire or SkunkDismiss).
    if state.phase == Phase::AfterFlip || state.phase == Phase::AfterMarket || matches!(state.subphase, SubPhase::SkunkDismiss { .. } | SubPhase::AlligatorDismiss { .. }) {
        let actions = state.legal_actions(registry, false);
        for action in actions {
            total_explored += 1;
            let mut next = *state;
            if next.apply_action(registry, action).is_ok() {
                let (decks, dismissed, market, toon_deck) =
                    build_post_cleanup_snapshot(&next, registry);
                let lhash = leaf_state_hash(next.num_players as usize, &decks, &dismissed, &market);
                if seen_leaves.insert(lhash) {
                    candidates.push(TurnCandidate {
                        actions: vec![action],
                        post_turn_state: next,
                        final_decks: decks,
                        final_dismissed: dismissed,
                        final_market: market,
                        final_toon_deck: toon_deck,
                    });
                }
            }
        }
        return (candidates, total_explored);
    }

    let market_scoring_present = has_market_scoring_card(state);
    let max_queue = max_candidates.saturating_mul(8).max(64);
    let mut queue: VecDeque<(GameState, Vec<Action>)> = VecDeque::with_capacity(64);
    queue.push_back((*state, Vec::new()));

    while let Some((cur, path)) = queue.pop_front() {
        if candidates.len() >= max_candidates {
            break;
        }
        // Check if hero's turn has ended.
        if cur.phase != Phase::Market || cur.active_player != hero {
            total_explored += 1;
            let (decks, dismissed, market, toon_deck) = build_post_cleanup_snapshot(&cur, registry);
            let lhash = leaf_state_hash(cur.num_players as usize, &decks, &dismissed, &market);
            if seen_leaves.insert(lhash) {
                candidates.push(TurnCandidate {
                    actions: path,
                    post_turn_state: cur,
                    final_decks: decks,
                    final_dismissed: dismissed,
                    final_market: market,
                    final_toon_deck: toon_deck,
                });
            }
            continue;
        }

        let ihash = intermediate_state_hash(&cur, hero as usize);
        if !seen_intermediate.insert(ihash) {
            continue;
        }

        let actions = cur.legal_actions(registry, false);
        let mut seen_raccoon_types: HashSet<(u8, u8)> = HashSet::new();
        for action in actions {
            if candidates.len() >= max_candidates {
                break;
            }
            // Deduplicate identical card types from the same dismissed pile during RaccoonHire.
            if let Action::RaccoonChoose(Some((owner, idx))) = action {
                if let Some(inst) = cur.players[owner as usize].dismissed.as_slice().get(idx) {
                    if !seen_raccoon_types.insert((owner, inst.card.0)) {
                        continue;
                    }
                }
            }
            // Prune no-op Horse market discards when no actions remain and no market-scoring cards exist.
            if let (SubPhase::HorseMarketCycle { .. }, Action::HorseDiscardSlot(true)) =
                (cur.subphase, action)
            {
                if cur.players[hero as usize].actions_remaining == 0 && !market_scoring_present {
                    continue;
                }
            }
            let mut next = cur;
            if next.apply_action(registry, action).is_ok() {
                let mut next_path = Vec::with_capacity(path.len() + 1);
                next_path.extend_from_slice(&path);
                next_path.push(action);
                if next.phase != Phase::Market || next.active_player != hero {
                    total_explored += 1;
                    let (decks, dismissed, market, toon_deck) =
                        build_post_cleanup_snapshot(&next, registry);
                    let lhash =
                        leaf_state_hash(next.num_players as usize, &decks, &dismissed, &market);
                    if seen_leaves.insert(lhash) {
                        candidates.push(TurnCandidate {
                            actions: next_path,
                            post_turn_state: next,
                            final_decks: decks,
                            final_dismissed: dismissed,
                            final_market: market,
                            final_toon_deck: toon_deck,
                        });
                    }
                } else if queue.len() < max_queue {
                    queue.push_back((next, next_path));
                }
            }
        }
    }

    (candidates, total_explored)
}

fn deck_uses_toon_deck(deck: &DeckBuf) -> bool {
    for i in 0..deck.len() {
        if let Some(c) = deck.get(i) {
            if matches!(c.card, CardId::MONGOOSE | CardId::SNAKE) {
                return true;
            }
        }
    }
    false
}

fn deck_has_cross_player_card(deck: &DeckBuf) -> bool {
    for i in 0..deck.len() {
        if let Some(c) = deck.get(i) {
            if matches!(
                c.card,
                CardId::DOG | CardId::CAMEL | CardId::FOX | CardId::MONGOOSE | CardId::SNAKE
            ) {
                return true;
            }
        }
    }
    false
}

#[inline]
fn roll_single_player(
    registry: &CardRegistry,
    deck: &DeckBuf,
    dismissed: &DismissedPile,
    market: &[Option<CardInstance>],
    rng: &mut Xoshiro256PlusPlus,
    cc_bonus: i16,
) -> i16 {
    let mut scratch_deck = *deck;
    scratch_deck.shuffle(rng);
    let mut grid = PlayerGrid::new();
    let mut scratch_dismissed = *dismissed;
    let _ = execute_player_flip(
        registry,
        &mut scratch_deck,
        &mut grid,
        &mut scratch_dismissed,
        None,
    );
    let ctx = ScoreContext {
        market,
        other_grids: &[],
        own_deck_remaining: scratch_deck.len(),
        own_dismissed: &scratch_dismissed,
    };
    score_player_grid(registry, &grid, &ctx) + cc_bonus
}

fn resolve_independent_tiebreaker(
    registry: &CardRegistry,
    hero: usize,
    hero_deck: &DeckBuf,
    hero_dismissed: &DismissedPile,
    opp_decks: &[DeckBuf; MAX_PLAYERS],
    opp_dismissed: &[DismissedPile; MAX_PLAYERS],
    market: &[Option<CardInstance>],
    critics_choice: Option<u8>,
    num_players: usize,
    mut tied_opp_mask: u8,
    tb_seed: u64,
) -> f64 {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(tb_seed);
    let hero_cc = if critics_choice == Some(hero as u8) {
        CRITICS_CHOICE_BONUS
    } else {
        0
    };

    for _ in 0..MAX_TIEBREAKER_REFLIPS {
        let my_score = roll_single_player(registry, hero_deck, hero_dismissed, market, &mut rng, hero_cc);
        let mut best_opp = i16::MIN;
        let mut next_tied_mask: u8 = 0;

        for s in 0..num_players {
            if s == hero || (tied_opp_mask & (1u8 << s)) == 0 {
                continue;
            }
            let occ = if critics_choice == Some(s as u8) {
                CRITICS_CHOICE_BONUS
            } else {
                0
            };
            let os = roll_single_player(registry, &opp_decks[s], &opp_dismissed[s], market, &mut rng, occ);
            if os > best_opp {
                best_opp = os;
                next_tied_mask = 1u8 << s;
            } else if os == best_opp {
                next_tied_mask |= 1u8 << s;
            }
        }

        if my_score > best_opp {
            return 1.0;
        } else if my_score < best_opp {
            return 0.0;
        }
        tied_opp_mask = next_tied_mask;
    }

    // Extremely rare deterministic tie: split win equity evenly among tied seats.
    1.0 / ((tied_opp_mask.count_ones() + 1) as f64)
}

fn evaluate_candidate_joint(
    registry: &CardRegistry,
    hero: usize,
    num_players: usize,
    critics_choice: Option<u8>,
    cand: &TurnCandidate,
    rollouts: u32,
    seed: u64,
) -> CandidateEval {
    let mut wins: f64 = 0.0;
    let mut sum_fame: f64 = 0.0;
    let mut sum_fame_sq: f64 = 0.0;
    let mut sum_margin: f64 = 0.0;
    let mut ge_30: u32 = 0;

    let mut grids = [PlayerGrid::new(); MAX_PLAYERS];
    let mut decks_rem = [0usize; MAX_PLAYERS];
    let mut dismissed_buf = [DismissedPile::new(); MAX_PLAYERS];
    let mut scores = [0i16; MAX_PLAYERS];

    let needs_toon = (0..num_players).any(|s| deck_uses_toon_deck(&cand.final_decks[s]));
    for r in 0..rollouts {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(splitmix64(seed ^ (r as u64)));
        let mut active_mask: u8 = (1u8 << num_players) - 1;
        let mut toon = cand.final_toon_deck;
        if needs_toon {
            toon.shuffle(&mut rng);
        }

        for tb in 0..=MAX_TIEBREAKER_REFLIPS {
            for s in 0..num_players {
                if (active_mask & (1u8 << s)) == 0 {
                    continue;
                }
                let mut d = cand.final_decks[s];
                d.shuffle(&mut rng);
                grids[s].clear();
                dismissed_buf[s] = cand.final_dismissed[s];
                let _ = execute_player_flip(
                    registry,
                    &mut d,
                    &mut grids[s],
                    &mut dismissed_buf[s],
                    Some(&mut toon),
                );
                decks_rem[s] = d.len();
            }

            let mut best_score = i16::MIN;
            let mut next_mask: u8 = 0;
            let mut best_opp = i16::MIN;

            for s in 0..num_players {
                if (active_mask & (1u8 << s)) == 0 {
                    continue;
                }
                let mut others: [&PlayerGrid; MAX_PLAYERS] = [&grids[0]; MAX_PLAYERS];
                let mut olen = 0usize;
                for o in 0..num_players {
                    if o != s {
                        others[olen] = &grids[o];
                        olen += 1;
                    }
                }
                let ctx = ScoreContext {
                    market: &cand.final_market,
                    other_grids: &others[..olen],
                    own_deck_remaining: decks_rem[s],
                    own_dismissed: &dismissed_buf[s],
                };
                let mut sc = score_player_grid(registry, &grids[s], &ctx);
                if critics_choice == Some(s as u8) {
                    sc += CRITICS_CHOICE_BONUS;
                }
                scores[s] = sc;
                if sc > best_score {
                    best_score = sc;
                    next_mask = 1u8 << s;
                } else if sc == best_score {
                    next_mask |= 1u8 << s;
                }
                if s != hero && sc > best_opp {
                    best_opp = sc;
                }
            }

            if tb == 0 {
                let hf = scores[hero];
                let hff = hf as f64;
                sum_fame += hff;
                sum_fame_sq += hff * hff;
                sum_margin += (hf - best_opp) as f64;
                if hf >= FINAL_FLIP_THRESHOLD {
                    ge_30 += 1;
                }
            }

            if (next_mask & (1u8 << hero)) == 0 {
                break;
            }
            if next_mask.count_ones() == 1 {
                wins += 1.0;
                break;
            }
            if tb == MAX_TIEBREAKER_REFLIPS {
                wins += 1.0 / (next_mask.count_ones() as f64);
                break;
            }
            active_mask = next_mask;
        }
    }

    let n = rollouts.max(1) as f64;
    let mean = sum_fame / n;
    let var = (sum_fame_sq / n - mean * mean).max(0.0);
    CandidateEval {
        actions: cand.actions.clone(),
        win_prob: wins / n,
        expected_fame: mean,
        expected_margin: sum_margin / n,
        fame_std: var.sqrt(),
        p_ge_30: (ge_30 as f64) / n,
    }
}

/// Evaluates a slice of deduplicated `TurnCandidate`s using `rollouts` Final-Flip MC rollouts
/// with Common Random Numbers (CRN), Critic's Choice `+3`, and exact tie-breaker re-flips.
/// Ranks strictly by `(win_prob, expected_margin, expected_fame)`.
pub fn evaluate_final_flip_candidates(
    base_state: &GameState,
    candidates: &[TurnCandidate],
    registry: &CardRegistry,
    rollouts: u32,
    seed: u64,
) -> Vec<CandidateEval> {
    if candidates.is_empty() {
        return Vec::new();
    }

    let hero = base_state.active_player as usize;
    let n = base_state.num_players as usize;
    let cc = base_state.critics_choice;
    let rollouts = rollouts.max(1);

    // Build baseline opponent post-cleanup decks to test if independent pre-rolling is exact.
    let (base_decks, base_dismissed, base_market, _) =
        build_post_cleanup_snapshot(base_state, registry);

    let mut opp_has_cross = false;
    for s in 0..n {
        if s != hero && deck_has_cross_player_card(&base_decks[s]) {
            opp_has_cross = true;
            break;
        }
    }

    // Pre-roll opponents once using CRN when opponents don't have cross-player cards.
    let mut best_opp_scores: Vec<i16> = Vec::new();
    let mut best_opp_masks: Vec<u8> = Vec::new();
    if !opp_has_cross {
        best_opp_scores.resize(rollouts as usize, i16::MIN);
        best_opp_masks.resize(rollouts as usize, 0);
        let mut opp_rng = Xoshiro256PlusPlus::seed_from_u64(splitmix64(seed ^ 0x0990_0990_DEAD_BEEF));
        for r in 0..rollouts as usize {
            let mut best = i16::MIN;
            let mut mask: u8 = 0;
            for s in 0..n {
                if s == hero {
                    continue;
                }
                let occ = if cc == Some(s as u8) {
                    CRITICS_CHOICE_BONUS
                } else {
                    0
                };
                let sc = roll_single_player(
                    registry,
                    &base_decks[s],
                    &base_dismissed[s],
                    &base_market,
                    &mut opp_rng,
                    occ,
                );
                if sc > best {
                    best = sc;
                    mask = 1u8 << s;
                } else if sc == best {
                    mask |= 1u8 << s;
                }
            }
            best_opp_scores[r] = best;
            best_opp_masks[r] = mask;
        }
    }

    let hero_cc = if cc == Some(hero as u8) {
        CRITICS_CHOICE_BONUS
    } else {
        0
    };
    let hero_seed = splitmix64(seed ^ 0xBEEF_CAFE_1234_5678);

    let mut evals: Vec<CandidateEval> = Vec::with_capacity(candidates.len());

    for cand in candidates {
        let hero_cross = deck_has_cross_player_card(&cand.final_decks[hero]);
        let mut opp_modified = false;
        if !opp_has_cross && !hero_cross {
            for s in 0..n {
                if s != hero
                    && (cand.final_decks[s] != base_decks[s]
                        || cand.final_dismissed[s] != base_dismissed[s])
                {
                    opp_modified = true;
                    break;
                }
            }
        }

        if opp_has_cross || hero_cross || opp_modified {
            evals.push(evaluate_candidate_joint(
                registry, hero, n, cc, cand, rollouts, seed,
            ));
        } else {
            let mut hero_rng = Xoshiro256PlusPlus::seed_from_u64(hero_seed);
            let mut wins: f64 = 0.0;
            let mut sum_fame: f64 = 0.0;
            let mut sum_fame_sq: f64 = 0.0;
            let mut sum_margin: f64 = 0.0;
            let mut ge_30: u32 = 0;

            for r in 0..rollouts as usize {
                let my_score = roll_single_player(
                    registry,
                    &cand.final_decks[hero],
                    &cand.final_dismissed[hero],
                    &cand.final_market,
                    &mut hero_rng,
                    hero_cc,
                );
                let bo = best_opp_scores[r];
                let mf = my_score as f64;
                sum_fame += mf;
                sum_fame_sq += mf * mf;
                sum_margin += (my_score - bo) as f64;
                if my_score >= FINAL_FLIP_THRESHOLD {
                    ge_30 += 1;
                }
                if my_score > bo {
                    wins += 1.0;
                } else if my_score == bo {
                    let tb_seed = splitmix64(seed ^ ((r as u64).wrapping_mul(0x9e3779b97f4a7c15)));
                    wins += resolve_independent_tiebreaker(
                        registry,
                        hero,
                        &cand.final_decks[hero],
                        &cand.final_dismissed[hero],
                        &base_decks,
                        &base_dismissed,
                        &cand.final_market,
                        cc,
                        n,
                        best_opp_masks[r],
                        tb_seed,
                    );
                }
            }

            let nf = rollouts as f64;
            let mean = sum_fame / nf;
            let var = (sum_fame_sq / nf - mean * mean).max(0.0);
            evals.push(CandidateEval {
                actions: cand.actions.clone(),
                win_prob: wins / nf,
                expected_fame: mean,
                expected_margin: sum_margin / nf,
                fame_std: var.sqrt(),
                p_ge_30: (ge_30 as f64) / nf,
            });
        }
    }

    evals.sort_by(|a, b| {
        b.win_prob
            .total_cmp(&a.win_prob)
            .then_with(|| b.expected_margin.total_cmp(&a.expected_margin))
            .then_with(|| b.expected_fame.total_cmp(&a.expected_fame))
            .then_with(|| a.actions.len().cmp(&b.actions.len()))
    });

    evals
}

/// Full Final-Flip Solver entry point: enumerates and deduplicates all legal full-turn
/// action sequences for the active player, evaluates each with `rollouts` Final-Flip MC
/// rollouts (with Critic's Choice `+3` and tie-breaker re-flips), and ranks strictly by
/// win probability (with expected Fame margin as tie-break).
pub fn solve_final_flip(
    state: &GameState,
    registry: &CardRegistry,
    rollouts: u32,
    seed: u64,
) -> FinalFlipSolution {
    let search_state = sanitize_search_state(state, seed);
    let (candidates, total_explored) =
        enumerate_market_turn_candidates(&search_state, registry, 512);
    let unique_candidates = candidates.len();
    let ranked =
        evaluate_final_flip_candidates(&search_state, &candidates, registry, rollouts, seed);
    FinalFlipSolution {
        candidates: ranked,
        total_sequences_explored: total_explored,
        unique_candidates,
        rollouts_per_candidate: rollouts,
    }
}
