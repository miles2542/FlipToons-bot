use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::sync::Arc;

use crate::bot::Bot;
use crate::card::{CardId, CardRegistry, NUM_CARDS};
use crate::deck::{CardInstance, DeckBuf, DismissedPile};
use crate::flip::{execute_player_flip, score_player_grid, ScoreContext};
use crate::grid::PlayerGrid;
use crate::nn::PolicyValueNet;
use crate::rl::{
    decode_canonical_action, encode_observation_with_raccoon, evaluate_terminal_win_probs,
    fill_action_mask_with_raccoon, final_flips_are_independent, rl_subphase_of,
    solve_independent_tie_dp, RlState, RlSubphase, ACT_PASS, ACT_RACCOON_PILE_START, FAME_BINS,
    FAME_MIN, F_GLOBAL, F_SEAT, NUM_ACTIONS,
};
use crate::rng::{splitmix64, SplitRng, Xoshiro256PlusPlus};
use crate::solver::{evaluate_deck_flip_ev, sanitize_search_state, FlipStats};
use crate::state::{
    Action, GameState, Phase, SubPhase, CRITICS_CHOICE_BONUS, FINAL_FLIP_THRESHOLD, MAX_MARKET_SLOTS,
    MAX_PLAYERS,
};

const MAX_NN_BATCH: usize = 64;
const GUMBEL_EPS: f64 = 1e-12;

#[derive(Clone, Copy, Debug)]
pub struct SearchConfig {
    /// Rollouts for current-deck Flip EV during `advise_instant`.
    pub instant_flip_rollouts: u32,
    /// Number of root candidate prefixes seeded for Sequential Halving (spec: 6–8).
    pub root_k: usize,
    /// Sequential Halving incremental rollout schedule (spec: `[16, 32, 64]` for `8 -> 4 -> 2`).
    pub halving_schedule: [u32; 3],
    /// Ratio-pruned softmax temperature for opponent Gumbel-Max rollouts (spec: `0.20`, `0.0` = greedy).
    pub opp_tau: f32,
    /// Minimum policy probability ratio relative to `pi_max` (spec: `0.15`).
    pub opp_ratio_min: f32,
    /// Maximum top actions kept in opponent ratio-pruned softmax (spec: `3`).
    pub opp_top_k: usize,
    /// Stage-1 prior stabilizer `c_prior * log pi(c)` (spec: `0.005–0.01`).
    pub c_prior: f64,
    /// Final Flips evaluated at terminal leaves when `num_opponents_yet_to_act > 0` (spec: `16–32`).
    pub leaf_final_flips: u32,
    /// Opponent 1D PMF rollouts when `num_opponents_yet_to_act == 0` on Final Market Turn (spec: `10_000`).
    pub final_opp_pmf_flips: u32,
    /// Self 1D PMF rollouts per candidate when `num_opponents_yet_to_act == 0` on Final Market Turn (spec: `2_000`).
    pub final_hero_pmf_flips: u32,
    /// Joint rollouts per candidate when Final Flips are coupled or opponent deck was modified.
    pub final_joint_flips: u32,
    /// Maximum deduplicated prefixes enumerated during Final Market Turn (`num_opponents_yet_to_act == 0`).
    pub max_final_candidates: usize,
    /// Maximum deduplicated prefixes enumerated during earlier turns before root seeding.
    pub max_prefix_candidates: usize,
    /// Extra rollout multiplier when `num_opponents_yet_to_act == 0` on earlier turns (seat-adaptive boost).
    pub last_seat_boost_num: u32,
    pub last_seat_boost_den: u32,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            instant_flip_rollouts: 256,
            root_k: 8,
            halving_schedule: [16, 32, 64],
            opp_tau: 0.20,
            opp_ratio_min: 0.15,
            opp_top_k: 3,
            c_prior: 0.007,
            leaf_final_flips: 24,
            final_opp_pmf_flips: 10_000,
            final_hero_pmf_flips: 2_000,
            final_joint_flips: 512,
            max_final_candidates: 48,
            max_prefix_candidates: 96,
            last_seat_boost_num: 3,
            last_seat_boost_den: 2,
        }
    }
}

impl SearchConfig {
    /// Lighter preset for fast multi-hundred-game CLI CRN benchmarks.
    pub fn fast_bench() -> Self {
        Self {
            instant_flip_rollouts: 64,
            root_k: 6,
            halving_schedule: [8, 16, 32],
            opp_tau: 0.20,
            opp_ratio_min: 0.15,
            opp_top_k: 3,
            c_prior: 0.007,
            leaf_final_flips: 16,
            final_opp_pmf_flips: 2_000,
            final_hero_pmf_flips: 500,
            final_joint_flips: 256,
            max_final_candidates: 32,
            max_prefix_candidates: 64,
            last_seat_boost_num: 1,
            last_seat_boost_den: 1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct InstantActionAdvice {
    pub canonical_action: usize,
    pub action: Action,
    pub policy_prob: f32,
    pub logit: f32,
}

#[derive(Clone, Debug)]
pub struct InstantAdvice {
    pub active_player: u8,
    pub num_players: u8,
    pub is_final_market_turn: bool,
    pub v_vec: [f32; MAX_PLAYERS],
    pub hero_win_prob: f32,
    pub flip_stats: FlipStats,
    pub top_actions: Vec<InstantActionAdvice>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchMode {
    FinalMarketExactPmf,
    FinalMarketOpponentRollout,
    Expectimax1Ply,
    SingleLegalAction,
}

#[derive(Clone, Debug)]
pub struct SearchCandidateAdvice {
    pub actions: Vec<Action>,
    pub win_prob: f64,
    pub score: f64,
    pub log_prior: f32,
    pub rollouts: u32,
    pub truncated_at_reveal: bool,
    pub flip_stats: Option<FlipStats>,
}

#[derive(Clone, Debug)]
pub struct SearchAdvice {
    pub mode: SearchMode,
    pub active_player: u8,
    pub num_players: u8,
    pub is_final_market_turn: bool,
    pub num_opponents_yet_to_act: usize,
    pub v_vec: [f32; MAX_PLAYERS],
    pub current_flip_stats: FlipStats,
    pub total_rollouts: u32,
    pub nn_evals: u32,
    pub stopped_early: bool,
    pub candidates: Vec<SearchCandidateAdvice>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrefixArchetype {
    PassOnly,
    HireOnly,
    DismissOnly,
    HireAndDismiss,
    Other,
}

#[derive(Clone, Debug)]
struct PrefixCandidate {
    actions: Vec<Action>,
    post_state: GameState,
    truncated_at_reveal: bool,
    log_prior: f32,
    archetype: PrefixArchetype,
}

#[inline]
pub fn is_final_market_turn(state: &GameState) -> bool {
    state.phase == Phase::Market && (state.final_flip_triggered || state.market_count() == 0)
}

#[inline]
pub fn count_opponents_yet_to_act(state: &GameState) -> usize {
    let hero = state.active_player as usize;
    let n = state.num_players as usize;
    let mut c = 0usize;
    for s in 0..n {
        if s != hero && !state.players[s].acted_this_market {
            c += 1;
        }
    }
    c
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
fn legal_softmax(logits: &[f32; NUM_ACTIONS], mask: &[bool; NUM_ACTIONS]) -> [f32; NUM_ACTIONS] {
    let mut max_l = f32::NEG_INFINITY;
    for i in 0..NUM_ACTIONS {
        if mask[i] && logits[i] > max_l {
            max_l = logits[i];
        }
    }
    let mut probs = [0.0f32; NUM_ACTIONS];
    if !max_l.is_finite() {
        return probs;
    }
    let mut sum = 0.0f32;
    for i in 0..NUM_ACTIONS {
        if mask[i] {
            let e = (logits[i] - max_l).exp();
            probs[i] = e;
            sum += e;
        }
    }
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for i in 0..NUM_ACTIONS {
            if mask[i] {
                probs[i] *= inv;
            }
        }
    }
    probs
}

/// Instant pass (`< 20 ms` in WASM): single-pass NN policy top-K + `V_vec` win probabilities
/// + current owned-deck Flip EV (`E[Fame]`, `Std`, `P(>=30)`).
pub fn advise_instant(
    state: &GameState,
    registry: &CardRegistry,
    net: &PolicyValueNet,
    config: &SearchConfig,
    top_k: usize,
    seed: u64,
) -> InstantAdvice {
    let hero = state.active_player as usize;
    let n = state.num_players;

    let mut x_seat = [[0.0f32; F_SEAT]; MAX_PLAYERS];
    let mut x_global = [0.0f32; F_GLOBAL];
    let mut seat_mask = [false; MAX_PLAYERS];
    encode_observation_with_raccoon(state, registry, None, &mut x_seat, &mut x_global, &mut seat_mask);

    let subphase = rl_subphase_of(state, None);
    let mut logits = [0.0f32; NUM_ACTIONS];
    let mut rel_v = [0.0f32; MAX_PLAYERS];
    net.forward_one(&x_seat, &x_global, &seat_mask, subphase, &mut logits, &mut rel_v);
    let v_vec = rotate_v_vec_to_absolute(&rel_v, state.active_player, n);

    let mut mask = [false; NUM_ACTIONS];
    fill_action_mask_with_raccoon(state, registry, None, &mut mask);
    let probs = legal_softmax(&logits, &mask);

    let mut scored: Vec<(usize, f32, f32)> = Vec::new();
    for i in 0..NUM_ACTIONS {
        if mask[i] {
            scored.push((i, probs[i], logits[i]));
        }
    }
    scored.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| b.2.total_cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut top_actions = Vec::with_capacity(top_k.min(scored.len()));
    for (act_id, prob, logit) in scored.into_iter().take(top_k.max(1)) {
        let engine_act = if subphase == RlSubphase::RaccoonPile && act_id != ACT_PASS {
            let rel_seat = act_id - ACT_RACCOON_PILE_START;
            let abs_pile = ((hero + rel_seat) % (n as usize)) as u8;
            let mut cmask = [false; NUM_ACTIONS];
            fill_action_mask_with_raccoon(state, registry, Some(abs_pile), &mut cmask);
            let mut cx_seat = [[0.0f32; F_SEAT]; MAX_PLAYERS];
            let mut cx_global = [0.0f32; F_GLOBAL];
            let mut csm = [false; MAX_PLAYERS];
            encode_observation_with_raccoon(
                state,
                registry,
                Some(abs_pile),
                &mut cx_seat,
                &mut cx_global,
                &mut csm,
            );
            let mut clogits = [0.0f32; NUM_ACTIONS];
            let mut cv = [0.0f32; MAX_PLAYERS];
            net.forward_one(&cx_seat, &cx_global, &csm, RlSubphase::RaccoonCard, &mut clogits, &mut cv);
            let mut best_c = ACT_PASS;
            let mut best_cl = f32::NEG_INFINITY;
            for i in 0..NUM_ACTIONS {
                if cmask[i] && clogits[i] > best_cl {
                    best_cl = clogits[i];
                    best_c = i;
                }
            }
            decode_canonical_action(state, registry, Some(abs_pile), best_c).ok()
        } else {
            decode_canonical_action(state, registry, None, act_id).ok()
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

/// Gumbel-Max opponent action selector with ratio-pruned softmax (`tau`, mask `< ratio_min * pi_max`, top-K).
/// Deterministic for a given `(rollout_seed, seat, market_action_index, subphase_id, action_id)`.
pub fn select_gumbel_crn_action(
    logits: &[f32; NUM_ACTIONS],
    mask: &[bool; NUM_ACTIONS],
    rollout_seed: u64,
    seat: u8,
    market_action_index: u8,
    subphase: RlSubphase,
    tau: f32,
    ratio_min: f32,
    top_k: usize,
) -> usize {
    let mut best_greedy = 0usize;
    let mut max_logit = f32::NEG_INFINITY;
    for i in 0..NUM_ACTIONS {
        if mask[i] && logits[i] > max_logit {
            max_logit = logits[i];
            best_greedy = i;
        }
    }
    if tau <= 0.0 || !max_logit.is_finite() {
        return best_greedy;
    }

    // 1. Ratio-prune: mask actions with pi(a) < ratio_min * pi_max <=> exp(l_a - max_l) < ratio_min.
    let mut candidates: [(usize, f32); NUM_ACTIONS] = [(0, f32::NEG_INFINITY); NUM_ACTIONS];
    let mut count = 0usize;
    let ln_ratio = if ratio_min > 0.0 {
        ratio_min.ln()
    } else {
        f32::NEG_INFINITY
    };
    for i in 0..NUM_ACTIONS {
        if mask[i] && (logits[i] - max_logit) >= ln_ratio {
            candidates[count] = (i, logits[i]);
            count += 1;
        }
    }
    if count <= 1 {
        return best_greedy;
    }

    // 2. Keep top-K by logit (descending, tie-break by action_id ascending).
    candidates[..count].sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let keep = count.min(top_k.max(1));

    // 3. Add Gumbel(0,1) noise keyed by (rollout_seed, seat, market_action_index, subphase_id, action_id).
    let inv_tau = 1.0f64 / (tau as f64);
    let sub_u64 = subphase as u8 as u64;
    let base_key = rollout_seed
        ^ ((seat as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ ((market_action_index as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        ^ (sub_u64.wrapping_mul(0x94D0_49BB_1331_11EB));

    let mut chosen = candidates[0].0;
    let mut best_perturbed = f64::NEG_INFINITY;
    for &(act_id, logit) in &candidates[..keep] {
        let h = splitmix64(base_key ^ ((act_id as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)));
        // Map 53 bits to (0, 1) strictly bounded away from 0 and 1.
        let u = (((h >> 11) as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64));
        let u = u.clamp(GUMBEL_EPS, 1.0 - GUMBEL_EPS);
        let gumbel = -(-u.ln()).ln();
        let val = (logit as f64) * inv_tau + gumbel;
        if val > best_perturbed {
            best_perturbed = val;
            chosen = act_id;
        }
    }
    chosen
}

// ============================================================================
// Deduplicated Canonical Prefix Enumeration (Truncated at Mid-Turn Reveals)
// ============================================================================

#[inline]
fn fnv_mix(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(0x0000_0100_0000_01B3)
}

fn deck_counts(deck: &DeckBuf) -> [u8; NUM_CARDS] {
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

fn dismissed_counts(dismissed: &DismissedPile) -> [u8; NUM_CARDS] {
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

fn prefix_state_hash(state: &GameState, hero: usize, truncated: bool) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    h = fnv_mix(h, truncated as u64);
    if truncated {
        let p = &state.players[hero];
        h = fnv_mix(h, p.actions_remaining as u64);
        h = fnv_mix(h, p.spendable_fame as u16 as u64);
        h = fnv_mix(h, rl_subphase_of(state, None) as u8 as u64);
    }
    for seat in 0..state.num_players as usize {
        h = fnv_mix(h, 0x100 + seat as u64);
        let mut owned = deck_counts(&state.players[seat].deck);
        for stack in &state.players[seat].grid.stacks {
            for gc in stack.as_slice() {
                if gc.card.is_valid() {
                    owned[gc.card.index()] += 1;
                }
            }
        }
        h = hash_counts(h, &owned);
        h = fnv_mix(h, 0x200 + seat as u64);
        h = hash_counts(h, &dismissed_counts(&state.players[seat].dismissed));
    }
    for (slot, m) in state.market.iter().enumerate() {
        let cid = m.map(|c| c.card.0 as u64).unwrap_or(255);
        h = fnv_mix(h, 0x300 | ((slot as u64) << 8) | cid);
    }
    h
}

fn intermediate_prefix_hash(state: &GameState, hero: usize) -> u64 {
    let mut h = prefix_state_hash(state, hero, true);
    // Include hero grid layout since dismiss costs depend on Ladybug/Donkey slot positions.
    for (s_idx, stack) in state.players[hero].grid.stacks.iter().enumerate() {
        for (d_idx, gc) in stack.as_slice().iter().enumerate() {
            let v = ((s_idx as u64) << 16)
                | ((d_idx as u64) << 12)
                | ((gc.face_down as u64) << 8)
                | (gc.card.0 as u64);
            h = fnv_mix(h, v);
        }
    }
    if let SubPhase::HorseMarketCycle { market_slot, .. } = state.subphase {
        h = fnv_mix(
            h,
            0x7000 | ((market_slot as u64) << 8) | (state.horse_discard_mask as u64),
        );
    }
    h
}

fn classify_archetype(actions: &[Action]) -> PrefixArchetype {
    let mut has_hire = false;
    let mut has_dismiss = false;
    let mut all_pass = true;
    for a in actions {
        match a {
            Action::HireMarketSlot(_) | Action::CrowChoose(Some(_)) | Action::RaccoonChoose(Some(_)) => {
                has_hire = true;
                all_pass = false;
            }
            Action::DismissGridCard { .. } | Action::TargetGridCard(Some(_)) => {
                has_dismiss = true;
                all_pass = false;
            }
            Action::PassMarketTurn
            | Action::CrowChoose(None)
            | Action::TargetGridCard(None)
            | Action::RaccoonChoose(None) => {}
            _ => {
                all_pass = false;
            }
        }
    }
    if all_pass {
        PrefixArchetype::PassOnly
    } else if has_hire && has_dismiss {
        PrefixArchetype::HireAndDismiss
    } else if has_hire {
        PrefixArchetype::HireOnly
    } else if has_dismiss {
        PrefixArchetype::DismissOnly
    } else {
        PrefixArchetype::Other
    }
}

fn step_reveals_hidden(state: &GameState, action: Action, next: &GameState) -> bool {
    if matches!(action, Action::PigPlaceInDeck(None)) {
        return true;
    }
    let toon_drew = next.toon_deck.len() < state.toon_deck.len();
    if !toon_drew {
        return false;
    }
    let is_crow_hire = matches!(action, Action::CrowChoose(Some(_)));
    let is_horse_last = matches!(
        state.subphase,
        SubPhase::HorseMarketCycle { market_slot, .. } if (market_slot as usize) + 1 >= state.market_slot_count()
    );
    is_crow_hire || is_horse_last
}

struct PrefixHeapNode {
    log_prior: f32,
    seq_id: u32,
    is_leaf: bool,
    truncated_at_reveal: bool,
    state: GameState,
    path: Vec<Action>,
}

impl PartialEq for PrefixHeapNode {
    fn eq(&self, other: &Self) -> bool {
        self.log_prior.to_bits() == other.log_prior.to_bits()
            && self.is_leaf == other.is_leaf
            && self.seq_id == other.seq_id
    }
}

impl Eq for PrefixHeapNode {}

impl Ord for PrefixHeapNode {
    fn cmp(&self, other: &Self) -> Ordering {
        self.log_prior
            .total_cmp(&other.log_prior)
            .then_with(|| self.is_leaf.cmp(&other.is_leaf))
            .then_with(|| other.seq_id.cmp(&self.seq_id))
    }
}

impl PartialOrd for PrefixHeapNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn step_log_prior(
    cur: &GameState,
    act: Action,
    probs: &[f32; NUM_ACTIONS],
    registry: &CardRegistry,
    net: &PolicyValueNet,
    raccoon_cache: &mut [Option<[f32; NUM_ACTIONS]>; MAX_PLAYERS],
    nn_evals: &mut u32,
) -> f32 {
    let eps = 1e-7f32;
    if let (SubPhase::RaccoonHire { .. }, Action::RaccoonChoose(Some((owner, _)))) =
        (cur.subphase, act)
    {
        if crate::rl::effective_raccoon_pile(cur, None).is_none() {
            let n_p = cur.num_players as usize;
            let rel = ((owner as usize) + n_p - (cur.active_player as usize)) % n_p;
            let p_pile = probs[crate::rl::ACT_RACCOON_PILE_START + rel].max(eps);
            let probs2 = if let Some(cached) = raccoon_cache[owner as usize] {
                cached
            } else {
                let mut xs2 = [[0.0f32; F_SEAT]; MAX_PLAYERS];
                let mut xg2 = [0.0f32; F_GLOBAL];
                let mut sm2 = [false; MAX_PLAYERS];
                encode_observation_with_raccoon(
                    cur,
                    registry,
                    Some(owner),
                    &mut xs2,
                    &mut xg2,
                    &mut sm2,
                );
                let sub2 = rl_subphase_of(cur, Some(owner));
                let mut logits2 = [0.0f32; NUM_ACTIONS];
                let mut vv2 = [0.0f32; MAX_PLAYERS];
                net.forward_one(&xs2, &xg2, &sm2, sub2, &mut logits2, &mut vv2);
                *nn_evals += 1;
                let mut mask2 = [false; NUM_ACTIONS];
                fill_action_mask_with_raccoon(cur, registry, Some(owner), &mut mask2);
                let p2 = legal_softmax(&logits2, &mask2);
                raccoon_cache[owner as usize] = Some(p2);
                p2
            };
            if let Some(cid) = crate::rl::encode_canonical_action(cur, act) {
                let p_card = probs2[cid].max(eps);
                return (p_pile * p_card).max(eps).ln();
            }
            return 0.0;
        }
    }
    if let Some(cid) = crate::rl::encode_canonical_action(cur, act) {
        probs[cid].max(eps).ln()
    } else {
        0.0
    }
}

/// Policy-guided best-first enumeration of deduplicated canonical post-state prefixes.
/// Expanding in descending `log_prior` order ensures the highest-prior action order is kept
/// per post-state and prevents high-prior moves from being truncated by `max_candidates`.
fn enumerate_prefix_candidates(
    sanitized_root: &GameState,
    registry: &CardRegistry,
    net: &PolicyValueNet,
    root_probs: &[f32; NUM_ACTIONS],
    max_candidates: usize,
) -> (Vec<PrefixCandidate>, u32) {
    let hero = sanitized_root.active_player;
    let mut candidates: Vec<PrefixCandidate> = Vec::new();
    let mut seen_leaves: HashSet<u64> = HashSet::new();
    let mut seen_intermediate: HashSet<u64> = HashSet::new();
    let mut nn_evals = 0u32;

    // Non-MarketAction standalone subphases (e.g. AfterFlip CrowHire or SkunkDismiss).
    if sanitized_root.phase == Phase::AfterFlip
        || matches!(sanitized_root.subphase, SubPhase::SkunkDismiss { .. })
    {
        let mut raccoon_cache: [Option<[f32; NUM_ACTIONS]>; MAX_PLAYERS] = [None; MAX_PLAYERS];
        let mut scored: Vec<(f32, Action)> = sanitized_root
            .legal_actions(registry, false)
            .into_iter()
            .map(|a| {
                let lp = step_log_prior(
                    sanitized_root,
                    a,
                    root_probs,
                    registry,
                    net,
                    &mut raccoon_cache,
                    &mut nn_evals,
                );
                (lp, a)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (lp, action) in scored {
            let mut next = *sanitized_root;
            if next.apply_action(registry, action).is_ok() {
                let rev = step_reveals_hidden(sanitized_root, action, &next);
                let lhash = prefix_state_hash(&next, hero as usize, rev);
                if seen_leaves.insert(lhash) {
                    let acts = vec![action];
                    let arch = classify_archetype(&acts);
                    candidates.push(PrefixCandidate {
                        actions: acts,
                        post_state: next,
                        truncated_at_reveal: rev,
                        log_prior: lp,
                        archetype: arch,
                    });
                }
            }
        }
        return (candidates, nn_evals);
    }

    let max_expansions = max_candidates.clamp(24, 48);
    let mut expansions = 0usize;
    let mut seq_counter = 0u32;
    let mut heap: BinaryHeap<PrefixHeapNode> = BinaryHeap::with_capacity(64);
    heap.push(PrefixHeapNode {
        log_prior: 0.0,
        seq_id: 0,
        is_leaf: false,
        truncated_at_reveal: false,
        state: *sanitized_root,
        path: Vec::new(),
    });

    while let Some(node) = heap.pop() {
        if candidates.len() >= max_candidates {
            break;
        }
        if node.is_leaf {
            let lhash = prefix_state_hash(&node.state, hero as usize, node.truncated_at_reveal);
            if seen_leaves.insert(lhash) {
                let arch = classify_archetype(&node.path);
                candidates.push(PrefixCandidate {
                    actions: node.path,
                    post_state: node.state,
                    truncated_at_reveal: node.truncated_at_reveal,
                    log_prior: node.log_prior,
                    archetype: arch,
                });
            }
            continue;
        }

        if expansions >= max_expansions {
            continue;
        }

        let cur = node.state;
        let ihash = intermediate_prefix_hash(&cur, hero as usize);
        if !seen_intermediate.insert(ihash) {
            continue;
        }
        expansions += 1;

        let probs = if node.path.is_empty() {
            *root_probs
        } else {
            let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
            let mut xg = [0.0f32; F_GLOBAL];
            let mut sm = [false; MAX_PLAYERS];
            encode_observation_with_raccoon(&cur, registry, None, &mut xs, &mut xg, &mut sm);
            let sub = rl_subphase_of(&cur, None);
            let mut logits = [0.0f32; NUM_ACTIONS];
            let mut vv = [0.0f32; MAX_PLAYERS];
            net.forward_one(&xs, &xg, &sm, sub, &mut logits, &mut vv);
            nn_evals += 1;
            let mut mask = [false; NUM_ACTIONS];
            fill_action_mask_with_raccoon(&cur, registry, None, &mut mask);
            legal_softmax(&logits, &mask)
        };

        // Branch A canonical deduplication: keep minimum-cost (and lowest auto-dismiss priority)
        // legal grid copy per card_id, matching rl::resolve_grid_target.
        let mut legal_actions = cur.legal_actions(registry, false);
        legal_actions.sort_by_key(|&act| match act {
            Action::DismissGridCard { slot_idx, depth } => {
                let grid = &cur.players[hero as usize].grid;
                let cost = grid.dismiss_cost(registry, slot_idx, depth).unwrap_or(i16::MAX);
                let auto_prio = grid.stacks[slot_idx]
                    .get(depth)
                    .map(|gc| {
                        let def = registry.get(gc.card);
                        if matches!(
                            def.after_market,
                            crate::card::AfterMarketKind::DismissSelfIfLowerRow
                        ) && crate::grid::is_lower_row(slot_idx)
                        {
                            1u8
                        } else {
                            0u8
                        }
                    })
                    .unwrap_or(0);
                (0u8, cost, auto_prio, slot_idx, depth)
            }
            Action::TargetGridCard(Some((slot_idx, depth))) => {
                let grid = &cur.players[hero as usize].grid;
                let auto_prio = grid.stacks[slot_idx]
                    .get(depth)
                    .map(|gc| {
                        let def = registry.get(gc.card);
                        if matches!(
                            def.after_market,
                            crate::card::AfterMarketKind::DismissSelfIfLowerRow
                        ) && crate::grid::is_lower_row(slot_idx)
                        {
                            1u8
                        } else {
                            0u8
                        }
                    })
                    .unwrap_or(0);
                (0u8, 0i16, auto_prio, slot_idx, depth)
            }
            Action::HireMarketSlot(slot) | Action::CrowChoose(Some(slot)) => {
                (1u8, slot as i16, 0u8, slot, 0usize)
            }
            _ => (2u8, 0i16, 0u8, 0usize, 0usize),
        });

        let mut seen_raccoon_types: HashSet<(u8, u8)> = HashSet::new();
        let mut seen_grid_card_ids: HashSet<u8> = HashSet::new();
        let mut seen_hire_card_ids: HashSet<u8> = HashSet::new();
        let mut raccoon_cache: [Option<[f32; NUM_ACTIONS]>; MAX_PLAYERS] = [None; MAX_PLAYERS];

        for action in legal_actions {
            match action {
                Action::HireMarketSlot(slot) | Action::CrowChoose(Some(slot)) => {
                    if let Some(inst) = cur.market[slot] {
                        if !seen_hire_card_ids.insert(inst.card.0) {
                            continue;
                        }
                    }
                }
                Action::DismissGridCard { slot_idx, depth } => {
                    if cur.is_guaranteed_free_after_market_dismiss(
                        registry,
                        hero as usize,
                        slot_idx,
                        depth,
                    ) {
                        continue;
                    }
                    if let Some(gc) = cur.players[hero as usize].grid.stacks[slot_idx].get(depth) {
                        if !seen_grid_card_ids.insert(gc.card.0) {
                            continue;
                        }
                    }
                }
                Action::TargetGridCard(Some((slot_idx, depth))) => {
                    if let Some(gc) = cur.players[hero as usize].grid.stacks[slot_idx].get(depth) {
                        if !seen_grid_card_ids.insert(gc.card.0) {
                            continue;
                        }
                    }
                }
                Action::RaccoonChoose(Some((owner, idx))) => {
                    if let Some(inst) = cur.players[owner as usize].dismissed.as_slice().get(idx) {
                        if !seen_raccoon_types.insert((owner, inst.card.0)) {
                            continue;
                        }
                    }
                }
                _ => {}
            }

            let step_lp = step_log_prior(
                &cur,
                action,
                &probs,
                registry,
                net,
                &mut raccoon_cache,
                &mut nn_evals,
            );
            let mut next = cur;
            if next.apply_action(registry, action).is_ok() {
                let mut next_path = Vec::with_capacity(node.path.len() + 1);
                next_path.extend_from_slice(&node.path);
                next_path.push(action);

                let rev = step_reveals_hidden(&cur, action, &next);
                let turn_ended = next.phase != Phase::Market || next.active_player != hero;
                seq_counter = seq_counter.wrapping_add(1);
                heap.push(PrefixHeapNode {
                    log_prior: node.log_prior + step_lp,
                    seq_id: seq_counter,
                    is_leaf: turn_ended || rev,
                    truncated_at_reveal: rev && !turn_ended,
                    state: next,
                    path: next_path,
                });
            }
        }
    }

    (candidates, nn_evals)
}

/// Seeds `K` diverse root combos: top policy + best Pass/single-action + distinct Hire/Dismiss archetypes.
fn seed_root_candidates(mut all: Vec<PrefixCandidate>, k: usize) -> Vec<PrefixCandidate> {
    if all.len() <= k {
        all.sort_by(|a, b| b.log_prior.total_cmp(&a.log_prior));
        return all;
    }
    all.sort_by(|a, b| b.log_prior.total_cmp(&a.log_prior));

    let mut chosen_flags = vec![false; all.len()];
    let mut selected: Vec<PrefixCandidate> = Vec::with_capacity(k);

    // 1. Reserve at most one slot per plausible archetype (within 6 nats of best prior)
    // so dead ~1e-7 archetypes (e.g. PassOnly on a rich market) don't displace real contenders.
    let best_log_prior = all[0].log_prior;
    let min_arch_log_prior = best_log_prior - 6.0;
    let target_archetypes = [
        PrefixArchetype::PassOnly,
        PrefixArchetype::HireOnly,
        PrefixArchetype::DismissOnly,
        PrefixArchetype::HireAndDismiss,
    ];
    for arch in target_archetypes {
        if selected.len() >= k {
            break;
        }
        if let Some(pos) = all
            .iter()
            .enumerate()
            .position(|(i, c)| {
                !chosen_flags[i] && c.archetype == arch && c.log_prior >= min_arch_log_prior
            })
        {
            chosen_flags[pos] = true;
            selected.push(all[pos].clone());
        }
    }

    // 2. Fill remaining slots with highest policy prior combos.
    for (i, c) in all.into_iter().enumerate() {
        if selected.len() >= k {
            break;
        }
        if !chosen_flags[i] {
            selected.push(c);
        }
    }

    selected.sort_by(|a, b| b.log_prior.total_cmp(&a.log_prior));
    selected
}

// ============================================================================
// Event-Driven Cross-Rollout Batched Simulator (1-Ply Expectimax & Final Opp Rollouts)
// ============================================================================

struct RolloutWorker {
    cand_idx: usize,
    rollout_seed: u64,
    rl: RlState,
    market_action_counters: [u8; MAX_PLAYERS],
    needs_leaf_v: bool,
    done: bool,
    value: f64,
}

/// Advances a rollout state with CRN per-physical-card shuffle keys on `Phase::Flip`
/// until either a multi-action decision, a post-Flip decision (if `stop_after_flip`), or terminal.
fn advance_worker_crn(
    worker: &mut RolloutWorker,
    registry: &CardRegistry,
    stop_after_flip: bool,
    hero: usize,
    leaf_final_flips: u32,
) {
    loop {
        match worker.rl.game.phase {
            Phase::Flip => {
                let epoch = worker.rl.game.round;
                worker
                    .rl
                    .game
                    .run_flip_phase_with_crn(registry, worker.rollout_seed, epoch);
            }
            Phase::CheckFame => {
                let was_final = worker.rl.game.is_final_flip;
                worker.rl.game.resolve_check_fame(registry);
                if !was_final && stop_after_flip && !worker.rl.is_terminal() {
                    // Advance to first legal decision after this Flip, then evaluate V_vec(s').
                    let meta = worker.rl.advance_to_decision_or_terminal(registry);
                    if meta.done {
                        let (p_vec, _) = evaluate_terminal_win_probs(
                            &worker.rl.game,
                            registry,
                            leaf_final_flips,
                            splitmix64(worker.rollout_seed ^ 0xF10A_1F11_0000_0001),
                        );
                        worker.value = p_vec[hero] as f64;
                        worker.done = true;
                    } else {
                        worker.needs_leaf_v = true;
                    }
                    return;
                }
            }
            Phase::AfterMarket => {
                worker.rl.game.resolve_after_market(registry);
            }
            Phase::Cleanup => {
                worker.rl.game.resolve_cleanup(registry);
            }
            Phase::FinalFlip | Phase::GameOver => {
                let (p_vec, _) = evaluate_terminal_win_probs(
                    &worker.rl.game,
                    registry,
                    leaf_final_flips,
                    splitmix64(worker.rollout_seed ^ 0xF10A_1F11_0000_0002),
                );
                worker.value = p_vec[hero] as f64;
                worker.done = true;
                return;
            }
            Phase::AfterFlip | Phase::Market => {
                if worker.rl.game.subphase == SubPhase::None {
                    if worker.rl.game.phase == Phase::AfterFlip {
                        worker.rl.game.phase = Phase::Market;
                        worker.rl.game.subphase = SubPhase::MarketAction;
                        worker.rl.game.active_player = worker.rl.game.first_player;
                        continue;
                    }
                    worker.rl.game.phase = Phase::AfterMarket;
                    continue;
                }
                if !matches!(worker.rl.game.subphase, SubPhase::RaccoonHire { .. }) {
                    worker.rl.raccoon_selected_pile = None;
                }
                // Auto-skip forced 1-action states (unified step contract).
                let mut mask = [false; NUM_ACTIONS];
                worker.rl.fill_action_mask(registry, &mut mask);
                let mut count = 0usize;
                let mut sole = 0usize;
                for (i, &ok) in mask.iter().enumerate() {
                    if ok {
                        count += 1;
                        sole = i;
                    }
                }
                if count == 0 {
                    // Defensive fallback: should never happen in valid states.
                    worker.value = 1.0 / (worker.rl.game.num_players as f64);
                    worker.done = true;
                    return;
                }
                if count == 1 {
                    let _ = worker.rl.apply_single_canonical_action(registry, sole);
                    continue;
                }
                // Ready for batched NN policy query.
                return;
            }
        }
    }
}

/// Runs `num_rollouts` CRN-coupled rollouts per active candidate in `active_cands`,
/// using event-driven cross-rollout trunk batching (`B_max = 64`).
/// Returns `(total_nn_evals, stopped_early)`.
fn run_batched_rollouts(
    sanitized_root: &GameState,
    registry: &CardRegistry,
    net: &PolicyValueNet,
    candidates: &[PrefixCandidate],
    active_cands: &[usize],
    rollout_start_idx: u32,
    rollout_count: u32,
    stop_after_flip: bool,
    config: &SearchConfig,
    base_seed: u64,
    should_stop: Option<&dyn Fn() -> bool>,
    cand_win_sum: &mut [f64],
    cand_rollouts: &mut [u32],
) -> (u32, bool) {
    let hero = sanitized_root.active_player as usize;
    let n = sanitized_root.num_players as usize;
    let mut nn_evals = 0u32;
    let mut stopped_early = false;

    // Process rollouts in waves so all active candidates share the exact same CRN rollout_seeds
    // even if anytime cutoff triggers mid-stage.
    let wave_rollouts = (MAX_NN_BATCH / active_cands.len().max(1)).clamp(1, 16) as u32;
    let mut r_offset = 0u32;

    while r_offset < rollout_count {
        if let Some(check) = should_stop {
            if check() {
                stopped_early = true;
                break;
            }
        }
        let wave_len = wave_rollouts.min(rollout_count - r_offset);
        let mut workers: Vec<RolloutWorker> =
            Vec::with_capacity(active_cands.len() * (wave_len as usize));

        for dr in 0..wave_len {
            let r_idx = rollout_start_idx + r_offset + dr;
            let rollout_seed = splitmix64(base_seed ^ ((r_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));

            // Build shared CRN-permuted root for this rollout_seed.
            let mut crn_root = *sanitized_root;
            crn_root.toon_deck.shuffle_by_crn_key(rollout_seed, 0);
            for s in 0..n {
                let s_seed = splitmix64(rollout_seed ^ ((s as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)));
                crn_root.players[s].deck.shuffle_by_crn_key(s_seed, 0);
            }
            crn_root.rng = SplitRng::new(
                splitmix64(rollout_seed ^ 0x1111_2222_3333_4444),
                splitmix64(rollout_seed ^ 0x5555_6666_7777_8888),
            );

            for &ci in active_cands {
                let mut st = crn_root;
                let mut ok = true;
                for &act in &candidates[ci].actions {
                    if st.apply_action(registry, act).is_err() {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                let mut w = RolloutWorker {
                    cand_idx: ci,
                    rollout_seed,
                    rl: RlState::new(st),
                    market_action_counters: [0u8; MAX_PLAYERS],
                    needs_leaf_v: false,
                    done: false,
                    value: 0.0,
                };
                advance_worker_crn(&mut w, registry, stop_after_flip, hero, config.leaf_final_flips);
                workers.push(w);
            }
        }

        // Event-driven cross-rollout batching loop.
        let mut max_iters = 64usize;
        while max_iters > 0 {
            max_iters -= 1;
            let mut pending: Vec<usize> = Vec::new();
            for (wi, w) in workers.iter().enumerate() {
                if !w.done {
                    pending.push(wi);
                }
            }
            if pending.is_empty() {
                break;
            }

            // Evaluate pending workers in chunks of MAX_NN_BATCH.
            for chunk in pending.chunks(MAX_NN_BATCH) {
                let bsz = chunk.len();
                let mut x_seat = vec![0.0f32; bsz * MAX_PLAYERS * F_SEAT];
                let mut x_global = vec![0.0f32; bsz * F_GLOBAL];
                let mut seat_mask = vec![false; bsz * MAX_PLAYERS];
                let mut subphases = Vec::with_capacity(bsz);

                for (bi, &wi) in chunk.iter().enumerate() {
                    let w = &workers[wi];
                    let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
                    let mut xg = [0.0f32; F_GLOBAL];
                    let mut sm = [false; MAX_PLAYERS];
                    w.rl.encode_observation(registry, &mut xs, &mut xg, &mut sm);
                    for k in 0..MAX_PLAYERS {
                        let off = (bi * MAX_PLAYERS + k) * F_SEAT;
                        x_seat[off..off + F_SEAT].copy_from_slice(&xs[k]);
                    }
                    x_global[bi * F_GLOBAL..(bi + 1) * F_GLOBAL].copy_from_slice(&xg);
                    seat_mask[bi * MAX_PLAYERS..(bi + 1) * MAX_PLAYERS].copy_from_slice(&sm);
                    subphases.push(w.rl.rl_subphase());
                }

                let mut out_logits = vec![0.0f32; bsz * NUM_ACTIONS];
                let mut out_v_vec = vec![0.0f32; bsz * MAX_PLAYERS];
                net.forward_batch(
                    &x_seat,
                    &x_global,
                    &seat_mask,
                    &subphases,
                    bsz,
                    &mut out_logits,
                    &mut out_v_vec,
                );
                nn_evals += bsz as u32;

                for (bi, &wi) in chunk.iter().enumerate() {
                    let w = &mut workers[wi];
                    if w.needs_leaf_v {
                        let active = w.rl.game.active_player as usize;
                        let rel_hero = (hero + n - active) % n;
                        w.value = out_v_vec[bi * MAX_PLAYERS + rel_hero] as f64;
                        w.done = true;
                        continue;
                    }

                    let mut mask = [false; NUM_ACTIONS];
                    w.rl.fill_action_mask(registry, &mut mask);
                    let mut logits = [0.0f32; NUM_ACTIONS];
                    logits.copy_from_slice(&out_logits[bi * NUM_ACTIONS..(bi + 1) * NUM_ACTIONS]);

                    let seat = w.rl.game.active_player;
                    let act_idx = w.market_action_counters[seat as usize];
                    w.market_action_counters[seat as usize] = act_idx.saturating_add(1);

                    let chosen = select_gumbel_crn_action(
                        &logits,
                        &mask,
                        w.rollout_seed,
                        seat,
                        act_idx,
                        subphases[bi],
                        config.opp_tau,
                        config.opp_ratio_min,
                        config.opp_top_k,
                    );
                    if w.rl.apply_single_canonical_action(registry, chosen).is_err() {
                        w.value = 1.0 / (n as f64);
                        w.done = true;
                        continue;
                    }
                    advance_worker_crn(w, registry, stop_after_flip, hero, config.leaf_final_flips);
                }
            }
        }

        // Accumulate completed wave values.
        for w in &workers {
            if w.done {
                cand_win_sum[w.cand_idx] += w.value;
                cand_rollouts[w.cand_idx] += 1;
            }
        }
        r_offset += wave_len;
    }

    (nn_evals, stopped_early)
}

// ============================================================================
// Final Market Turn Exact 1D PMF Precomputation (num_opponents_yet_to_act == 0)
// ============================================================================

fn build_1d_pmf(
    registry: &CardRegistry,
    deck: &DeckBuf,
    dismissed: &DismissedPile,
    market: &[Option<CardInstance>],
    cc_bonus: i16,
    rollouts: u32,
    seed: u64,
) -> ([f64; FAME_BINS], FlipStats) {
    let mut pmf = [0.0f64; FAME_BINS];
    let m = rollouts.max(1);
    let inv_m = 1.0 / (m as f64);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut base_deck = *deck;
    base_deck.canonicalize();

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut ge_30 = 0u32;

    for _ in 0..m {
        let mut d = base_deck;
        d.shuffle(&mut rng);
        let mut grid = PlayerGrid::new();
        let mut dism = *dismissed;
        let _ = execute_player_flip(registry, &mut d, &mut grid, &mut dism, None);
        let ctx = ScoreContext {
            market,
            other_grids: &[],
            own_deck_remaining: d.len(),
            own_dismissed: &dism,
        };
        let raw_fame = score_player_grid(registry, &grid, &ctx);
        let total = raw_fame + cc_bonus;
        let bin = (total - FAME_MIN).clamp(0, (FAME_BINS - 1) as i16) as usize;
        pmf[bin] += inv_m;

        let f = raw_fame as f64;
        sum += f;
        sum_sq += f * f;
        if raw_fame >= FINAL_FLIP_THRESHOLD {
            ge_30 += 1;
        }
    }

    let mean = sum * inv_m;
    let var = (sum_sq * inv_m - mean * mean).max(0.0);
    (
        pmf,
        FlipStats {
            mean_fame: mean,
            std_fame: var.sqrt(),
            p_ge_30: (ge_30 as f64) * inv_m,
        },
    )
}

fn opponents_unmodified(
    base_decks: &[DeckBuf; MAX_PLAYERS],
    base_dismissed: &[DismissedPile; MAX_PLAYERS],
    cand_state: &GameState,
    hero: usize,
) -> bool {
    for s in 0..cand_state.num_players as usize {
        if s == hero {
            continue;
        }
        let d = build_owned_deck(cand_state, s);
        if d != base_decks[s] || cand_state.players[s].dismissed != base_dismissed[s] {
            return false;
        }
    }
    true
}

/// Full search pass implementing `.scratch/rl-v2-spec.md` §4:
/// - Final Market Turn (`num_opponents_yet_to_act == 0`): exact BFS (truncated at hidden reveals)
///   + precomputed opponent 1D PMFs when independent and un-Pigged (else joint rollouts).
/// - Final Market Turn (`num_opponents_yet_to_act > 0`): Sequential Halving over K root combos
///   with batched Gumbel-CRN opponent rollouts and `M_ff` Final Flip leaf evaluation.
/// - Earlier Turns (1-Ply Expectimax): Sequential Halving (`8 -> 4 -> 2` at `M = 16, +32, +64`,
///   seat-adaptive boost, hard anytime cutoff) with CRN coupling, stopping at first post-Flip
///   decision and reading `V_vec[my_seat_index] + c_prior * log pi(c)`.
pub fn advise_search(
    state: &GameState,
    registry: &CardRegistry,
    net: &PolicyValueNet,
    config: &SearchConfig,
    seed: u64,
    should_stop: Option<&dyn Fn() -> bool>,
) -> SearchAdvice {
    let hero = state.active_player as usize;
    let n = state.num_players as usize;
    let final_mkt = is_final_market_turn(state);
    let opps_left = count_opponents_yet_to_act(state);

    // Root NN evaluation for V_vec and step-0 policy prior.
    let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
    let mut xg = [0.0f32; F_GLOBAL];
    let mut sm = [false; MAX_PLAYERS];
    encode_observation_with_raccoon(state, registry, None, &mut xs, &mut xg, &mut sm);
    let subphase = rl_subphase_of(state, None);
    let mut root_logits = [0.0f32; NUM_ACTIONS];
    let mut rel_v = [0.0f32; MAX_PLAYERS];
    net.forward_one(&xs, &xg, &sm, subphase, &mut root_logits, &mut rel_v);
    let mut nn_evals = 1u32;
    let v_vec = rotate_v_vec_to_absolute(&rel_v, state.active_player, state.num_players);

    let mut root_mask = [false; NUM_ACTIONS];
    fill_action_mask_with_raccoon(state, registry, None, &mut root_mask);
    let root_probs = legal_softmax(&root_logits, &root_mask);

    let owned_deck = build_owned_deck(state, hero);
    let mut toon_copy = state.toon_deck;
    toon_copy.canonicalize();
    let current_flip_stats = evaluate_deck_flip_ev(
        registry,
        &owned_deck,
        &state.players[hero].dismissed,
        &state.market,
        Some(&toon_copy),
        config.instant_flip_rollouts,
        splitmix64(seed ^ 0xF11D_E000_0000_0001 ^ (hero as u64)),
    );

    // Sanitize hidden toon_deck and all players' hidden deck orders for zero-leakage search.
    let sanitized_root = sanitize_search_state(state, seed);

    // Quick check for single legal action.
    let legal = sanitized_root.legal_actions(registry, false);
    if legal.len() <= 1 {
        let mut cands = Vec::new();
        if let Some(&only) = legal.first() {
            cands.push(SearchCandidateAdvice {
                actions: vec![only],
                win_prob: v_vec[hero] as f64,
                score: v_vec[hero] as f64,
                log_prior: 0.0,
                rollouts: 0,
                truncated_at_reveal: false,
                flip_stats: Some(current_flip_stats),
            });
        }
        return SearchAdvice {
            mode: SearchMode::SingleLegalAction,
            active_player: state.active_player,
            num_players: state.num_players,
            is_final_market_turn: final_mkt,
            num_opponents_yet_to_act: opps_left,
            v_vec,
            current_flip_stats,
            total_rollouts: 0,
            nn_evals,
            stopped_early: false,
            candidates: cands,
        };
    }

    // ------------------------------------------------------------------------
    // Mode 1: Final Market Turn with num_opponents_yet_to_act == 0
    // ------------------------------------------------------------------------
    if final_mkt && opps_left == 0 {
        let (prefixes, enum_evals) = enumerate_prefix_candidates(
            &sanitized_root,
            registry,
            net,
            &root_probs,
            config.max_final_candidates,
        );
        nn_evals += enum_evals;

        // Precompute baseline opponent decks and independent 1D PMFs once.
        let mut base_decks = [DeckBuf::new(); MAX_PLAYERS];
        let mut base_dismissed = [DismissedPile::new(); MAX_PLAYERS];
        for s in 0..n {
            base_decks[s] = build_owned_deck(&sanitized_root, s);
            base_dismissed[s] = sanitized_root.players[s].dismissed;
        }
        let base_independent = final_flips_are_independent(&sanitized_root);
        let mut opp_pmfs = [[0.0f64; FAME_BINS]; MAX_PLAYERS];
        let mut turn_order_rank = [0u8; MAX_PLAYERS];
        for s in 0..n {
            turn_order_rank[s] = ((s + n - (sanitized_root.first_player as usize)) % n) as u8;
        }
        let cc_local = sanitized_root.critics_choice.map(|c| c as usize);
        let hero_cc = if sanitized_root.critics_choice == Some(hero as u8) {
            CRITICS_CHOICE_BONUS
        } else {
            0
        };

        if base_independent {
            for s in 0..n {
                if s == hero {
                    continue;
                }
                let occ = if sanitized_root.critics_choice == Some(s as u8) {
                    CRITICS_CHOICE_BONUS
                } else {
                    0
                };
                let (pmf, _) = build_1d_pmf(
                    registry,
                    &base_decks[s],
                    &base_dismissed[s],
                    &sanitized_root.market,
                    occ,
                    config.final_opp_pmf_flips,
                    splitmix64(seed ^ 0x0DD0_9999_0000_0000 ^ (s as u64)),
                );
                opp_pmfs[s] = pmf;
            }
        }

        let mut results: Vec<SearchCandidateAdvice> = Vec::with_capacity(prefixes.len());
        let mut total_rollouts = 0u32;
        let mut stopped_early = false;
        let hero_pmf_seed = splitmix64(seed ^ 0xBEEF_1D00_CAFE_0001);

        for (ci, cand) in prefixes.iter().enumerate() {
            if ci > 0 {
                if let Some(check) = should_stop {
                    if check() {
                        stopped_early = true;
                        break;
                    }
                }
            }

            if cand.truncated_at_reveal {
                // Truncated at mid-turn hidden reveal: roll out remaining hero actions + Final Flips.
                let mut win_sum = [0.0f64; 1];
                let mut r_cnt = [0u32; 1];
                let single_slice = [cand.clone()];
                let (ne, se) = run_batched_rollouts(
                    &sanitized_root,
                    registry,
                    net,
                    &single_slice,
                    &[0],
                    0,
                    config.halving_schedule[0],
                    false,
                    config,
                    splitmix64(seed ^ (ci as u64)),
                    should_stop,
                    &mut win_sum,
                    &mut r_cnt,
                );
                nn_evals += ne;
                total_rollouts += r_cnt[0];
                let wp = if r_cnt[0] > 0 {
                    win_sum[0] / (r_cnt[0] as f64)
                } else {
                    v_vec[hero] as f64
                };
                results.push(SearchCandidateAdvice {
                    actions: cand.actions.clone(),
                    win_prob: wp,
                    score: wp,
                    log_prior: cand.log_prior,
                    rollouts: r_cnt[0],
                    truncated_at_reveal: true,
                    flip_stats: None,
                });
                if se {
                    stopped_early = true;
                    break;
                }
                continue;
            }

            let mut snap = cand.post_state;
            snap.resolve_after_market(registry);
            let can_use_precomputed = base_independent
                && final_flips_are_independent(&snap)
                && opponents_unmodified(&base_decks, &base_dismissed, &snap, hero);

            if can_use_precomputed {
                let hero_deck = build_owned_deck(&snap, hero);
                let (hero_pmf, fstats) = build_1d_pmf(
                    registry,
                    &hero_deck,
                    &snap.players[hero].dismissed,
                    &snap.market,
                    hero_cc,
                    config.final_hero_pmf_flips,
                    hero_pmf_seed,
                );
                let mut all_pmfs = opp_pmfs;
                all_pmfs[hero] = hero_pmf;
                let win_probs = solve_independent_tie_dp(
                    n,
                    &all_pmfs[..n],
                    cc_local,
                    &turn_order_rank[..n],
                );
                total_rollouts += config.final_hero_pmf_flips;
                results.push(SearchCandidateAdvice {
                    actions: cand.actions.clone(),
                    win_prob: win_probs[hero],
                    score: win_probs[hero],
                    log_prior: cand.log_prior,
                    rollouts: config.final_hero_pmf_flips,
                    truncated_at_reveal: false,
                    flip_stats: Some(fstats),
                });
            } else {
                let (p_vec, mean_fame) = evaluate_terminal_win_probs(
                    &snap,
                    registry,
                    config.final_joint_flips,
                    splitmix64(seed ^ 0xC00D_1E00_0000_0000 ^ (ci as u64)),
                );
                total_rollouts += config.final_joint_flips;
                results.push(SearchCandidateAdvice {
                    actions: cand.actions.clone(),
                    win_prob: p_vec[hero] as f64,
                    score: p_vec[hero] as f64,
                    log_prior: cand.log_prior,
                    rollouts: config.final_joint_flips,
                    truncated_at_reveal: false,
                    flip_stats: Some(FlipStats {
                        mean_fame: mean_fame[hero] as f64,
                        std_fame: 0.0,
                        p_ge_30: 0.0,
                    }),
                });
            }
        }

        results.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.log_prior.total_cmp(&a.log_prior))
        });

        return SearchAdvice {
            mode: SearchMode::FinalMarketExactPmf,
            active_player: state.active_player,
            num_players: state.num_players,
            is_final_market_turn: true,
            num_opponents_yet_to_act: 0,
            v_vec,
            current_flip_stats,
            total_rollouts,
            nn_evals,
            stopped_early,
            candidates: results,
        };
    }

    // ------------------------------------------------------------------------
    // Mode 2 & Mode 3: Sequential Halving (Final Market w/ Opponents OR Earlier 1-Ply Expectimax)
    // ------------------------------------------------------------------------
    let stop_after_flip = !final_mkt;
    let mode = if final_mkt {
        SearchMode::FinalMarketOpponentRollout
    } else {
        SearchMode::Expectimax1Ply
    };

    let (all_prefixes, enum_evals) = enumerate_prefix_candidates(
        &sanitized_root,
        registry,
        net,
        &root_probs,
        config.max_prefix_candidates,
    );
    nn_evals += enum_evals;
    if all_prefixes.is_empty() {
        return SearchAdvice {
            mode: SearchMode::SingleLegalAction,
            active_player: state.active_player,
            num_players: state.num_players,
            is_final_market_turn: final_mkt,
            num_opponents_yet_to_act: opps_left,
            v_vec,
            current_flip_stats,
            total_rollouts: 0,
            nn_evals,
            stopped_early: false,
            candidates: Vec::new(),
        };
    }
    let seeded = seed_root_candidates(all_prefixes, config.root_k.max(2));
    let k = seeded.len();

    let mut cand_win_sum = vec![0.0f64; k];
    let mut cand_rollouts = vec![0u32; k];
    let mut active_cands: Vec<usize> = (0..k).collect();
    let mut rollout_cursor = 0u32;
    let mut stopped_early = false;

    let prior_weight = if final_mkt { 0.0 } else { config.c_prior };

    for (stage_idx, &base_m) in config.halving_schedule.iter().enumerate() {
        if active_cands.is_empty() {
            break;
        }
        // Seat-adaptive boost on earlier turns when no opponents remain to act this market.
        let stage_m = if !final_mkt && opps_left == 0 && config.last_seat_boost_den > 0 {
            (base_m.saturating_mul(config.last_seat_boost_num) / config.last_seat_boost_den).max(1)
        } else {
            base_m.max(1)
        };

        let (ne, se) = run_batched_rollouts(
            &sanitized_root,
            registry,
            net,
            &seeded,
            &active_cands,
            rollout_cursor,
            stage_m,
            stop_after_flip,
            config,
            seed,
            should_stop,
            &mut cand_win_sum,
            &mut cand_rollouts,
        );
        nn_evals += ne;
        rollout_cursor += stage_m;
        if se {
            stopped_early = true;
            break;
        }

        // Halve surviving candidates (`8 -> 4 -> 2`) between stages.
        if stage_idx + 1 < config.halving_schedule.len() && active_cands.len() > 2 {
            active_cands.sort_by(|&a, &b| {
                let sa = if cand_rollouts[a] > 0 {
                    cand_win_sum[a] / (cand_rollouts[a] as f64)
                } else {
                    0.0
                } + prior_weight * (seeded[a].log_prior as f64);
                let sb = if cand_rollouts[b] > 0 {
                    cand_win_sum[b] / (cand_rollouts[b] as f64)
                } else {
                    0.0
                } + prior_weight * (seeded[b].log_prior as f64);
                sb.total_cmp(&sa)
                    .then_with(|| seeded[b].log_prior.total_cmp(&seeded[a].log_prior))
            });
            let next_len = (active_cands.len() / 2).max(2);
            active_cands.truncate(next_len);
        }
    }

    let mut total_rollouts = 0u32;
    let mut results: Vec<SearchCandidateAdvice> = Vec::with_capacity(k);
    for i in 0..k {
        let rc = cand_rollouts[i];
        total_rollouts += rc;
        let wp = if rc > 0 {
            cand_win_sum[i] / (rc as f64)
        } else {
            v_vec[hero] as f64
        };
        let score = wp + prior_weight * (seeded[i].log_prior as f64);
        results.push(SearchCandidateAdvice {
            actions: seeded[i].actions.clone(),
            win_prob: wp,
            score,
            log_prior: seeded[i].log_prior,
            rollouts: rc,
            truncated_at_reveal: seeded[i].truncated_at_reveal,
            flip_stats: None,
        });
    }

    // Prefer candidates that survived to the highest rollout count first, then by score.
    let max_rc = results.iter().map(|c| c.rollouts).max().unwrap_or(0);
    results.sort_by(|a, b| {
        let a_top = a.rollouts == max_rc && max_rc > 0;
        let b_top = b.rollouts == max_rc && max_rc > 0;
        b_top
            .cmp(&a_top)
            .then_with(|| b.score.total_cmp(&a.score))
            .then_with(|| b.log_prior.total_cmp(&a.log_prior))
    });

    SearchAdvice {
        mode,
        active_player: state.active_player,
        num_players: state.num_players,
        is_final_market_turn: final_mkt,
        num_opponents_yet_to_act: opps_left,
        v_vec,
        current_flip_stats,
        total_rollouts,
        nn_evals,
        stopped_early,
        candidates: results,
    }
}

// ============================================================================
// ExpectimaxBot (implements Bot trait for CLI CRN bench)
// ============================================================================

#[derive(Clone, Debug)]
pub struct ExpectimaxBot {
    net: Arc<PolicyValueNet>,
    config: SearchConfig,
    label: String,
    cached_plan: Vec<Action>,
    plan_cursor: usize,
    plan_round: u32,
    plan_seat: u8,
    expected_market: [Option<CardId>; MAX_MARKET_SLOTS],
}

impl ExpectimaxBot {
    pub fn new(net: Arc<PolicyValueNet>, config: SearchConfig, label: impl Into<String>) -> Self {
        Self {
            net,
            config,
            label: label.into(),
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

impl Bot for ExpectimaxBot {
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
        let advice = advise_search(state, registry, &self.net, &self.config, search_seed, None);

        if let Some(best) = advice.candidates.first() {
            if let Some(&first) = best.actions.first() {
                if best.actions.len() > 1 && !best.truncated_at_reveal {
                    let mut probe = sanitize_search_state(state, search_seed);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bot::RandomBot;
    use crate::card::Season;
    use crate::eval::{run_crn_tournament, CrnTournamentConfig};
    use crate::grid::{GridCard, MAIN_SLOT_START};
    use std::cell::Cell;

    fn make_midgame_state(registry: &CardRegistry, num_players: u8, seed: u64) -> GameState {
        let mut st = GameState::new(registry, Season::Season2, num_players, seed, seed ^ 0x55AA);
        st.advance_until_decision(registry);
        st
    }

    #[test]
    fn gumbel_crn_is_deterministic_and_respects_ratio_pruning_and_top_k() {
        let mut logits = [-10.0f32; NUM_ACTIONS];
        let mut mask = [false; NUM_ACTIONS];
        // Action 0: pi_max (logit 2.0), Action 1: close (1.8), Action 2: close (1.6),
        // Action 3: close (1.5 -> 4th, should be pruned by top_k=3),
        // Action 4: low (-5.0 -> pruned by ratio < 0.15 * pi_max).
        logits[0] = 2.0; mask[0] = true;
        logits[1] = 1.8; mask[1] = true;
        logits[2] = 1.6; mask[2] = true;
        logits[3] = 1.5; mask[3] = true;
        logits[4] = -5.0; mask[4] = true;

        // Greedy (tau = 0.0) always picks action 0.
        for s in 0..20u64 {
            let a = select_gumbel_crn_action(
                &logits, &mask, s, 1, 0, RlSubphase::MarketAction, 0.0, 0.15, 3,
            );
            assert_eq!(a, 0);
        }

        // Gumbel-CRN is bit-identical across repeated calls with same key and never picks pruned actions 3 or 4.
        for s in 0..200u64 {
            let a1 = select_gumbel_crn_action(
                &logits, &mask, s, 1, 2, RlSubphase::MarketAction, 0.20, 0.15, 3,
            );
            let a2 = select_gumbel_crn_action(
                &logits, &mask, s, 1, 2, RlSubphase::MarketAction, 0.20, 0.15, 3,
            );
            assert_eq!(a1, a2);
            assert!(a1 <= 2, "pruned action {a1} must never be selected");
        }
    }

    #[test]
    fn sequential_halving_runs_8_to_4_to_2_and_honors_anytime_cutoff() {
        let registry = CardRegistry::new();
        let net = PolicyValueNet::new_deterministic(123);
        let mut st = make_midgame_state(&registry, 2, 77);
        // Ensure plenty of fame and actions so >= 8 distinct candidates exist.
        let hero = st.active_player as usize;
        st.players[hero].spendable_fame = 25;
        st.players[hero].actions_remaining = 2;

        let cfg = SearchConfig {
            root_k: 8,
            halving_schedule: [16, 32, 64],
            last_seat_boost_num: 1,
            last_seat_boost_den: 1,
            ..SearchConfig::default()
        };
        let advice = advise_search(&st, &registry, &net, &cfg, 999, None);
        assert_eq!(advice.mode, SearchMode::Expectimax1Ply);
        assert!(!advice.stopped_early);
        assert!(advice.candidates.len() >= 4, "expected >= 4 candidates, got {}", advice.candidates.len());

        // Top 2 candidates should have received 16 + 32 + 64 = 112 rollouts each.
        assert_eq!(advice.candidates[0].rollouts, 112);
        assert_eq!(advice.candidates[1].rollouts, 112);
        // Candidates eliminated after stage 1 (if >= 8 candidates) received 16 rollouts.
        if advice.candidates.len() == 8 {
            let r112 = advice.candidates.iter().filter(|c| c.rollouts == 112).count();
            let r48 = advice.candidates.iter().filter(|c| c.rollouts == 48).count();
            let r16 = advice.candidates.iter().filter(|c| c.rollouts == 16).count();
            assert_eq!((r112, r48, r16), (2, 2, 4));
        }

        // Anytime cutoff stops cleanly after first check.
        let calls = Cell::new(0u32);
        let stop_fn = || {
            let c = calls.get();
            calls.set(c + 1);
            c >= 1
        };
        let cut = advise_search(&st, &registry, &net, &cfg, 999, Some(&stop_fn));
        assert!(cut.stopped_early);
        assert!(cut.total_rollouts < advice.total_rollouts);
        assert!(!cut.candidates.is_empty());
    }

    #[test]
    fn hidden_deck_permutation_invariance_for_instant_and_search() {
        let registry = CardRegistry::new();
        let net = PolicyValueNet::new_deterministic(55);
        let st_a = make_midgame_state(&registry, 3, 2026);
        let mut st_b = st_a;

        // Shuffle hidden toon_deck and every player's hidden undrawn deck differently.
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xDEAD_BEEF_1234_5678);
        st_b.toon_deck.shuffle(&mut rng);
        for s in 0..st_b.num_players as usize {
            st_b.players[s].deck.shuffle(&mut rng);
        }

        let cfg = SearchConfig::fast_bench();
        let inst_a = advise_instant(&st_a, &registry, &net, &cfg, 5, 42);
        let inst_b = advise_instant(&st_b, &registry, &net, &cfg, 5, 42);
        assert_eq!(inst_a.v_vec, inst_b.v_vec);
        assert_eq!(inst_a.flip_stats.mean_fame.to_bits(), inst_b.flip_stats.mean_fame.to_bits());
        assert_eq!(inst_a.top_actions.len(), inst_b.top_actions.len());
        for (a, b) in inst_a.top_actions.iter().zip(inst_b.top_actions.iter()) {
            assert_eq!(a.canonical_action, b.canonical_action);
            assert_eq!(a.policy_prob.to_bits(), b.policy_prob.to_bits());
        }

        let srch_a = advise_search(&st_a, &registry, &net, &cfg, 42, None);
        let srch_b = advise_search(&st_b, &registry, &net, &cfg, 42, None);
        assert_eq!(srch_a.mode, srch_b.mode);
        assert_eq!(srch_a.candidates.len(), srch_b.candidates.len());
        for (a, b) in srch_a.candidates.iter().zip(srch_b.candidates.iter()) {
            assert_eq!(a.actions, b.actions);
            assert_eq!(a.win_prob.to_bits(), b.win_prob.to_bits());
            assert_eq!(a.score.to_bits(), b.score.to_bits());
        }
    }

    #[test]
    fn final_market_turn_handles_last_seat_pmf_and_remaining_opponents() {
        let registry = CardRegistry::new();
        let net = PolicyValueNet::new_deterministic(88);
        let cfg = SearchConfig::fast_bench();

        // Build Final Market Turn state where seat 0 acts last (opps_left == 0).
        let mut st = GameState::new(&registry, Season::Season2, 2, 11, 22);
        st.final_flip_triggered = true;
        st.phase = Phase::Market;
        st.subphase = SubPhase::MarketAction;
        st.active_player = 0;
        st.players[0].spendable_fame = 18;
        st.players[0].actions_remaining = 2;
        st.players[0].grid.stacks[MAIN_SLOT_START].push(GridCard::new(CardId::MOSQUITO, 900));
        st.players[1].acted_this_market = true;

        let adv_last = advise_search(&st, &registry, &net, &cfg, 77, None);
        assert_eq!(adv_last.mode, SearchMode::FinalMarketExactPmf);
        assert!(!adv_last.candidates.is_empty());
        assert!(adv_last.candidates[0].win_prob >= 0.0 && adv_last.candidates[0].win_prob <= 1.0);

        // Now mark opponent 1 as not yet acted (opps_left == 1).
        st.players[1].acted_this_market = false;
        st.players[1].spendable_fame = 15;
        st.players[1].actions_remaining = 2;
        let adv_opp = advise_search(&st, &registry, &net, &cfg, 77, None);
        assert_eq!(adv_opp.mode, SearchMode::FinalMarketOpponentRollout);
        assert!(!adv_opp.candidates.is_empty());
        assert!(adv_opp.candidates[0].win_prob >= 0.0 && adv_opp.candidates[0].win_prob <= 1.0);
    }

    #[test]
    fn expectimax_bot_completes_2p_and_3p_crn_games() {
        let registry = CardRegistry::new();
        let net = Arc::new(PolicyValueNet::new_deterministic(42));
        let cfg = SearchConfig {
            instant_flip_rollouts: 16,
            root_k: 4,
            halving_schedule: [4, 8, 8],
            leaf_final_flips: 8,
            final_opp_pmf_flips: 200,
            final_hero_pmf_flips: 100,
            final_joint_flips: 64,
            max_final_candidates: 16,
            max_prefix_candidates: 24,
            ..SearchConfig::fast_bench()
        };
        for &n_players in &[2u8, 3u8] {
            let tcfg = CrnTournamentConfig {
                num_players: n_players,
                season: Season::Season2,
                verified_only: false,
                num_seeds: 1,
                base_seed: 300 + n_players as u64,
            };
            let res = run_crn_tournament(
                tcfg,
                &registry,
                || Box::new(ExpectimaxBot::new(Arc::clone(&net), cfg, "expectimax:test")) as Box<dyn Bot>,
                || Box::new(RandomBot::new()) as Box<dyn Bot>,
            );
            assert_eq!(res.total_games, n_players as u64);
            assert!(res.total_rounds >= n_players as u64);
        }
    }

    #[test]
    fn enumerate_prefix_prefers_ladybug_discounted_copy() {
        let registry = CardRegistry::new();
        let mut st = GameState::new(&registry, Season::Season2, 2, 10, 20);
        st.phase = Phase::Market;
        st.subphase = SubPhase::MarketAction;
        st.active_player = 0;
        st.players[0].spendable_fame = 6;
        st.players[0].actions_remaining = 1;
        st.players[0].grid.clear();
        // Slot 0 (top-left, 5 Fame to dismiss): Mosquito
        st.players[0].grid.stacks[MAIN_SLOT_START].push(GridCard::new(CardId::MOSQUITO, 101));
        // Slot 4 (bottom-mid): Ladybug (discounts adjacent slots 1, 3, 5 to 3 Fame)
        st.players[0].grid.stacks[MAIN_SLOT_START + 4].push(GridCard::new(CardId::LADYBUG, 102));
        // Slot 5 (bottom-right, adjacent to Ladybug, 3 Fame to dismiss): Mosquito
        st.players[0].grid.stacks[MAIN_SLOT_START + 5].push(GridCard::new(CardId::MOSQUITO, 103));
        // Ensure >= 7 owned cards so manual dismiss is legal.
        while st.players[0].total_owned_cards() < 7 {
            st.players[0].deck.push_bottom(CardInstance::new(CardId::BEE, 200));
        }

        let net = PolicyValueNet::new_deterministic(3);
        let root_probs = [1.0f32 / (NUM_ACTIONS as f32); NUM_ACTIONS];
        let (cands, _) = enumerate_prefix_candidates(&st, &registry, &net, &root_probs, 32);
        let mosq_dismiss = cands
            .iter()
            .find(|c| {
                matches!(
                    c.actions.first(),
                    Some(Action::DismissGridCard { slot_idx, .. })
                        if *slot_idx == MAIN_SLOT_START || *slot_idx == MAIN_SLOT_START + 5
                )
            })
            .expect("should enumerate a Mosquito dismiss candidate");
        assert_eq!(
            mosq_dismiss.actions[0],
            Action::DismissGridCard {
                slot_idx: MAIN_SLOT_START + 5,
                depth: 0
            },
            "must select Ladybug-discounted 3-Fame Mosquito copy over 5-Fame slot-0 copy"
        );
    }

    #[test]
    fn score_prefix_priors_handles_two_step_raccoon_hire() {
        let registry = CardRegistry::new();
        let net = PolicyValueNet::new_deterministic(7);
        let mut st = GameState::new(&registry, Season::Season2, 2, 11, 22);
        st.phase = Phase::Market;
        st.subphase = SubPhase::RaccoonHire { seat: 0 };
        st.active_player = 0;
        st.players[0].dismissed.push(CardInstance::new(CardId::MOSQUITO, 501));
        st.players[1].dismissed.push(CardInstance::new(CardId::PANTHER, 502));
        assert!(crate::rl::effective_raccoon_pile(&st, None).is_none());

        let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
        let mut xg = [0.0f32; F_GLOBAL];
        let mut sm = [false; MAX_PLAYERS];
        encode_observation_with_raccoon(&st, &registry, None, &mut xs, &mut xg, &mut sm);
        let mut logits = [0.0f32; NUM_ACTIONS];
        let mut vv = [0.0f32; MAX_PLAYERS];
        net.forward_one(&xs, &xg, &sm, rl_subphase_of(&st, None), &mut logits, &mut vv);
        let mut mask = [false; NUM_ACTIONS];
        fill_action_mask_with_raccoon(&st, &registry, None, &mut mask);
        let root_probs = legal_softmax(&logits, &mask);

        let (cands, evals) = enumerate_prefix_candidates(&st, &registry, &net, &root_probs, 16);
        assert!(evals > 0, "must evaluate Step-2 RaccoonCard head");
        for c in &cands {
            if matches!(c.actions.first(), Some(Action::RaccoonChoose(Some(_)))) {
                assert!(
                    c.log_prior > -10.0,
                    "2-step Raccoon hire prior should not collapse to eps (got {})",
                    c.log_prior
                );
            }
        }
    }

    #[test]
    fn advise_search_edge_states_never_panic_and_return_legal() {
        let registry = CardRegistry::new();
        let net = PolicyValueNet::new_deterministic(19);
        let cfg = SearchConfig {
            instant_flip_rollouts: 16,
            root_k: 4,
            halving_schedule: [4, 4, 4],
            leaf_final_flips: 8,
            final_opp_pmf_flips: 64,
            final_hero_pmf_flips: 64,
            final_joint_flips: 32,
            max_final_candidates: 16,
            max_prefix_candidates: 24,
            ..SearchConfig::fast_bench()
        };

        // 1. Empty market + 0 fame (single legal action: PassMarketTurn)
        let mut s_empty = GameState::new(&registry, Season::Season2, 4, 1, 2);
        s_empty.phase = Phase::Market;
        s_empty.subphase = SubPhase::MarketAction;
        s_empty.active_player = 2;
        s_empty.market = [None; MAX_MARKET_SLOTS];
        s_empty.players[2].spendable_fame = 0;
        let adv = advise_search(&s_empty, &registry, &net, &cfg, 5, None);
        assert_eq!(adv.mode, SearchMode::SingleLegalAction);
        assert_eq!(adv.candidates[0].actions, vec![Action::PassMarketTurn]);

        // 2. HorseMarketCycle, PantherDismiss, CrowHire, PigPlacement, 4P
        let mut s_horse = GameState::new(&registry, Season::Season1, 4, 3, 4);
        s_horse.phase = Phase::Market;
        s_horse.subphase = SubPhase::HorseMarketCycle { seat: 1, market_slot: 0 };
        s_horse.active_player = 1;
        let adv_h = advise_search(&s_horse, &registry, &net, &cfg, 6, None);
        assert!(!adv_h.candidates.is_empty());
        assert!(s_horse.is_action_legal(&registry, adv_h.candidates[0].actions[0]).is_ok());

        let mut s_panther = GameState::new(&registry, Season::Season2, 3, 5, 6);
        s_panther.phase = Phase::Market;
        s_panther.subphase = SubPhase::PantherDismiss { seat: 0 };
        s_panther.active_player = 0;
        s_panther.players[0].grid.stacks[MAIN_SLOT_START].push(GridCard::new(CardId::MOSQUITO, 701));
        s_panther.players[0].grid.stacks[MAIN_SLOT_START + 1].push(GridCard::new(CardId::FIREFLY, 702));
        let adv_p = advise_search(&s_panther, &registry, &net, &cfg, 7, None);
        assert!(!adv_p.candidates.is_empty());
        assert!(s_panther.is_action_legal(&registry, adv_p.candidates[0].actions[0]).is_ok());

        let mut s_crow = GameState::new(&registry, Season::Season2, 3, 8, 9);
        s_crow.phase = Phase::Market;
        s_crow.subphase = SubPhase::CrowHire { seat: 2, during_after_flip: false };
        s_crow.active_player = 2;
        let adv_c = advise_search(&s_crow, &registry, &net, &cfg, 8, None);
        assert!(!adv_c.candidates.is_empty());
        assert!(s_crow.is_action_legal(&registry, adv_c.candidates[0].actions[0]).is_ok());
    }

    #[test]
    fn best_first_prefix_enumeration_preserves_high_prior_order_under_tight_cap() {
        let registry = CardRegistry::new();
        let net = PolicyValueNet::new_deterministic(29);
        let mut st = GameState::new(&registry, Season::Season2, 2, 10, 20);
        st.phase = Phase::Market;
        st.subphase = SubPhase::MarketAction;
        st.active_player = 0;
        st.players[0].spendable_fame = 20;
        st.players[0].actions_remaining = 2;
        st.players[0].grid.clear();
        let grid_cards = [
            CardId::MOSQUITO,
            CardId::LADYBUG,
            CardId::GRASSHOPPER,
            CardId::SPIDER,
            CardId::FIREFLY,
            CardId::RAT,
        ];
        for (i, &c) in grid_cards.iter().enumerate() {
            st.players[0].grid.stacks[MAIN_SLOT_START + i]
                .push(GridCard::new(c, 300 + i as u16));
        }
        while st.players[0].total_owned_cards() < 10 {
            st.players[0].deck.push_bottom(CardInstance::new(CardId::BEE, 400));
        }

        // Strongly prefer HireMarketSlot(0) over all Dismiss actions at root.
        let mut root_probs = [1e-5f32; NUM_ACTIONS];
        let hire0_id = crate::rl::encode_canonical_action(&st, Action::HireMarketSlot(0)).unwrap();
        root_probs[hire0_id] = 0.99;

        // Even under a tight cap of 12 candidates, HireMarketSlot(0) sequences must be enumerated
        // first rather than being truncated by Dismiss-first permutations.
        let (cands, _) = enumerate_prefix_candidates(&st, &registry, &net, &root_probs, 12);
        assert!(!cands.is_empty());
        assert_eq!(
            cands[0].actions[0],
            Action::HireMarketSlot(0),
            "top candidate must start with high-prior HireMarketSlot(0), got {:?}",
            cands[0].actions
        );
        assert!(
            cands[0].log_prior > -5.0,
            "Hire-first sequence must retain its high prior rather than reversed Dismiss-first prior (got {})",
            cands[0].log_prior
        );
    }

    #[test]
    fn duplicate_market_cards_canonicalize_to_cheapest_slot_while_allowing_double_hire() {
        let registry = CardRegistry::new();
        let net = PolicyValueNet::new_deterministic(31);
        let mut st = GameState::new(&registry, Season::Season1, 2, 10, 20);
        st.phase = Phase::Market;
        st.subphase = SubPhase::MarketAction;
        st.active_player = 0;
        st.players[0].spendable_fame = 20;
        st.players[0].actions_remaining = 2;
        st.market = [None; MAX_MARKET_SLOTS];
        st.market[0] = Some(CardInstance::new(CardId::BUTTERFLY, 100));
        st.market[1] = Some(CardInstance::new(CardId::DOG, 101)); // 4 Fame
        st.market[2] = Some(CardInstance::new(CardId::DOG, 102)); // 7 Fame
        st.market[3] = Some(CardInstance::new(CardId::DOG, 103)); // 10 Fame
        st.market[4] = Some(CardInstance::new(CardId::CAMEL, 104)); // 15 Fame

        // Even if the raw NN prior favors the pricier slot 2 Dog over slot 1 Dog,
        // canonical deduplication must only branch on the cheapest Dog (slot 1) first.
        let mut root_probs = [1e-4f32; NUM_ACTIONS];
        let hire1 = crate::rl::encode_canonical_action(&st, Action::HireMarketSlot(1)).unwrap();
        let hire2 = crate::rl::encode_canonical_action(&st, Action::HireMarketSlot(2)).unwrap();
        let hire3 = crate::rl::encode_canonical_action(&st, Action::HireMarketSlot(3)).unwrap();
        root_probs[hire1] = 0.25;
        root_probs[hire2] = 0.50;
        root_probs[hire3] = 0.15;

        let (cands, _) = enumerate_prefix_candidates(&st, &registry, &net, &root_probs, 64);
        assert!(!cands.is_empty());
        assert!(
            cands.iter().all(|c| !matches!(
                c.actions.first(),
                Some(Action::HireMarketSlot(2) | Action::HireMarketSlot(3))
            )),
            "must never start by hiring a pricier duplicate Dog slot"
        );
        assert!(
            cands.iter().any(|c| c.actions.starts_with(&[
                Action::HireMarketSlot(1),
                Action::HireMarketSlot(2),
            ])),
            "buying two Dogs in one turn must still be enumerated via cheapest pair (slot 1 -> slot 2)"
        );
    }
}
