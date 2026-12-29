use std::collections::HashSet;
use std::sync::Arc;

use crate::bot::Bot;
use crate::card::{CardId, CardRegistry, NUM_CARDS};
use crate::deck::DeckBuf;
use crate::flip::{execute_player_flip, score_player_grid, ScoreContext};
use crate::grid::PlayerGrid;
use crate::nn::PolicyValueNet;
use crate::nn_v4::{NnScratchV4, PolicyValueNetV4};
use crate::rl::{
    advance_phases_until_decision_or_final_flip, decode_canonical_action, effective_raccoon_pile,
    encode_afterstate_observation, encode_observation_with_raccoon, fill_action_mask_with_raccoon,
    final_flips_are_independent, rl_subphase_of, solve_independent_tie_dp, RlState, RlSubphase,
    ACT_PASS, ACT_RACCOON_PILE_START, FAME_BINS, FAME_MIN, F_GLOBAL, F_SEAT, NUM_ACTIONS,
};
use crate::rl_v4::{
    action_to_index_v4, encode_afterstate_observation_v4_into,
    encode_observation_v4_with_raccoon_into, fill_legal_action_mask_v4,
    index_to_action_v4_with_raccoon, ObsV4, ACT_GRID_TARGET_START_V4, ACT_HORSE_KEEP_V4,
    ACT_MARKET_START_V4, ACT_PASS_V4, ACT_RACCOON_CARD_START_V4, ACT_RACCOON_PILE_START_V4,
    NUM_ACTIONS_V4,
};
use crate::rng::{splitmix64, SplitRng, Xoshiro256PlusPlus};
use crate::search::{
    count_opponents_yet_to_act, is_final_market_turn, select_gumbel_crn_action, SearchAdvice,
    SearchCandidateAdvice, SearchMode,
};
use crate::search_mcts::{select_top_b_actions, MctsTree, PuctEnsemble};
use crate::solver::{evaluate_deck_flip_ev, sanitize_search_state, FlipStats};
use crate::state::{
    Action, GameState, IllegalActionReason, Phase, SubPhase, CRITICS_CHOICE_BONUS,
    FINAL_FLIP_THRESHOLD, MAX_PLAYERS,
};

pub(crate) const MAX_NN_BATCH: usize = 64;
const EXACT_PERM_LIMIT: u64 = 1_024;
const FAST_FINAL_MC_FLIPS: u32 = 256;
const DEEP_FINAL_MC_STAGES: [u32; 2] = [1_024, 4_096];
const FAST_WORLDS_PER_UNIT: u32 = 4;
const DEEP_WORLDS_PER_UNIT: u32 = 2;
const PUCT_INIT_WORLDS_PER_UNIT: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeepAlgo {
    TwoRound,
    Puct,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchRegime {
    Legacy,
    Regime1Early,
    Regime2MidLate,
    Regime3FinalMarket,
}

#[derive(Clone, Copy, Debug)]
pub struct SearchV3Config {
    pub fast_budget_ms: f64,
    pub max_budget_ms: f64,
    pub fast_worlds: u32,
    pub tau_phase: f64,
    pub tau_soft: f64,
    pub m0_crn: f64,
    pub deep_batch_worlds: u32,
    pub max_deep_worlds: u32,
    pub early_stop_se: f64,
    pub instant_flip_rollouts: u32,
    pub cv_fixed: bool,
    pub deep_full_turn: bool,
    pub deep_halving: bool,
    pub deep_algo: DeepAlgo,
    pub puct_c: f64,
    pub puct_worlds: u32,
    pub puct_sims: u32,
    pub puct_fpu_penalty: f64,
    pub regime_split: bool,
    pub deep_min_round: u32,
    pub trigger_p30_thresh: f64,
    pub regime1_max_cands: usize,
    pub regime1_worlds: u32,
    pub regime1_opp_branch: usize,
    pub regime2_2p_worlds: u32,
    pub regime2_2p_use_puct: bool,
    pub regime2_2p_puct_worlds: u32,
    pub regime2_2p_puct_sims: u32,
    pub regime2_3p_use_puct: bool,
    pub regime2_4p_use_puct: bool,
    pub regime2_mp_puct_worlds: u32,
    pub regime2_mp_puct_sims: u32,
    pub regime2_4p_puct_worlds: u32,
    pub regime2_4p_puct_sims: u32,
    pub final_opp_worlds: u32,
}

impl Default for SearchV3Config {
    fn default() -> Self {
        Self {
            fast_budget_ms: 500.0,
            max_budget_ms: 15_000.0,
            fast_worlds: 24,
            tau_phase: 0.015,
            tau_soft: 0.030,
            m0_crn: 8.0,
            deep_batch_worlds: 16,
            max_deep_worlds: 512,
            early_stop_se: 0.004,
            instant_flip_rollouts: 128,
            cv_fixed: true,
            deep_full_turn: true,
            deep_halving: true,
            deep_algo: DeepAlgo::TwoRound,
            puct_c: 0.65,
            puct_worlds: 16,
            puct_sims: 48,
            puct_fpu_penalty: 0.03,
            regime_split: false,
            deep_min_round: 4,
            trigger_p30_thresh: 0.15,
            regime1_max_cands: 6,
            regime1_worlds: 16,
            regime1_opp_branch: 3,
            regime2_2p_worlds: 48,
            regime2_2p_use_puct: false,
            regime2_2p_puct_worlds: 0,
            regime2_2p_puct_sims: 0,
            regime2_3p_use_puct: true,
            regime2_4p_use_puct: true,
            regime2_mp_puct_worlds: 32,
            regime2_mp_puct_sims: 16,
            regime2_4p_puct_worlds: 0,
            regime2_4p_puct_sims: 0,
            final_opp_worlds: 0,
        }
    }
}

impl SearchV3Config {
    pub fn fast_only(fast_worlds: u32) -> Self {
        Self {
            fast_budget_ms: 500.0,
            max_budget_ms: 500.0,
            fast_worlds: fast_worlds.max(1),
            max_deep_worlds: 0,
            ..Self::default()
        }
    }

    /// Regime-Split production preset: R1–R3 Current-Round bounded search (W=16 or W=1 det),
    /// R4+ (or p_any_triggers_30 >= 0.15) 2P flat TwoRound W=48 / 3P-4P Mid-PUCT W=32 s=16,
    /// Final Market 0-opp exact/MC PMF DP and >0-opp W=32 Current-Round Max-N.
    pub fn regime_split_r4_w48() -> Self {
        Self {
            fast_budget_ms: 400.0,
            max_budget_ms: 2_500.0,
            fast_worlds: 16,
            tau_phase: 0.005,
            m0_crn: 8.0,
            max_deep_worlds: 48,
            puct_c: 0.65,
            puct_worlds: 32,
            puct_sims: 16,
            puct_fpu_penalty: 0.03,
            regime_split: true,
            deep_min_round: 4,
            trigger_p30_thresh: 0.15,
            regime1_max_cands: 6,
            regime1_worlds: 16,
            regime1_opp_branch: 3,
            regime2_2p_worlds: 48,
            regime2_mp_puct_worlds: 32,
            regime2_mp_puct_sims: 16,
            final_opp_worlds: 32,
            ..Self::default()
        }
    }

    /// Higher-world Regime-Split preset: R4+ 2P flat TwoRound W=64 / 3P-4P Mid-PUCT W=48 s=16.
    pub fn regime_split_r4_w64() -> Self {
        Self {
            max_deep_worlds: 64,
            puct_worlds: 48,
            regime2_2p_worlds: 64,
            regime2_mp_puct_worlds: 48,
            ..Self::regime_split_r4_w48()
        }
    }

    /// Earlier-escalation Regime-Split preset: enters Regime 2 at R3+ (deep_min_round = 3).
    pub fn regime_split_r3_w48() -> Self {
        Self {
            deep_min_round: 3,
            ..Self::regime_split_r4_w48()
        }
    }

    /// Flat Two-Round Regime-Split preset across ALL player counts (2P/3P/4P):
    /// R1-R3 W=24, R4+ TwoRound W=64 (crosses Flip into R+1 for 3P/4P too), Final opp W=48.
    pub fn regime_split_r4_2r_w64() -> Self {
        Self {
            max_budget_ms: 14_000.0,
            fast_worlds: 24,
            max_deep_worlds: 64,
            regime1_worlds: 24,
            regime2_2p_worlds: 64,
            regime2_3p_use_puct: false,
            regime2_4p_use_puct: false,
            final_opp_worlds: 48,
            ..Self::regime_split_r4_w48()
        }
    }

    /// Max-Potential Flat Two-Round preset (13-15s WASM target) across ALL player counts:
    /// R1-R3 W=32, R4+ TwoRound W=96, Final opp W=64.
    pub fn regime_split_r4_2r_w96() -> Self {
        Self {
            max_budget_ms: 15_000.0,
            fast_worlds: 32,
            max_deep_worlds: 96,
            regime1_worlds: 32,
            regime2_2p_worlds: 96,
            regime2_3p_use_puct: false,
            regime2_4p_use_puct: false,
            final_opp_worlds: 64,
            ..Self::regime_split_r4_w48()
        }
    }

    /// Deep-PUCT 3P/4P preset (13-15s WASM target): R4+ 2P TwoRound W=64, 3P/4P PUCT W=64 s=48.
    pub fn regime_split_r4_puct_w64_s48() -> Self {
        Self {
            max_budget_ms: 15_000.0,
            fast_worlds: 24,
            max_deep_worlds: 64,
            puct_worlds: 64,
            puct_sims: 48,
            regime1_worlds: 24,
            regime2_2p_worlds: 64,
            regime2_3p_use_puct: true,
            regime2_4p_use_puct: true,
            regime2_mp_puct_worlds: 64,
            regime2_mp_puct_sims: 48,
            final_opp_worlds: 48,
            ..Self::regime_split_r4_w48()
        }
    }

    /// Optimal Hybrid Regime-Split preset (balanced teacher / fast-to-deep default):
    /// R1-R3 W=24; R4+ 2P Flat TwoRound W=64, 3P Deep PUCT W=48 s=48, 4P Flat TwoRound W=64;
    /// Final opp W=48.
    pub fn regime_split_r4_hybrid() -> Self {
        Self {
            max_budget_ms: 15_000.0,
            fast_worlds: 24,
            max_deep_worlds: 64,
            puct_worlds: 48,
            puct_sims: 48,
            regime1_worlds: 24,
            regime2_2p_worlds: 64,
            regime2_3p_use_puct: true,
            regime2_4p_use_puct: false,
            regime2_mp_puct_worlds: 48,
            regime2_mp_puct_sims: 48,
            final_opp_worlds: 48,
            ..Self::regime_split_r4_w48()
        }
    }

    /// Max-Potential Hybrid Regime-Split preset (13-15s WASM anytime target):
    /// R1-R3 W=32; R4+ 2P Flat TwoRound W=96, 3P Deep PUCT W=64 s=48, 4P Mid-PUCT W=48 s=16;
    /// Final opp W=64.
    pub fn regime_split_r4_hybrid_max() -> Self {
        Self {
            max_budget_ms: 15_000.0,
            fast_worlds: 32,
            max_deep_worlds: 96,
            puct_worlds: 64,
            puct_sims: 48,
            regime1_worlds: 32,
            regime2_2p_worlds: 96,
            regime2_3p_use_puct: true,
            regime2_4p_use_puct: true,
            regime2_mp_puct_worlds: 64,
            regime2_mp_puct_sims: 48,
            regime2_4p_puct_worlds: 48,
            regime2_4p_puct_sims: 16,
            final_opp_worlds: 64,
            ..Self::regime_split_r4_w48()
        }
    }

    /// Anytime Hybrid-Deep preset combining best-per-player-count regimes:
    /// R1-R3 W=32; R4+ 2P Flat TwoRound W=96, 3P Deep PUCT W=96 s=64, 4P Mid-PUCT W=48 s=16;
    /// Final opp W=96; 120s anytime budget cap.
    pub fn regime_split_r4_hybrid_deep() -> Self {
        Self {
            max_budget_ms: 120_000.0,
            puct_worlds: 96,
            puct_sims: 64,
            regime2_mp_puct_worlds: 96,
            regime2_mp_puct_sims: 64,
            final_opp_worlds: 96,
            ..Self::regime_split_r4_hybrid_max()
        }
    }

    /// Uncapped Deep-PUCT preset across ALL player counts (2P/3P/4P):
    /// R1-R3 W=32; R4+ 2P PUCT W=64 s=48, 3P PUCT W=64 s=48, 4P PUCT W=64 s=24; Final opp W=64.
    pub fn regime_split_r4_puct_all() -> Self {
        Self {
            max_budget_ms: 120_000.0,
            fast_worlds: 32,
            max_deep_worlds: 96,
            puct_worlds: 64,
            puct_sims: 48,
            regime1_worlds: 32,
            regime2_2p_worlds: 96,
            regime2_2p_use_puct: true,
            regime2_2p_puct_worlds: 64,
            regime2_2p_puct_sims: 48,
            regime2_3p_use_puct: true,
            regime2_4p_use_puct: true,
            regime2_mp_puct_worlds: 64,
            regime2_mp_puct_sims: 48,
            regime2_4p_puct_worlds: 64,
            regime2_4p_puct_sims: 24,
            final_opp_worlds: 64,
            ..Self::regime_split_r4_w48()
        }
    }

    /// Uncapped Teacher-Max / Deep Search On preset across ALL player counts (2P/3P/4P):
    /// R1-R2 W=48; R3+ 2P PUCT W=96 s=64, 3P PUCT W=96 s=64, 4P PUCT W=64 s=32; Final opp W=96.
    pub fn regime_split_r4_teacher_max() -> Self {
        Self {
            max_budget_ms: 120_000.0,
            deep_min_round: 3,
            fast_worlds: 32,
            max_deep_worlds: 128,
            puct_worlds: 96,
            puct_sims: 64,
            regime1_worlds: 48,
            regime2_2p_worlds: 128,
            regime2_2p_use_puct: true,
            regime2_2p_puct_worlds: 96,
            regime2_2p_puct_sims: 64,
            regime2_3p_use_puct: true,
            regime2_4p_use_puct: true,
            regime2_mp_puct_worlds: 96,
            regime2_mp_puct_sims: 64,
            regime2_4p_puct_worlds: 64,
            regime2_4p_puct_sims: 32,
            final_opp_worlds: 96,
            ..Self::regime_split_r4_w48()
        }
    }

    #[inline]
    pub fn allows_deep(&self) -> bool {
        let has_deep_work = if self.regime_split {
            self.regime2_2p_worlds > 0
                || (self.regime2_2p_puct_worlds > 0 && self.regime2_2p_puct_sims > 0)
                || (self.regime2_mp_puct_worlds > 0 && self.regime2_mp_puct_sims > 0)
                || self.final_opp_worlds > 0
        } else {
            match self.deep_algo {
                DeepAlgo::TwoRound => self.max_deep_worlds > 0,
                DeepAlgo::Puct => self.puct_worlds > 0 && self.puct_sims > 0,
            }
        };
        has_deep_work && self.max_budget_ms > self.fast_budget_ms
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchV3Phase {
    Fast,
    Deep,
}

impl SearchV3Phase {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Deep => "deep",
        }
    }
}

#[derive(Clone, Debug)]
pub struct StepOutcomeV3 {
    pub phase: SearchV3Phase,
    pub progress: f64,
    pub done: bool,
    pub fast_just_finished: bool,
    pub deep_worlds: u32,
}

#[inline]
pub(crate) fn rotate_v_vec_to_absolute(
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
pub(crate) fn legal_softmax(logits: &[f32; NUM_ACTIONS], mask: &[bool; NUM_ACTIONS]) -> [f32; NUM_ACTIONS] {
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

#[inline]
fn argmax_legal(logits: &[f32; NUM_ACTIONS], mask: &[bool; NUM_ACTIONS]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for i in 0..NUM_ACTIONS {
        if mask[i] && logits[i] > best_v {
            best_v = logits[i];
            best = i;
        }
    }
    best
}

#[inline]
pub(crate) fn is_special_subphase(subphase: SubPhase) -> bool {
    matches!(
        subphase,
        SubPhase::CrowHire { .. }
            | SubPhase::RaccoonHire { .. }
            | SubPhase::PigPlacement { .. }
    )
}

fn select_top_k_with_pass(
    probs: &[f32; NUM_ACTIONS],
    mask: &[bool; NUM_ACTIONS],
    k: usize,
) -> Vec<(usize, f32)> {
    let mut top: Vec<(usize, f32)> = (0..NUM_ACTIONS)
        .filter(|&a| mask[a])
        .map(|a| (a, probs[a]))
        .collect();
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    top.truncate(k);
    if k > 0 && mask[ACT_PASS] && !top.iter().any(|&(a, _)| a == ACT_PASS) {
        if top.len() < k {
            top.push((ACT_PASS, probs[ACT_PASS]));
        } else {
            top[k - 1] = (ACT_PASS, probs[ACT_PASS]);
        }
    }
    top
}

#[derive(Clone, Copy)]
enum SearchNet<'a> {
    V23(&'a PolicyValueNet),
    V4(&'a PolicyValueNetV4),
}

impl<'a> SearchNet<'a> {
    #[inline]
    fn is_v4(self) -> bool {
        matches!(self, Self::V4(_))
    }
}

struct V4ScratchBufs {
    scratch: NnScratchV4,
    obs_batch: Vec<ObsV4>,
    logits_batch: Vec<[f32; NUM_ACTIONS_V4]>,
    v_batch: Vec<[f32; MAX_PLAYERS]>,
    masks_batch: Vec<[bool; NUM_ACTIONS_V4]>,
}

impl V4ScratchBufs {
    fn new() -> Self {
        Self {
            scratch: NnScratchV4::new(MAX_NN_BATCH),
            obs_batch: vec![ObsV4::zeroed(); MAX_NN_BATCH],
            logits_batch: vec![[0.0f32; NUM_ACTIONS_V4]; MAX_NN_BATCH],
            v_batch: vec![[0.0f32; MAX_PLAYERS]; MAX_NN_BATCH],
            masks_batch: vec![[false; NUM_ACTIONS_V4]; MAX_NN_BATCH],
        }
    }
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

#[inline]
fn argmax_legal_v4(logits: &[f32; NUM_ACTIONS_V4], mask: &[bool; NUM_ACTIONS_V4]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for i in 0..NUM_ACTIONS_V4 {
        if mask[i] && logits[i] > best_v {
            best_v = logits[i];
            best = i;
        }
    }
    best
}

fn select_top_k_with_pass_v4(
    probs: &[f32; NUM_ACTIONS_V4],
    mask: &[bool; NUM_ACTIONS_V4],
    k: usize,
) -> Vec<(usize, f32)> {
    let mut top: Vec<(usize, f32)> = (0..NUM_ACTIONS_V4)
        .filter(|&a| mask[a])
        .map(|a| (a, probs[a]))
        .collect();
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    top.truncate(k);
    if k > 0 && mask[ACT_PASS_V4] && !top.iter().any(|&(a, _)| a == ACT_PASS_V4) {
        if top.len() < k {
            top.push((ACT_PASS_V4, probs[ACT_PASS_V4]));
        } else {
            top[k - 1] = (ACT_PASS_V4, probs[ACT_PASS_V4]);
        }
    }
    top
}

fn select_top_b_actions_v4(
    rl: &RlState,
    probs: &[f32; NUM_ACTIONS_V4],
    mask: &[bool; NUM_ACTIONS_V4],
) -> Vec<(usize, f32)> {
    let b = if is_final_market_turn(&rl.game) || is_special_subphase(rl.game.subphase) {
        6
    } else {
        4
    };

    let mut legal: Vec<(usize, f32)> = (0..NUM_ACTIONS_V4)
        .filter(|&a| mask[a])
        .map(|a| (a, probs[a]))
        .collect();
    legal.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut chosen: Vec<(usize, f32)> = legal.into_iter().take(b).collect();

    if mask[ACT_PASS_V4] && !chosen.iter().any(|&(a, _)| a == ACT_PASS_V4) {
        chosen.push((ACT_PASS_V4, probs[ACT_PASS_V4]));
    }

    if !is_special_subphase(rl.game.subphase) {
        let mut best_dismiss: Option<(usize, f32)> = None;
        for aid in ACT_GRID_TARGET_START_V4..(ACT_GRID_TARGET_START_V4 + NUM_CARDS) {
            if mask[aid] {
                let p = probs[aid];
                if best_dismiss.map_or(true, |(_, bp)| p > bp) {
                    best_dismiss = Some((aid, p));
                }
            }
        }
        if let Some((aid, p)) = best_dismiss {
            if !chosen.iter().any(|&(a, _)| a == aid) {
                chosen.push((aid, p));
            }
        }

        for slot in 0..rl.game.market_slot_count() {
            let aid = ACT_MARKET_START_V4 + slot;
            if aid < NUM_ACTIONS_V4 && mask[aid] {
                if let Some(ci) = rl.game.market[slot] {
                    if matches!(ci.card, CardId::CROW | CardId::RACCOON | CardId::PIG)
                        && !chosen.iter().any(|&(a, _)| a == aid)
                    {
                        chosen.push((aid, probs[aid]));
                    }
                }
            }
        }
    }

    let mut sum = 0.0f32;
    for &mut (_, ref mut p) in &mut chosen {
        *p = p.max(1e-5);
        sum += *p;
    }
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for &mut (_, ref mut p) in &mut chosen {
            *p *= inv;
        }
    }
    chosen
}

fn select_gumbel_crn_action_v4(
    logits: &[f32; NUM_ACTIONS_V4],
    mask: &[bool; NUM_ACTIONS_V4],
    rollout_seed: u64,
    seat: u8,
    market_action_index: u8,
    subphase: RlSubphase,
    tau: f32,
    ratio_min: f32,
    top_k: usize,
) -> usize {
    const GUMBEL_EPS_V4: f64 = 1e-12;
    let mut best_greedy = 0usize;
    let mut max_logit = f32::NEG_INFINITY;
    for i in 0..NUM_ACTIONS_V4 {
        if mask[i] && logits[i] > max_logit {
            max_logit = logits[i];
            best_greedy = i;
        }
    }
    if tau <= 0.0 || !max_logit.is_finite() {
        return best_greedy;
    }

    let mut candidates: [(usize, f32); NUM_ACTIONS_V4] = [(0, f32::NEG_INFINITY); NUM_ACTIONS_V4];
    let mut count = 0usize;
    let ln_ratio = if ratio_min > 0.0 {
        ratio_min.ln()
    } else {
        f32::NEG_INFINITY
    };
    for i in 0..NUM_ACTIONS_V4 {
        if mask[i] && (logits[i] - max_logit) >= ln_ratio {
            candidates[count] = (i, logits[i]);
            count += 1;
        }
    }
    if count <= 1 {
        return best_greedy;
    }

    candidates[..count].sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let keep = count.min(top_k.max(1));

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
        let u = (((h >> 11) as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64));
        let u = u.clamp(GUMBEL_EPS_V4, 1.0 - GUMBEL_EPS_V4);
        let gumbel = -(-u.ln()).ln();
        let val = (logit as f64) * inv_tau + gumbel;
        if val > best_perturbed {
            best_perturbed = val;
            chosen = act_id;
        }
    }
    chosen
}

fn apply_single_canonical_action_v4(
    rl: &mut RlState,
    registry: &CardRegistry,
    action_id: usize,
) -> Result<(bool, bool), IllegalActionReason> {
    if let SubPhase::RaccoonHire { .. } = rl.game.subphase {
        if (ACT_RACCOON_PILE_START_V4..ACT_HORSE_KEEP_V4).contains(&action_id) {
            let rel_seat = action_id - ACT_RACCOON_PILE_START_V4;
            let n = rl.game.num_players as usize;
            if rel_seat >= n || rl.effective_raccoon_pile().is_some() {
                return Err(IllegalActionReason::InvalidTarget);
            }
            let abs_seat = ((rl.game.active_player as usize) + rel_seat) % n;
            if rl.game.players[abs_seat].dismissed.is_empty() {
                return Err(IllegalActionReason::InvalidTarget);
            }
            rl.raccoon_selected_pile = Some(abs_seat as u8);
            return Ok((false, false));
        }
    }

    let engine_action = index_to_action_v4_with_raccoon(
        &rl.game,
        action_id,
        rl.game.active_player as usize,
        rl.raccoon_selected_pile,
        registry,
    )
    .ok_or(IllegalActionReason::InvalidTarget)?;
    let prev_toon_len = rl.game.toon_deck.len();
    let is_pig_toon = matches!(engine_action, Action::PigPlaceInDeck(None));
    let is_crow_hire = matches!(engine_action, Action::CrowChoose(Some(_)));
    let is_horse_last = matches!(
        rl.game.subphase,
        SubPhase::HorseMarketCycle { market_slot, .. } if (market_slot as usize) + 1 >= rl.game.market_slot_count()
    );
    let is_pass_turn = matches!(engine_action, Action::PassMarketTurn);

    rl.game.apply_action(registry, engine_action)?;
    rl.raccoon_selected_pile = None;

    let toon_drew = rl.game.toon_deck.len() < prev_toon_len;
    let hidden_reveal = is_pig_toon || ((is_crow_hire || is_horse_last) && toon_drew);
    Ok((hidden_reveal, is_pass_turn))
}

#[inline]
fn apply_single_canonical_action_for(
    rl: &mut RlState,
    registry: &CardRegistry,
    action_id: usize,
    is_v4: bool,
) -> Result<(bool, bool), IllegalActionReason> {
    if is_v4 {
        apply_single_canonical_action_v4(rl, registry, action_id)
    } else {
        rl.apply_single_canonical_action(registry, action_id)
    }
}

#[inline]
fn decode_action_for(
    state: &GameState,
    registry: &CardRegistry,
    raccoon_pile: Option<u8>,
    action_id: usize,
    is_v4: bool,
) -> Option<Action> {
    if is_v4 {
        index_to_action_v4_with_raccoon(
            state,
            action_id,
            state.active_player as usize,
            raccoon_pile,
            registry,
        )
    } else {
        decode_canonical_action(state, registry, raccoon_pile, action_id).ok()
    }
}

fn advance_to_decision_or_terminal_for(
    rl: &mut RlState,
    registry: &CardRegistry,
    is_v4: bool,
) -> bool {
    if !is_v4 {
        return rl.advance_to_decision_or_terminal(registry).done;
    }
    loop {
        let _ = advance_phases_until_decision_or_final_flip(&mut rl.game, registry);
        if rl.is_terminal() {
            rl.raccoon_selected_pile = None;
            return true;
        }
        if !matches!(rl.game.subphase, SubPhase::RaccoonHire { .. }) {
            rl.raccoon_selected_pile = None;
        }
        let mut mask = [false; NUM_ACTIONS_V4];
        fill_legal_action_mask_v4(&rl.game, rl.raccoon_selected_pile, registry, &mut mask);
        let mut count = 0usize;
        let mut sole = 0usize;
        for (i, &legal) in mask.iter().enumerate() {
            if legal {
                count += 1;
                sole = i;
            }
        }
        if count == 0 {
            return true;
        }
        if count == 1 {
            if apply_single_canonical_action_v4(rl, registry, sole).is_err() {
                return true;
            }
            continue;
        }
        return false;
    }
}

fn advance_until_decision_or_flip_for(
    rl: &mut RlState,
    registry: &CardRegistry,
    is_v4: bool,
) -> bool {
    if !is_v4 {
        return advance_until_decision_or_flip(rl, registry);
    }
    loop {
        match rl.game.phase {
            Phase::Flip | Phase::FinalFlip | Phase::GameOver => return true,
            Phase::AfterMarket => rl.game.resolve_after_market(registry),
            Phase::Cleanup => rl.game.resolve_cleanup(registry),
            Phase::CheckFame => rl.game.resolve_check_fame(registry),
            Phase::AfterFlip | Phase::Market => {
                if rl.game.subphase == SubPhase::None {
                    if rl.game.phase == Phase::AfterFlip {
                        rl.game.phase = Phase::Market;
                        rl.game.subphase = SubPhase::MarketAction;
                        rl.game.active_player = rl.game.first_player;
                        continue;
                    }
                    rl.game.phase = Phase::AfterMarket;
                    continue;
                }
                if !matches!(rl.game.subphase, SubPhase::RaccoonHire { .. }) {
                    rl.raccoon_selected_pile = None;
                }
                let mut mask = [false; NUM_ACTIONS_V4];
                fill_legal_action_mask_v4(&rl.game, rl.raccoon_selected_pile, registry, &mut mask);
                let mut legal_n = 0usize;
                let mut sole = 0usize;
                for (a, &ok) in mask.iter().enumerate() {
                    if ok {
                        legal_n += 1;
                        sole = a;
                    }
                }
                if legal_n == 0 {
                    return true;
                }
                if legal_n == 1 {
                    let _ = apply_single_canonical_action_v4(rl, registry, sole);
                    continue;
                }
                return false;
            }
        }
    }
}

// ============================================================================
// Self-contained V4 Max-N PUCT Ensemble (147-action space, zero-alloc NnScratchV4)
// ============================================================================

const NO_CHILD_V4: u32 = u32::MAX;
const PUCT_FINAL_LEAF_MC_FLIPS_V4: u32 = 128;
const MAX_SELECT_DEPTH_V4: usize = 128;

#[derive(Clone, Copy, Debug)]
struct MctsEdgeV4 {
    action_id: u16,
    prior: f32,
    child: u32,
}

#[derive(Clone, Debug)]
enum MctsNodeKindV4 {
    Decision {
        expanded: bool,
        edges_start: u32,
        edges_len: u16,
    },
    FlipChance {
        cached_v: Option<[f64; MAX_PLAYERS]>,
    },
    Terminal {
        cached_v: Option<[f64; MAX_PLAYERS]>,
    },
}

#[derive(Clone, Debug)]
struct MctsNodeV4 {
    state: RlState,
    depth: u16,
    visits: u32,
    w_vec: [f64; MAX_PLAYERS],
    v_prior: [f64; MAX_PLAYERS],
    kind: MctsNodeKindV4,
}

#[derive(Clone, Debug)]
struct MctsTreeV4 {
    cand_idx: usize,
    world_idx: u32,
    num_players: usize,
    nodes: Vec<MctsNodeV4>,
    edges: Vec<MctsEdgeV4>,
}

impl MctsTreeV4 {
    fn new_terminal(
        cand_idx: usize,
        world_idx: u32,
        num_players: usize,
        state: RlState,
        v_vec: [f64; MAX_PLAYERS],
    ) -> Self {
        let node = MctsNodeV4 {
            state,
            depth: 0,
            visits: 1,
            w_vec: v_vec,
            v_prior: v_vec,
            kind: MctsNodeKindV4::Terminal {
                cached_v: Some(v_vec),
            },
        };
        Self {
            cand_idx,
            world_idx,
            num_players,
            nodes: vec![node],
            edges: Vec::new(),
        }
    }

    fn new_decision_root(
        cand_idx: usize,
        world_idx: u32,
        num_players: usize,
        state: RlState,
        v_dec: [f64; MAX_PLAYERS],
        top_actions: &[(usize, f32)],
    ) -> Self {
        let mut edges = Vec::with_capacity(top_actions.len() * 8);
        for &(aid, pr) in top_actions {
            edges.push(MctsEdgeV4 {
                action_id: aid as u16,
                prior: pr,
                child: NO_CHILD_V4,
            });
        }
        let edges_len = edges.len() as u16;
        let root = MctsNodeV4 {
            state,
            depth: 0,
            visits: 1,
            w_vec: v_dec,
            v_prior: v_dec,
            kind: MctsNodeKindV4::Decision {
                expanded: true,
                edges_start: 0,
                edges_len,
            },
        };
        let mut nodes = Vec::with_capacity(32);
        nodes.push(root);
        Self {
            cand_idx,
            world_idx,
            num_players,
            nodes,
            edges,
        }
    }

    #[inline]
    fn is_terminal_root(&self) -> bool {
        matches!(self.nodes[0].kind, MctsNodeKindV4::Terminal { .. })
    }

    #[inline]
    fn root_q_hero(&self, hero: usize) -> f64 {
        let root = &self.nodes[0];
        if root.visits == 0 {
            return 0.0;
        }
        let (edges_start, edges_len) = match root.kind {
            MctsNodeKindV4::Decision {
                expanded: true,
                edges_start,
                edges_len,
            } if edges_len > 0 => (edges_start as usize, edges_len as usize),
            _ => return root.w_vec[hero] / (root.visits as f64),
        };

        let mut max_visits = 0u32;
        for ei in edges_start..(edges_start + edges_len) {
            let child = self.edges[ei].child;
            if child != NO_CHILD_V4 {
                let v = self.nodes[child as usize].visits;
                if v > max_visits {
                    max_visits = v;
                }
            }
        }
        if max_visits == 0 {
            return root.w_vec[hero] / (root.visits as f64);
        }
        if max_visits == 1 {
            let p = root.state.game.active_player as usize;
            let mut best_q_p = f64::NEG_INFINITY;
            let mut best_q_hero = root.w_vec[hero] / (root.visits as f64);
            for ei in edges_start..(edges_start + edges_len) {
                let child = self.edges[ei].child;
                if child != NO_CHILD_V4 {
                    let cn = &self.nodes[child as usize];
                    if cn.visits > 0 {
                        let q_p = cn.w_vec[p] / (cn.visits as f64);
                        if q_p > best_q_p {
                            best_q_p = q_p;
                            best_q_hero = cn.w_vec[hero] / (cn.visits as f64);
                        }
                    }
                }
            }
            return best_q_hero;
        }

        let mut w_sum = 0.0f64;
        let mut q_sum = 0.0f64;
        for ei in edges_start..(edges_start + edges_len) {
            let child = self.edges[ei].child;
            if child != NO_CHILD_V4 {
                let cn = &self.nodes[child as usize];
                if cn.visits > 0 && cn.visits.saturating_mul(3) >= max_visits.saturating_mul(2) {
                    let vf = cn.visits as f64;
                    let weight = vf * vf;
                    w_sum += weight;
                    q_sum += weight * (cn.w_vec[hero] / vf);
                }
            }
        }
        if w_sum > 0.0 {
            q_sum / w_sum
        } else {
            root.w_vec[hero] / (root.visits as f64)
        }
    }

    #[inline]
    fn backup(&mut self, path: &[u32], val: &[f64; MAX_PLAYERS]) {
        let n = self.num_players;
        for &ni in path {
            let node = &mut self.nodes[ni as usize];
            node.visits += 1;
            for s in 0..n {
                node.w_vec[s] += val[s];
            }
        }
    }

    fn select_decision_edge(&self, node_idx: u32, c_puct: f64, fpu_penalty: f64) -> Option<usize> {
        let node = &self.nodes[node_idx as usize];
        let (edges_start, edges_len) = match node.kind {
            MctsNodeKindV4::Decision {
                expanded: true,
                edges_start,
                edges_len,
            } => (edges_start as usize, edges_len as usize),
            _ => return None,
        };
        if edges_len == 0 {
            return None;
        }
        let p = node.state.game.active_player as usize;
        let sqrt_n = (node.visits.max(1) as f64).sqrt();
        let fpu = (node.v_prior[p] - fpu_penalty).clamp(0.0, 1.0);

        let mut best_edge_idx = edges_start;
        let mut best_score = f64::NEG_INFINITY;
        for ei in edges_start..(edges_start + edges_len) {
            let e = self.edges[ei];
            let (n_child, q_p) = if e.child == NO_CHILD_V4 {
                (0u32, fpu)
            } else {
                let cn = &self.nodes[e.child as usize];
                if cn.visits == 0 {
                    (0u32, fpu)
                } else {
                    (cn.visits, cn.w_vec[p] / (cn.visits as f64))
                }
            };
            let score = q_p + c_puct * (e.prior as f64) * sqrt_n / (1.0 + (n_child as f64));
            if score > best_score {
                best_score = score;
                best_edge_idx = ei;
            }
        }
        Some(best_edge_idx)
    }

    fn expand_decision_node(
        &mut self,
        node_idx: u32,
        v_dec: [f64; MAX_PLAYERS],
        top_actions: &[(usize, f32)],
    ) {
        let edges_start = self.edges.len() as u32;
        for &(aid, pr) in top_actions {
            self.edges.push(MctsEdgeV4 {
                action_id: aid as u16,
                prior: pr,
                child: NO_CHILD_V4,
            });
        }
        let edges_len = top_actions.len() as u16;
        let node = &mut self.nodes[node_idx as usize];
        node.v_prior = v_dec;
        node.kind = MctsNodeKindV4::Decision {
            expanded: true,
            edges_start,
            edges_len,
        };
    }

    fn push_child_from_state(&mut self, rl: RlState, depth: u16, stopped: bool) -> u32 {
        let kind = if matches!(rl.game.phase, Phase::FinalFlip | Phase::GameOver) {
            MctsNodeKindV4::Terminal { cached_v: None }
        } else if rl.game.phase == Phase::Flip {
            MctsNodeKindV4::FlipChance { cached_v: None }
        } else if stopped {
            MctsNodeKindV4::Terminal { cached_v: None }
        } else {
            MctsNodeKindV4::Decision {
                expanded: false,
                edges_start: 0,
                edges_len: 0,
            }
        };
        let idx = self.nodes.len() as u32;
        self.nodes.push(MctsNodeV4 {
            state: rl,
            depth,
            visits: 0,
            w_vec: [0.0; MAX_PLAYERS],
            v_prior: [0.0; MAX_PLAYERS],
            kind,
        });
        idx
    }
}

struct PendingLeafV4 {
    tree_idx: usize,
    node_idx: u32,
    path: Vec<u32>,
}

struct PuctEnsembleV4 {
    trees: Vec<MctsTreeV4>,
    cand_active: Vec<bool>,
    base_seed: u64,
    c_puct: f64,
    fpu_penalty: f64,
    sims_done: u32,
}

impl PuctEnsembleV4 {
    fn new(num_cands: usize, base_seed: u64, c_puct: f64, fpu_penalty: f64) -> Self {
        Self {
            trees: Vec::new(),
            cand_active: vec![false; num_cands],
            base_seed,
            c_puct,
            fpu_penalty,
            sims_done: 0,
        }
    }

    fn set_cand_active(&mut self, cand_idx: usize, active: bool) {
        if cand_idx < self.cand_active.len() {
            self.cand_active[cand_idx] = active;
        }
    }

    fn push_tree(&mut self, tree: MctsTreeV4) {
        self.trees.push(tree);
    }

    fn trees(&self) -> &[MctsTreeV4] {
        &self.trees
    }

    fn sims_done(&self) -> u32 {
        self.sims_done
    }

    fn active_tree_count(&self) -> usize {
        self.trees
            .iter()
            .filter(|t| self.cand_active.get(t.cand_idx).copied().unwrap_or(false) && !t.is_terminal_root())
            .count()
    }

    fn run_lockstep_sims(
        &mut self,
        n_sims: u32,
        registry: &CardRegistry,
        net: &PolicyValueNetV4,
        bufs: &mut V4ScratchBufs,
        nn_evals: &mut u32,
    ) {
        if n_sims == 0 || self.trees.is_empty() {
            return;
        }
        let mut pending_dec: Vec<PendingLeafV4> = Vec::with_capacity(self.trees.len());
        let mut pending_flip: Vec<PendingLeafV4> = Vec::with_capacity(self.trees.len());

        for _ in 0..n_sims {
            pending_dec.clear();
            pending_flip.clear();

            for ti in 0..self.trees.len() {
                let ci = self.trees[ti].cand_idx;
                if !self.cand_active.get(ci).copied().unwrap_or(false)
                    || self.trees[ti].is_terminal_root()
                {
                    continue;
                }

                let mut node_idx = 0u32;
                let mut path = Vec::with_capacity(16);
                path.push(0u32);

                for _step in 0..MAX_SELECT_DEPTH_V4 {
                    let kind_tag = match &self.trees[ti].nodes[node_idx as usize].kind {
                        MctsNodeKindV4::Terminal { cached_v } => {
                            if let Some(v) = *cached_v {
                                self.trees[ti].backup(&path, &v);
                                break;
                            }
                            0u8
                        }
                        MctsNodeKindV4::FlipChance { cached_v } => {
                            if let Some(v) = *cached_v {
                                self.trees[ti].backup(&path, &v);
                                break;
                            }
                            1u8
                        }
                        MctsNodeKindV4::Decision { expanded, .. } => {
                            if *expanded { 3u8 } else { 2u8 }
                        }
                    };

                    match kind_tag {
                        0 => {
                            let depth = self.trees[ti].nodes[node_idx as usize].depth;
                            let world_idx = self.trees[ti].world_idx;
                            let leaf_seed = splitmix64(
                                self.base_seed
                                    ^ 0xF1A1_7E00
                                    ^ ((world_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                                    ^ ((node_idx as u64) << 16)
                                    ^ (depth as u64),
                            );
                            let v = evaluate_final_state_win_probs(
                                &self.trees[ti].nodes[node_idx as usize].state.game,
                                registry,
                                PUCT_FINAL_LEAF_MC_FLIPS_V4,
                                leaf_seed,
                            );
                            self.trees[ti].nodes[node_idx as usize].kind =
                                MctsNodeKindV4::Terminal { cached_v: Some(v) };
                            self.trees[ti].backup(&path, &v);
                            break;
                        }
                        1 => {
                            pending_flip.push(PendingLeafV4 {
                                tree_idx: ti,
                                node_idx,
                                path,
                            });
                            break;
                        }
                        2 => {
                            pending_dec.push(PendingLeafV4 {
                                tree_idx: ti,
                                node_idx,
                                path,
                            });
                            break;
                        }
                        _ => {
                            let Some(edge_idx) = self.trees[ti].select_decision_edge(
                                node_idx,
                                self.c_puct,
                                self.fpu_penalty,
                            ) else {
                                let v = self.trees[ti].nodes[node_idx as usize].v_prior;
                                self.trees[ti].backup(&path, &v);
                                break;
                            };
                            let existing_child = self.trees[ti].edges[edge_idx].child;
                            let next_child = if existing_child != NO_CHILD_V4 {
                                existing_child
                            } else {
                                let act_id = self.trees[ti].edges[edge_idx].action_id as usize;
                                let depth = self.trees[ti].nodes[node_idx as usize].depth;
                                let mut child_rl =
                                    self.trees[ti].nodes[node_idx as usize].state.clone();
                                if apply_single_canonical_action_v4(&mut child_rl, registry, act_id)
                                    .is_err()
                                {
                                    let v = self.trees[ti].nodes[node_idx as usize].v_prior;
                                    self.trees[ti].backup(&path, &v);
                                    break;
                                }
                                let stopped =
                                    advance_until_decision_or_flip_for(&mut child_rl, registry, true);
                                let child_idx = self.trees[ti].push_child_from_state(
                                    child_rl,
                                    depth.saturating_add(1),
                                    stopped,
                                );
                                self.trees[ti].edges[edge_idx].child = child_idx;
                                child_idx
                            };
                            path.push(next_child);
                            node_idx = next_child;
                        }
                    }
                }
            }

            // Batched V4 Decision leaf expansion.
            for chunk in pending_dec.chunks(MAX_NN_BATCH) {
                let b = chunk.len();
                for (bi, leaf) in chunk.iter().enumerate() {
                    let rl = &self.trees[leaf.tree_idx].nodes[leaf.node_idx as usize].state;
                    encode_observation_v4_with_raccoon_into(
                        &rl.game,
                        rl.game.active_player as usize,
                        rl.raccoon_selected_pile,
                        registry,
                        false,
                        &mut bufs.obs_batch[bi],
                    );
                    fill_legal_action_mask_v4(
                        &rl.game,
                        rl.raccoon_selected_pile,
                        registry,
                        &mut bufs.masks_batch[bi],
                    );
                }
                net.forward_batch(
                    &bufs.obs_batch[..b],
                    &mut bufs.scratch,
                    &mut bufs.logits_batch[..b],
                    &mut bufs.v_batch[..b],
                );
                *nn_evals += b as u32;

                for (bi, leaf) in chunk.iter().enumerate() {
                    let tree = &mut self.trees[leaf.tree_idx];
                    let rl = &tree.nodes[leaf.node_idx as usize].state;
                    let abs_v_f32 = rotate_v_vec_to_absolute(
                        &bufs.v_batch[bi],
                        rl.game.active_player,
                        rl.game.num_players,
                    );
                    let mut abs_v = [0.0f64; MAX_PLAYERS];
                    for s in 0..tree.num_players {
                        abs_v[s] = abs_v_f32[s] as f64;
                    }
                    let probs = legal_softmax_v4(&bufs.logits_batch[bi], &bufs.masks_batch[bi]);
                    let top = select_top_b_actions_v4(rl, &probs, &bufs.masks_batch[bi]);
                    tree.expand_decision_node(leaf.node_idx, abs_v, &top);
                    tree.backup(&leaf.path, &abs_v);
                }
            }

            // Batched V4 V_after evaluation for FlipChance leaves.
            for chunk in pending_flip.chunks(MAX_NN_BATCH) {
                let b = chunk.len();
                for (bi, leaf) in chunk.iter().enumerate() {
                    let st = &self.trees[leaf.tree_idx].nodes[leaf.node_idx as usize].state.game;
                    encode_afterstate_observation_v4_into(st, registry, false, &mut bufs.obs_batch[bi]);
                }
                net.forward_v_after_batch(
                    &bufs.obs_batch[..b],
                    &mut bufs.scratch,
                    &mut bufs.v_batch[..b],
                );
                *nn_evals += b as u32;

                for (bi, leaf) in chunk.iter().enumerate() {
                    let tree = &mut self.trees[leaf.tree_idx];
                    let st = &tree.nodes[leaf.node_idx as usize].state.game;
                    // encode_afterstate_observation_v4_into uses perspective = first_player.
                    let abs_v_f32 = rotate_v_vec_to_absolute(
                        &bufs.v_batch[bi],
                        st.first_player,
                        st.num_players,
                    );
                    let mut v_after = [0.0f64; MAX_PLAYERS];
                    for s in 0..tree.num_players {
                        v_after[s] = abs_v_f32[s] as f64;
                    }
                    tree.nodes[leaf.node_idx as usize].kind = MctsNodeKindV4::FlipChance {
                        cached_v: Some(v_after),
                    };
                    tree.backup(&leaf.path, &v_after);
                }
            }

            self.sims_done += 1;
        }
    }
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

/// Deterministic Priority-Key shuffle keyed on `(seed, world_idx, round, seat, card_id, copy_idx)`.
/// Identical decks under the same `(seed, world_idx, round, seat)` always produce the exact same
/// draw order, and adding/removing a card preserves the relative order of all other cards.
pub fn priority_key_shuffle_deck(
    deck: &mut DeckBuf,
    seed: u64,
    world_idx: u32,
    round: u32,
    seat: usize,
) {
    let n = deck.len();
    if n <= 1 {
        deck.canonicalize();
        return;
    }
    deck.canonicalize();
    let mut items = Vec::with_capacity(n);
    for i in 0..n {
        if let Some(c) = deck.get(i) {
            items.push(c);
        }
    }
    // Canonical sort so copy_idx assignment is invariant to prior deck ordering.
    items.sort_unstable_by_key(|c| (c.card.0, c.instance_id));
    let mut counts = [0u8; NUM_CARDS];
    let base = splitmix64(
        seed ^ ((world_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ ((round as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
            ^ ((seat as u64).wrapping_mul(0x94D0_49BB_1331_11EB)),
    );
    let mut keyed: Vec<(u64, u8, u8, crate::deck::CardInstance)> = Vec::with_capacity(n);
    for c in items {
        let idx = c.card.index();
        let copy_idx = counts[idx];
        counts[idx] = counts[idx].saturating_add(1);
        let key = splitmix64(
            base ^ ((c.card.0 as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93))
                ^ ((copy_idx as u64).wrapping_mul(0xA076_1D64_78BD_642F)),
        );
        keyed.push((key, c.card.0, copy_idx, c));
    }
    keyed.sort_unstable_by_key(|&(k, cid, cp, _)| (k, cid, cp));
    deck.clear();
    for (_, _, _, c) in keyed {
        deck.push_bottom(c);
    }
}

/// Runs `Phase::Flip` using deterministic Priority-Key Flips for all active seats.
pub fn run_flip_phase_priority_key(
    state: &mut GameState,
    registry: &CardRegistry,
    seed: u64,
    world_idx: u32,
) {
    let n = state.num_players as usize;
    let round = state.round;
    state.clear_pending_after_flip();
    state.pending_skunk_seat = None;

    for offset in 0..n {
        let seat = ((state.first_player as usize) + offset) % n;
        if state.is_final_flip && !state.players[seat].in_tiebreaker {
            continue;
        }
        state.players[seat].grid.clear();
        priority_key_shuffle_deck(&mut state.players[seat].deck, seed, world_idx, round, seat);
        let outcome = execute_player_flip(
            registry,
            &mut state.players[seat].deck,
            &mut state.players[seat].grid,
            &mut state.players[seat].dismissed,
            Some(&mut state.toon_deck),
        );
        for i in 0..outcome.deferred_after_flip_count as usize {
            if let Some(item) = outcome.deferred_after_flip[i] {
                state.push_pending_after_flip(seat, item);
            }
        }
        state.players[seat].total_actions = 2 + outcome.bonus_actions_from_snake_peacock;
        state.players[seat].spendable_fame = outcome.bonus_fame_from_snake_peacock;
    }

    if state.is_final_flip {
        state.clear_pending_after_flip();
    }
    state.phase = Phase::CheckFame;
    state.subphase = SubPhase::None;
}

/// Returns `Some(unique_perms)` if the deck's multiset permutation count is `<= EXACT_PERM_LIMIT`.
pub fn count_unique_deck_perms_bounded(deck: &DeckBuf) -> Option<u64> {
    let n = deck.len();
    if n <= 1 {
        return Some(1);
    }
    let mut counts = [0u32; NUM_CARDS];
    for i in 0..n {
        if let Some(c) = deck.get(i) {
            if c.card.is_valid() {
                counts[c.card.index()] += 1;
            }
        }
    }
    let mut perms: u128 = 1;
    let mut k_so_far: u128 = 0;
    for &c in &counts {
        for j in 1..=(c as u128) {
            k_so_far += 1;
            perms = (perms * k_so_far) / j;
            if perms > EXACT_PERM_LIMIT as u128 {
                return None;
            }
        }
    }
    Some(perms as u64)
}

fn next_lex_perm(arr: &mut [u8]) -> bool {
    let n = arr.len();
    if n < 2 {
        return false;
    }
    let mut i = n - 2;
    while arr[i] >= arr[i + 1] {
        if i == 0 {
            return false;
        }
        i -= 1;
    }
    let mut j = n - 1;
    while arr[j] <= arr[i] {
        j -= 1;
    }
    arr.swap(i, j);
    arr[i + 1..].reverse();
    true
}

#[derive(Clone, Debug)]
struct SeatPmf {
    pmf: [f64; FAME_BINS],
    mean_fame: f64,
    std_fame: f64,
    p_ge_30: f64,
    is_exact: bool,
    samples: u32,
}

impl SeatPmf {
    fn from_counts(counts: &[u64; FAME_BINS], total: u64, is_exact: bool) -> Self {
        let mut pmf = [0.0f64; FAME_BINS];
        let denom = (total.max(1)) as f64;
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut ge30 = 0.0f64;
        for (bin, &c) in counts.iter().enumerate() {
            if c > 0 {
                let p = (c as f64) / denom;
                pmf[bin] = p;
                let fame = (bin as i16 + FAME_MIN) as f64;
                sum += p * fame;
                sum_sq += p * fame * fame;
                if bin as i16 + FAME_MIN >= FINAL_FLIP_THRESHOLD {
                    ge30 += p;
                }
            }
        }
        let var = (sum_sq - sum * sum).max(0.0);
        Self {
            pmf,
            mean_fame: sum,
            std_fame: var.sqrt(),
            p_ge_30: ge30,
            is_exact,
            samples: total as u32,
        }
    }

    fn flip_stats(&self) -> FlipStats {
        FlipStats {
            mean_fame: self.mean_fame,
            std_fame: self.std_fame,
            p_ge_30: self.p_ge_30,
        }
    }
}

fn eval_single_deck_flip_fame(
    registry: &CardRegistry,
    deck: &DeckBuf,
    base_dismissed: &crate::deck::DismissedPile,
    market: &[Option<crate::deck::CardInstance>],
    has_cc: bool,
) -> i16 {
    let mut d = *deck;
    let mut grid = PlayerGrid::default();
    let mut dismissed = *base_dismissed;
    execute_player_flip(registry, &mut d, &mut grid, &mut dismissed, None);
    let ctx = ScoreContext {
        market,
        other_grids: &[],
        own_deck_remaining: d.len(),
        own_dismissed: &dismissed,
    };
    let mut fame = score_player_grid(registry, &grid, &ctx);
    if has_cc {
        fame += CRITICS_CHOICE_BONUS;
    }
    fame
}

fn compute_exact_seat_pmf(
    registry: &CardRegistry,
    deck: &DeckBuf,
    base_dismissed: &crate::deck::DismissedPile,
    market: &[Option<crate::deck::CardInstance>],
    has_cc: bool,
) -> SeatPmf {
    let n = deck.len();
    let mut ids: Vec<u8> = Vec::with_capacity(n);
    for i in 0..n {
        if let Some(c) = deck.get(i) {
            ids.push(c.card.0);
        }
    }
    ids.sort_unstable();
    let mut counts = [0u64; FAME_BINS];
    let mut total = 0u64;
    let mut d = DeckBuf::new();
    loop {
        d.clear();
        for (idx, &cid) in ids.iter().enumerate() {
            d.push_bottom(crate::deck::CardInstance::new(CardId(cid), idx as u16 + 1));
        }
        let fame = eval_single_deck_flip_fame(registry, &d, base_dismissed, market, has_cc);
        let bin = (fame - FAME_MIN).clamp(0, (FAME_BINS - 1) as i16) as usize;
        counts[bin] += 1;
        total += 1;
        if !next_lex_perm(&mut ids) {
            break;
        }
    }
    SeatPmf::from_counts(&counts, total, true)
}

fn compute_mc_seat_pmf(
    registry: &CardRegistry,
    deck: &DeckBuf,
    base_dismissed: &crate::deck::DismissedPile,
    market: &[Option<crate::deck::CardInstance>],
    has_cc: bool,
    start_sample: u32,
    num_samples: u32,
    seed: u64,
    seat: usize,
    counts: &mut [u64; FAME_BINS],
) {
    for s in start_sample..(start_sample + num_samples) {
        let mut d = *deck;
        priority_key_shuffle_deck(&mut d, seed, s, 999, seat);
        let fame = eval_single_deck_flip_fame(registry, &d, base_dismissed, market, has_cc);
        let bin = (fame - FAME_MIN).clamp(0, (FAME_BINS - 1) as i16) as usize;
        counts[bin] += 1;
    }
}

/// Evaluates a terminal (`FinalFlip` or `GameOver`) state across all seats via exact PMF
/// (if `unique_perms <= 1024`) or CRN priority-key MC PMF (`mc_flips`) + `solve_independent_tie_dp`.
pub(crate) fn evaluate_final_state_win_probs(
    state: &GameState,
    registry: &CardRegistry,
    mc_flips: u32,
    seed: u64,
) -> [f64; MAX_PLAYERS] {
    let n = state.num_players as usize;
    let mut out = [0.0f64; MAX_PLAYERS];
    if state.phase == Phase::GameOver {
        let mut best = i16::MIN;
        for s in 0..n {
            if state.players[s].fame > best {
                best = state.players[s].fame;
            }
        }
        let mut ties = 0usize;
        for s in 0..n {
            if state.players[s].fame == best {
                ties += 1;
            }
        }
        let share = 1.0 / (ties.max(1) as f64);
        for s in 0..n {
            if state.players[s].fame == best {
                out[s] = share;
            }
        }
        return out;
    }

    if final_flips_are_independent(state) {
        let mut pmfs = [[0.0f64; FAME_BINS]; MAX_PLAYERS];
        let mut turn_order_rank = [0u8; MAX_PLAYERS];
        let fp = state.first_player as usize;
        for s in 0..n {
            turn_order_rank[s] = ((s + n - fp) % n) as u8;
            let deck = build_owned_deck(state, s);
            let has_cc = state.critics_choice == Some(s as u8);
            let spmf = if count_unique_deck_perms_bounded(&deck).is_some() {
                compute_exact_seat_pmf(
                    registry,
                    &deck,
                    &state.players[s].dismissed,
                    state.active_market(),
                    has_cc,
                )
            } else {
                let mut counts = [0u64; FAME_BINS];
                compute_mc_seat_pmf(
                    registry,
                    &deck,
                    &state.players[s].dismissed,
                    state.active_market(),
                    has_cc,
                    0,
                    mc_flips,
                    seed,
                    s,
                    &mut counts,
                );
                SeatPmf::from_counts(&counts, mc_flips as u64, false)
            };
            pmfs[s] = spmf.pmf;
        }
        let cc_local = state.critics_choice.map(|c| c as usize);
        let win_probs = solve_independent_tie_dp(n, &pmfs[..n], cc_local, &turn_order_rank[..n]);
        for s in 0..n {
            out[s] = win_probs[s];
        }
        return out;
    }

    // Coupled Final Flip fallback: joint CRN rollouts across all seats.
    let mut win_sums = [0.0f64; MAX_PLAYERS];
    for w in 0..mc_flips {
        let mut sim = *state;
        sim.is_final_flip = true;
        for s in 0..n {
            sim.players[s].in_tiebreaker = true;
            sim.players[s].deck = build_owned_deck(state, s);
            sim.players[s].grid.clear();
        }
        let mut guard = 0u32;
        while sim.phase != Phase::GameOver && guard < 16 {
            guard += 1;
            run_flip_phase_priority_key(&mut sim, registry, seed ^ (guard as u64 * 0x9E37), w);
            sim.resolve_check_fame(registry);
        }
        let mut best = i16::MIN;
        for s in 0..n {
            if sim.players[s].fame > best {
                best = sim.players[s].fame;
            }
        }
        let mut ties = 0usize;
        for s in 0..n {
            if sim.players[s].fame == best {
                ties += 1;
            }
        }
        let share = 1.0 / (ties.max(1) as f64);
        for s in 0..n {
            if sim.players[s].fame == best {
                win_sums[s] += share;
            }
        }
    }
    let inv = 1.0 / (mc_flips.max(1) as f64);
    for s in 0..n {
        out[s] = win_sums[s] * inv;
    }
    out
}

fn evaluate_final_state_win_prob(
    state: &GameState,
    registry: &CardRegistry,
    hero: usize,
    mc_flips: u32,
    seed: u64,
) -> f64 {
    evaluate_final_state_win_probs(state, registry, mc_flips, seed)[hero]
}

fn step_reveals_hidden(state: &GameState, action: Action, next: &GameState) -> bool {
    if matches!(action, Action::PigPlaceInDeck(None)) {
        return true;
    }
    if matches!(
        action,
        Action::HireMarketSlot(_) | Action::CrowChoose(Some(_)) | Action::HorseDiscardSlot(_)
    ) && next.toon_deck.len() < state.toon_deck.len()
    {
        return true;
    }
    false
}

fn canonical_action_prob(
    state: &GameState,
    action: Action,
    probs: &[f32; NUM_ACTIONS],
    registry: &CardRegistry,
    net: &PolicyValueNet,
    raccoon_cache: &mut [Option<[f32; NUM_ACTIONS]>; MAX_PLAYERS],
    nn_evals: &mut u32,
) -> f32 {
    if let Action::RaccoonChoose(Some((owner, idx))) = action {
        let card_id = state.players[owner as usize]
            .dismissed
            .as_slice()
            .get(idx)
            .map(|c| c.card);
        if effective_raccoon_pile(state, None) == Some(owner) {
            return card_id
                .map(|cid| crate::rl::local_card_idx(state.season, cid))
                .map(|li| probs[crate::rl::ACT_RACCOON_CARD_START + li])
                .unwrap_or(1e-4f32)
                .max(1e-7f32);
        }
        let hero = state.active_player as usize;
        let n = state.num_players as usize;
        let rel = (owner as usize + n - hero) % n;
        let p_pile = probs[ACT_RACCOON_PILE_START + rel].max(1e-7);
        let card_probs = raccoon_cache[owner as usize].get_or_insert_with(|| {
            let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
            let mut xg = [0.0f32; F_GLOBAL];
            let mut sm = [false; MAX_PLAYERS];
            encode_observation_with_raccoon(state, registry, Some(owner), &mut xs, &mut xg, &mut sm);
            let sub = rl_subphase_of(state, Some(owner));
            let mut logits = [0.0f32; NUM_ACTIONS];
            let mut vv = [0.0f32; MAX_PLAYERS];
            net.forward_one(&xs, &xg, &sm, sub, &mut logits, &mut vv);
            *nn_evals += 1;
            let mut mask = [false; NUM_ACTIONS];
            fill_action_mask_with_raccoon(state, registry, Some(owner), &mut mask);
            legal_softmax(&logits, &mask)
        });
        let p_card: f32 = card_id
            .map(|cid| crate::rl::local_card_idx(state.season, cid))
            .map(|li| card_probs[crate::rl::ACT_RACCOON_CARD_START + li])
            .unwrap_or(1e-4f32)
            .max(1e-7f32);
        return (p_pile * p_card).max(1e-7f32);
    }

    let hero = state.active_player as usize;
    let canon = match action {
        Action::HireMarketSlot(slot) | Action::CrowChoose(Some(slot)) => {
            Some(crate::rl::ACT_MARKET_START + slot)
        }
        Action::DismissGridCard { slot_idx, depth }
        | Action::TargetGridCard(Some((slot_idx, depth))) => state.players[hero].grid.stacks[slot_idx]
            .get(depth)
            .map(|gc| crate::rl::ACT_GRID_TARGET_START + crate::rl::local_card_idx(state.season, gc.card)),
        Action::PassMarketTurn
        | Action::CrowChoose(None)
        | Action::TargetGridCard(None)
        | Action::RaccoonChoose(None) => Some(ACT_PASS),
        Action::HorseDiscardSlot(true) => Some(crate::rl::ACT_HORSE_DISCARD),
        Action::HorseDiscardSlot(false) => Some(crate::rl::ACT_HORSE_KEEP),
        Action::PigPlaceInDeck(Some(seat)) => {
            let n = state.num_players as usize;
            let rel = (seat as usize + n - hero) % n;
            Some(crate::rl::ACT_PIG_START + rel)
        }
        Action::PigPlaceInDeck(None) => Some(crate::rl::ACT_PIG_TOON_DECK),
        Action::RaccoonChoose(Some(_)) | Action::UndoLast => None,
    };
    canon.map(|id| probs[id]).unwrap_or(1e-7).max(1e-7)
}

fn canonical_action_prob_v4(
    state: &GameState,
    action: Action,
    probs: &[f32; NUM_ACTIONS_V4],
    registry: &CardRegistry,
    net: &PolicyValueNetV4,
    bufs: &mut V4ScratchBufs,
    raccoon_cache: &mut [Option<[f32; NUM_ACTIONS_V4]>; MAX_PLAYERS],
    nn_evals: &mut u32,
) -> f32 {
    let hero = state.active_player as usize;
    if let Action::RaccoonChoose(Some((owner, idx))) = action {
        let card_id = state.players[owner as usize]
            .dismissed
            .as_slice()
            .get(idx)
            .map(|c| c.card);
        if effective_raccoon_pile(state, None) == Some(owner) {
            return card_id
                .filter(|cid| cid.is_valid())
                .map(|cid| probs[ACT_RACCOON_CARD_START_V4 + cid.index()])
                .unwrap_or(1e-4f32)
                .max(1e-7f32);
        }
        let n = state.num_players as usize;
        let rel = (owner as usize + n - hero) % n;
        let p_pile = probs[ACT_RACCOON_PILE_START_V4 + rel].max(1e-7);
        let card_probs = raccoon_cache[owner as usize].get_or_insert_with(|| {
            encode_observation_v4_with_raccoon_into(
                state,
                hero,
                Some(owner),
                registry,
                false,
                &mut bufs.obs_batch[0],
            );
            let (logits, _vv) = net.forward(&bufs.obs_batch[0], &mut bufs.scratch);
            *nn_evals += 1;
            fill_legal_action_mask_v4(state, Some(owner), registry, &mut bufs.masks_batch[0]);
            legal_softmax_v4(&logits, &bufs.masks_batch[0])
        });
        let p_card: f32 = card_id
            .filter(|cid| cid.is_valid())
            .map(|cid| card_probs[ACT_RACCOON_CARD_START_V4 + cid.index()])
            .unwrap_or(1e-4f32)
            .max(1e-7f32);
        return (p_pile * p_card).max(1e-7f32);
    }

    action_to_index_v4(state, action, hero, registry)
        .map(|id| probs[id])
        .unwrap_or(1e-7)
        .max(1e-7)
}

fn is_force_included_root_action(
    state: &GameState,
    action: Action,
    registry: &CardRegistry,
) -> bool {
    match action {
        Action::CrowChoose(Some(_))
        | Action::RaccoonChoose(Some(_))
        | Action::PigPlaceInDeck(_) => true,
        Action::HireMarketSlot(slot) => {
            if let Some(ci) = state.market[slot] {
                if matches!(ci.card, CardId::CROW | CardId::RACCOON | CardId::PIG) {
                    return true;
                }
                // Force-include >= 30 Fame triggers (high-Fame card or near threshold).
                let hero = state.active_player as usize;
                let def = registry.get(ci.card);
                if state.players[hero].fame >= 24 && def.base_fame.unwrap_or(0) >= 4 {
                    return true;
                }
            }
            false
        }
        Action::PassMarketTurn => {
            let hero = state.active_player as usize;
            state.final_flip_triggered || state.players[hero].fame >= FINAL_FLIP_THRESHOLD
        }
        _ => false,
    }
}

fn deduplicated_legal_actions(state: &GameState, registry: &CardRegistry) -> Vec<Action> {
    let hero = state.active_player as usize;
    let mut legal = state.legal_actions(registry, false);
    legal.sort_by_key(|&act| match act {
        Action::DismissGridCard { slot_idx, depth } => {
            let grid = &state.players[hero].grid;
            let cost = grid.dismiss_cost(registry, slot_idx, depth).unwrap_or(i16::MAX);
            let auto_prio = if state.is_guaranteed_free_after_market_dismiss(
                registry,
                hero,
                slot_idx,
                depth,
            ) {
                1u8
            } else {
                0u8
            };
            (0u8, cost, auto_prio, slot_idx, depth)
        }
        Action::TargetGridCard(Some((slot_idx, depth))) => {
            let grid = &state.players[hero].grid;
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

    let mut seen_grid: HashSet<u8> = HashSet::new();
    let mut seen_hire: HashSet<u8> = HashSet::new();
    let mut seen_raccoon: HashSet<(u8, u8)> = HashSet::new();
    let mut out = Vec::with_capacity(legal.len());
    for act in legal {
        match act {
            Action::HireMarketSlot(slot) | Action::CrowChoose(Some(slot)) => {
                if let Some(inst) = state.market[slot] {
                    if !seen_hire.insert(inst.card.0) {
                        continue;
                    }
                }
            }
            Action::DismissGridCard { slot_idx, depth } => {
                if state.is_guaranteed_free_after_market_dismiss(registry, hero, slot_idx, depth) {
                    continue;
                }
                if let Some(gc) = state.players[hero].grid.stacks[slot_idx].get(depth) {
                    if !seen_grid.insert(gc.card.0) {
                        continue;
                    }
                }
            }
            Action::TargetGridCard(Some((slot_idx, depth))) => {
                if let Some(gc) = state.players[hero].grid.stacks[slot_idx].get(depth) {
                    if !seen_grid.insert(gc.card.0) {
                        continue;
                    }
                }
            }
            Action::RaccoonChoose(Some((owner, idx))) => {
                if let Some(inst) = state.players[owner as usize].dismissed.as_slice().get(idx) {
                    if !seen_raccoon.insert((owner, inst.card.0)) {
                        continue;
                    }
                }
            }
            _ => {}
        }
        out.push(act);
    }
    out
}

fn mask_dominated_market_actions_v4(
    state: &GameState,
    raccoon_pile: Option<u8>,
    registry: &CardRegistry,
    mask: &mut [bool; NUM_ACTIONS_V4],
) {
    if state.phase != Phase::Market || state.subphase != SubPhase::MarketAction {
        return;
    }
    let hero = state.active_player as usize;
    let mut seen_hire: HashSet<u8> = HashSet::new();
    for slot in 0..state.market_slot_count() {
        let aid = ACT_MARKET_START_V4 + slot;
        if aid < NUM_ACTIONS_V4 && mask[aid] {
            if let Some(inst) = state.market[slot] {
                if !seen_hire.insert(inst.card.0) {
                    mask[aid] = false;
                }
            }
        }
    }
    for aid in ACT_GRID_TARGET_START_V4..ACT_RACCOON_PILE_START_V4 {
        if aid < NUM_ACTIONS_V4 && mask[aid] {
            if let Some(Action::DismissGridCard { slot_idx, depth }) =
                decode_action_for(state, registry, raccoon_pile, aid, true)
            {
                if state.is_guaranteed_free_after_market_dismiss(registry, hero, slot_idx, depth) {
                    if let Some(card_id) = state.players[hero].grid.stacks[slot_idx].get(depth).map(|g| g.card) {
                    let has_non_auto_copy = state.players[hero]
                        .grid
                        .stacks
                        .iter()
                        .enumerate()
                        .any(|(s, st)| {
                            st.as_slice().iter().enumerate().any(|(d, gc)| {
                                !gc.face_down
                                    && gc.card == card_id
                                    && !state.is_guaranteed_free_after_market_dismiss(
                                        registry, hero, s, d,
                                    )
                            })
                        });
                        if !has_non_auto_copy {
                            mask[aid] = false;
                        }
                    }
                }
            }
        }
    }
}

fn mask_dominated_market_actions_v23(
    state: &GameState,
    raccoon_pile: Option<u8>,
    registry: &CardRegistry,
    mask: &mut [bool; NUM_ACTIONS],
) {
    if state.phase != Phase::Market || state.subphase != SubPhase::MarketAction {
        return;
    }
    let hero = state.active_player as usize;
    let mut seen_hire: HashSet<u8> = HashSet::new();
    for slot in 0..state.market_slot_count() {
        let aid = crate::rl::ACT_MARKET_START + slot;
        if aid < NUM_ACTIONS && mask[aid] {
            if let Some(inst) = state.market[slot] {
                if !seen_hire.insert(inst.card.0) {
                    mask[aid] = false;
                }
            }
        }
    }
    for aid in crate::rl::ACT_GRID_TARGET_START..crate::rl::ACT_RACCOON_PILE_START {
        if aid < NUM_ACTIONS && mask[aid] {
            if let Some(Action::DismissGridCard { slot_idx, depth }) =
                decode_action_for(state, registry, raccoon_pile, aid, false)
            {
                if state.is_guaranteed_free_after_market_dismiss(registry, hero, slot_idx, depth) {
                    if let Some(card_id) = state.players[hero].grid.stacks[slot_idx].get(depth).map(|g| g.card) {
                    let has_non_auto_copy = state.players[hero]
                        .grid
                        .stacks
                        .iter()
                        .enumerate()
                        .any(|(s, st)| {
                            st.as_slice().iter().enumerate().any(|(d, gc)| {
                                !gc.face_down
                                    && gc.card == card_id
                                    && !state.is_guaranteed_free_after_market_dismiss(
                                        registry, hero, s, d,
                                    )
                            })
                        });
                        if !has_non_auto_copy {
                            mask[aid] = false;
                        }
                    }
                }
            }
        }
    }
}

/// Builds the display PV for a single root action: root action + greedy deterministic follow-ups
/// within the same turn until a hidden reveal (setting `truncated_at_reveal = true` if truncated).
fn build_greedy_pv(
    sanitized_root: &GameState,
    root_action: Action,
    registry: &CardRegistry,
    net: &PolicyValueNet,
    nn_evals: &mut u32,
) -> (Vec<Action>, bool) {
    let hero = sanitized_root.active_player;
    let root_phase = sanitized_root.phase;
    let mut cur = *sanitized_root;
    let mut pv = vec![root_action];

    let mut next = cur;
    if next.apply_action(registry, root_action).is_err() {
        return (pv, false);
    }
    let rev0 = step_reveals_hidden(&cur, root_action, &next);
    let turn_ended0 = next.phase != root_phase || next.active_player != hero;
    if turn_ended0 {
        return (pv, false);
    }
    if rev0 {
        return (pv, true);
    }
    cur = next;

    for _ in 0..7 {
        let rl = RlState::new(cur);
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
        if count == 0 {
            break;
        }
        let chosen_id = if count == 1 {
            sole
        } else {
            let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
            let mut xg = [0.0f32; F_GLOBAL];
            let mut sm = [false; MAX_PLAYERS];
            rl.encode_observation(registry, &mut xs, &mut xg, &mut sm);
            let sub = rl.rl_subphase();
            let mut logits = [0.0f32; NUM_ACTIONS];
            let mut vv = [0.0f32; MAX_PLAYERS];
            net.forward_one(&xs, &xg, &sm, sub, &mut logits, &mut vv);
            *nn_evals += 1;
            argmax_legal(&logits, &mask)
        };

        // Handle two-step Raccoon pile selection if needed.
        if matches!(cur.subphase, SubPhase::RaccoonHire { .. })
            && chosen_id >= ACT_RACCOON_PILE_START
            && chosen_id < ACT_RACCOON_PILE_START + MAX_PLAYERS
        {
            let rel = chosen_id - ACT_RACCOON_PILE_START;
            let owner = ((cur.active_player as usize + rel) % (cur.num_players as usize)) as u8;
            let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
            let mut xg = [0.0f32; F_GLOBAL];
            let mut sm = [false; MAX_PLAYERS];
            encode_observation_with_raccoon(&cur, registry, Some(owner), &mut xs, &mut xg, &mut sm);
            let sub = rl_subphase_of(&cur, Some(owner));
            let mut logits = [0.0f32; NUM_ACTIONS];
            let mut vv = [0.0f32; MAX_PLAYERS];
            net.forward_one(&xs, &xg, &sm, sub, &mut logits, &mut vv);
            *nn_evals += 1;
            let mut mask2 = [false; NUM_ACTIONS];
            fill_action_mask_with_raccoon(&cur, registry, Some(owner), &mut mask2);
            let card_act_id = argmax_legal(&logits, &mask2);
            let Ok(act) = decode_canonical_action(&cur, registry, Some(owner), card_act_id) else {
                break;
            };
            let mut nxt = cur;
            if nxt.apply_action(registry, act).is_err() {
                break;
            }
            pv.push(act);
            let rev = step_reveals_hidden(&cur, act, &nxt);
            let ended = nxt.phase != root_phase || nxt.active_player != hero;
            if ended {
                return (pv, false);
            }
            if rev {
                return (pv, true);
            }
            cur = nxt;
            continue;
        }

        let Ok(act) = decode_canonical_action(&cur, registry, None, chosen_id) else {
            break;
        };
        let mut nxt = cur;
        if nxt.apply_action(registry, act).is_err() {
            break;
        }
        pv.push(act);
        let rev = step_reveals_hidden(&cur, act, &nxt);
        let ended = nxt.phase != root_phase || nxt.active_player != hero;
        if ended {
            return (pv, false);
        }
        if rev {
            return (pv, true);
        }
        cur = nxt;
    }

    (pv, false)
}

fn build_greedy_pv_v4(
    sanitized_root: &GameState,
    root_action: Action,
    registry: &CardRegistry,
    net: &PolicyValueNetV4,
    bufs: &mut V4ScratchBufs,
    nn_evals: &mut u32,
) -> (Vec<Action>, bool) {
    let hero = sanitized_root.active_player;
    let root_phase = sanitized_root.phase;
    let mut cur = *sanitized_root;
    let mut pv = vec![root_action];

    let mut next = cur;
    if next.apply_action(registry, root_action).is_err() {
        return (pv, false);
    }
    let rev0 = step_reveals_hidden(&cur, root_action, &next);
    let turn_ended0 = next.phase != root_phase || next.active_player != hero;
    if turn_ended0 {
        return (pv, false);
    }
    if rev0 {
        return (pv, true);
    }
    cur = next;

    for _ in 0..7 {
        fill_legal_action_mask_v4(&cur, None, registry, &mut bufs.masks_batch[0]);
        mask_dominated_market_actions_v4(&cur, None, registry, &mut bufs.masks_batch[0]);
        let mut count = 0usize;
        let mut sole = 0usize;
        for (i, &ok) in bufs.masks_batch[0].iter().enumerate() {
            if ok {
                count += 1;
                sole = i;
            }
        }
        if count == 0 {
            break;
        }
        let chosen_id = if count == 1 {
            sole
        } else {
            encode_observation_v4_with_raccoon_into(
                &cur,
                cur.active_player as usize,
                None,
                registry,
                false,
                &mut bufs.obs_batch[0],
            );
            let (logits, _vv) = net.forward(&bufs.obs_batch[0], &mut bufs.scratch);
            *nn_evals += 1;
            argmax_legal_v4(&logits, &bufs.masks_batch[0])
        };

        if matches!(cur.subphase, SubPhase::RaccoonHire { .. })
            && (ACT_RACCOON_PILE_START_V4..ACT_HORSE_KEEP_V4).contains(&chosen_id)
        {
            let rel = chosen_id - ACT_RACCOON_PILE_START_V4;
            let owner = ((cur.active_player as usize + rel) % (cur.num_players as usize)) as u8;
            encode_observation_v4_with_raccoon_into(
                &cur,
                cur.active_player as usize,
                Some(owner),
                registry,
                false,
                &mut bufs.obs_batch[0],
            );
            let (logits, _vv) = net.forward(&bufs.obs_batch[0], &mut bufs.scratch);
            *nn_evals += 1;
            fill_legal_action_mask_v4(&cur, Some(owner), registry, &mut bufs.masks_batch[0]);
            let card_act_id = argmax_legal_v4(&logits, &bufs.masks_batch[0]);
            let Some(act) = index_to_action_v4_with_raccoon(
                &cur,
                card_act_id,
                cur.active_player as usize,
                Some(owner),
                registry,
            ) else {
                break;
            };
            let mut nxt = cur;
            if nxt.apply_action(registry, act).is_err() {
                break;
            }
            pv.push(act);
            let rev = step_reveals_hidden(&cur, act, &nxt);
            let ended = nxt.phase != root_phase || nxt.active_player != hero;
            if ended {
                return (pv, false);
            }
            if rev {
                return (pv, true);
            }
            cur = nxt;
            continue;
        }

        let Some(act) = index_to_action_v4_with_raccoon(
            &cur,
            chosen_id,
            cur.active_player as usize,
            None,
            registry,
        ) else {
            break;
        };
        let mut nxt = cur;
        if nxt.apply_action(registry, act).is_err() {
            break;
        }
        pv.push(act);
        let rev = step_reveals_hidden(&cur, act, &nxt);
        let ended = nxt.phase != root_phase || nxt.active_player != hero;
        if ended {
            return (pv, false);
        }
        if rev {
            return (pv, true);
        }
        cur = nxt;
    }

    (pv, false)
}

/// Appends only forced (single-legal-action) non-revealing same-turn steps to `pv`.
fn append_forced_same_turn_steps(
    cur: &mut GameState,
    hero: u8,
    root_phase: Phase,
    registry: &CardRegistry,
    pv: &mut Vec<Action>,
    is_v4: bool,
) -> bool {
    for _ in 0..7 {
        let act = if is_v4 {
            let mut mask = [false; NUM_ACTIONS_V4];
            fill_legal_action_mask_v4(cur, None, registry, &mut mask);
            let mut count = 0usize;
            let mut sole = 0usize;
            for (i, &ok) in mask.iter().enumerate() {
                if ok {
                    count += 1;
                    sole = i;
                }
            }
            if count != 1 {
                return false;
            }
            let Some(a) =
                index_to_action_v4_with_raccoon(cur, sole, cur.active_player as usize, None, registry)
            else {
                return false;
            };
            a
        } else {
            let rl = RlState::new(*cur);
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
            if count != 1 {
                return false;
            }
            let Ok(a) = decode_canonical_action(cur, registry, None, sole) else {
                return false;
            };
            a
        };
        let mut nxt = *cur;
        if nxt.apply_action(registry, act).is_err() {
            return false;
        }
        pv.push(act);
        let rev = step_reveals_hidden(cur, act, &nxt);
        let ended = nxt.phase != root_phase || nxt.active_player != hero;
        if ended {
            return false;
        }
        if rev {
            return true;
        }
        *cur = nxt;
    }
    false
}

/// Builds a PV containing `root_action` plus only forced (single-legal-action) non-revealing follow-ups.
fn build_forced_only_pv(
    sanitized_root: &GameState,
    root_action: Action,
    registry: &CardRegistry,
    is_v4: bool,
) -> (Vec<Action>, bool) {
    let hero = sanitized_root.active_player;
    let root_phase = sanitized_root.phase;
    let mut cur = *sanitized_root;
    let mut pv = vec![root_action];
    let mut next = cur;
    if next.apply_action(registry, root_action).is_err() {
        return (pv, false);
    }
    let rev0 = step_reveals_hidden(&cur, root_action, &next);
    let ended0 = next.phase != root_phase || next.active_player != hero;
    if ended0 {
        return (pv, false);
    }
    if rev0 {
        return (pv, true);
    }
    cur = next;
    let trunc = append_forced_same_turn_steps(&mut cur, hero, root_phase, registry, &mut pv, is_v4);
    (pv, trunc)
}

/// Builds a PV containing `root_action`, any intermediate forced steps, the searched `searched_second`
/// action, and any trailing forced (single-legal-action) same-turn steps. Never appends unsearched
/// nontrivial NN `argmax` actions.
fn build_searched_pv(
    sanitized_root: &GameState,
    root_action: Action,
    searched_second: Action,
    registry: &CardRegistry,
    is_v4: bool,
) -> Option<(Vec<Action>, bool)> {
    let hero = sanitized_root.active_player;
    let root_phase = sanitized_root.phase;
    let mut cur = *sanitized_root;
    let mut pv = vec![root_action];
    let mut next = cur;
    if next.apply_action(registry, root_action).is_err() {
        return None;
    }
    if step_reveals_hidden(&cur, root_action, &next)
        || next.phase != root_phase
        || next.active_player != hero
    {
        return None;
    }
    cur = next;
    if append_forced_same_turn_steps(&mut cur, hero, root_phase, registry, &mut pv, is_v4) {
        return None;
    }
    if cur.phase != root_phase || cur.active_player != hero {
        return None;
    }
    let mut next2 = cur;
    if next2.apply_action(registry, searched_second).is_err() {
        return None;
    }
    pv.push(searched_second);
    let rev2 = step_reveals_hidden(&cur, searched_second, &next2);
    let ended2 = next2.phase != root_phase || next2.active_player != hero;
    if ended2 {
        return Some((pv, false));
    }
    if rev2 {
        return Some((pv, true));
    }
    cur = next2;
    let trunc = append_forced_same_turn_steps(&mut cur, hero, root_phase, registry, &mut pv, is_v4);
    Some((pv, trunc))
}

#[derive(Clone, Debug)]
struct RootCandV3 {
    root_action: Action,
    pv_actions: Vec<Action>,
    truncated_at_reveal: bool,
    log_prior: f32,
    force_included: bool,
    root_world_invariant: bool,
    cached_second_top: Option<Vec<(usize, f32)>>,
    second_action_v_sum: Vec<f64>,
    second_action_counts: Vec<u32>,

    // Fast pass accumulators
    fast_v_sum: f64,
    fast_worlds: u32,
    fast_flip_stats: Option<FlipStats>,

    final_is_exact: bool,

    // Deep pass paired per-world arrays (strictly lockstep across active deep candidates)
    deep_active: bool,
    deep_search_r1: Vec<f64>,
    deep_v_after: Vec<f64>,
    deep_v_dec: Vec<f64>,
}

impl RootCandV3 {
    fn fast_mean(&self) -> f64 {
        if self.fast_worlds == 0 {
            0.0
        } else {
            self.fast_v_sum / (self.fast_worlds as f64)
        }
    }

    fn deep_worlds(&self) -> usize {
        self.deep_search_r1.len()
    }

    fn deep_cv_mean(&self, m0_crn: f64, cv_fixed: bool, pool_fast_v_after: bool) -> f64 {
        let w = self.deep_search_r1.len();
        if w == 0 {
            return self.fast_mean();
        }
        let wf = w as f64;
        if cv_fixed {
            let mean_v_after: f64 = if pool_fast_v_after && self.fast_worlds > 0 {
                let total_w = (self.fast_worlds as usize) + w;
                (self.fast_v_sum + self.deep_v_after.iter().sum::<f64>()) / (total_w as f64)
            } else {
                self.deep_v_after.iter().sum::<f64>() / wf
            };
            let mean_surplus: f64 = self
                .deep_search_r1
                .iter()
                .zip(self.deep_v_dec.iter())
                .map(|(&s, &vd)| s - vd)
                .sum::<f64>()
                / wf;
            let shrink = wf / (wf + m0_crn);
            (mean_v_after + shrink * mean_surplus).clamp(0.0, 1.0)
        } else {
            let mean_s: f64 = self.deep_search_r1.iter().sum::<f64>() / wf;
            let mean_diff: f64 = self
                .deep_v_after
                .iter()
                .zip(self.deep_v_dec.iter())
                .map(|(&va, &vd)| va - vd)
                .sum::<f64>()
                / wf;
            let alpha = m0_crn / (wf + m0_crn);
            (mean_s + alpha * mean_diff).clamp(0.0, 1.0)
        }
    }

    fn deep_world_sample(&self, idx: usize, m0_crn: f64, cv_fixed: bool) -> f64 {
        let wf = self.deep_search_r1.len().max(1) as f64;
        if cv_fixed {
            let shrink = wf / (wf + m0_crn);
            self.deep_v_after[idx] + shrink * (self.deep_search_r1[idx] - self.deep_v_dec[idx])
        } else {
            let alpha = m0_crn / (wf + m0_crn);
            self.deep_search_r1[idx] + alpha * (self.deep_v_after[idx] - self.deep_v_dec[idx])
        }
    }
}

/// Advances `rl` through non-decision phases and forced single-action steps, stopping at any
/// nontrivial decision (`>= 2` legal actions) or at `Phase::Flip` / `Phase::FinalFlip` / `Phase::GameOver`.
/// Returns `true` if stopped at Flip/FinalFlip/GameOver (or 0 legal actions), `false` at a decision.
pub(crate) fn advance_until_decision_or_flip(rl: &mut RlState, registry: &CardRegistry) -> bool {
    loop {
        match rl.game.phase {
            Phase::Flip | Phase::FinalFlip | Phase::GameOver => return true,
            Phase::AfterMarket => rl.game.resolve_after_market(registry),
            Phase::Cleanup => rl.game.resolve_cleanup(registry),
            Phase::CheckFame => rl.game.resolve_check_fame(registry),
            Phase::AfterFlip | Phase::Market => {
                if rl.game.subphase == SubPhase::None {
                    if rl.game.phase == Phase::AfterFlip {
                        rl.game.phase = Phase::Market;
                        rl.game.subphase = SubPhase::MarketAction;
                        rl.game.active_player = rl.game.first_player;
                        continue;
                    }
                    rl.game.phase = Phase::AfterMarket;
                    continue;
                }
                if !matches!(rl.game.subphase, SubPhase::RaccoonHire { .. }) {
                    rl.raccoon_selected_pile = None;
                }
                let mut mask = [false; NUM_ACTIONS];
                rl.fill_action_mask(registry, &mut mask);
                let mut legal_n = 0usize;
                let mut sole = 0usize;
                for (a, &ok) in mask.iter().enumerate() {
                    if ok {
                        legal_n += 1;
                        sole = a;
                    }
                }
                if legal_n == 0 {
                    return true;
                }
                if legal_n == 1 {
                    let _ = rl.apply_single_canonical_action(registry, sole);
                    continue;
                }
                return false;
            }
        }
    }
}

/// Batched rollout helper: advances all states in `states` through the current Market/AfterFlip
/// round until every state reaches `Phase::Flip`, `Phase::FinalFlip`, or `Phase::GameOver`.
/// If `gumbel_tau > 0.0`, uses CRN Gumbel-Max keyed by `(world_seed, round, seat, dec_idx)`.
/// Otherwise uses greedy top-1 NN policy.
fn rollout_to_afterstate_batched_net(
    states: &mut [RlState],
    world_seeds: &[u64],
    registry: &CardRegistry,
    net: SearchNet<'_>,
    v4_bufs: &mut Option<V4ScratchBufs>,
    gumbel_tau: f32,
    nn_evals: &mut u32,
) {
    let count = states.len();
    if count == 0 {
        return;
    }
    let is_v4 = net.is_v4();
    let mut dec_counters = vec![[0u8; MAX_PLAYERS]; count];
    let mut done = vec![false; count];

    for i in 0..count {
        done[i] = advance_until_decision_or_flip_for(&mut states[i], registry, is_v4);
    }

    for _iter in 0..64 {
        let pending: Vec<usize> = (0..count).filter(|&i| !done[i]).collect();
        if pending.is_empty() {
            break;
        }
        for chunk in pending.chunks(MAX_NN_BATCH) {
            let b = chunk.len();
            match net {
                SearchNet::V23(net23) => {
                    let mut batch_xs = vec![0.0f32; b * MAX_PLAYERS * F_SEAT];
                    let mut batch_xg = vec![0.0f32; b * F_GLOBAL];
                    let mut batch_sm = vec![false; b * MAX_PLAYERS];
                    let mut batch_subs = Vec::with_capacity(b);
                    let mut batch_masks = vec![[false; NUM_ACTIONS]; b];

                    for (bi, &wi) in chunk.iter().enumerate() {
                        let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
                        let mut xg = [0.0f32; F_GLOBAL];
                        let mut sm = [false; MAX_PLAYERS];
                        states[wi].encode_observation(registry, &mut xs, &mut xg, &mut sm);
                        let flat_s =
                            &mut batch_xs[bi * MAX_PLAYERS * F_SEAT..(bi + 1) * MAX_PLAYERS * F_SEAT];
                        for s in 0..MAX_PLAYERS {
                            flat_s[s * F_SEAT..(s + 1) * F_SEAT].copy_from_slice(&xs[s]);
                        }
                        batch_xg[bi * F_GLOBAL..(bi + 1) * F_GLOBAL].copy_from_slice(&xg);
                        batch_sm[bi * MAX_PLAYERS..(bi + 1) * MAX_PLAYERS].copy_from_slice(&sm);
                        batch_subs.push(states[wi].rl_subphase());
                        states[wi].fill_action_mask(registry, &mut batch_masks[bi]);
                    }

                    let mut out_logits = vec![0.0f32; b * NUM_ACTIONS];
                    let mut out_v = vec![0.0f32; b * MAX_PLAYERS];
                    net23.forward_batch(
                        &batch_xs,
                        &batch_xg,
                        &batch_sm,
                        &batch_subs,
                        b,
                        &mut out_logits,
                        &mut out_v,
                    );
                    *nn_evals += b as u32;

                    for (bi, &wi) in chunk.iter().enumerate() {
                        let mut logits = [0.0f32; NUM_ACTIONS];
                        logits.copy_from_slice(&out_logits[bi * NUM_ACTIONS..(bi + 1) * NUM_ACTIONS]);
                        let seat = states[wi].game.active_player;
                        let dec_idx = dec_counters[wi][seat as usize];
                        dec_counters[wi][seat as usize] = dec_idx.wrapping_add(1);
                        let act_id = if gumbel_tau > 0.0 {
                            let round_seed = splitmix64(
                                world_seeds[wi]
                                    ^ ((states[wi].game.round as u64)
                                        .wrapping_mul(0xBF58_476D_1CE4_E5B9)),
                            );
                            select_gumbel_crn_action(
                                &logits,
                                &batch_masks[bi],
                                round_seed,
                                seat,
                                dec_idx,
                                batch_subs[bi],
                                gumbel_tau,
                                0.0,
                                NUM_ACTIONS,
                            )
                        } else {
                            argmax_legal(&logits, &batch_masks[bi])
                        };
                        if states[wi].apply_single_canonical_action(registry, act_id).is_err() {
                            done[wi] = true;
                        } else {
                            done[wi] = advance_until_decision_or_flip(&mut states[wi], registry);
                        }
                    }
                }
                SearchNet::V4(net4) => {
                    let bufs = v4_bufs.get_or_insert_with(V4ScratchBufs::new);
                    for (bi, &wi) in chunk.iter().enumerate() {
                        let rl = &states[wi];
                        encode_observation_v4_with_raccoon_into(
                            &rl.game,
                            rl.game.active_player as usize,
                            rl.raccoon_selected_pile,
                            registry,
                            false,
                            &mut bufs.obs_batch[bi],
                        );
                        fill_legal_action_mask_v4(
                            &rl.game,
                            rl.raccoon_selected_pile,
                            registry,
                            &mut bufs.masks_batch[bi],
                        );
                    }
                    net4.forward_batch(
                        &bufs.obs_batch[..b],
                        &mut bufs.scratch,
                        &mut bufs.logits_batch[..b],
                        &mut bufs.v_batch[..b],
                    );
                    *nn_evals += b as u32;

                    for (bi, &wi) in chunk.iter().enumerate() {
                        let seat = states[wi].game.active_player;
                        let dec_idx = dec_counters[wi][seat as usize];
                        dec_counters[wi][seat as usize] = dec_idx.wrapping_add(1);
                        let act_id = if gumbel_tau > 0.0 {
                            let round_seed = splitmix64(
                                world_seeds[wi]
                                    ^ ((states[wi].game.round as u64)
                                        .wrapping_mul(0xBF58_476D_1CE4_E5B9)),
                            );
                            let sub = states[wi].rl_subphase();
                            select_gumbel_crn_action_v4(
                                &bufs.logits_batch[bi],
                                &bufs.masks_batch[bi],
                                round_seed,
                                seat,
                                dec_idx,
                                sub,
                                gumbel_tau,
                                0.0,
                                NUM_ACTIONS_V4,
                            )
                        } else {
                            argmax_legal_v4(&bufs.logits_batch[bi], &bufs.masks_batch[bi])
                        };
                        if apply_single_canonical_action_v4(&mut states[wi], registry, act_id)
                            .is_err()
                        {
                            done[wi] = true;
                        } else {
                            done[wi] =
                                advance_until_decision_or_flip_for(&mut states[wi], registry, true);
                        }
                    }
                }
            }
        }
    }
}

/// Evaluates `V_after(s_after)` across all seats in batches for `Phase::Flip` states, and
/// Final-Flip PMF DP for `Phase::FinalFlip` / `Phase::GameOver` states.
fn eval_afterstates_batched_all_seats_net(
    states: &[GameState],
    world_seeds: &[u64],
    registry: &CardRegistry,
    net: SearchNet<'_>,
    v4_bufs: &mut Option<V4ScratchBufs>,
    mc_flips: u32,
    nn_evals: &mut u32,
) -> Vec<[f64; MAX_PLAYERS]> {
    let n_total = states.len();
    let mut vals = vec![[0.0f64; MAX_PLAYERS]; n_total];
    let mut nn_indices = Vec::with_capacity(n_total);

    for (i, st) in states.iter().enumerate() {
        if matches!(st.phase, Phase::FinalFlip | Phase::GameOver) {
            vals[i] = evaluate_final_state_win_probs(
                st,
                registry,
                mc_flips,
                splitmix64(world_seeds[i] ^ 0xF1A1_E001),
            );
        } else {
            nn_indices.push(i);
        }
    }

    for chunk in nn_indices.chunks(MAX_NN_BATCH) {
        let b = chunk.len();
        match net {
            SearchNet::V23(net23) => {
                let mut batch_xs = vec![0.0f32; b * MAX_PLAYERS * F_SEAT];
                let mut batch_xg = vec![0.0f32; b * F_GLOBAL];
                let mut batch_sm = vec![false; b * MAX_PLAYERS];

                for (bi, &idx) in chunk.iter().enumerate() {
                    let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
                    let mut xg = [0.0f32; F_GLOBAL];
                    let mut sm = [false; MAX_PLAYERS];
                    encode_afterstate_observation(&states[idx], registry, &mut xs, &mut xg, &mut sm);
                    let flat_s =
                        &mut batch_xs[bi * MAX_PLAYERS * F_SEAT..(bi + 1) * MAX_PLAYERS * F_SEAT];
                    for s in 0..MAX_PLAYERS {
                        flat_s[s * F_SEAT..(s + 1) * F_SEAT].copy_from_slice(&xs[s]);
                    }
                    batch_xg[bi * F_GLOBAL..(bi + 1) * F_GLOBAL].copy_from_slice(&xg);
                    batch_sm[bi * MAX_PLAYERS..(bi + 1) * MAX_PLAYERS].copy_from_slice(&sm);
                }

                let mut out_v_after = vec![0.0f32; b * MAX_PLAYERS];
                net23.forward_v_after_batch(&batch_xs, &batch_xg, &batch_sm, b, &mut out_v_after);
                *nn_evals += b as u32;

                for (bi, &idx) in chunk.iter().enumerate() {
                    let n = states[idx].num_players as usize;
                    // encode_afterstate_observation uses perspective_seat = 0 (canonical seat order).
                    for s in 0..n {
                        vals[idx][s] = out_v_after[bi * MAX_PLAYERS + s] as f64;
                    }
                }
            }
            SearchNet::V4(net4) => {
                let bufs = v4_bufs.get_or_insert_with(V4ScratchBufs::new);
                for (bi, &idx) in chunk.iter().enumerate() {
                    encode_afterstate_observation_v4_into(
                        &states[idx],
                        registry,
                        false,
                        &mut bufs.obs_batch[bi],
                    );
                }
                net4.forward_v_after_batch(
                    &bufs.obs_batch[..b],
                    &mut bufs.scratch,
                    &mut bufs.v_batch[..b],
                );
                *nn_evals += b as u32;

                for (bi, &idx) in chunk.iter().enumerate() {
                    let st = &states[idx];
                    let n = st.num_players as usize;
                    // encode_afterstate_observation_v4_into uses perspective = first_player.
                    let abs_v =
                        rotate_v_vec_to_absolute(&bufs.v_batch[bi], st.first_player, st.num_players);
                    for s in 0..n {
                        vals[idx][s] = abs_v[s] as f64;
                    }
                }
            }
        }
    }

    vals
}

/// Evaluates `V_after(s_after)` for `hero` in batches for all `Phase::Flip` states, and
/// Final-Flip PMF DP for `Phase::FinalFlip` / `Phase::GameOver` states.
fn eval_afterstates_batched_net(
    states: &[GameState],
    world_seeds: &[u64],
    registry: &CardRegistry,
    net: SearchNet<'_>,
    v4_bufs: &mut Option<V4ScratchBufs>,
    hero: usize,
    mc_flips: u32,
    nn_evals: &mut u32,
) -> Vec<f64> {
    eval_afterstates_batched_all_seats_net(
        states,
        world_seeds,
        registry,
        net,
        v4_bufs,
        mc_flips,
        nn_evals,
    )
    .into_iter()
    .map(|v| v[hero])
    .collect()
}

/// Legacy V2/V3 wrapper retained for unit tests.
#[cfg(test)]
fn eval_afterstates_batched(
    states: &[GameState],
    world_seeds: &[u64],
    registry: &CardRegistry,
    net: &PolicyValueNet,
    hero: usize,
    mc_flips: u32,
    nn_evals: &mut u32,
) -> Vec<f64> {
    let mut none_bufs = None;
    eval_afterstates_batched_net(
        states,
        world_seeds,
        registry,
        SearchNet::V23(net),
        &mut none_bufs,
        hero,
        mc_flips,
        nn_evals,
    )
}

/// Fast deterministic CRN estimate of `P(any seat scores >= 30 on next Flip)`, including
/// Critic's Choice bonus, used for Regime 1 vs Regime 2 escalation.
fn estimate_p_any_triggers_30(
    state: &GameState,
    registry: &CardRegistry,
    seed: u64,
) -> f64 {
    const SAMPLES: u32 = 64;
    let n = state.num_players as usize;
    let market = state.active_market();
    let base_seed = splitmix64(seed ^ 0x3030_F119);
    let mut p_none = 1.0f64;
    for s in 0..n {
        let deck = build_owned_deck(state, s);
        let has_cc = state.critics_choice == Some(s as u8);
        let mut ge30 = 0u32;
        for w in 0..SAMPLES {
            let mut d = deck;
            priority_key_shuffle_deck(&mut d, base_seed, w, state.round.saturating_add(1), s);
            let fame = eval_single_deck_flip_fame(
                registry,
                &d,
                &state.players[s].dismissed,
                market,
                has_cc,
            );
            if fame >= FINAL_FLIP_THRESHOLD {
                ge30 += 1;
            }
        }
        let p_s = (ge30 as f64) / (SAMPLES as f64);
        p_none *= 1.0 - p_s;
    }
    (1.0 - p_none).clamp(0.0, 1.0)
}

/// Returns `true` when Hero is the last actor in the Market round and no candidate path can
/// draw or reveal unseen cards from `toon_deck`, making `W = 1` exact and deterministic.
fn has_no_unseen_reveals_for_last_actor(
    state: &GameState,
    candidates: &[RootCandV3],
) -> bool {
    if count_opponents_yet_to_act(state) > 0 {
        return false;
    }
    if state.toon_deck.is_empty() {
        return true;
    }
    if state.active_market().iter().any(|slot| slot.is_none()) {
        return false;
    }
    for c in candidates {
        if matches!(
            c.root_action,
            Action::HireMarketSlot(_)
                | Action::CrowChoose(Some(_))
                | Action::HorseDiscardSlot(_)
                | Action::PigPlaceInDeck(None)
        ) {
            return false;
        }
    }
    let hero = state.active_player as usize;
    if state.players[hero].actions_remaining >= 2 {
        let spend = state.players[hero].spendable_fame;
        for slot in 0..state.market_slot_count() {
            if state.market[slot].is_some() && state.market_price(slot) <= spend {
                return false;
            }
        }
    }
    true
}

/// Returns `true` when at least one opponent yet to act can afford a currently available market
/// card and Hero's candidate set includes a market hire, indicating shared-market contention.
fn is_shared_market_contested(
    state: &GameState,
    candidates: &[RootCandV3],
) -> bool {
    if count_opponents_yet_to_act(state) == 0 {
        return false;
    }
    let hero_considers_market = candidates.iter().any(|c| {
        matches!(
            c.root_action,
            Action::HireMarketSlot(_) | Action::CrowChoose(Some(_))
        )
    });
    if !hero_considers_market {
        return false;
    }
    let Some(min_cost) = (0..state.market_slot_count())
        .filter(|&slot| state.market[slot].is_some())
        .map(|slot| state.market_price(slot))
        .min()
    else {
        return false;
    };
    let hero = state.active_player as usize;
    let n = state.num_players as usize;
    for s in 0..n {
        if s != hero
            && !state.players[s].acted_this_market
            && state.players[s].actions_remaining > 0
            && state.players[s].spendable_fame >= min_cost
        {
            return true;
        }
    }
    false
}

/// Evaluates `V_dec(s')` in batches at decision states (rotated back to absolute `hero`).
fn eval_v_dec_batched_net(
    rls: &[RlState],
    registry: &CardRegistry,
    net: SearchNet<'_>,
    v4_bufs: &mut Option<V4ScratchBufs>,
    hero: usize,
    nn_evals: &mut u32,
) -> Vec<f64> {
    let n_total = rls.len();
    let mut vals = vec![0.0f64; n_total];
    for (chunk_start, chunk) in rls.chunks(MAX_NN_BATCH).enumerate() {
        let base = chunk_start * MAX_NN_BATCH;
        let b = chunk.len();
        match net {
            SearchNet::V23(net23) => {
                let mut batch_xs = vec![0.0f32; b * MAX_PLAYERS * F_SEAT];
                let mut batch_xg = vec![0.0f32; b * F_GLOBAL];
                let mut batch_sm = vec![false; b * MAX_PLAYERS];
                let mut batch_subs = Vec::with_capacity(b);

                for (bi, rl) in chunk.iter().enumerate() {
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
                }

                let mut out_logits = vec![0.0f32; b * NUM_ACTIONS];
                let mut out_v = vec![0.0f32; b * MAX_PLAYERS];
                net23.forward_batch(
                    &batch_xs,
                    &batch_xg,
                    &batch_sm,
                    &batch_subs,
                    b,
                    &mut out_logits,
                    &mut out_v,
                );
                *nn_evals += b as u32;

                for (bi, rl) in chunk.iter().enumerate() {
                    let mut rel_v = [0.0f32; MAX_PLAYERS];
                    rel_v.copy_from_slice(&out_v[bi * MAX_PLAYERS..(bi + 1) * MAX_PLAYERS]);
                    let abs_v =
                        rotate_v_vec_to_absolute(&rel_v, rl.game.active_player, rl.game.num_players);
                    vals[base + bi] = abs_v[hero] as f64;
                }
            }
            SearchNet::V4(net4) => {
                let bufs = v4_bufs.get_or_insert_with(V4ScratchBufs::new);
                for (bi, rl) in chunk.iter().enumerate() {
                    encode_observation_v4_with_raccoon_into(
                        &rl.game,
                        rl.game.active_player as usize,
                        rl.raccoon_selected_pile,
                        registry,
                        false,
                        &mut bufs.obs_batch[bi],
                    );
                }
                net4.forward_batch(
                    &bufs.obs_batch[..b],
                    &mut bufs.scratch,
                    &mut bufs.logits_batch[..b],
                    &mut bufs.v_batch[..b],
                );
                *nn_evals += b as u32;

                for (bi, rl) in chunk.iter().enumerate() {
                    let abs_v = rotate_v_vec_to_absolute(
                        &bufs.v_batch[bi],
                        rl.game.active_player,
                        rl.game.num_players,
                    );
                    vals[base + bi] = abs_v[hero] as f64;
                }
            }
        }
    }
    vals
}

/// Rolls pre-hero seats in Round `r+1` with CRN Gumbel-Max (`tau = 1.0`) until hero's decision
/// or the round ends (`Phase::Flip` / `Phase::FinalFlip` / `Phase::GameOver`).
fn rollout_to_hero_r1_batched_net(
    states: &mut [RlState],
    world_seeds: &[u64],
    registry: &CardRegistry,
    net: SearchNet<'_>,
    v4_bufs: &mut Option<V4ScratchBufs>,
    hero: u8,
    gumbel_tau: f32,
    nn_evals: &mut u32,
) {
    let count = states.len();
    if count == 0 {
        return;
    }
    let is_v4 = net.is_v4();
    let mut dec_counters = vec![[0u8; MAX_PLAYERS]; count];
    let mut stopped = vec![false; count];

    let advance = |rl: &mut RlState| -> bool {
        loop {
            match rl.game.phase {
                Phase::Flip | Phase::FinalFlip | Phase::GameOver => return true,
                Phase::AfterMarket => rl.game.resolve_after_market(registry),
                Phase::Cleanup => rl.game.resolve_cleanup(registry),
                Phase::CheckFame => rl.game.resolve_check_fame(registry),
                Phase::AfterFlip | Phase::Market => {
                    if rl.game.subphase == SubPhase::None {
                        if rl.game.phase == Phase::AfterFlip {
                            rl.game.phase = Phase::Market;
                            rl.game.subphase = SubPhase::MarketAction;
                            rl.game.active_player = rl.game.first_player;
                            continue;
                        }
                        rl.game.phase = Phase::AfterMarket;
                        continue;
                    }
                    if !matches!(rl.game.subphase, SubPhase::RaccoonHire { .. }) {
                        rl.raccoon_selected_pile = None;
                    }
                    let (legal_n, sole) = if is_v4 {
                        let mut mask = [false; NUM_ACTIONS_V4];
                        fill_legal_action_mask_v4(
                            &rl.game,
                            rl.raccoon_selected_pile,
                            registry,
                            &mut mask,
                        );
                        let mut ln = 0usize;
                        let mut s = 0usize;
                        for (a, &ok) in mask.iter().enumerate() {
                            if ok {
                                ln += 1;
                                s = a;
                            }
                        }
                        (ln, s)
                    } else {
                        let mut mask = [false; NUM_ACTIONS];
                        rl.fill_action_mask(registry, &mut mask);
                        let mut ln = 0usize;
                        let mut s = 0usize;
                        for (a, &ok) in mask.iter().enumerate() {
                            if ok {
                                ln += 1;
                                s = a;
                            }
                        }
                        (ln, s)
                    };
                    if legal_n == 0 {
                        return true;
                    }
                    if legal_n == 1 {
                        let _ = apply_single_canonical_action_for(rl, registry, sole, is_v4);
                        continue;
                    }
                    // Stop if it's hero's decision!
                    return rl.game.active_player == hero;
                }
            }
        }
    };

    for i in 0..count {
        stopped[i] = advance(&mut states[i]);
    }

    for _iter in 0..48 {
        let pending: Vec<usize> = (0..count).filter(|&i| !stopped[i]).collect();
        if pending.is_empty() {
            break;
        }
        for chunk in pending.chunks(MAX_NN_BATCH) {
            let b = chunk.len();
            match net {
                SearchNet::V23(net23) => {
                    let mut batch_xs = vec![0.0f32; b * MAX_PLAYERS * F_SEAT];
                    let mut batch_xg = vec![0.0f32; b * F_GLOBAL];
                    let mut batch_sm = vec![false; b * MAX_PLAYERS];
                    let mut batch_subs = Vec::with_capacity(b);
                    let mut batch_masks = vec![[false; NUM_ACTIONS]; b];

                    for (bi, &wi) in chunk.iter().enumerate() {
                        let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
                        let mut xg = [0.0f32; F_GLOBAL];
                        let mut sm = [false; MAX_PLAYERS];
                        states[wi].encode_observation(registry, &mut xs, &mut xg, &mut sm);
                        let flat_s =
                            &mut batch_xs[bi * MAX_PLAYERS * F_SEAT..(bi + 1) * MAX_PLAYERS * F_SEAT];
                        for s in 0..MAX_PLAYERS {
                            flat_s[s * F_SEAT..(s + 1) * F_SEAT].copy_from_slice(&xs[s]);
                        }
                        batch_xg[bi * F_GLOBAL..(bi + 1) * F_GLOBAL].copy_from_slice(&xg);
                        batch_sm[bi * MAX_PLAYERS..(bi + 1) * MAX_PLAYERS].copy_from_slice(&sm);
                        batch_subs.push(states[wi].rl_subphase());
                        states[wi].fill_action_mask(registry, &mut batch_masks[bi]);
                    }

                    let mut out_logits = vec![0.0f32; b * NUM_ACTIONS];
                    let mut out_v = vec![0.0f32; b * MAX_PLAYERS];
                    net23.forward_batch(
                        &batch_xs,
                        &batch_xg,
                        &batch_sm,
                        &batch_subs,
                        b,
                        &mut out_logits,
                        &mut out_v,
                    );
                    *nn_evals += b as u32;

                    for (bi, &wi) in chunk.iter().enumerate() {
                        let mut logits = [0.0f32; NUM_ACTIONS];
                        logits.copy_from_slice(&out_logits[bi * NUM_ACTIONS..(bi + 1) * NUM_ACTIONS]);
                        let act_id = if gumbel_tau <= 0.0 {
                            argmax_legal(&logits, &batch_masks[bi])
                        } else {
                            let seat = states[wi].game.active_player;
                            let dec_idx = dec_counters[wi][seat as usize];
                            dec_counters[wi][seat as usize] = dec_idx.wrapping_add(1);
                            let round_seed = splitmix64(
                                world_seeds[wi]
                                    ^ ((states[wi].game.round as u64)
                                        .wrapping_mul(0xBF58_476D_1CE4_E5B9)),
                            );
                            select_gumbel_crn_action(
                                &logits,
                                &batch_masks[bi],
                                round_seed,
                                seat,
                                dec_idx,
                                batch_subs[bi],
                                gumbel_tau,
                                0.0,
                                NUM_ACTIONS,
                            )
                        };
                        if states[wi].apply_single_canonical_action(registry, act_id).is_err() {
                            stopped[wi] = true;
                        } else {
                            stopped[wi] = advance(&mut states[wi]);
                        }
                    }
                }
                SearchNet::V4(net4) => {
                    let bufs = v4_bufs.get_or_insert_with(V4ScratchBufs::new);
                    for (bi, &wi) in chunk.iter().enumerate() {
                        let rl = &states[wi];
                        encode_observation_v4_with_raccoon_into(
                            &rl.game,
                            rl.game.active_player as usize,
                            rl.raccoon_selected_pile,
                            registry,
                            false,
                            &mut bufs.obs_batch[bi],
                        );
                        fill_legal_action_mask_v4(
                            &rl.game,
                            rl.raccoon_selected_pile,
                            registry,
                            &mut bufs.masks_batch[bi],
                        );
                    }
                    net4.forward_batch(
                        &bufs.obs_batch[..b],
                        &mut bufs.scratch,
                        &mut bufs.logits_batch[..b],
                        &mut bufs.v_batch[..b],
                    );
                    *nn_evals += b as u32;

                    for (bi, &wi) in chunk.iter().enumerate() {
                        let act_id = if gumbel_tau <= 0.0 {
                            argmax_legal_v4(&bufs.logits_batch[bi], &bufs.masks_batch[bi])
                        } else {
                            let seat = states[wi].game.active_player;
                            let dec_idx = dec_counters[wi][seat as usize];
                            dec_counters[wi][seat as usize] = dec_idx.wrapping_add(1);
                            let round_seed = splitmix64(
                                world_seeds[wi]
                                    ^ ((states[wi].game.round as u64)
                                        .wrapping_mul(0xBF58_476D_1CE4_E5B9)),
                            );
                            let sub = states[wi].rl_subphase();
                            select_gumbel_crn_action_v4(
                                &bufs.logits_batch[bi],
                                &bufs.masks_batch[bi],
                                round_seed,
                                seat,
                                dec_idx,
                                sub,
                                gumbel_tau,
                                0.0,
                                NUM_ACTIONS_V4,
                            )
                        };
                        if apply_single_canonical_action_v4(&mut states[wi], registry, act_id)
                            .is_err()
                        {
                            stopped[wi] = true;
                        } else {
                            stopped[wi] = advance(&mut states[wi]);
                        }
                    }
                }
            }
        }
    }
}

/// Cooperative two-stage anytime search session (Pillar 1 v3).
pub struct SearchSessionV3 {
    sanitized_root: GameState,
    config: SearchV3Config,
    seed: u64,
    hero: u8,
    num_players: u8,
    is_final_market: bool,
    opps_yet_to_act: usize,
    use_final_pmf_branch: bool,
    regime: SearchRegime,
    p_any_triggers_30: f64,
    deterministic_no_reveals: bool,
    market_contested: bool,
    all_final_exact: bool,
    base_independent: bool,

    v_vec: [f32; MAX_PLAYERS],
    current_flip_stats: FlipStats,
    candidates: Vec<RootCandV3>,
    top1_log_prior: f32,

    // Cached opponent PMFs for Final Market 0-opps branch
    opp_pmfs: [Option<SeatPmf>; MAX_PLAYERS],
    opp_mc_counts: [[u64; FAME_BINS]; MAX_PLAYERS],
    final_mc_stage_idx: usize,

    phase: SearchV3Phase,
    fast_worlds_done: u32,
    deep_worlds_done: u32,
    deep_pruned_at_32: bool,
    deep_halving_stage: u8,
    puct_ensemble: Option<PuctEnsemble>,
    puct_ensemble_v4: Option<PuctEnsembleV4>,
    v4_bufs: Option<V4ScratchBufs>,
    puct_halved: bool,
    nn_evals: u32,
    stopped_early: bool,
    done: bool,
    single_legal_only: bool,
}

impl SearchSessionV3 {
    pub fn new(
        state: &GameState,
        registry: &CardRegistry,
        net: &PolicyValueNet,
        config: SearchV3Config,
        seed: u64,
    ) -> Self {
        Self::new_net(state, registry, SearchNet::V23(net), config, seed)
    }

    pub fn new_v4(
        state: &GameState,
        registry: &CardRegistry,
        net: &PolicyValueNetV4,
        config: SearchV3Config,
        seed: u64,
    ) -> Self {
        Self::new_net(state, registry, SearchNet::V4(net), config, seed)
    }

    fn new_net(
        state: &GameState,
        registry: &CardRegistry,
        net: SearchNet<'_>,
        config: SearchV3Config,
        seed: u64,
    ) -> Self {
        let is_v4 = net.is_v4();
        let mut v4_bufs = if is_v4 {
            Some(V4ScratchBufs::new())
        } else {
            None
        };
        let sanitized_root = sanitize_search_state(state, seed);
        let hero = sanitized_root.active_player;
        let num_players = sanitized_root.num_players;
        let is_final_market = is_final_market_turn(&sanitized_root);
        let opps_yet_to_act = count_opponents_yet_to_act(&sanitized_root);
        let base_independent = final_flips_are_independent(&sanitized_root);
        let p_any_triggers_30 = if is_final_market {
            1.0
        } else if config.regime_split && sanitized_root.round < config.deep_min_round {
            estimate_p_any_triggers_30(&sanitized_root, registry, seed)
        } else {
            0.0
        };
        let regime = if !config.regime_split {
            SearchRegime::Legacy
        } else if is_final_market {
            SearchRegime::Regime3FinalMarket
        } else if sanitized_root.round < config.deep_min_round
            && p_any_triggers_30 < config.trigger_p30_thresh
        {
            SearchRegime::Regime1Early
        } else {
            SearchRegime::Regime2MidLate
        };

        let hero_deck = build_owned_deck(&sanitized_root, hero as usize);
        let current_flip_stats = evaluate_deck_flip_ev(
            registry,
            &hero_deck,
            &sanitized_root.players[hero as usize].dismissed,
            &sanitized_root.market,
            Some(&sanitized_root.toon_deck),
            config.instant_flip_rollouts.max(32),
            splitmix64(seed ^ 0xA11C_E501),
        );

        let mut nn_evals = 1u32;
        let (v_vec, probs_v23, probs_v4) = match net {
            SearchNet::V23(net23) => {
                let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
                let mut xg = [0.0f32; F_GLOBAL];
                let mut sm = [false; MAX_PLAYERS];
                encode_observation_with_raccoon(
                    &sanitized_root,
                    registry,
                    None,
                    &mut xs,
                    &mut xg,
                    &mut sm,
                );
                let sub = rl_subphase_of(&sanitized_root, None);
                let mut logits = [0.0f32; NUM_ACTIONS];
                let mut rel_v = [0.0f32; MAX_PLAYERS];
                net23.forward_one(&xs, &xg, &sm, sub, &mut logits, &mut rel_v);
                let v_vec = rotate_v_vec_to_absolute(&rel_v, hero, num_players);
                let mut mask = [false; NUM_ACTIONS];
                fill_action_mask_with_raccoon(&sanitized_root, registry, None, &mut mask);
                let probs = legal_softmax(&logits, &mask);
                (v_vec, Some(probs), None)
            }
            SearchNet::V4(net4) => {
                let bufs = v4_bufs.as_mut().expect("v4_bufs initialized");
                encode_observation_v4_with_raccoon_into(
                    &sanitized_root,
                    hero as usize,
                    None,
                    registry,
                    false,
                    &mut bufs.obs_batch[0],
                );
                let (logits, rel_v) = net4.forward(&bufs.obs_batch[0], &mut bufs.scratch);
                let v_vec = rotate_v_vec_to_absolute(&rel_v, hero, num_players);
                fill_legal_action_mask_v4(&sanitized_root, None, registry, &mut bufs.masks_batch[0]);
                let probs = legal_softmax_v4(&logits, &bufs.masks_batch[0]);
                (v_vec, None, Some(probs))
            }
        };

        let legal = deduplicated_legal_actions(&sanitized_root, registry);
        if legal.len() <= 1 {
            let mut cands = Vec::new();
            if let Some(&act) = legal.first() {
                cands.push(RootCandV3 {
                    root_action: act,
                    pv_actions: vec![act],
                    truncated_at_reveal: false,
                    log_prior: 0.0,
                    force_included: true,
                    root_world_invariant: true,
                    cached_second_top: None,
                    second_action_v_sum: Vec::new(),
                    second_action_counts: Vec::new(),
                    fast_v_sum: v_vec[hero as usize] as f64,
                    fast_worlds: 1,
                    fast_flip_stats: Some(current_flip_stats),
                    final_is_exact: true,
                    deep_active: false,
                    deep_search_r1: Vec::new(),
                    deep_v_after: Vec::new(),
                    deep_v_dec: Vec::new(),
                });
            }
            return Self {
                sanitized_root,
                config,
                seed,
                hero,
                num_players,
                is_final_market,
                opps_yet_to_act,
                use_final_pmf_branch: false,
                regime,
                p_any_triggers_30,
                deterministic_no_reveals: true,
                market_contested: false,
                all_final_exact: true,
                base_independent,
                v_vec,
                current_flip_stats,
                candidates: cands,
                top1_log_prior: 0.0,
                opp_pmfs: [const { None }; MAX_PLAYERS],
                opp_mc_counts: [[0u64; FAME_BINS]; MAX_PLAYERS],
                final_mc_stage_idx: 0,
                phase: SearchV3Phase::Fast,
                fast_worlds_done: 1,
                deep_worlds_done: 0,
                deep_pruned_at_32: false,
                deep_halving_stage: 0,
                puct_ensemble: None,
                puct_ensemble_v4: None,
                v4_bufs,
                puct_halved: false,
                nn_evals,
                stopped_early: false,
                done: true,
                single_legal_only: true,
            };
        }

        // Score every legal immediate action by NN prior and apply nucleus pruning.
        let mut scored: Vec<(Action, f32, bool)> = match net {
            SearchNet::V23(net23) => {
                let probs = probs_v23.as_ref().expect("probs_v23 initialized");
                let mut raccoon_cache: [Option<[f32; NUM_ACTIONS]>; MAX_PLAYERS] =
                    [None; MAX_PLAYERS];
                legal
                    .into_iter()
                    .map(|act| {
                        let p = canonical_action_prob(
                            &sanitized_root,
                            act,
                            probs,
                            registry,
                            net23,
                            &mut raccoon_cache,
                            &mut nn_evals,
                        );
                        let forced = is_force_included_root_action(&sanitized_root, act, registry);
                        (act, p, forced)
                    })
                    .collect()
            }
            SearchNet::V4(net4) => {
                let probs = probs_v4.as_ref().expect("probs_v4 initialized");
                let bufs = v4_bufs.as_mut().expect("v4_bufs initialized");
                let mut raccoon_cache: [Option<[f32; NUM_ACTIONS_V4]>; MAX_PLAYERS] =
                    [None; MAX_PLAYERS];
                legal
                    .into_iter()
                    .map(|act| {
                        let p = canonical_action_prob_v4(
                            &sanitized_root,
                            act,
                            probs,
                            registry,
                            net4,
                            bufs,
                            &mut raccoon_cache,
                            &mut nn_evals,
                        );
                        let forced = is_force_included_root_action(&sanitized_root, act, registry);
                        (act, p, forced)
                    })
                    .collect()
            }
        };
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));

        let max_root_cands = if regime == SearchRegime::Regime1Early {
            config.regime1_max_cands.max(1)
        } else {
            10
        };
        let mut kept: Vec<(Action, f32, bool)> = Vec::with_capacity(max_root_cands);
        let mut cum_mass = 0.0f32;
        for &(act, p, forced) in &scored {
            let need_min = kept.len() < 3.min(max_root_cands);
            let in_nucleus = kept.len() < max_root_cands && (cum_mass < 0.992 || p >= 0.002);
            if need_min || in_nucleus {
                kept.push((act, p, forced));
                cum_mass += p;
            } else if forced {
                // Always force-include >=30 triggers and Crow/Raccoon/Pig powers.
                kept.push((act, p, forced));
            }
        }

        let top1_log_prior = kept[0].1.max(1e-7).ln();
        let mut candidates = Vec::with_capacity(kept.len());
        for (act, p, forced) in kept {
            let (pv_actions, truncated_at_reveal) = match net {
                SearchNet::V23(net23) => {
                    build_greedy_pv(&sanitized_root, act, registry, net23, &mut nn_evals)
                }
                SearchNet::V4(net4) => build_greedy_pv_v4(
                    &sanitized_root,
                    act,
                    registry,
                    net4,
                    v4_bufs.as_mut().expect("v4_bufs initialized"),
                    &mut nn_evals,
                ),
            };
            let root_world_invariant = {
                let mut st_chk = sanitized_root;
                if st_chk.apply_action(registry, act).is_ok() {
                    let rev = step_reveals_hidden(&sanitized_root, act, &st_chk);
                    let mut rl_chk = RlState::new(st_chk);
                    let _ = advance_to_decision_or_terminal_for(&mut rl_chk, registry, is_v4);
                    !rev
                        && rl_chk.game.toon_deck.len() == sanitized_root.toon_deck.len()
                        && rl_chk.game.phase == sanitized_root.phase
                        && rl_chk.game.round == sanitized_root.round
                } else {
                    false
                }
            };
            candidates.push(RootCandV3 {
                root_action: act,
                pv_actions,
                truncated_at_reveal,
                log_prior: p.max(1e-7).ln(),
                force_included: forced,
                root_world_invariant,
                cached_second_top: None,
                second_action_v_sum: Vec::new(),
                second_action_counts: Vec::new(),
                fast_v_sum: 0.0,
                fast_worlds: 0,
                fast_flip_stats: None,
                final_is_exact: false,
                deep_active: false,
                deep_search_r1: Vec::new(),
                deep_v_after: Vec::new(),
                deep_v_dec: Vec::new(),
            });
        }

        let use_final_pmf_branch = is_final_market && opps_yet_to_act == 0;
        let deterministic_no_reveals = regime == SearchRegime::Regime1Early
            && has_no_unseen_reveals_for_last_actor(&sanitized_root, &candidates);
        let market_contested = regime == SearchRegime::Regime1Early
            && is_shared_market_contested(&sanitized_root, &candidates);

        Self {
            sanitized_root,
            config,
            seed,
            hero,
            num_players,
            is_final_market,
            opps_yet_to_act,
            use_final_pmf_branch,
            regime,
            p_any_triggers_30,
            deterministic_no_reveals,
            market_contested,
            all_final_exact: false,
            base_independent,
            v_vec,
            current_flip_stats,
            candidates,
            top1_log_prior,
            opp_pmfs: [const { None }; MAX_PLAYERS],
            opp_mc_counts: [[0u64; FAME_BINS]; MAX_PLAYERS],
            final_mc_stage_idx: 0,
            phase: SearchV3Phase::Fast,
            fast_worlds_done: 0,
            deep_worlds_done: 0,
            deep_pruned_at_32: false,
            deep_halving_stage: 0,
            puct_ensemble: None,
            puct_ensemble_v4: None,
            v4_bufs,
            puct_halved: false,
            nn_evals,
            stopped_early: false,
            done: false,
            single_legal_only: false,
        }
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    pub fn phase(&self) -> SearchV3Phase {
        self.phase
    }

    pub fn fast_complete(&self) -> bool {
        self.done || self.phase == SearchV3Phase::Deep
    }

    pub fn deep_worlds_done(&self) -> u32 {
        self.deep_worlds_done
    }

    pub fn regime(&self) -> SearchRegime {
        self.regime
    }

    pub fn p_any_triggers_30(&self) -> f64 {
        self.p_any_triggers_30
    }

    pub fn is_deterministic_no_reveals(&self) -> bool {
        self.deterministic_no_reveals
    }

    #[inline]
    fn effective_fast_worlds(&self) -> u32 {
        match self.regime {
            SearchRegime::Regime1Early => {
                if self.deterministic_no_reveals {
                    1
                } else {
                    self.config.regime1_worlds.max(1)
                }
            }
            _ => self.config.fast_worlds.max(1),
        }
    }

    #[inline]
    fn regime2_uses_puct(&self) -> bool {
        match self.num_players {
            2 => self.config.regime2_2p_use_puct,
            3 => self.config.regime2_3p_use_puct,
            4.. => self.config.regime2_4p_use_puct,
            _ => false,
        }
    }

    #[inline]
    fn allows_deep_session(&self) -> bool {
        match self.regime {
            SearchRegime::Regime1Early => false,
            SearchRegime::Regime2MidLate => {
                self.config.max_budget_ms > self.config.fast_budget_ms
                    && if self.regime2_uses_puct() {
                        self.effective_puct_worlds() > 0 && self.effective_puct_sims() > 0
                    } else {
                        self.config.regime2_2p_worlds > 0
                    }
            }
            SearchRegime::Regime3FinalMarket => {
                self.config.max_budget_ms > self.config.fast_budget_ms
                    && (self.use_final_pmf_branch || self.effective_two_round_worlds() > 0)
            }
            SearchRegime::Legacy => self.config.allows_deep(),
        }
    }

    #[inline]
    fn use_puct_deep(&self) -> bool {
        match self.regime {
            SearchRegime::Regime1Early | SearchRegime::Regime3FinalMarket => false,
            SearchRegime::Regime2MidLate => self.regime2_uses_puct(),
            SearchRegime::Legacy => {
                self.config.deep_algo == DeepAlgo::Puct
                    && !(self.is_final_market && self.opps_yet_to_act > 0)
            }
        }
    }

    #[inline]
    fn effective_puct_worlds(&self) -> u32 {
        match self.regime {
            SearchRegime::Regime2MidLate => {
                if self.num_players == 2 && self.config.regime2_2p_puct_worlds > 0 {
                    self.config.regime2_2p_puct_worlds
                } else if self.num_players >= 4 && self.config.regime2_4p_puct_worlds > 0 {
                    self.config.regime2_4p_puct_worlds
                } else {
                    self.config.regime2_mp_puct_worlds
                }
            }
            _ => self.config.puct_worlds,
        }
    }

    #[inline]
    fn effective_puct_sims(&self) -> u32 {
        match self.regime {
            SearchRegime::Regime2MidLate => {
                if self.num_players == 2 && self.config.regime2_2p_puct_sims > 0 {
                    self.config.regime2_2p_puct_sims
                } else if self.num_players >= 4 && self.config.regime2_4p_puct_sims > 0 {
                    self.config.regime2_4p_puct_sims
                } else {
                    self.config.regime2_mp_puct_sims
                }
            }
            _ => self.config.puct_sims,
        }
    }

    #[inline]
    fn should_branch_next_opp(&self) -> bool {
        self.regime == SearchRegime::Regime1Early
            && self.config.regime1_opp_branch > 1
            && self.market_contested
    }

    #[inline]
    fn effective_two_round_worlds(&self) -> u32 {
        match self.regime {
            SearchRegime::Regime1Early => 0,
            SearchRegime::Regime2MidLate => self.config.regime2_2p_worlds,
            SearchRegime::Regime3FinalMarket => {
                if self.config.final_opp_worlds > 0 {
                    self.config.final_opp_worlds
                } else {
                    32
                }
            }
            SearchRegime::Legacy => {
                if self.config.deep_algo == DeepAlgo::Puct
                    && self.is_final_market
                    && self.opps_yet_to_act > 0
                {
                    if self.config.final_opp_worlds > 0 {
                        return self.config.final_opp_worlds;
                    }
                    let target = if self.config.puct_worlds <= 16 {
                        64
                    } else {
                        self.config.max_deep_worlds.max(64)
                    };
                    if self.config.max_deep_worlds > 0 {
                        self.config
                            .max_deep_worlds
                            .min(target)
                            .max(self.config.puct_worlds)
                    } else {
                        target.max(self.config.puct_worlds)
                    }
                } else {
                    self.config.max_deep_worlds
                }
            }
        }
    }

    pub fn progress(&self) -> f64 {
        if self.done {
            return 1.0;
        }
        if !self.allows_deep_session() || (self.use_final_pmf_branch && self.all_final_exact) {
            let target = self.effective_fast_worlds() as f64;
            return ((self.fast_worlds_done as f64) / target).clamp(0.0, 0.99);
        }
        match self.phase {
            SearchV3Phase::Fast => {
                let target = self.effective_fast_worlds() as f64;
                0.20 * ((self.fast_worlds_done as f64) / target).clamp(0.0, 1.0)
            }
            SearchV3Phase::Deep => {
                if self.use_final_pmf_branch {
                    let frac = (self.final_mc_stage_idx as f64) / (DEEP_FINAL_MC_STAGES.len() as f64);
                    (0.20 + 0.80 * frac).clamp(0.20, 0.99)
                } else if self.use_puct_deep() {
                    let w_target = self.effective_puct_worlds().max(1) as f64;
                    let w_frac = ((self.deep_worlds_done as f64) / w_target).clamp(0.0, 1.0);
                    let s_done = self
                        .puct_ensemble
                        .as_ref()
                        .map(|e| e.sims_done())
                        .or_else(|| self.puct_ensemble_v4.as_ref().map(|e| e.sims_done()))
                        .unwrap_or(0) as f64;
                    let s_target = self.effective_puct_sims().max(1) as f64;
                    let s_frac = (s_done / s_target).clamp(0.0, 1.0);
                    (0.20 + 0.15 * w_frac + 0.65 * s_frac).clamp(0.20, 0.99)
                } else {
                    let target = self.effective_two_round_worlds().max(1) as f64;
                    (0.20 + 0.80 * ((self.deep_worlds_done as f64) / target)).clamp(0.20, 0.99)
                }
            }
        }
    }

    fn effective_tau_phase(&self) -> f64 {
        if self.regime == SearchRegime::Regime1Early
            || self.use_final_pmf_branch
            || is_special_subphase(self.sanitized_root.subphase)
        {
            0.0
        } else if self.phase == SearchV3Phase::Deep
            && (self.deep_worlds_done >= 32
                || (self.use_puct_deep() && (self.puct_ensemble.is_some() || self.puct_ensemble_v4.is_some())))
        {
            if self.regime == SearchRegime::Regime2MidLate || self.sanitized_root.round > 3 {
                0.0
            } else {
                self.config.tau_phase.min(0.003)
            }
        } else {
            self.config.tau_phase
        }
    }

    fn candidate_win_prob(&self, c: &RootCandV3) -> f64 {
        if self.phase == SearchV3Phase::Deep && c.deep_worlds() > 0 {
            c.deep_cv_mean(
                self.config.m0_crn,
                self.config.cv_fixed,
                self.config.deep_full_turn,
            )
        } else {
            c.fast_mean()
        }
    }

    fn candidate_score(&self, c: &RootCandV3) -> f64 {
        let v = self.candidate_win_prob(c);
        let tau = self.effective_tau_phase();
        if tau <= 0.0 {
            v
        } else {
            let log_ratio = ((c.log_prior - self.top1_log_prior) as f64).max(-4.0);
            v + tau * log_ratio
        }
    }

    /// Evaluates Final Market 0-opps branch at a given target MC sample count (`256`, `1024`, or `4096`).
    fn run_final_pmf_stage_net(&mut self, registry: &CardRegistry, net: SearchNet<'_>, target_mc: u32) {
        let is_v4 = net.is_v4();
        let hero = self.hero as usize;
        let n = self.num_players as usize;
        let mut all_exact = self.base_independent;

        // 1. Ensure opponent PMFs are computed/extended to `target_mc`.
        if self.base_independent {
            for s in 0..n {
                if s == hero {
                    continue;
                }
                if let Some(existing) = &self.opp_pmfs[s] {
                    if existing.is_exact || existing.samples >= target_mc {
                        continue;
                    }
                }
                let deck = build_owned_deck(&self.sanitized_root, s);
                let has_cc = self.sanitized_root.critics_choice == Some(s as u8);
                if count_unique_deck_perms_bounded(&deck).is_some() {
                    self.opp_pmfs[s] = Some(compute_exact_seat_pmf(
                        registry,
                        &deck,
                        &self.sanitized_root.players[s].dismissed,
                        &self.sanitized_root.market,
                        has_cc,
                    ));
                } else {
                    all_exact = false;
                    let already = self.opp_pmfs[s].as_ref().map(|p| p.samples).unwrap_or(0);
                    if target_mc > already {
                        compute_mc_seat_pmf(
                            registry,
                            &deck,
                            &self.sanitized_root.players[s].dismissed,
                            &self.sanitized_root.market,
                            has_cc,
                            already,
                            target_mc - already,
                            splitmix64(self.seed ^ 0xF1A1_0001),
                            s,
                            &mut self.opp_mc_counts[s],
                        );
                        self.opp_pmfs[s] = Some(SeatPmf::from_counts(
                            &self.opp_mc_counts[s],
                            target_mc as u64,
                            false,
                        ));
                    }
                }
            }
        }

        // Helper to evaluate a terminal Final-Market post-turn state using exact/MC PMF DP.
        let eval_final_post = |post: &GameState,
                               mc_flips: u32,
                               eval_seed: u64,
                               base_indep: bool,
                               opp_pmfs: &[Option<SeatPmf>; MAX_PLAYERS]|
         -> (f64, FlipStats, bool, u32) {
            let cand_independent = base_indep && final_flips_are_independent(post);
            if cand_independent {
                let hero_deck = build_owned_deck(post, hero);
                let has_cc = post.critics_choice == Some(self.hero);
                let (hero_spmf, is_exact) = if count_unique_deck_perms_bounded(&hero_deck).is_some()
                {
                    (
                        compute_exact_seat_pmf(
                            registry,
                            &hero_deck,
                            &post.players[hero].dismissed,
                            &post.market,
                            has_cc,
                        ),
                        true,
                    )
                } else {
                    let mut counts = [0u64; FAME_BINS];
                    compute_mc_seat_pmf(
                        registry,
                        &hero_deck,
                        &post.players[hero].dismissed,
                        &post.market,
                        has_cc,
                        0,
                        mc_flips,
                        eval_seed,
                        hero,
                        &mut counts,
                    );
                    (SeatPmf::from_counts(&counts, mc_flips as u64, false), false)
                };

                let mut pmfs = [[0.0f64; FAME_BINS]; MAX_PLAYERS];
                let mut turn_order_rank = [0u8; MAX_PLAYERS];
                let mut all_seats_exact = is_exact;
                let fp = post.first_player as usize;
                for s in 0..n {
                    turn_order_rank[s] = ((s + n - fp) % n) as u8;
                    if s == hero {
                        pmfs[s] = hero_spmf.pmf;
                    } else {
                        let opp_modified = post.players[s].deck.len()
                            != self.sanitized_root.players[s].deck.len()
                            || post.players[s].dismissed.len()
                                != self.sanitized_root.players[s].dismissed.len();
                        if opp_modified {
                            let opp_deck = build_owned_deck(post, s);
                            let opp_cc = post.critics_choice == Some(s as u8);
                            let opp_spmf = if count_unique_deck_perms_bounded(&opp_deck).is_some() {
                                compute_exact_seat_pmf(
                                    registry,
                                    &opp_deck,
                                    &post.players[s].dismissed,
                                    &post.market,
                                    opp_cc,
                                )
                            } else {
                                all_seats_exact = false;
                                let mut counts = [0u64; FAME_BINS];
                                compute_mc_seat_pmf(
                                    registry,
                                    &opp_deck,
                                    &post.players[s].dismissed,
                                    &post.market,
                                    opp_cc,
                                    0,
                                    mc_flips,
                                    eval_seed,
                                    s,
                                    &mut counts,
                                );
                                SeatPmf::from_counts(&counts, mc_flips as u64, false)
                            };
                            pmfs[s] = opp_spmf.pmf;
                        } else if let Some(ref op) = opp_pmfs[s] {
                            pmfs[s] = op.pmf;
                        }
                    }
                }
                let cc_local = post.critics_choice.map(|c| c as usize);
                let win_probs =
                    solve_independent_tie_dp(n, &pmfs[..n], cc_local, &turn_order_rank[..n]);
                (
                    win_probs[hero],
                    hero_spmf.flip_stats(),
                    all_seats_exact,
                    hero_spmf.samples.max(1),
                )
            } else {
                let wp = evaluate_final_state_win_prob(
                    post,
                    registry,
                    hero,
                    mc_flips,
                    eval_seed ^ 0x51A1_0004,
                );
                let hdeck = build_owned_deck(post, hero);
                let fstats = evaluate_deck_flip_ev(
                    registry,
                    &hdeck,
                    &post.players[hero].dismissed,
                    &post.market,
                    Some(&post.toon_deck),
                    128,
                    eval_seed ^ 0x51A1_0005,
                );
                (wp, fstats, false, mc_flips.max(1))
            }
        };

        // 2. Evaluate each candidate with full-turn Final Market branching (top-8 2nd actions).
        const HIDDEN_REFILL_WORLDS: u32 = 16;
        const SECOND_ACTION_REFILL_WORLDS: u32 = 8;

        for ci in 0..self.candidates.len() {
            if self.phase == SearchV3Phase::Deep && !self.candidates[ci].deep_active {
                continue;
            }
            let root_act = self.candidates[ci].root_action;
            let mut probe = self.sanitized_root;
            if probe.apply_action(registry, root_act).is_err() {
                continue;
            }
            let reveals_now = step_reveals_hidden(&self.sanitized_root, root_act, &probe);
            let enters_hidden_subphase = !reveals_now
                && matches!(
                    probe.subphase,
                    SubPhase::HorseMarketCycle { .. }
                        | SubPhase::CrowHire { .. }
                        | SubPhase::PigPlacement { .. }
                );

            let mut wp_final = 0.0f64;
            let mut cand_exact = !(reveals_now || enters_hidden_subphase);
            let mut last_fstats: Option<FlipStats> = None;
            let mut best_followup_act: Option<Action> = None;

            if enters_hidden_subphase {
                // Delayed hidden reveal (e.g. Hire Horse -> HorseMarketCycle, Horse slot 0..m-2,
                // or Dismiss Crow -> CrowHire): hero chooses `a2` BEFORE seeing the refill, so
                // evaluate `max_{a2} E_rw[wp(rw, a2)]` across 16 CRN shuffled toon_deck worlds
                // (zero clairvoyance, zero 1-world overfitting).
                let num_worlds = HIDDEN_REFILL_WORLDS;
                let mc_per_world = (target_mc / num_worlds).max(64);
                let mut rl_det = RlState::new(probe);
                let done_rl = advance_to_decision_or_terminal_for(&mut rl_det, registry, is_v4);

                if done_rl
                    || matches!(
                        rl_det.game.phase,
                        Phase::Flip | Phase::FinalFlip | Phase::GameOver
                    )
                    || rl_det.game.active_player != self.hero
                {
                    let mut arr: Vec<RlState> = Vec::with_capacity(num_worlds as usize);
                    let mut ws: Vec<u64> = Vec::with_capacity(num_worlds as usize);
                    for rw in 0..num_worlds {
                        let rw_seed = splitmix64(
                            self.seed
                                ^ 0xF1A1_0002
                                ^ ((rw as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                        );
                        let mut st = rl_det.game;
                        st.toon_deck.shuffle_by_crn_key(rw_seed, 0);
                        arr.push(RlState::new(st));
                        ws.push(rw_seed);
                    }
                    rollout_to_afterstate_batched_net(
                        &mut arr,
                        &ws,
                        registry,
                        net,
                        &mut self.v4_bufs,
                        0.0,
                        &mut self.nn_evals,
                    );
                    let mut wp_sum = 0.0f64;
                    for (rw, r) in arr.iter().enumerate() {
                        let (wp, fstats, _, _) = eval_final_post(
                            &r.game,
                            mc_per_world,
                            splitmix64(self.seed ^ 0xF1A1_0003 ^ (rw as u64)),
                            self.base_independent,
                            &self.opp_pmfs,
                        );
                        wp_sum += wp;
                        last_fstats = Some(fstats);
                    }
                    wp_final = wp_sum / (num_worlds as f64);
                } else {
                    let top: Vec<(usize, f32)> = match net {
                        SearchNet::V23(net23) => {
                            let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
                            let mut xg = [0.0f32; F_GLOBAL];
                            let mut sm = [false; MAX_PLAYERS];
                            rl_det.encode_observation(registry, &mut xs, &mut xg, &mut sm);
                            let sub = rl_det.rl_subphase();
                            let mut logits = [0.0f32; NUM_ACTIONS];
                            let mut rel_v = [0.0f32; MAX_PLAYERS];
                            net23.forward_one(&xs, &xg, &sm, sub, &mut logits, &mut rel_v);
                            self.nn_evals += 1;
                            let mut mask = [false; NUM_ACTIONS];
                            rl_det.fill_action_mask(registry, &mut mask);
                            mask_dominated_market_actions_v23(
                                &rl_det.game,
                                rl_det.raccoon_selected_pile,
                                registry,
                                &mut mask,
                            );
                            let probs = legal_softmax(&logits, &mask);
                            select_top_k_with_pass(&probs, &mask, 8)
                        }
                        SearchNet::V4(net4) => {
                            let bufs = self.v4_bufs.get_or_insert_with(V4ScratchBufs::new);
                            encode_observation_v4_with_raccoon_into(
                                &rl_det.game,
                                rl_det.game.active_player as usize,
                                rl_det.raccoon_selected_pile,
                                registry,
                                false,
                                &mut bufs.obs_batch[0],
                            );
                            let (logits, _rel_v) =
                                net4.forward(&bufs.obs_batch[0], &mut bufs.scratch);
                            self.nn_evals += 1;
                            fill_legal_action_mask_v4(
                                &rl_det.game,
                                rl_det.raccoon_selected_pile,
                                registry,
                                &mut bufs.masks_batch[0],
                            );
                            mask_dominated_market_actions_v4(
                                &rl_det.game,
                                rl_det.raccoon_selected_pile,
                                registry,
                                &mut bufs.masks_batch[0],
                            );
                            let probs = legal_softmax_v4(&logits, &bufs.masks_batch[0]);
                            select_top_k_with_pass_v4(&probs, &bufs.masks_batch[0], 8)
                        }
                    };

                    let mut best_wp = f64::NEG_INFINITY;
                    let mut best_fs: Option<FlipStats> = None;
                    let mut best_a2_id: Option<usize> = None;

                    for (a2_id, _) in top {
                        let mut arr: Vec<RlState> = Vec::with_capacity(num_worlds as usize);
                        let mut ws: Vec<u64> = Vec::with_capacity(num_worlds as usize);
                        for rw in 0..num_worlds {
                            let rw_seed = splitmix64(
                                self.seed
                                    ^ 0xF1A1_0002
                                    ^ ((rw as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                            );
                            let mut child = rl_det.clone();
                            child.game.toon_deck.shuffle_by_crn_key(rw_seed, 0);
                            if apply_single_canonical_action_for(&mut child, registry, a2_id, is_v4)
                                .is_err()
                            {
                                continue;
                            }
                            arr.push(child);
                            ws.push(rw_seed);
                        }
                        if arr.is_empty() {
                            continue;
                        }
                        rollout_to_afterstate_batched_net(
                            &mut arr,
                            &ws,
                            registry,
                            net,
                            &mut self.v4_bufs,
                            0.0,
                            &mut self.nn_evals,
                        );
                        let mut sum_wp = 0.0f64;
                        let mut fs_last = None;
                        for (rw, r) in arr.iter().enumerate() {
                            let (wp, fstats, _, _) = eval_final_post(
                                &r.game,
                                mc_per_world,
                                splitmix64(self.seed ^ 0xF1A1_0003 ^ (rw as u64)),
                                self.base_independent,
                                &self.opp_pmfs,
                            );
                            sum_wp += wp;
                            fs_last = Some(fstats);
                        }
                        let mean_wp = sum_wp / (arr.len() as f64);
                        if mean_wp > best_wp {
                            best_wp = mean_wp;
                            best_fs = fs_last;
                            best_a2_id = Some(a2_id);
                        }
                    }

                    if best_wp.is_finite() {
                        wp_final = best_wp;
                        last_fstats = best_fs;
                        if let Some(a2_id) = best_a2_id {
                            best_followup_act = decode_action_for(
                                &rl_det.game,
                                registry,
                                rl_det.raccoon_selected_pile,
                                a2_id,
                                is_v4,
                            );
                        }
                    }
                }
            } else {
                // Either `reveals_now` (refill already revealed by `root_act` -> average over
                // 16 CRN refill worlds with post-reveal optimal `a2`), or deterministic `root_act`
                // (`num_refill_worlds = 1`).
                let num_refill_worlds: u32 = if reveals_now { HIDDEN_REFILL_WORLDS } else { 1 };
                let mc_per_world = (target_mc / num_refill_worlds).max(64);
                let mut wp_sum = 0.0f64;

                for rw in 0..num_refill_worlds {
                    let rw_seed = splitmix64(
                        self.seed
                            ^ 0xF1A1_0002
                            ^ ((rw as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                    );
                    let mut st = self.sanitized_root;
                    if reveals_now {
                        st.toon_deck.shuffle_by_crn_key(rw_seed, 0);
                    }
                    if st.apply_action(registry, root_act).is_err() {
                        continue;
                    }
                    let mut rl = RlState::new(st);
                    let done_rl = advance_to_decision_or_terminal_for(&mut rl, registry, is_v4);

                    if done_rl
                        || matches!(rl.game.phase, Phase::Flip | Phase::FinalFlip | Phase::GameOver)
                        || rl.game.active_player != self.hero
                    {
                        let mut arr = [rl];
                        let ws = [rw_seed];
                        rollout_to_afterstate_batched_net(
                            &mut arr,
                            &ws,
                            registry,
                            net,
                            &mut self.v4_bufs,
                            0.0,
                            &mut self.nn_evals,
                        );
                        let (wp, fstats, is_ex, _) = eval_final_post(
                            &arr[0].game,
                            mc_per_world,
                            splitmix64(self.seed ^ 0xF1A1_0003 ^ (rw as u64)),
                            self.base_independent,
                            &self.opp_pmfs,
                        );
                        wp_sum += wp;
                        cand_exact &= is_ex;
                        last_fstats = Some(fstats);
                    } else {
                        // Hero still has another action in Final Market: branch top-8 legal actions + Pass.
                        let top: Vec<(usize, f32)> = match net {
                            SearchNet::V23(net23) => {
                                let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
                                let mut xg = [0.0f32; F_GLOBAL];
                                let mut sm = [false; MAX_PLAYERS];
                                rl.encode_observation(registry, &mut xs, &mut xg, &mut sm);
                                let sub = rl.rl_subphase();
                                let mut logits = [0.0f32; NUM_ACTIONS];
                                let mut rel_v = [0.0f32; MAX_PLAYERS];
                                net23.forward_one(&xs, &xg, &sm, sub, &mut logits, &mut rel_v);
                                self.nn_evals += 1;
                                let mut mask = [false; NUM_ACTIONS];
                                rl.fill_action_mask(registry, &mut mask);
                                mask_dominated_market_actions_v23(
                                    &rl.game,
                                    rl.raccoon_selected_pile,
                                    registry,
                                    &mut mask,
                                );
                                let probs = legal_softmax(&logits, &mask);
                                select_top_k_with_pass(&probs, &mask, 8)
                            }
                            SearchNet::V4(net4) => {
                                let bufs = self.v4_bufs.get_or_insert_with(V4ScratchBufs::new);
                                encode_observation_v4_with_raccoon_into(
                                    &rl.game,
                                    rl.game.active_player as usize,
                                    rl.raccoon_selected_pile,
                                    registry,
                                    false,
                                    &mut bufs.obs_batch[0],
                                );
                                let (logits, _rel_v) =
                                    net4.forward(&bufs.obs_batch[0], &mut bufs.scratch);
                                self.nn_evals += 1;
                                fill_legal_action_mask_v4(
                                    &rl.game,
                                    rl.raccoon_selected_pile,
                                    registry,
                                    &mut bufs.masks_batch[0],
                                );
                                mask_dominated_market_actions_v4(
                                    &rl.game,
                                    rl.raccoon_selected_pile,
                                    registry,
                                    &mut bufs.masks_batch[0],
                                );
                                let probs = legal_softmax_v4(&logits, &bufs.masks_batch[0]);
                                select_top_k_with_pass_v4(&probs, &bufs.masks_batch[0], 8)
                            }
                        };

                        let mut best_wp = f64::NEG_INFINITY;
                        let mut best_fs: Option<FlipStats> = None;
                        let mut best_ex = true;
                        let mut best_a2_id: Option<usize> = None;

                        for (a2_id, _) in top {
                            let mut child = rl.clone();
                            if apply_single_canonical_action_for(&mut child, registry, a2_id, is_v4)
                                .is_err()
                            {
                                continue;
                            }
                            let a2_enters_hidden = !reveals_now
                                && (child.game.toon_deck.len() < rl.game.toon_deck.len()
                                    || matches!(
                                        child.game.subphase,
                                        SubPhase::HorseMarketCycle { .. }
                                            | SubPhase::CrowHire { .. }
                                            | SubPhase::PigPlacement { .. }
                                    ));
                            let (wp, fstats, is_ex) = if a2_enters_hidden {
                                let w2 = SECOND_ACTION_REFILL_WORLDS;
                                let mc2 = (mc_per_world / w2).max(64);
                                let mut arr: Vec<RlState> = Vec::with_capacity(w2 as usize);
                                let mut ws: Vec<u64> = Vec::with_capacity(w2 as usize);
                                for rw2 in 0..w2 {
                                    let s2 = splitmix64(
                                        self.seed
                                            ^ 0xF1A2_0002
                                            ^ ((rw2 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                                    );
                                    let mut c2 = rl.clone();
                                    c2.game.toon_deck.shuffle_by_crn_key(s2, 0);
                                    if apply_single_canonical_action_for(
                                        &mut c2, registry, a2_id, is_v4,
                                    )
                                    .is_err()
                                    {
                                        continue;
                                    }
                                    arr.push(c2);
                                    ws.push(s2);
                                }
                                if arr.is_empty() {
                                    continue;
                                }
                                rollout_to_afterstate_batched_net(
                                    &mut arr,
                                    &ws,
                                    registry,
                                    net,
                                    &mut self.v4_bufs,
                                    0.0,
                                    &mut self.nn_evals,
                                );
                                let mut sum2 = 0.0f64;
                                let mut fs2 = FlipStats {
                                    mean_fame: 0.0,
                                    std_fame: 0.0,
                                    p_ge_30: 0.0,
                                };
                                for (rw2, r) in arr.iter().enumerate() {
                                    let (w_i, f_i, _, _) = eval_final_post(
                                        &r.game,
                                        mc2,
                                        splitmix64(self.seed ^ 0xF1A2_0003 ^ (rw2 as u64)),
                                        self.base_independent,
                                        &self.opp_pmfs,
                                    );
                                    sum2 += w_i;
                                    fs2 = f_i;
                                }
                                (sum2 / (arr.len() as f64), fs2, false)
                            } else {
                                let mut arr = [child];
                                let ws = [rw_seed];
                                rollout_to_afterstate_batched_net(
                                    &mut arr,
                                    &ws,
                                    registry,
                                    net,
                                    &mut self.v4_bufs,
                                    0.0,
                                    &mut self.nn_evals,
                                );
                                let (w_i, f_i, ex_i, _) = eval_final_post(
                                    &arr[0].game,
                                    mc_per_world,
                                    splitmix64(self.seed ^ 0xF1A1_0003 ^ (rw as u64)),
                                    self.base_independent,
                                    &self.opp_pmfs,
                                );
                                (w_i, f_i, ex_i)
                            };
                            if wp > best_wp {
                                best_wp = wp;
                                best_fs = Some(fstats);
                                best_ex = is_ex;
                                best_a2_id = Some(a2_id);
                            }
                        }

                        if best_wp.is_finite() {
                            wp_sum += best_wp;
                            cand_exact &= best_ex;
                            last_fstats = best_fs;
                            if rw == 0 && !reveals_now {
                                if let Some(a2_id) = best_a2_id {
                                    best_followup_act = decode_action_for(
                                        &rl.game,
                                        registry,
                                        rl.raccoon_selected_pile,
                                        a2_id,
                                        is_v4,
                                    );
                                }
                            }
                        }
                    }
                }
                wp_final = wp_sum / (num_refill_worlds as f64);
            }

            let wp = wp_final;
            self.candidates[ci].final_is_exact = cand_exact;
            if !cand_exact {
                all_exact = false;
            }
            self.candidates[ci].fast_v_sum = wp * (target_mc as f64);
            self.candidates[ci].fast_worlds = target_mc;
            if let Some(fs) = last_fstats {
                self.candidates[ci].fast_flip_stats = Some(fs);
            }
            if let Some(a2) = best_followup_act {
                if let Some((pv, trunc)) =
                    build_searched_pv(&self.sanitized_root, root_act, a2, registry, is_v4)
                {
                    self.candidates[ci].pv_actions = pv;
                    self.candidates[ci].truncated_at_reveal = trunc;
                } else {
                    self.candidates[ci].pv_actions = vec![root_act, a2];
                }
            } else if !reveals_now && self.candidates[ci].pv_actions.len() > 1 {
                let (pv, trunc) =
                    build_forced_only_pv(&self.sanitized_root, root_act, registry, is_v4);
                self.candidates[ci].pv_actions = pv;
                self.candidates[ci].truncated_at_reveal = trunc;
            }
        }

        self.all_final_exact = all_exact;
    }

    /// Evaluates Round `r` post-root states with full-turn hero top-3 branching (force-including
    /// Pass when legal) and caches world-invariant 2nd-action logits once per candidate.
    /// Returns `(after_games, v_after_vals)` where `after_games[idx]` is the best-scoring branch's
    /// afterstate for downstream Phase B continuation.
    fn evaluate_round_r_full_turn_net(
        &mut self,
        rls: &mut [RlState],
        world_seeds: &[u64],
        cand_indices: &[usize],
        registry: &CardRegistry,
        net: SearchNet<'_>,
    ) -> (Vec<GameState>, Vec<f64>) {
        let is_v4 = net.is_v4();
        let hero = self.hero as usize;
        let count = rls.len();
        let mut after_games: Vec<GameState> = rls.iter().map(|r| r.game).collect();
        let mut vals = vec![0.0f64; count];

        let mut hero_dec_slots = Vec::new();
        let mut direct_slots = Vec::new();
        for (idx, rl) in rls.iter_mut().enumerate() {
            let done_rl = advance_to_decision_or_terminal_for(rl, registry, is_v4);
            if !done_rl
                && !matches!(rl.game.phase, Phase::Flip | Phase::FinalFlip | Phase::GameOver)
                && rl.game.active_player == self.hero
            {
                hero_dec_slots.push(idx);
            } else {
                direct_slots.push(idx);
            }
        }

        // 1. Direct slots (hero's turn already ended): roll opponents to s_after and eval V_after.
        // In Regime 1 with shared-market contention, branch top-B next-opp actions via Max-N.
        if !direct_slots.is_empty() {
            let mut dir_rls: Vec<RlState> =
                direct_slots.iter().map(|&idx| rls[idx].clone()).collect();
            let dir_ws: Vec<u64> = direct_slots.iter().map(|&idx| world_seeds[idx]).collect();
            if self.should_branch_next_opp() {
                let opp_b = self.config.regime1_opp_branch.max(2);
                let mut opp_dec_slots = Vec::new();
                let mut term_dir_slots = Vec::new();
                for (di, rl) in dir_rls.iter_mut().enumerate() {
                    let stopped = advance_until_decision_or_flip_for(rl, registry, is_v4);
                    if !stopped
                        && rl.game.phase == Phase::Market
                        && rl.game.active_player != self.hero
                    {
                        opp_dec_slots.push(di);
                    } else {
                        term_dir_slots.push(di);
                    }
                }
                if !term_dir_slots.is_empty() {
                    let mut trls: Vec<RlState> =
                        term_dir_slots.iter().map(|&di| dir_rls[di].clone()).collect();
                    let tws: Vec<u64> = term_dir_slots.iter().map(|&di| dir_ws[di]).collect();
                    rollout_to_afterstate_batched_net(
                        &mut trls,
                        &tws,
                        registry,
                        net,
                        &mut self.v4_bufs,
                        0.0,
                        &mut self.nn_evals,
                    );
                    let tgames: Vec<GameState> = trls.iter().map(|r| r.game).collect();
                    let tvals = eval_afterstates_batched_net(
                        &tgames,
                        &tws,
                        registry,
                        net,
                        &mut self.v4_bufs,
                        hero,
                        FAST_FINAL_MC_FLIPS,
                        &mut self.nn_evals,
                    );
                    for (ti, &di) in term_dir_slots.iter().enumerate() {
                        let idx = direct_slots[di];
                        after_games[idx] = tgames[ti];
                        vals[idx] = tvals[ti];
                    }
                }
                if !opp_dec_slots.is_empty() {
                    let mut opp_branch_rls: Vec<RlState> =
                        Vec::with_capacity(opp_dec_slots.len() * opp_b);
                    let mut opp_branch_ws: Vec<u64> =
                        Vec::with_capacity(opp_dec_slots.len() * opp_b);
                    let mut opp_slot_entries: Vec<(usize, usize, Vec<usize>)> =
                        Vec::with_capacity(opp_dec_slots.len());

                    for chunk in opp_dec_slots.chunks(MAX_NN_BATCH) {
                        let b = chunk.len();
                        match net {
                            SearchNet::V23(net23) => {
                                let mut batch_xs = vec![0.0f32; b * MAX_PLAYERS * F_SEAT];
                                let mut batch_xg = vec![0.0f32; b * F_GLOBAL];
                                let mut batch_sm = vec![false; b * MAX_PLAYERS];
                                let mut batch_subs = Vec::with_capacity(b);
                                let mut batch_masks = vec![[false; NUM_ACTIONS]; b];
                                for (bi, &di) in chunk.iter().enumerate() {
                                    let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
                                    let mut xg = [0.0f32; F_GLOBAL];
                                    let mut sm = [false; MAX_PLAYERS];
                                    dir_rls[di].encode_observation(registry, &mut xs, &mut xg, &mut sm);
                                    let flat_s = &mut batch_xs
                                        [bi * MAX_PLAYERS * F_SEAT..(bi + 1) * MAX_PLAYERS * F_SEAT];
                                    for s in 0..MAX_PLAYERS {
                                        flat_s[s * F_SEAT..(s + 1) * F_SEAT].copy_from_slice(&xs[s]);
                                    }
                                    batch_xg[bi * F_GLOBAL..(bi + 1) * F_GLOBAL].copy_from_slice(&xg);
                                    batch_sm[bi * MAX_PLAYERS..(bi + 1) * MAX_PLAYERS]
                                        .copy_from_slice(&sm);
                                    batch_subs.push(dir_rls[di].rl_subphase());
                                    dir_rls[di].fill_action_mask(registry, &mut batch_masks[bi]);
                                }
                                let mut out_logits = vec![0.0f32; b * NUM_ACTIONS];
                                let mut out_v = vec![0.0f32; b * MAX_PLAYERS];
                                net23.forward_batch(
                                    &batch_xs,
                                    &batch_xg,
                                    &batch_sm,
                                    &batch_subs,
                                    b,
                                    &mut out_logits,
                                    &mut out_v,
                                );
                                self.nn_evals += b as u32;

                                for (bi, &di) in chunk.iter().enumerate() {
                                    let mut logits = [0.0f32; NUM_ACTIONS];
                                    logits.copy_from_slice(
                                        &out_logits[bi * NUM_ACTIONS..(bi + 1) * NUM_ACTIONS],
                                    );
                                    let probs = legal_softmax(&logits, &batch_masks[bi]);
                                    let top = select_top_k_with_pass(&probs, &batch_masks[bi], opp_b);
                                    let opp_seat = dir_rls[di].game.active_player as usize;
                                    let mut b_indices = Vec::with_capacity(top.len());
                                    for (act_id, _) in top {
                                        let mut child = dir_rls[di].clone();
                                        if child.apply_single_canonical_action(registry, act_id).is_ok()
                                        {
                                            b_indices.push(opp_branch_rls.len());
                                            opp_branch_rls.push(child);
                                            opp_branch_ws.push(dir_ws[di]);
                                        }
                                    }
                                    opp_slot_entries.push((direct_slots[di], opp_seat, b_indices));
                                }
                            }
                            SearchNet::V4(net4) => {
                                let bufs = self.v4_bufs.get_or_insert_with(V4ScratchBufs::new);
                                for (bi, &di) in chunk.iter().enumerate() {
                                    let rl = &dir_rls[di];
                                    encode_observation_v4_with_raccoon_into(
                                        &rl.game,
                                        rl.game.active_player as usize,
                                        rl.raccoon_selected_pile,
                                        registry,
                                        false,
                                        &mut bufs.obs_batch[bi],
                                    );
                                    fill_legal_action_mask_v4(
                                        &rl.game,
                                        rl.raccoon_selected_pile,
                                        registry,
                                        &mut bufs.masks_batch[bi],
                                    );
                                }
                                net4.forward_batch(
                                    &bufs.obs_batch[..b],
                                    &mut bufs.scratch,
                                    &mut bufs.logits_batch[..b],
                                    &mut bufs.v_batch[..b],
                                );
                                self.nn_evals += b as u32;

                                for (bi, &di) in chunk.iter().enumerate() {
                                    let probs = legal_softmax_v4(
                                        &bufs.logits_batch[bi],
                                        &bufs.masks_batch[bi],
                                    );
                                    let top = select_top_k_with_pass_v4(
                                        &probs,
                                        &bufs.masks_batch[bi],
                                        opp_b,
                                    );
                                    let opp_seat = dir_rls[di].game.active_player as usize;
                                    let mut b_indices = Vec::with_capacity(top.len());
                                    for (act_id, _) in top {
                                        let mut child = dir_rls[di].clone();
                                        if apply_single_canonical_action_v4(
                                            &mut child, registry, act_id,
                                        )
                                        .is_ok()
                                        {
                                            b_indices.push(opp_branch_rls.len());
                                            opp_branch_rls.push(child);
                                            opp_branch_ws.push(dir_ws[di]);
                                        }
                                    }
                                    opp_slot_entries.push((direct_slots[di], opp_seat, b_indices));
                                }
                            }
                        }
                    }

                    rollout_to_afterstate_batched_net(
                        &mut opp_branch_rls,
                        &opp_branch_ws,
                        registry,
                        net,
                        &mut self.v4_bufs,
                        0.0,
                        &mut self.nn_evals,
                    );
                    let ob_games: Vec<GameState> = opp_branch_rls.iter().map(|r| r.game).collect();
                    let ob_vals = eval_afterstates_batched_all_seats_net(
                        &ob_games,
                        &opp_branch_ws,
                        registry,
                        net,
                        &mut self.v4_bufs,
                        FAST_FINAL_MC_FLIPS,
                        &mut self.nn_evals,
                    );
                    for (idx, opp_seat, b_indices) in opp_slot_entries {
                        if b_indices.is_empty() {
                            continue;
                        }
                        let mut best_b = b_indices[0];
                        let mut best_opp_v = ob_vals[best_b][opp_seat];
                        for &b_idx in b_indices.iter().skip(1) {
                            if ob_vals[b_idx][opp_seat] > best_opp_v {
                                best_opp_v = ob_vals[b_idx][opp_seat];
                                best_b = b_idx;
                            }
                        }
                        after_games[idx] = ob_games[best_b];
                        vals[idx] = ob_vals[best_b][hero];
                    }
                }
            } else {
                rollout_to_afterstate_batched_net(
                    &mut dir_rls,
                    &dir_ws,
                    registry,
                    net,
                    &mut self.v4_bufs,
                    0.0,
                    &mut self.nn_evals,
                );
                let dir_games: Vec<GameState> = dir_rls.iter().map(|r| r.game).collect();
                let dir_vals = eval_afterstates_batched_net(
                    &dir_games,
                    &dir_ws,
                    registry,
                    net,
                    &mut self.v4_bufs,
                    hero,
                    FAST_FINAL_MC_FLIPS,
                    &mut self.nn_evals,
                );
                for (di, &idx) in direct_slots.iter().enumerate() {
                    after_games[idx] = dir_games[di];
                    vals[idx] = dir_vals[di];
                }
            }
        }

        // 2. Hero still has another action in the same turn: branch top-3 follow-up actions.
        if !hero_dec_slots.is_empty() {
            let mut need_eval_slots: Vec<usize> = Vec::with_capacity(hero_dec_slots.len());
            let mut inv_scheduled = vec![false; self.candidates.len()];
            for &idx in &hero_dec_slots {
                let ci = cand_indices[idx];
                if self.candidates[ci].root_world_invariant {
                    if self.candidates[ci].cached_second_top.is_none() && !inv_scheduled[ci] {
                        inv_scheduled[ci] = true;
                        need_eval_slots.push(idx);
                    }
                } else {
                    need_eval_slots.push(idx);
                }
            }

            let mut slot_tops: Vec<Option<Vec<(usize, f32)>>> = vec![None; count];
            for chunk in need_eval_slots.chunks(MAX_NN_BATCH) {
                let b = chunk.len();
                match net {
                    SearchNet::V23(net23) => {
                        let mut batch_xs = vec![0.0f32; b * MAX_PLAYERS * F_SEAT];
                        let mut batch_xg = vec![0.0f32; b * F_GLOBAL];
                        let mut batch_sm = vec![false; b * MAX_PLAYERS];
                        let mut batch_subs = Vec::with_capacity(b);
                        let mut batch_masks = vec![[false; NUM_ACTIONS]; b];

                        for (bi, &idx) in chunk.iter().enumerate() {
                            let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
                            let mut xg = [0.0f32; F_GLOBAL];
                            let mut sm = [false; MAX_PLAYERS];
                            rls[idx].encode_observation(registry, &mut xs, &mut xg, &mut sm);
                            let flat_s = &mut batch_xs
                                [bi * MAX_PLAYERS * F_SEAT..(bi + 1) * MAX_PLAYERS * F_SEAT];
                            for s in 0..MAX_PLAYERS {
                                flat_s[s * F_SEAT..(s + 1) * F_SEAT].copy_from_slice(&xs[s]);
                            }
                            batch_xg[bi * F_GLOBAL..(bi + 1) * F_GLOBAL].copy_from_slice(&xg);
                            batch_sm[bi * MAX_PLAYERS..(bi + 1) * MAX_PLAYERS].copy_from_slice(&sm);
                            batch_subs.push(rls[idx].rl_subphase());
                            rls[idx].fill_action_mask(registry, &mut batch_masks[bi]);
                        }

                        let mut out_logits = vec![0.0f32; b * NUM_ACTIONS];
                        let mut out_v = vec![0.0f32; b * MAX_PLAYERS];
                        net23.forward_batch(
                            &batch_xs,
                            &batch_xg,
                            &batch_sm,
                            &batch_subs,
                            b,
                            &mut out_logits,
                            &mut out_v,
                        );
                        self.nn_evals += b as u32;

                        for (bi, &idx) in chunk.iter().enumerate() {
                            let mut logits = [0.0f32; NUM_ACTIONS];
                            logits.copy_from_slice(
                                &out_logits[bi * NUM_ACTIONS..(bi + 1) * NUM_ACTIONS],
                            );
                            let mut m = batch_masks[bi];
                            mask_dominated_market_actions_v23(
                                &rls[idx].game,
                                rls[idx].raccoon_selected_pile,
                                registry,
                                &mut m,
                            );
                            let probs = legal_softmax(&logits, &m);
                            let top = select_top_k_with_pass(&probs, &m, 3);
                            let ci = cand_indices[idx];
                            if self.candidates[ci].root_world_invariant {
                                let top_len = top.len();
                                self.candidates[ci].cached_second_top = Some(top);
                                self.candidates[ci].second_action_v_sum = vec![0.0; top_len];
                                self.candidates[ci].second_action_counts = vec![0; top_len];
                            } else {
                                slot_tops[idx] = Some(top);
                            }
                        }
                    }
                    SearchNet::V4(net4) => {
                        let bufs = self.v4_bufs.get_or_insert_with(V4ScratchBufs::new);
                        for (bi, &idx) in chunk.iter().enumerate() {
                            let rl = &rls[idx];
                            encode_observation_v4_with_raccoon_into(
                                &rl.game,
                                rl.game.active_player as usize,
                                rl.raccoon_selected_pile,
                                registry,
                                false,
                                &mut bufs.obs_batch[bi],
                            );
                            fill_legal_action_mask_v4(
                                &rl.game,
                                rl.raccoon_selected_pile,
                                registry,
                                &mut bufs.masks_batch[bi],
                            );
                            mask_dominated_market_actions_v4(
                                &rl.game,
                                rl.raccoon_selected_pile,
                                registry,
                                &mut bufs.masks_batch[bi],
                            );
                        }
                        net4.forward_batch(
                            &bufs.obs_batch[..b],
                            &mut bufs.scratch,
                            &mut bufs.logits_batch[..b],
                            &mut bufs.v_batch[..b],
                        );
                        self.nn_evals += b as u32;

                        for (bi, &idx) in chunk.iter().enumerate() {
                            let probs =
                                legal_softmax_v4(&bufs.logits_batch[bi], &bufs.masks_batch[bi]);
                            let top = select_top_k_with_pass_v4(&probs, &bufs.masks_batch[bi], 3);
                            let ci = cand_indices[idx];
                            if self.candidates[ci].root_world_invariant {
                                let top_len = top.len();
                                self.candidates[ci].cached_second_top = Some(top);
                                self.candidates[ci].second_action_v_sum = vec![0.0; top_len];
                                self.candidates[ci].second_action_counts = vec![0; top_len];
                            } else {
                                slot_tops[idx] = Some(top);
                            }
                        }
                    }
                }
            }

            let mut branch_rls: Vec<RlState> = Vec::with_capacity(hero_dec_slots.len() * 3);
            let mut branch_ws: Vec<u64> = Vec::with_capacity(hero_dec_slots.len() * 3);
            let mut slot_branches: Vec<(usize, Vec<(usize, usize, f64)>)> =
                Vec::with_capacity(hero_dec_slots.len());

            for &idx in &hero_dec_slots {
                let ci = cand_indices[idx];
                let top_slice: &[(usize, f32)] = if self.candidates[ci].root_world_invariant {
                    self.candidates[ci]
                        .cached_second_top
                        .as_deref()
                        .unwrap_or(&[])
                } else {
                    slot_tops[idx].as_deref().unwrap_or(&[])
                };
                let mut entries = Vec::with_capacity(top_slice.len());
                for (k_idx, &(a2_id, pr)) in top_slice.iter().enumerate() {
                    let mut child = rls[idx].clone();
                    if apply_single_canonical_action_for(&mut child, registry, a2_id, is_v4).is_ok()
                    {
                        let b_idx = branch_rls.len();
                        branch_rls.push(child);
                        branch_ws.push(world_seeds[idx]);
                        entries.push((b_idx, k_idx, (pr as f64).max(1e-7)));
                    }
                }
                slot_branches.push((idx, entries));
            }

            rollout_to_afterstate_batched_net(
                &mut branch_rls,
                &branch_ws,
                registry,
                net,
                &mut self.v4_bufs,
                0.0,
                &mut self.nn_evals,
            );
            let branch_games: Vec<GameState> = branch_rls.iter().map(|r| r.game).collect();
            let branch_vals = eval_afterstates_batched_net(
                &branch_games,
                &branch_ws,
                registry,
                net,
                &mut self.v4_bufs,
                hero,
                FAST_FINAL_MC_FLIPS,
                &mut self.nn_evals,
            );

            // First pass: accumulate pooled 2nd-action values across worlds for root_world_invariant
            // candidates so we select a single non-clairvoyant 2nd action (max_a2 E_w[V_w(a1, a2)])
            // rather than peeking at each world's hidden refill (E_w[max_a2 V_w(a1, a2)]).
            let mut rep_slot_for_cand: Vec<Option<usize>> = vec![None; self.candidates.len()];
            for (idx, entries) in &slot_branches {
                if entries.is_empty() {
                    continue;
                }
                let ci = cand_indices[*idx];
                if self.candidates[ci].root_world_invariant {
                    if rep_slot_for_cand[ci].is_none() {
                        rep_slot_for_cand[ci] = Some(*idx);
                    }
                    for &(b_idx, k_idx, _) in entries {
                        if k_idx < self.candidates[ci].second_action_v_sum.len() {
                            self.candidates[ci].second_action_v_sum[k_idx] += branch_vals[b_idx];
                            self.candidates[ci].second_action_counts[k_idx] += 1;
                        }
                    }
                }
            }

            let mut pooled_best_k: Vec<Option<usize>> = vec![None; self.candidates.len()];
            for ci in 0..self.candidates.len() {
                if !self.candidates[ci].root_world_invariant {
                    continue;
                }
                let mut best_k: Option<usize> = None;
                let mut best_mean = f64::NEG_INFINITY;
                for k in 0..self.candidates[ci].second_action_counts.len() {
                    let cnt = self.candidates[ci].second_action_counts[k];
                    if cnt > 0 {
                        let mean = self.candidates[ci].second_action_v_sum[k] / (cnt as f64);
                        if mean > best_mean {
                            best_mean = mean;
                            best_k = Some(k);
                        }
                    }
                }
                pooled_best_k[ci] = best_k;
            }

            for (idx, entries) in slot_branches {
                if entries.is_empty() {
                    continue;
                }
                let ci = cand_indices[idx];
                let (best_b, selected_v) = if self.candidates[ci].root_world_invariant {
                    let chosen = pooled_best_k[ci]
                        .and_then(|bk| entries.iter().find(|&&(_, k_idx, _)| k_idx == bk).copied())
                        .unwrap_or(entries[0]);
                    (chosen.0, branch_vals[chosen.0])
                } else {
                    let mut best_b = entries[0].0;
                    let mut max_v = branch_vals[best_b];
                    for &(b_idx, _, _) in entries.iter().skip(1) {
                        if branch_vals[b_idx] > max_v {
                            max_v = branch_vals[b_idx];
                            best_b = b_idx;
                        }
                    }
                    (best_b, max_v)
                };
                after_games[idx] = branch_games[best_b];

                // Use exact V_after of the selected best_b afterstate so Phase B's CV anchor
                // matches after_games[idx] with zero soft-avg bias against 1-branch Pass.
                vals[idx] = selected_v;
            }

            // Write the searched best 2nd action (pooled mean across evaluated worlds) into pv_actions
            // so callers/caches never silently replay unsearched pure-NN argmax from build_greedy_pv.
            for (ci, rep_opt) in rep_slot_for_cand.into_iter().enumerate() {
                let Some(rep_idx) = rep_opt else {
                    continue;
                };
                let root_act = self.candidates[ci].root_action;
                let best_a2_id = self.candidates[ci]
                    .cached_second_top
                    .as_ref()
                    .and_then(|top| pooled_best_k[ci].and_then(|k| top.get(k).map(|x| x.0)));
                let decoded_a2 = best_a2_id.and_then(|a2_id| {
                    decode_action_for(
                        &rls[rep_idx].game,
                        registry,
                        rls[rep_idx].raccoon_selected_pile,
                        a2_id,
                        is_v4,
                    )
                });
                if let Some(a2) = decoded_a2 {
                    if let Some((pv, trunc)) =
                        build_searched_pv(&self.sanitized_root, root_act, a2, registry, is_v4)
                    {
                        self.candidates[ci].pv_actions = pv;
                        self.candidates[ci].truncated_at_reveal = trunc;
                        continue;
                    }
                }
                let (pv, trunc) =
                    build_forced_only_pv(&self.sanitized_root, root_act, registry, is_v4);
                self.candidates[ci].pv_actions = pv;
                self.candidates[ci].truncated_at_reveal = trunc;
            }
        }

        (after_games, vals)
    }

    #[cfg(test)]
    fn run_fast_worlds_chunk(&mut self, registry: &CardRegistry, net: &PolicyValueNet, n_worlds: u32) {
        self.run_fast_worlds_chunk_net(registry, SearchNet::V23(net), n_worlds);
    }

    fn run_fast_worlds_chunk_net(
        &mut self,
        registry: &CardRegistry,
        net: SearchNet<'_>,
        n_worlds: u32,
    ) {
        let k_len = self.candidates.len();
        if k_len == 0 || n_worlds == 0 {
            return;
        }
        let n = self.num_players as usize;

        let mut rls = Vec::with_capacity(k_len * (n_worlds as usize));
        let mut world_seeds = Vec::with_capacity(k_len * (n_worlds as usize));
        let mut cand_map = Vec::with_capacity(k_len * (n_worlds as usize));

        for dw in 0..n_worlds {
            let w_idx = self.fast_worlds_done + dw;
            let w_seed = splitmix64(self.seed ^ ((w_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let mut crn_root = self.sanitized_root;
            crn_root.toon_deck.shuffle_by_crn_key(w_seed, 0);
            for s in 0..n {
                let s_seed = splitmix64(w_seed ^ ((s as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)));
                crn_root.players[s].deck.shuffle_by_crn_key(s_seed, 0);
            }
            crn_root.rng = SplitRng::new(
                splitmix64(w_seed ^ 0x1111_2222_3333_4444),
                splitmix64(w_seed ^ 0x5555_6666_7777_8888),
            );

            for ci in 0..k_len {
                let mut st = crn_root;
                if st.apply_action(registry, self.candidates[ci].root_action).is_ok() {
                    rls.push(RlState::new(st));
                    world_seeds.push(w_seed);
                    cand_map.push(ci);
                }
            }
        }

        let (_after_games, vals) =
            self.evaluate_round_r_full_turn_net(&mut rls, &world_seeds, &cand_map, registry, net);

        for (idx, &ci) in cand_map.iter().enumerate() {
            self.candidates[ci].fast_v_sum += vals[idx];
            self.candidates[ci].fast_worlds += 1;
        }
        // Keep fast_v_sum aligned with the single pooled best 2nd action across chunks.
        for ci in 0..k_len {
            let c = &mut self.candidates[ci];
            if c.root_world_invariant && c.fast_worlds > 0 {
                let mut best_mean = f64::NEG_INFINITY;
                let mut best_sum = None;
                for k in 0..c.second_action_counts.len() {
                    if c.second_action_counts[k] == c.fast_worlds {
                        let m = c.second_action_v_sum[k] / (c.fast_worlds as f64);
                        if m > best_mean {
                            best_mean = m;
                            best_sum = Some(c.second_action_v_sum[k]);
                        }
                    }
                }
                if let Some(s) = best_sum {
                    c.fast_v_sum = s;
                }
            }
        }
        self.fast_worlds_done += n_worlds;
    }

    fn promote_to_deep(&mut self) {
        let mut order: Vec<(usize, f64)> = self
            .candidates
            .iter()
            .enumerate()
            .map(|(i, c)| (i, self.candidate_score(c)))
            .collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1));

        let max_k = if self.use_puct_deep() {
            4
        } else if self.config.deep_halving {
            if self.effective_two_round_worlds() >= 128 {
                6
            } else {
                4
            }
        } else {
            6
        };
        let min_k = 3usize.min(max_k);

        let best_score = order.first().map(|x| x.1).unwrap_or(0.0);
        let mut promoted = vec![false; self.candidates.len()];
        let mut count = 0usize;

        for &(ci, sc) in &order {
            let need_min = count < min_k;
            let within_4pp = count < max_k && (best_score - sc) <= 0.04;
            if need_min || within_4pp {
                promoted[ci] = true;
                count += 1;
            }
        }
        // Always retain force-included >=30 triggers if present.
        for (ci, c) in self.candidates.iter().enumerate() {
            if c.force_included && !promoted[ci] && count < max_k {
                promoted[ci] = true;
                count += 1;
            }
        }
        for (ci, c) in self.candidates.iter_mut().enumerate() {
            c.deep_active = promoted[ci];
        }
        self.phase = SearchV3Phase::Deep;
    }

    fn run_deep_worlds_chunk_net(
        &mut self,
        registry: &CardRegistry,
        net: SearchNet<'_>,
        n_worlds: u32,
    ) {
        let is_v4 = net.is_v4();
        let active_cands: Vec<usize> = self
            .candidates
            .iter()
            .enumerate()
            .filter_map(|(i, c)| if c.deep_active { Some(i) } else { None })
            .collect();
        if active_cands.is_empty() || n_worlds == 0 {
            self.done = true;
            return;
        }

        let hero = self.hero as usize;
        let n = self.num_players as usize;
        let k_act = active_cands.len();
        let total_pairs = k_act * (n_worlds as usize);

        // ============================================================
        // Phase A (Round r Market — strictly blind to w_flip)
        // ============================================================
        let mut rls_a = Vec::with_capacity(total_pairs);
        let mut w_seeds_a = Vec::with_capacity(total_pairs);
        let mut pair_meta: Vec<(usize, u32)> = Vec::with_capacity(total_pairs); // (cand_idx, world_idx)

        for dw in 0..n_worlds {
            let w_idx = self.deep_worlds_done + dw;
            let w_refill_seed = splitmix64(
                self.seed ^ 0xDEE9_A000 ^ ((w_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            let mut crn_root = self.sanitized_root;
            crn_root.toon_deck.shuffle_by_crn_key(w_refill_seed, 0);
            for s in 0..n {
                let s_seed =
                    splitmix64(w_refill_seed ^ ((s as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)));
                crn_root.players[s].deck.shuffle_by_crn_key(s_seed, 0);
            }
            crn_root.rng = SplitRng::new(
                splitmix64(w_refill_seed ^ 0x1111_2222_3333_4444),
                splitmix64(w_refill_seed ^ 0x5555_6666_7777_8888),
            );

            for &ci in &active_cands {
                let mut st = crn_root;
                if st.apply_action(registry, self.candidates[ci].root_action).is_ok() {
                    rls_a.push(RlState::new(st));
                    w_seeds_a.push(w_refill_seed);
                    pair_meta.push((ci, w_idx));
                }
            }
        }

        let (after_games_a, v_after_a) = if self.config.deep_full_turn {
            let cand_indices_a: Vec<usize> = pair_meta.iter().map(|&(ci, _)| ci).collect();
            self.evaluate_round_r_full_turn_net(
                &mut rls_a,
                &w_seeds_a,
                &cand_indices_a,
                registry,
                net,
            )
        } else {
            rollout_to_afterstate_batched_net(
                &mut rls_a,
                &w_seeds_a,
                registry,
                net,
                &mut self.v4_bufs,
                0.0,
                &mut self.nn_evals,
            );
            let games: Vec<GameState> = rls_a.iter().map(|r| r.game).collect();
            let vals = eval_afterstates_batched_net(
                &games,
                &w_seeds_a,
                registry,
                net,
                &mut self.v4_bufs,
                hero,
                FAST_FINAL_MC_FLIPS,
                &mut self.nn_evals,
            );
            (games, vals)
        };

        // ============================================================
        // Phase B (Round r+1 — unlocked only after s_after)
        // ============================================================
        let mut search_r1_vals = vec![0.0f64; pair_meta.len()];
        let mut v_dec_vals = vec![0.0f64; pair_meta.len()];

        // Collect non-terminal s' states for batched V_dec and Round r+1 rollout.
        let mut s_prime_indices = Vec::new();
        let mut s_prime_rls = Vec::new();
        let mut s_prime_wseeds = Vec::new();

        for (pi, &(_, w_idx)) in pair_meta.iter().enumerate() {
            let s_after = after_games_a[pi];
            if matches!(s_after.phase, Phase::FinalFlip | Phase::GameOver) {
                search_r1_vals[pi] = v_after_a[pi];
                v_dec_vals[pi] = v_after_a[pi];
                continue;
            }
            // 1. Deterministic Priority-Key Flip w_flip
            let mut st = s_after;
            run_flip_phase_priority_key(&mut st, registry, self.seed ^ 0xF119_B000, w_idx);
            st.resolve_check_fame(registry);

            let mut rl_prime = RlState::new(st);
            let done_rl = advance_to_decision_or_terminal_for(&mut rl_prime, registry, is_v4);
            if done_rl || matches!(rl_prime.game.phase, Phase::FinalFlip | Phase::GameOver) {
                let term_v = evaluate_final_state_win_prob(
                    &rl_prime.game,
                    registry,
                    hero,
                    FAST_FINAL_MC_FLIPS,
                    splitmix64(self.seed ^ 0xDEE9_B001 ^ (w_idx as u64)),
                );
                search_r1_vals[pi] = term_v;
                v_dec_vals[pi] = term_v;
            } else {
                s_prime_indices.push(pi);
                s_prime_rls.push(rl_prime);
                s_prime_wseeds.push(splitmix64(
                    self.seed ^ 0xDEE9_B002 ^ ((w_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                ));
            }
        }

        if !s_prime_rls.is_empty() {
            // 2. Evaluate V_dec(s') at the first post-Flip decision state.
            let v_dec_batch = eval_v_dec_batched_net(
                &s_prime_rls,
                registry,
                net,
                &mut self.v4_bufs,
                hero,
                &mut self.nn_evals,
            );
            for (si, &pi) in s_prime_indices.iter().enumerate() {
                v_dec_vals[pi] = v_dec_batch[si];
            }

            let phase_b_tau = if self.config.deep_full_turn { 0.0f32 } else { 1.0f32 };
            // 3. Roll out pre-hero Round r+1 seats (greedy when deep_full_turn, else tau = 1.0).
            rollout_to_hero_r1_batched_net(
                &mut s_prime_rls,
                &s_prime_wseeds,
                registry,
                net,
                &mut self.v4_bufs,
                self.hero,
                phase_b_tau,
                &mut self.nn_evals,
            );

            // 4. Branch hero's top-3 prior actions at Round r+1 decision.
            //    Batch-evaluate hero policy for all s_prime_rls that reached hero's decision.
            let mut hero_dec_slots = Vec::new();
            let mut non_hero_slots = Vec::new();
            for (si, rl) in s_prime_rls.iter().enumerate() {
                if !matches!(rl.game.phase, Phase::Flip | Phase::FinalFlip | Phase::GameOver)
                    && rl.game.active_player == self.hero
                {
                    hero_dec_slots.push(si);
                } else {
                    non_hero_slots.push(si);
                }
            }

            // Direct evaluation for any slot that already reached Round r+1 afterstate / terminal.
            if !non_hero_slots.is_empty() {
                let mut rem_rls: Vec<RlState> =
                    non_hero_slots.iter().map(|&si| s_prime_rls[si].clone()).collect();
                let rem_ws: Vec<u64> = non_hero_slots.iter().map(|&si| s_prime_wseeds[si]).collect();
                rollout_to_afterstate_batched_net(
                    &mut rem_rls,
                    &rem_ws,
                    registry,
                    net,
                    &mut self.v4_bufs,
                    phase_b_tau,
                    &mut self.nn_evals,
                );
                let rem_games: Vec<GameState> = rem_rls.iter().map(|r| r.game).collect();
                let rem_vals = eval_afterstates_batched_net(
                    &rem_games,
                    &rem_ws,
                    registry,
                    net,
                    &mut self.v4_bufs,
                    hero,
                    FAST_FINAL_MC_FLIPS,
                    &mut self.nn_evals,
                );
                for (ri, &si) in non_hero_slots.iter().enumerate() {
                    let pi = s_prime_indices[si];
                    search_r1_vals[pi] = rem_vals[ri];
                }
            }

            if !hero_dec_slots.is_empty() {
                // Batch NN forward for hero's Round r+1 prior policy.
                let mut branch_rls: Vec<RlState> = Vec::with_capacity(hero_dec_slots.len() * 3);
                let mut branch_ws: Vec<u64> = Vec::with_capacity(hero_dec_slots.len() * 3);
                // Per hero_dec_slot: (pi, is_final_r1, Vec<(branch_idx_in_branch_rls, prior_prob)>)
                let mut slot_branches: Vec<(usize, bool, Vec<(usize, f64)>)> =
                    Vec::with_capacity(hero_dec_slots.len());

                for chunk in hero_dec_slots.chunks(MAX_NN_BATCH) {
                    let b = chunk.len();
                    match net {
                        SearchNet::V23(net23) => {
                            let mut batch_xs = vec![0.0f32; b * MAX_PLAYERS * F_SEAT];
                            let mut batch_xg = vec![0.0f32; b * F_GLOBAL];
                            let mut batch_sm = vec![false; b * MAX_PLAYERS];
                            let mut batch_subs = Vec::with_capacity(b);
                            let mut batch_masks = vec![[false; NUM_ACTIONS]; b];

                            for (bi, &si) in chunk.iter().enumerate() {
                                let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
                                let mut xg = [0.0f32; F_GLOBAL];
                                let mut sm = [false; MAX_PLAYERS];
                                s_prime_rls[si].encode_observation(registry, &mut xs, &mut xg, &mut sm);
                                let flat_s = &mut batch_xs
                                    [bi * MAX_PLAYERS * F_SEAT..(bi + 1) * MAX_PLAYERS * F_SEAT];
                                for s in 0..MAX_PLAYERS {
                                    flat_s[s * F_SEAT..(s + 1) * F_SEAT].copy_from_slice(&xs[s]);
                                }
                                batch_xg[bi * F_GLOBAL..(bi + 1) * F_GLOBAL].copy_from_slice(&xg);
                                batch_sm[bi * MAX_PLAYERS..(bi + 1) * MAX_PLAYERS]
                                    .copy_from_slice(&sm);
                                batch_subs.push(s_prime_rls[si].rl_subphase());
                                s_prime_rls[si].fill_action_mask(registry, &mut batch_masks[bi]);
                            }

                            let mut out_logits = vec![0.0f32; b * NUM_ACTIONS];
                            let mut out_v = vec![0.0f32; b * MAX_PLAYERS];
                            net23.forward_batch(
                                &batch_xs,
                                &batch_xg,
                                &batch_sm,
                                &batch_subs,
                                b,
                                &mut out_logits,
                                &mut out_v,
                            );
                            self.nn_evals += b as u32;

                            for (bi, &si) in chunk.iter().enumerate() {
                                let mut logits = [0.0f32; NUM_ACTIONS];
                                logits.copy_from_slice(
                                    &out_logits[bi * NUM_ACTIONS..(bi + 1) * NUM_ACTIONS],
                                );
                                let probs = legal_softmax(&logits, &batch_masks[bi]);

                                let mut top: Vec<(usize, f32)> = (0..NUM_ACTIONS)
                                    .filter(|&a| batch_masks[bi][a])
                                    .map(|a| (a, probs[a]))
                                    .collect();
                                top.sort_by(|a, b| b.1.total_cmp(&a.1));
                                top.truncate(3);

                                let pi = s_prime_indices[si];
                                let is_final_r1 = is_final_market_turn(&s_prime_rls[si].game);
                                let mut b_entries = Vec::with_capacity(top.len());
                                for (act_id, pr) in top {
                                    let mut child = s_prime_rls[si].clone();
                                    if child.apply_single_canonical_action(registry, act_id).is_ok()
                                    {
                                        let b_idx = branch_rls.len();
                                        branch_rls.push(child);
                                        branch_ws.push(s_prime_wseeds[si]);
                                        b_entries.push((b_idx, (pr as f64).max(1e-7)));
                                    }
                                }
                                slot_branches.push((pi, is_final_r1, b_entries));
                            }
                        }
                        SearchNet::V4(net4) => {
                            let bufs = self.v4_bufs.get_or_insert_with(V4ScratchBufs::new);
                            for (bi, &si) in chunk.iter().enumerate() {
                                let rl = &s_prime_rls[si];
                                encode_observation_v4_with_raccoon_into(
                                    &rl.game,
                                    rl.game.active_player as usize,
                                    rl.raccoon_selected_pile,
                                    registry,
                                    false,
                                    &mut bufs.obs_batch[bi],
                                );
                                fill_legal_action_mask_v4(
                                    &rl.game,
                                    rl.raccoon_selected_pile,
                                    registry,
                                    &mut bufs.masks_batch[bi],
                                );
                            }
                            net4.forward_batch(
                                &bufs.obs_batch[..b],
                                &mut bufs.scratch,
                                &mut bufs.logits_batch[..b],
                                &mut bufs.v_batch[..b],
                            );
                            self.nn_evals += b as u32;

                            for (bi, &si) in chunk.iter().enumerate() {
                                let probs =
                                    legal_softmax_v4(&bufs.logits_batch[bi], &bufs.masks_batch[bi]);

                                let mut top: Vec<(usize, f32)> = (0..NUM_ACTIONS_V4)
                                    .filter(|&a| bufs.masks_batch[bi][a])
                                    .map(|a| (a, probs[a]))
                                    .collect();
                                top.sort_by(|a, b| b.1.total_cmp(&a.1));
                                top.truncate(3);

                                let pi = s_prime_indices[si];
                                let is_final_r1 = is_final_market_turn(&s_prime_rls[si].game);
                                let mut b_entries = Vec::with_capacity(top.len());
                                for (act_id, pr) in top {
                                    let mut child = s_prime_rls[si].clone();
                                    if apply_single_canonical_action_v4(&mut child, registry, act_id)
                                        .is_ok()
                                    {
                                        let b_idx = branch_rls.len();
                                        branch_rls.push(child);
                                        branch_ws.push(s_prime_wseeds[si]);
                                        b_entries.push((b_idx, (pr as f64).max(1e-7)));
                                    }
                                }
                                slot_branches.push((pi, is_final_r1, b_entries));
                            }
                        }
                    }
                }

                // Roll out all hero Round r+1 branches to s_after^(r+1)(b).
                rollout_to_afterstate_batched_net(
                    &mut branch_rls,
                    &branch_ws,
                    registry,
                    net,
                    &mut self.v4_bufs,
                    phase_b_tau,
                    &mut self.nn_evals,
                );
                let branch_games: Vec<GameState> = branch_rls.iter().map(|r| r.game).collect();
                let branch_vals = eval_afterstates_batched_net(
                    &branch_games,
                    &branch_ws,
                    registry,
                    net,
                    &mut self.v4_bufs,
                    hero,
                    FAST_FINAL_MC_FLIPS,
                    &mut self.nn_evals,
                );

                // Soft-improved expectation backup (hard max in Final Market).
                let tau_soft = self.config.tau_soft.max(1e-6);
                for (pi, is_final_r1, entries) in slot_branches {
                    if entries.is_empty() {
                        search_r1_vals[pi] = v_dec_vals[pi];
                        continue;
                    }
                    if is_final_r1 {
                        let mut best = f64::NEG_INFINITY;
                        for &(b_idx, _) in &entries {
                            if branch_vals[b_idx] > best {
                                best = branch_vals[b_idx];
                            }
                        }
                        search_r1_vals[pi] = best;
                    } else {
                        let mut max_v = f64::NEG_INFINITY;
                        for &(b_idx, _) in &entries {
                            if branch_vals[b_idx] > max_v {
                                max_v = branch_vals[b_idx];
                            }
                        }
                        let mut z = 0.0f64;
                        let mut num = 0.0f64;
                        for &(b_idx, pr) in &entries {
                            let v = branch_vals[b_idx];
                            let w = pr * ((v - max_v) / tau_soft).exp();
                            z += w;
                            num += w * v;
                        }
                        search_r1_vals[pi] = if z > 0.0 && z.is_finite() {
                            num / z
                        } else {
                            max_v
                        };
                    }
                }
            }
        }

        // Record paired world samples into each active candidate.
        for (pi, &(ci, _)) in pair_meta.iter().enumerate() {
            self.candidates[ci].deep_search_r1.push(search_r1_vals[pi]);
            self.candidates[ci].deep_v_after.push(v_after_a[pi]);
            self.candidates[ci].deep_v_dec.push(v_dec_vals[pi]);
        }
        self.deep_worlds_done += n_worlds;

        // Check Sequential Halving (or legacy W=32 pruning) and early-stop at batch boundaries.
        let target_worlds = self.effective_two_round_worlds();
        let batch_sz = self.config.deep_batch_worlds.max(1);
        if self.config.deep_halving {
            if target_worlds >= 128 {
                if self.deep_worlds_done >= 16 && self.deep_halving_stage == 0 {
                    self.prune_deep_to_top_k(3);
                    self.deep_halving_stage = 1;
                }
                if self.deep_worlds_done >= 64 && self.deep_halving_stage == 1 {
                    self.prune_deep_to_top_k(2);
                    self.deep_halving_stage = 2;
                }
            } else if self.deep_worlds_done >= 16 && self.deep_halving_stage == 0 {
                self.prune_deep_to_top_k(2);
                self.deep_halving_stage = 1;
            }
        } else if self.deep_worlds_done >= 32 && !self.deep_pruned_at_32 {
            self.prune_deep_at_32();
            self.deep_pruned_at_32 = true;
        }
        if self.deep_worlds_done >= 32 && (self.deep_worlds_done % batch_sz == 0) {
            if self.check_deep_early_stop() {
                self.stopped_early = true;
                self.done = true;
            }
        }
        if self.deep_worlds_done >= target_worlds {
            self.done = true;
        }
    }

    fn prune_deep_to_top_k(&mut self, keep_k: usize) {
        let mut active: Vec<(usize, f64)> = self
            .candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| c.deep_active)
            .map(|(i, c)| (i, self.candidate_score(c)))
            .collect();
        if active.len() <= keep_k {
            return;
        }
        active.sort_by(|a, b| b.1.total_cmp(&a.1));
        for &(ci, _) in active.iter().skip(keep_k) {
            self.candidates[ci].deep_active = false;
        }
    }

    fn prune_deep_at_32(&mut self) {
        let mut active: Vec<(usize, f64)> = self
            .candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| c.deep_active)
            .map(|(i, c)| (i, self.candidate_score(c)))
            .collect();
        if active.len() <= 3 {
            return;
        }
        active.sort_by(|a, b| b.1.total_cmp(&a.1));
        let best_sc = active[0].1;
        for (rank, &(ci, sc)) in active.iter().enumerate() {
            let keep = rank < 3 || (best_sc - sc) <= 0.025;
            if !keep {
                self.candidates[ci].deep_active = false;
            }
        }
    }

    fn check_deep_early_stop(&self) -> bool {
        let mut active: Vec<(usize, f64)> = self
            .candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| c.deep_active && c.deep_worlds() >= 32)
            .map(|(i, c)| (i, self.candidate_win_prob(c)))
            .collect();
        if active.len() < 2 {
            return true;
        }
        active.sort_by(|a, b| b.1.total_cmp(&a.1));
        let c1 = &self.candidates[active[0].0];
        let c2 = &self.candidates[active[1].0];
        let w = c1.deep_worlds().min(c2.deep_worlds());
        if w < 32 {
            return false;
        }
        let m0 = self.config.m0_crn;
        let cv_fixed = self.config.cv_fixed;
        let mut sum_d = 0.0f64;
        for i in 0..w {
            let d = c1.deep_world_sample(i, m0, cv_fixed) - c2.deep_world_sample(i, m0, cv_fixed);
            sum_d += d;
        }
        let mean_d = sum_d / (w as f64);
        let mut var_num = 0.0f64;
        for i in 0..w {
            let d = c1.deep_world_sample(i, m0, cv_fixed) - c2.deep_world_sample(i, m0, cv_fixed);
            let diff = d - mean_d;
            var_num += diff * diff;
        }
        let var_d = var_num / ((w - 1) as f64);
        let se_diff = (var_d / (w as f64)).sqrt();
        let gap = (active[0].1 - active[1].1).max(0.0);
        se_diff < self.config.early_stop_se && gap > 3.0 * se_diff
    }


    fn puct_stage1_sims(&self) -> u32 {
        let sims = self.effective_puct_sims();
        if !self.config.deep_halving {
            return sims;
        }
        (sims / 3).max(8).min(sims)
    }

    fn run_puct_init_chunk_net(
        &mut self,
        registry: &CardRegistry,
        net: SearchNet<'_>,
        n_worlds: u32,
    ) {
        let is_v4 = net.is_v4();
        let active_cands: Vec<usize> = self
            .candidates
            .iter()
            .enumerate()
            .filter_map(|(i, c)| if c.deep_active { Some(i) } else { None })
            .collect();
        if active_cands.is_empty() || n_worlds == 0 {
            self.done = true;
            return;
        }

        if is_v4 {
            if self.puct_ensemble_v4.is_none() {
                let mut ens = PuctEnsembleV4::new(
                    self.candidates.len(),
                    splitmix64(self.seed ^ 0x90C7_0001),
                    self.config.puct_c,
                    self.config.puct_fpu_penalty,
                );
                for &ci in &active_cands {
                    ens.set_cand_active(ci, true);
                }
                self.puct_ensemble_v4 = Some(ens);
            }
        } else if self.puct_ensemble.is_none() {
            let mut ens = PuctEnsemble::new(
                self.candidates.len(),
                splitmix64(self.seed ^ 0x90C7_0001),
                self.config.puct_c,
                self.config.puct_fpu_penalty,
            );
            for &ci in &active_cands {
                ens.set_cand_active(ci, true);
            }
            self.puct_ensemble = Some(ens);
        }

        let hero = self.hero as usize;
        let n = self.num_players as usize;
        let k_act = active_cands.len();
        let total_pairs = k_act * (n_worlds as usize);

        let mut rls_a = Vec::with_capacity(total_pairs);
        let mut w_seeds_a = Vec::with_capacity(total_pairs);
        let mut pair_meta: Vec<(usize, u32)> = Vec::with_capacity(total_pairs);

        for dw in 0..n_worlds {
            let w_idx = self.deep_worlds_done + dw;
            let w_refill_seed = splitmix64(
                self.seed ^ 0xDEE9_A000 ^ ((w_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            let mut crn_root = self.sanitized_root;
            crn_root.toon_deck.shuffle_by_crn_key(w_refill_seed, 0);
            for s in 0..n {
                let s_seed =
                    splitmix64(w_refill_seed ^ ((s as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)));
                crn_root.players[s].deck.shuffle_by_crn_key(s_seed, 0);
            }
            crn_root.rng = SplitRng::new(
                splitmix64(w_refill_seed ^ 0x1111_2222_3333_4444),
                splitmix64(w_refill_seed ^ 0x5555_6666_7777_8888),
            );

            for &ci in &active_cands {
                let mut st = crn_root;
                if st.apply_action(registry, self.candidates[ci].root_action).is_ok() {
                    rls_a.push(RlState::new(st));
                    w_seeds_a.push(w_refill_seed);
                    pair_meta.push((ci, w_idx));
                }
            }
        }

        let (after_games_a, v_after_a) = if self.config.deep_full_turn {
            let cand_indices_a: Vec<usize> = pair_meta.iter().map(|&(ci, _)| ci).collect();
            self.evaluate_round_r_full_turn_net(
                &mut rls_a,
                &w_seeds_a,
                &cand_indices_a,
                registry,
                net,
            )
        } else {
            rollout_to_afterstate_batched_net(
                &mut rls_a,
                &w_seeds_a,
                registry,
                net,
                &mut self.v4_bufs,
                0.0,
                &mut self.nn_evals,
            );
            let games: Vec<GameState> = rls_a.iter().map(|r| r.game).collect();
            let vals = eval_afterstates_batched_net(
                &games,
                &w_seeds_a,
                registry,
                net,
                &mut self.v4_bufs,
                hero,
                FAST_FINAL_MC_FLIPS,
                &mut self.nn_evals,
            );
            (games, vals)
        };

        let mut v_dec_hero_vals = vec![0.0f64; pair_meta.len()];
        let mut s_prime_indices: Vec<usize> = Vec::new();
        let mut s_prime_rls: Vec<RlState> = Vec::new();

        match net {
            SearchNet::V23(net23) => {
                let mut new_trees: Vec<Option<MctsTree>> = vec![None; pair_meta.len()];
                for (pi, &(ci, w_idx)) in pair_meta.iter().enumerate() {
                    let s_after = after_games_a[pi];
                    if matches!(s_after.phase, Phase::FinalFlip | Phase::GameOver) {
                        let mut v_vec = [0.0f64; MAX_PLAYERS];
                        v_vec[hero] = v_after_a[pi];
                        v_dec_hero_vals[pi] = v_after_a[pi];
                        new_trees[pi] = Some(MctsTree::new_terminal(
                            ci,
                            w_idx,
                            n,
                            RlState::new(s_after),
                            v_vec,
                        ));
                        continue;
                    }
                    let mut st = s_after;
                    run_flip_phase_priority_key(&mut st, registry, self.seed ^ 0xF119_B000, w_idx);
                    st.resolve_check_fame(registry);

                    let mut rl_prime = RlState::new(st);
                    let stopped = advance_until_decision_or_flip(&mut rl_prime, registry);
                    if stopped
                        || matches!(
                            rl_prime.game.phase,
                            Phase::Flip | Phase::FinalFlip | Phase::GameOver
                        )
                    {
                        let term_v =
                            if matches!(rl_prime.game.phase, Phase::FinalFlip | Phase::GameOver) {
                                evaluate_final_state_win_probs(
                                    &rl_prime.game,
                                    registry,
                                    FAST_FINAL_MC_FLIPS,
                                    splitmix64(self.seed ^ 0xDEE9_B001 ^ (w_idx as u64)),
                                )
                            } else {
                                let mut v_vec = [0.0f64; MAX_PLAYERS];
                                v_vec[hero] = v_after_a[pi];
                                v_vec
                            };
                        v_dec_hero_vals[pi] = term_v[hero];
                        new_trees[pi] =
                            Some(MctsTree::new_terminal(ci, w_idx, n, rl_prime, term_v));
                    } else {
                        s_prime_indices.push(pi);
                        s_prime_rls.push(rl_prime);
                    }
                }

                // Batch-evaluate V_dec(s') AND root policy priors in one forward_batch pass.
                for (chunk_start, chunk) in s_prime_rls.chunks(MAX_NN_BATCH).enumerate() {
                    let base = chunk_start * MAX_NN_BATCH;
                    let b = chunk.len();
                    let mut batch_xs = vec![0.0f32; b * MAX_PLAYERS * F_SEAT];
                    let mut batch_xg = vec![0.0f32; b * F_GLOBAL];
                    let mut batch_sm = vec![false; b * MAX_PLAYERS];
                    let mut batch_subs = Vec::with_capacity(b);
                    let mut batch_masks = vec![[false; NUM_ACTIONS]; b];

                    for (bi, rl) in chunk.iter().enumerate() {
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
                        rl.fill_action_mask(registry, &mut batch_masks[bi]);
                    }

                    let mut out_logits = vec![0.0f32; b * NUM_ACTIONS];
                    let mut out_v = vec![0.0f32; b * MAX_PLAYERS];
                    net23.forward_batch(
                        &batch_xs,
                        &batch_xg,
                        &batch_sm,
                        &batch_subs,
                        b,
                        &mut out_logits,
                        &mut out_v,
                    );
                    self.nn_evals += b as u32;

                    for (bi, rl) in chunk.iter().enumerate() {
                        let pi = s_prime_indices[base + bi];
                        let (ci, w_idx) = pair_meta[pi];
                        let mut logits = [0.0f32; NUM_ACTIONS];
                        logits.copy_from_slice(&out_logits[bi * NUM_ACTIONS..(bi + 1) * NUM_ACTIONS]);
                        let mut rel_v = [0.0f32; MAX_PLAYERS];
                        rel_v.copy_from_slice(&out_v[bi * MAX_PLAYERS..(bi + 1) * MAX_PLAYERS]);
                        let abs_v_f32 = rotate_v_vec_to_absolute(
                            &rel_v,
                            rl.game.active_player,
                            rl.game.num_players,
                        );
                        let mut abs_v = [0.0f64; MAX_PLAYERS];
                        for s in 0..n {
                            abs_v[s] = abs_v_f32[s] as f64;
                        }
                        v_dec_hero_vals[pi] = abs_v[hero];
                        let probs = legal_softmax(&logits, &batch_masks[bi]);
                        let top = select_top_b_actions(rl, &probs, &batch_masks[bi]);
                        new_trees[pi] = Some(MctsTree::new_decision_root(
                            ci,
                            w_idx,
                            n,
                            rl.clone(),
                            abs_v,
                            &top,
                        ));
                    }
                }

                let ens = self.puct_ensemble.as_mut().expect("puct_ensemble initialized");
                for (pi, &(ci, _)) in pair_meta.iter().enumerate() {
                    if let Some(tree) = new_trees[pi].take() {
                        let q0 = tree.root_q_hero(hero);
                        ens.push_tree(tree);
                        self.candidates[ci].deep_v_after.push(v_after_a[pi]);
                        self.candidates[ci].deep_v_dec.push(v_dec_hero_vals[pi]);
                        self.candidates[ci].deep_search_r1.push(q0);
                    }
                }
                self.deep_worlds_done += n_worlds;

                if self.deep_worlds_done >= self.effective_puct_worlds()
                    && self
                        .puct_ensemble
                        .as_ref()
                        .map(|e| e.active_tree_count())
                        .unwrap_or(0)
                        == 0
                {
                    self.done = true;
                }
            }
            SearchNet::V4(net4) => {
                let mut new_trees: Vec<Option<MctsTreeV4>> = vec![None; pair_meta.len()];
                for (pi, &(ci, w_idx)) in pair_meta.iter().enumerate() {
                    let s_after = after_games_a[pi];
                    if matches!(s_after.phase, Phase::FinalFlip | Phase::GameOver) {
                        let mut v_vec = [0.0f64; MAX_PLAYERS];
                        v_vec[hero] = v_after_a[pi];
                        v_dec_hero_vals[pi] = v_after_a[pi];
                        new_trees[pi] = Some(MctsTreeV4::new_terminal(
                            ci,
                            w_idx,
                            n,
                            RlState::new(s_after),
                            v_vec,
                        ));
                        continue;
                    }
                    let mut st = s_after;
                    run_flip_phase_priority_key(&mut st, registry, self.seed ^ 0xF119_B000, w_idx);
                    st.resolve_check_fame(registry);

                    let mut rl_prime = RlState::new(st);
                    let stopped = advance_until_decision_or_flip_for(&mut rl_prime, registry, true);
                    if stopped
                        || matches!(
                            rl_prime.game.phase,
                            Phase::Flip | Phase::FinalFlip | Phase::GameOver
                        )
                    {
                        let term_v =
                            if matches!(rl_prime.game.phase, Phase::FinalFlip | Phase::GameOver) {
                                evaluate_final_state_win_probs(
                                    &rl_prime.game,
                                    registry,
                                    FAST_FINAL_MC_FLIPS,
                                    splitmix64(self.seed ^ 0xDEE9_B001 ^ (w_idx as u64)),
                                )
                            } else {
                                let mut v_vec = [0.0f64; MAX_PLAYERS];
                                v_vec[hero] = v_after_a[pi];
                                v_vec
                            };
                        v_dec_hero_vals[pi] = term_v[hero];
                        new_trees[pi] =
                            Some(MctsTreeV4::new_terminal(ci, w_idx, n, rl_prime, term_v));
                    } else {
                        s_prime_indices.push(pi);
                        s_prime_rls.push(rl_prime);
                    }
                }

                let bufs = self.v4_bufs.get_or_insert_with(V4ScratchBufs::new);
                for (chunk_start, chunk) in s_prime_rls.chunks(MAX_NN_BATCH).enumerate() {
                    let base = chunk_start * MAX_NN_BATCH;
                    let b = chunk.len();
                    for (bi, rl) in chunk.iter().enumerate() {
                        encode_observation_v4_with_raccoon_into(
                            &rl.game,
                            rl.game.active_player as usize,
                            rl.raccoon_selected_pile,
                            registry,
                            false,
                            &mut bufs.obs_batch[bi],
                        );
                        fill_legal_action_mask_v4(
                            &rl.game,
                            rl.raccoon_selected_pile,
                            registry,
                            &mut bufs.masks_batch[bi],
                        );
                    }
                    net4.forward_batch(
                        &bufs.obs_batch[..b],
                        &mut bufs.scratch,
                        &mut bufs.logits_batch[..b],
                        &mut bufs.v_batch[..b],
                    );
                    self.nn_evals += b as u32;

                    for (bi, rl) in chunk.iter().enumerate() {
                        let pi = s_prime_indices[base + bi];
                        let (ci, w_idx) = pair_meta[pi];
                        let abs_v_f32 = rotate_v_vec_to_absolute(
                            &bufs.v_batch[bi],
                            rl.game.active_player,
                            rl.game.num_players,
                        );
                        let mut abs_v = [0.0f64; MAX_PLAYERS];
                        for s in 0..n {
                            abs_v[s] = abs_v_f32[s] as f64;
                        }
                        v_dec_hero_vals[pi] = abs_v[hero];
                        let probs =
                            legal_softmax_v4(&bufs.logits_batch[bi], &bufs.masks_batch[bi]);
                        let top = select_top_b_actions_v4(rl, &probs, &bufs.masks_batch[bi]);
                        new_trees[pi] = Some(MctsTreeV4::new_decision_root(
                            ci,
                            w_idx,
                            n,
                            rl.clone(),
                            abs_v,
                            &top,
                        ));
                    }
                }

                let ens = self
                    .puct_ensemble_v4
                    .as_mut()
                    .expect("puct_ensemble_v4 initialized");
                for (pi, &(ci, _)) in pair_meta.iter().enumerate() {
                    if let Some(tree) = new_trees[pi].take() {
                        let q0 = tree.root_q_hero(hero);
                        ens.push_tree(tree);
                        self.candidates[ci].deep_v_after.push(v_after_a[pi]);
                        self.candidates[ci].deep_v_dec.push(v_dec_hero_vals[pi]);
                        self.candidates[ci].deep_search_r1.push(q0);
                    }
                }
                self.deep_worlds_done += n_worlds;

                if self.deep_worlds_done >= self.effective_puct_worlds()
                    && self
                        .puct_ensemble_v4
                        .as_ref()
                        .map(|e| e.active_tree_count())
                        .unwrap_or(0)
                        == 0
                {
                    self.done = true;
                }
            }
        }
    }

    fn run_puct_sims_chunk_net(&mut self, registry: &CardRegistry, net: SearchNet<'_>) {
        let hero = self.hero as usize;
        let stage1_sims = self.puct_stage1_sims();
        let target_sims = self.effective_puct_sims();

        match net {
            SearchNet::V23(net23) => {
                let (sims_done, active_trees) = match self.puct_ensemble.as_ref() {
                    Some(ens) => (ens.sims_done(), ens.active_tree_count()),
                    None => {
                        self.done = true;
                        return;
                    }
                };
                if active_trees == 0 || sims_done >= target_sims {
                    self.done = true;
                    return;
                }

                // Run 1 sim/unit when > 48 active trees, 2 sims/unit when <= 48 active trees
                // so each step_unit stays <= ~64 NN evals (~50 ms WASM) for clean 40ms yielding.
                let mut take_sims = if active_trees > 48 { 1u32 } else { 2u32 };
                if self.config.deep_halving && !self.puct_halved && sims_done < stage1_sims {
                    take_sims = take_sims.min(stage1_sims - sims_done);
                } else {
                    take_sims = take_sims.min(target_sims - sims_done);
                }

                if let Some(ens) = self.puct_ensemble.as_mut() {
                    ens.run_lockstep_sims(take_sims, registry, net23, &mut self.nn_evals);
                    for tree in ens.trees() {
                        let ci = tree.cand_idx;
                        let wi = tree.world_idx as usize;
                        if self.candidates[ci].deep_active
                            && wi < self.candidates[ci].deep_search_r1.len()
                        {
                            self.candidates[ci].deep_search_r1[wi] = tree.root_q_hero(hero);
                        }
                    }
                }

                let new_sims_done = self
                    .puct_ensemble
                    .as_ref()
                    .map(|e| e.sims_done())
                    .unwrap_or(target_sims);

                if self.config.deep_halving && !self.puct_halved && new_sims_done >= stage1_sims {
                    self.prune_deep_to_top_k(2);
                    self.puct_halved = true;
                    if let Some(ens) = self.puct_ensemble.as_mut() {
                        for (ci, c) in self.candidates.iter().enumerate() {
                            ens.set_cand_active(ci, c.deep_active);
                        }
                    }
                }

                if new_sims_done >= target_sims {
                    self.done = true;
                }
            }
            SearchNet::V4(net4) => {
                let (sims_done, active_trees) = match self.puct_ensemble_v4.as_ref() {
                    Some(ens) => (ens.sims_done(), ens.active_tree_count()),
                    None => {
                        self.done = true;
                        return;
                    }
                };
                if active_trees == 0 || sims_done >= target_sims {
                    self.done = true;
                    return;
                }

                let mut take_sims = if active_trees > 48 { 1u32 } else { 2u32 };
                if self.config.deep_halving && !self.puct_halved && sims_done < stage1_sims {
                    take_sims = take_sims.min(stage1_sims - sims_done);
                } else {
                    take_sims = take_sims.min(target_sims - sims_done);
                }

                let bufs = self.v4_bufs.get_or_insert_with(V4ScratchBufs::new);
                if let Some(ens) = self.puct_ensemble_v4.as_mut() {
                    ens.run_lockstep_sims(take_sims, registry, net4, bufs, &mut self.nn_evals);
                    for tree in ens.trees() {
                        let ci = tree.cand_idx;
                        let wi = tree.world_idx as usize;
                        if self.candidates[ci].deep_active
                            && wi < self.candidates[ci].deep_search_r1.len()
                        {
                            self.candidates[ci].deep_search_r1[wi] = tree.root_q_hero(hero);
                        }
                    }
                }

                let new_sims_done = self
                    .puct_ensemble_v4
                    .as_ref()
                    .map(|e| e.sims_done())
                    .unwrap_or(target_sims);

                if self.config.deep_halving && !self.puct_halved && new_sims_done >= stage1_sims {
                    self.prune_deep_to_top_k(2);
                    self.puct_halved = true;
                    if let Some(ens) = self.puct_ensemble_v4.as_mut() {
                        for (ci, c) in self.candidates.iter().enumerate() {
                            ens.set_cand_active(ci, c.deep_active);
                        }
                    }
                }

                if new_sims_done >= target_sims {
                    self.done = true;
                }
            }
        }
    }

    /// Advances the search by one small deterministic unit of work.
    pub fn step_unit(&mut self, registry: &CardRegistry, net: &PolicyValueNet) -> StepOutcomeV3 {
        self.step_unit_net(registry, SearchNet::V23(net))
    }

    /// Advances an `FTN4` (`PolicyValueNetV4`) search by one small deterministic unit of work.
    pub fn step_unit_v4(
        &mut self,
        registry: &CardRegistry,
        net: &PolicyValueNetV4,
    ) -> StepOutcomeV3 {
        self.step_unit_net(registry, SearchNet::V4(net))
    }

    fn step_unit_net(&mut self, registry: &CardRegistry, net: SearchNet<'_>) -> StepOutcomeV3 {
        if self.done {
            return StepOutcomeV3 {
                phase: self.phase,
                progress: 1.0,
                done: true,
                fast_just_finished: false,
                deep_worlds: self.deep_worlds_done,
            };
        }

        let mut fast_just_finished = false;

        match self.phase {
            SearchV3Phase::Fast => {
                let target_fast = self.effective_fast_worlds();
                if self.use_final_pmf_branch {
                    self.run_final_pmf_stage_net(registry, net, FAST_FINAL_MC_FLIPS);
                    self.fast_worlds_done = target_fast;
                    fast_just_finished = true;
                    if self.all_final_exact || !self.allows_deep_session() {
                        self.done = true;
                    } else {
                        self.promote_to_deep();
                    }
                } else {
                    let rem = target_fast.saturating_sub(self.fast_worlds_done);
                    let take = rem.min(FAST_WORLDS_PER_UNIT).max(1);
                    self.run_fast_worlds_chunk_net(registry, net, take);
                    if self.fast_worlds_done >= target_fast {
                        fast_just_finished = true;
                        if self.allows_deep_session() {
                            self.promote_to_deep();
                        } else {
                            self.done = true;
                        }
                    }
                }
            }
            SearchV3Phase::Deep => {
                if self.use_final_pmf_branch {
                    if self.final_mc_stage_idx < DEEP_FINAL_MC_STAGES.len() {
                        let target = DEEP_FINAL_MC_STAGES[self.final_mc_stage_idx];
                        self.run_final_pmf_stage_net(registry, net, target);
                        self.final_mc_stage_idx += 1;
                        self.deep_worlds_done = target;
                    }
                    if self.final_mc_stage_idx >= DEEP_FINAL_MC_STAGES.len() || self.all_final_exact
                    {
                        self.done = true;
                    }
                } else if self.use_puct_deep() {
                    let puct_w = self.effective_puct_worlds();
                    if self.deep_worlds_done < puct_w {
                        let rem = puct_w.saturating_sub(self.deep_worlds_done);
                        let take = rem.min(PUCT_INIT_WORLDS_PER_UNIT).max(1);
                        self.run_puct_init_chunk_net(registry, net, take);
                    } else {
                        self.run_puct_sims_chunk_net(registry, net);
                    }
                } else {
                    let target_worlds = self.effective_two_round_worlds();
                    let rem = target_worlds.saturating_sub(self.deep_worlds_done);
                    let take = rem.min(DEEP_WORLDS_PER_UNIT).max(1);
                    self.run_deep_worlds_chunk_net(registry, net, take);
                }
            }
        }

        let reported_phase = if fast_just_finished {
            SearchV3Phase::Fast
        } else {
            self.phase
        };
        StepOutcomeV3 {
            phase: reported_phase,
            progress: self.progress(),
            done: self.done,
            fast_just_finished,
            deep_worlds: self.deep_worlds_done,
        }
    }

    /// Advances cooperatively for up to `slice_ms`, respecting `fast_budget_ms` and `max_budget_ms`.
    /// When `now_ms` returns a constant (e.g. `0.0` in native unit tests), executes 1 unit per call.
    pub fn step_with_budget(
        &mut self,
        registry: &CardRegistry,
        net: &PolicyValueNet,
        now_ms: impl Fn() -> f64,
        slice_ms: f64,
        session_start_ms: f64,
    ) -> StepOutcomeV3 {
        self.step_with_budget_net(
            registry,
            SearchNet::V23(net),
            now_ms,
            slice_ms,
            session_start_ms,
        )
    }

    /// Advances an `FTN4` (`PolicyValueNetV4`) session cooperatively for up to `slice_ms`.
    pub fn step_with_budget_v4(
        &mut self,
        registry: &CardRegistry,
        net: &PolicyValueNetV4,
        now_ms: impl Fn() -> f64,
        slice_ms: f64,
        session_start_ms: f64,
    ) -> StepOutcomeV3 {
        self.step_with_budget_net(
            registry,
            SearchNet::V4(net),
            now_ms,
            slice_ms,
            session_start_ms,
        )
    }

    fn step_with_budget_net(
        &mut self,
        registry: &CardRegistry,
        net: SearchNet<'_>,
        now_ms: impl Fn() -> f64,
        slice_ms: f64,
        session_start_ms: f64,
    ) -> StepOutcomeV3 {
        let slice_start = now_ms();
        let slice_cap = if slice_ms.is_finite() && slice_ms > 0.0 {
            slice_ms
        } else {
            40.0
        };
        let mut last = self.step_unit_net(registry, net);
        let after_first = now_ms();
        // If wall-clock timer is unavailable/stationary (native tests), return after 1 deterministic unit.
        if (after_first - slice_start).abs() < 1e-9 && session_start_ms == 0.0 && slice_start == 0.0
        {
            return last;
        }

        loop {
            if self.done {
                break;
            }
            let now = now_ms();
            let total_elapsed = (now - session_start_ms).max(0.0);

            // Check Fast Pass budget boundary.
            if self.phase == SearchV3Phase::Fast
                && self.fast_worlds_done > 0
                && total_elapsed >= self.config.fast_budget_ms
            {
                last.fast_just_finished = true;
                if self.allows_deep_session()
                    && !(self.use_final_pmf_branch && self.all_final_exact)
                {
                    self.promote_to_deep();
                    last.phase = SearchV3Phase::Fast;
                    last.progress = self.progress();
                } else {
                    self.done = true;
                    last.done = true;
                    last.progress = 1.0;
                }
                break;
            }

            // Check overall Deep Pass budget cap.
            if self.phase == SearchV3Phase::Deep && total_elapsed >= self.config.max_budget_ms {
                self.done = true;
                last.done = true;
                last.progress = 1.0;
                break;
            }

            // Yield at phase boundary or when slice time is exhausted.
            if last.fast_just_finished || (now - slice_start) >= slice_cap {
                break;
            }

            let step = self.step_unit_net(registry, net);
            last.phase = step.phase;
            last.progress = step.progress;
            last.done = step.done;
            last.fast_just_finished |= step.fast_just_finished;
            last.deep_worlds = step.deep_worlds;
        }

        last
    }

    /// Emits a complete, valid `SearchAdvice` snapshot from the current search state.
    pub fn snapshot(&self) -> SearchAdvice {
        let mode = if self.single_legal_only {
            SearchMode::SingleLegalAction
        } else if self.use_final_pmf_branch {
            SearchMode::FinalMarketExactPmf
        } else if self.is_final_market {
            SearchMode::FinalMarketOpponentRollout
        } else {
            SearchMode::Expectimax1Ply
        };

        let any_deep_samples = self.phase == SearchV3Phase::Deep
            && self.candidates.iter().any(|c| c.deep_worlds() > 0);

        let mut ranked_with_tier: Vec<(u8, SearchCandidateAdvice)> = self
            .candidates
            .iter()
            .map(|c| {
                let win_prob = self.candidate_win_prob(c);
                let score = self.candidate_score(c);
                let rollouts = if self.phase == SearchV3Phase::Deep && c.deep_worlds() > 0 {
                    c.deep_worlds() as u32
                } else {
                    c.fast_worlds
                };
                let tier = if !any_deep_samples {
                    0u8
                } else if c.deep_active && c.deep_worlds() > 0 {
                    2u8
                } else if c.deep_worlds() > 0 {
                    1u8
                } else {
                    0u8
                };
                (
                    tier,
                    SearchCandidateAdvice {
                        actions: c.pv_actions.clone(),
                        win_prob,
                        score,
                        log_prior: c.log_prior,
                        rollouts,
                        truncated_at_reveal: c.truncated_at_reveal,
                        flip_stats: c.fast_flip_stats,
                    },
                )
            })
            .collect();

        // Strictly partition surviving deep_active candidates > halved deep candidates > fast-only.
        ranked_with_tier.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.score.total_cmp(&a.1.score))
        });
        let ranked: Vec<SearchCandidateAdvice> =
            ranked_with_tier.into_iter().map(|(_, adv)| adv).collect();

        let total_rollouts = if self.phase == SearchV3Phase::Deep && self.deep_worlds_done > 0 {
            self.deep_worlds_done
        } else {
            self.fast_worlds_done
        };

        SearchAdvice {
            mode,
            active_player: self.hero,
            num_players: self.num_players,
            is_final_market_turn: self.is_final_market,
            num_opponents_yet_to_act: self.opps_yet_to_act,
            v_vec: self.v_vec,
            current_flip_stats: self.current_flip_stats,
            total_rollouts,
            nn_evals: self.nn_evals,
            stopped_early: self.stopped_early,
            candidates: ranked,
        }
    }
}

/// Runs `SearchSessionV3` to completion using deterministic world counts (no wall-clock jitter).
pub fn advise_search_v3(
    state: &GameState,
    registry: &CardRegistry,
    net: &PolicyValueNet,
    config: &SearchV3Config,
    seed: u64,
) -> SearchAdvice {
    let mut sess = SearchSessionV3::new(state, registry, net, *config, seed);
    while !sess.is_done() {
        sess.step_unit(registry, net);
    }
    sess.snapshot()
}

/// Runs `SearchSessionV3` to completion with an `FTN4` (`PolicyValueNetV4`) network
/// using deterministic world counts (no wall-clock jitter).
pub fn advise_search_v3_v4(
    state: &GameState,
    registry: &CardRegistry,
    net: &PolicyValueNetV4,
    config: &SearchV3Config,
    seed: u64,
) -> SearchAdvice {
    let mut sess = SearchSessionV3::new_v4(state, registry, net, *config, seed);
    while !sess.is_done() {
        sess.step_unit_v4(registry, net);
    }
    sess.snapshot()
}

#[inline]
fn map_root_action_to_canonical(rl: &RlState, action: Action) -> Option<usize> {
    let hero = rl.game.active_player as usize;
    let n = rl.game.num_players as usize;
    match action {
        Action::HireMarketSlot(slot) | Action::CrowChoose(Some(slot)) => {
            Some(crate::rl::ACT_MARKET_START + slot)
        }
        Action::DismissGridCard { slot_idx, depth }
        | Action::TargetGridCard(Some((slot_idx, depth))) => rl.game.players[hero].grid.stacks
            [slot_idx]
            .get(depth)
            .map(|gc| {
                crate::rl::ACT_GRID_TARGET_START
                    + crate::rl::local_card_idx(rl.game.season, gc.card)
            }),
        Action::PassMarketTurn
        | Action::CrowChoose(None)
        | Action::TargetGridCard(None)
        | Action::RaccoonChoose(None) => Some(ACT_PASS),
        Action::HorseDiscardSlot(true) => Some(crate::rl::ACT_HORSE_DISCARD),
        Action::HorseDiscardSlot(false) => Some(crate::rl::ACT_HORSE_KEEP),
        Action::PigPlaceInDeck(Some(seat)) => {
            let rel = (seat as usize + n - hero) % n;
            Some(crate::rl::ACT_PIG_START + rel)
        }
        Action::PigPlaceInDeck(None) => Some(crate::rl::ACT_PIG_TOON_DECK),
        Action::RaccoonChoose(Some((owner, idx))) => {
            if let Some(sel_owner) = rl.effective_raccoon_pile() {
                if owner == sel_owner {
                    rl.game.players[owner as usize]
                        .dismissed
                        .as_slice()
                        .get(idx)
                        .map(|inst| {
                            crate::rl::ACT_RACCOON_CARD_START
                                + crate::rl::local_card_idx(rl.game.season, inst.card)
                        })
                } else {
                    None
                }
            } else {
                let rel = (owner as usize + n - hero) % n;
                Some(ACT_RACCOON_PILE_START + rel)
            }
        }
        Action::UndoLast => None,
    }
}

/// Computes the Gumbel MuZero completed-Q improved policy over all legal canonical actions:
/// evaluated root candidates use `q(a) = cand.win_prob`, un-evaluated legal actions use `q(a) = v_root`,
/// and improved logits are `root_logits[a] + c_scale * (q(a) - v_root)` followed by a masked softmax.
pub fn compute_completed_q_policy(
    rl: &RlState,
    root_logits: &[f32; NUM_ACTIONS],
    action_mask: &[bool; NUM_ACTIONS],
    advice: &SearchAdvice,
    v_root: f64,
    c_scale: f64,
) -> [f32; NUM_ACTIONS] {
    let mut q_eval = [None::<f64>; NUM_ACTIONS];
    for cand in &advice.candidates {
        if !cand.win_prob.is_finite() {
            continue;
        }
        if let Some(&first_act) = cand.actions.first() {
            if let Some(a) = map_root_action_to_canonical(rl, first_act) {
                if a < NUM_ACTIONS && action_mask[a] {
                    q_eval[a] = Some(match q_eval[a] {
                        Some(prev) => prev.max(cand.win_prob),
                        None => cand.win_prob,
                    });
                }
            }
        }
    }

    let scale = if c_scale.is_finite() { c_scale } else { 0.0 };
    let v_base = if v_root.is_finite() { v_root } else { 0.5 };
    let mut improved = [f32::NEG_INFINITY; NUM_ACTIONS];
    for a in 0..NUM_ACTIONS {
        if action_mask[a] {
            let q_a = q_eval[a].unwrap_or(v_base);
            improved[a] = root_logits[a] + (scale * (q_a - v_base)) as f32;
        }
    }
    legal_softmax(&improved, action_mask)
}

/// `Bot` trait wrapper around `SearchSessionV3` for deterministic CLI CRN tournaments.
#[derive(Clone, Debug)]
pub struct SearchV3Bot {
    net: Arc<PolicyValueNet>,
    config: SearchV3Config,
    label: String,
}

impl SearchV3Bot {
    pub fn new(net: Arc<PolicyValueNet>, config: SearchV3Config, label: impl Into<String>) -> Self {
        Self {
            net,
            config,
            label: label.into(),
        }
    }
}

impl Bot for SearchV3Bot {
    fn name(&self) -> &str {
        &self.label
    }

    fn choose_action(
        &mut self,
        state: &GameState,
        registry: &CardRegistry,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Action {
        let search_seed = splitmix64(
            rng.next_u64() ^ ((state.round as u64) << 16) ^ (state.active_player as u64),
        );
        let advice = advise_search_v3(state, registry, &self.net, &self.config, search_seed);
        if let Some(best) = advice.candidates.first() {
            if let Some(&first) = best.actions.first() {
                if state.is_action_legal(registry, first).is_ok() {
                    return first;
                }
            }
        }
        state.legal_actions(registry, false)[0]
    }
}

/// `Bot` trait wrapper around `SearchSessionV3` using `PolicyValueNetV4` (`FTN4`).
#[derive(Clone, Debug)]
pub struct SearchV3BotV4 {
    net: Arc<PolicyValueNetV4>,
    config: SearchV3Config,
    label: String,
}

impl SearchV3BotV4 {
    pub fn new(
        net: Arc<PolicyValueNetV4>,
        config: SearchV3Config,
        label: impl Into<String>,
    ) -> Self {
        Self {
            net,
            config,
            label: label.into(),
        }
    }
}

impl Bot for SearchV3BotV4 {
    fn name(&self) -> &str {
        &self.label
    }

    fn choose_action(
        &mut self,
        state: &GameState,
        registry: &CardRegistry,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Action {
        let search_seed = splitmix64(
            rng.next_u64() ^ ((state.round as u64) << 16) ^ (state.active_player as u64),
        );
        let advice = advise_search_v3_v4(state, registry, &self.net, &self.config, search_seed);
        if let Some(best) = advice.candidates.first() {
            if let Some(&first) = best.actions.first() {
                if state.is_action_legal(registry, first).is_ok() {
                    return first;
                }
            }
        }
        state.legal_actions(registry, false)[0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::Season;
    use crate::nn::{PolicyValueNetV2, PolicyValueNetV3};

    fn make_dummy_net_v2() -> PolicyValueNet {
        PolicyValueNet::V2(PolicyValueNetV2::new_deterministic(12345))
    }

    fn make_dummy_net_v3() -> PolicyValueNet {
        PolicyValueNet::V3(PolicyValueNetV3::new_deterministic(54321))
    }

    fn advance_to_market(reg: &CardRegistry, n_players: u8, seed: u64) -> GameState {
        let mut st = GameState::new(reg, Season::Season2, n_players, seed, seed ^ 0x55AA);
        let mut rl = RlState::new(st);
        let _ = rl.advance_to_decision_or_terminal(reg);
        st = rl.game;
        st
    }

    #[test]
    fn priority_key_flip_is_deterministic_and_crn_coupled() {
        let reg = CardRegistry::new();
        let st = advance_to_market(&reg, 2, 101);
        let mut d1 = build_owned_deck(&st, 0);
        let mut d2 = d1;
        // Reverse d2 to verify order-invariance before priority-key shuffle.
        let mut rev = DeckBuf::new();
        for i in (0..d2.len()).rev() {
            rev.push_bottom(d2.get(i).unwrap());
        }
        d2 = rev;

        priority_key_shuffle_deck(&mut d1, 777, 5, 2, 0);
        priority_key_shuffle_deck(&mut d2, 777, 5, 2, 0);
        assert_eq!(d1.len(), d2.len());
        for i in 0..d1.len() {
            assert_eq!(
                d1.get(i).unwrap().card,
                d2.get(i).unwrap().card,
                "priority key shuffle must be deterministic & input-order invariant at pos {i}"
            );
        }

        // Different world_idx should produce a different order (for non-trivial deck).
        let mut diff_found = false;
        for w in 6..20 {
            let mut d3 = build_owned_deck(&st, 0);
            priority_key_shuffle_deck(&mut d3, 777, w, 2, 0);
            if (0..d1.len()).any(|i| d1.get(i).unwrap().card != d3.get(i).unwrap().card) {
                diff_found = true;
                break;
            }
        }
        assert!(diff_found, "different world indices must yield distinct shuffles");
    }

    #[test]
    fn single_action_legality_across_2p_3p_4p_and_final_market() {
        let reg = CardRegistry::new();
        let net = make_dummy_net_v3();
        let cfg = SearchV3Config {
            fast_worlds: 4,
            max_deep_worlds: 4,
            deep_batch_worlds: 4,
            instant_flip_rollouts: 32,
            ..SearchV3Config::default()
        };

        for n in [2u8, 3, 4] {
            let mut st = advance_to_market(&reg, n, 200 + n as u64);
            let adv = advise_search_v3(&st, &reg, &net, &cfg, 42 + n as u64);
            assert!(!adv.candidates.is_empty(), "{n}P must emit candidates");
            for c in &adv.candidates {
                assert!(!c.actions.is_empty());
                let mut cur = st;
                for &act in &c.actions {
                    assert!(
                        cur.is_action_legal(&reg, act).is_ok(),
                        "{n}P PV action {act:?} must be legal"
                    );
                    cur.apply_action(&reg, act).unwrap();
                }
            }

            // Final Market (0 opponents yet to act)
            st.final_flip_triggered = true;
            for s in 0..(n as usize) {
                if s != st.active_player as usize {
                    st.players[s].acted_this_market = true;
                }
            }
            let adv_final = advise_search_v3(&st, &reg, &net, &cfg, 99 + n as u64);
            assert!(adv_final.is_final_market_turn);
            assert_eq!(adv_final.mode, SearchMode::FinalMarketExactPmf);
            for c in &adv_final.candidates {
                let mut cur = st;
                for &act in &c.actions {
                    assert!(cur.is_action_legal(&reg, act).is_ok());
                    cur.apply_action(&reg, act).unwrap();
                }
            }
        }
    }

    #[test]
    fn session_steps_fast_to_deep_monotonically_and_terminates() {
        let reg = CardRegistry::new();
        let net = make_dummy_net_v2();
        let st = advance_to_market(&reg, 2, 314);
        let cfg = SearchV3Config {
            fast_worlds: 8,
            max_deep_worlds: 6,
            deep_batch_worlds: 4,
            instant_flip_rollouts: 32,
            ..SearchV3Config::default()
        };

        let mut sess = SearchSessionV3::new(&st, &reg, &net, cfg, 777);
        assert_eq!(sess.phase(), SearchV3Phase::Fast);
        assert!(!sess.is_done());

        let mut prev_progress = 0.0f64;
        let mut saw_fast_boundary = false;
        let mut saw_deep = false;
        let mut steps = 0usize;

        while !sess.is_done() {
            let out = sess.step_unit(&reg, &net);
            steps += 1;
            assert!(
                out.progress >= prev_progress - 1e-12 && out.progress <= 1.0,
                "progress must be monotonic in [0, 1]: prev={prev_progress}, cur={}",
                out.progress
            );
            prev_progress = out.progress;
            if out.fast_just_finished {
                saw_fast_boundary = true;
                let fast_snap = sess.snapshot();
                assert!(!fast_snap.candidates.is_empty());
            }
            if out.phase == SearchV3Phase::Deep {
                saw_deep = true;
            }
            assert!(steps < 100, "session must terminate cleanly");
        }

        assert!(saw_fast_boundary, "must observe fast pass completion");
        assert!(saw_deep, "must transition to deep pass");
        assert_eq!(prev_progress, 1.0);
        let final_snap = sess.snapshot();
        assert!(!final_snap.candidates.is_empty());
        assert!(final_snap.nn_evals > 1);
    }

    #[test]
    fn completed_q_policy_sums_to_one_respects_mask_and_is_monotonic() {
        let reg = CardRegistry::new();
        let st = advance_to_market(&reg, 2, 404);
        let rl = RlState::new(st);

        // Synthetic controlled test: 3 legal market actions + Pass (4 legal total), equal priors.
        let mut mask = [false; NUM_ACTIONS];
        mask[0] = true; // HireMarketSlot(0): high win_prob
        mask[1] = true; // HireMarketSlot(1): low win_prob
        mask[2] = true; // HireMarketSlot(2): un-evaluated (completed with v_root)
        mask[ACT_PASS] = true; // PassMarketTurn: medium-high win_prob

        let mut logits = [0.0f32; NUM_ACTIONS];
        logits[3] = 10.0; // Illegal action with huge logit must still get 0.0 mass.
        logits[10] = 5.0;

        let v_root = 0.50;
        let c_scale = 15.0;
        let advice = SearchAdvice {
            mode: SearchMode::Expectimax1Ply,
            active_player: st.active_player,
            num_players: st.num_players,
            is_final_market_turn: false,
            num_opponents_yet_to_act: 1,
            v_vec: [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            current_flip_stats: FlipStats {
                mean_fame: 10.0,
                std_fame: 2.0,
                p_ge_30: 0.0,
            },
            total_rollouts: 16,
            nn_evals: 20,
            stopped_early: false,
            candidates: vec![
                SearchCandidateAdvice {
                    actions: vec![Action::HireMarketSlot(0)],
                    win_prob: 0.62,
                    score: 0.62,
                    log_prior: -1.38,
                    rollouts: 16,
                    truncated_at_reveal: false,
                    flip_stats: None,
                },
                SearchCandidateAdvice {
                    actions: vec![Action::PassMarketTurn],
                    win_prob: 0.54,
                    score: 0.54,
                    log_prior: -1.38,
                    rollouts: 16,
                    truncated_at_reveal: false,
                    flip_stats: None,
                },
                SearchCandidateAdvice {
                    actions: vec![Action::HireMarketSlot(1)],
                    win_prob: 0.40,
                    score: 0.40,
                    log_prior: -1.38,
                    rollouts: 16,
                    truncated_at_reveal: false,
                    flip_stats: None,
                },
            ],
        };

        let pi = compute_completed_q_policy(&rl, &logits, &mask, &advice, v_root, c_scale);
        let sum: f32 = pi.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "completed-Q policy must sum to 1.0, got {sum}");
        for a in 0..NUM_ACTIONS {
            if !mask[a] {
                assert_eq!(pi[a], 0.0, "illegal action {a} must have zero mass");
            } else {
                assert!(pi[a] > 0.0 && pi[a].is_finite(), "legal action {a} must have positive finite mass");
            }
        }
        // Strict monotonicity: q(0)=0.62 > q(PASS)=0.54 > q(2)=v_root=0.50 > q(1)=0.40
        assert!(pi[0] > pi[ACT_PASS], "higher win_prob must get strictly higher prob");
        assert!(pi[ACT_PASS] > pi[2], "above-v_root candidate must beat baseline completion");
        assert!(pi[2] > pi[1], "baseline completion must beat below-v_root candidate");

        // Also check non-uniform prior monotonicity relative to prior (ratio pi[a] / prior[a]).
        let mut skewed_logits = [0.0f32; NUM_ACTIONS];
        skewed_logits[0] = -1.0;
        skewed_logits[1] = 1.0;
        skewed_logits[2] = 0.2;
        skewed_logits[ACT_PASS] = -0.3;
        let prior = legal_softmax(&skewed_logits, &mask);
        let pi_skewed = compute_completed_q_policy(&rl, &skewed_logits, &mask, &advice, v_root, c_scale);
        let r0 = pi_skewed[0] / prior[0];
        let r_pass = pi_skewed[ACT_PASS] / prior[ACT_PASS];
        let r2 = pi_skewed[2] / prior[2];
        let r1 = pi_skewed[1] / prior[1];
        assert!(r0 > r_pass && r_pass > r2 && r2 > r1, "likelihood ratios must be strictly monotonic in completed Q");
        assert!((pi_skewed.iter().sum::<f32>() - 1.0).abs() < 1e-6);

        // End-to-end check on real advise_search_v3 output.
        let net = make_dummy_net_v3();
        let cfg = SearchV3Config::fast_only(4);
        let real_adv = advise_search_v3(&st, &reg, &net, &cfg, 909);
        let mut real_mask = [false; NUM_ACTIONS];
        rl.fill_action_mask(&reg, &mut real_mask);
        let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
        let mut xg = [0.0f32; F_GLOBAL];
        let mut sm = [false; MAX_PLAYERS];
        rl.encode_observation(&reg, &mut xs, &mut xg, &mut sm);
        let mut real_logits = [0.0f32; NUM_ACTIONS];
        let mut rel_v = [0.0f32; MAX_PLAYERS];
        net.forward_one(&xs, &xg, &sm, rl.rl_subphase(), &mut real_logits, &mut rel_v);
        let real_pi = compute_completed_q_policy(&rl, &real_logits, &real_mask, &real_adv, rel_v[0] as f64, 15.0);
        assert!((real_pi.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        for a in 0..NUM_ACTIONS {
            if !real_mask[a] {
                assert_eq!(real_pi[a], 0.0);
            }
        }
    }
    #[test]
    fn raccoon_prior_and_pv_handle_single_pile_and_nonzero_hero_seat() {
        let reg = CardRegistry::new();
        let net = make_dummy_net_v3();

        // 1. Single non-empty dismissed pile: canonical_action_prob must read direct Step-2 card prob,
        //    NOT masked-out ACT_RACCOON_PILE_START (which would clamp to 1e-7).
        let mut st_single = advance_to_market(&reg, 3, 501);
        st_single.active_player = 2;
        st_single.subphase = SubPhase::RaccoonHire { seat: 2 };
        for s in 0..3 {
            st_single.players[s].dismissed.clear();
        }
        st_single.players[0]
            .dismissed
            .push(crate::deck::CardInstance::new(CardId::CRAB, 9001));

        let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
        let mut xg = [0.0f32; F_GLOBAL];
        let mut sm = [false; MAX_PLAYERS];
        encode_observation_with_raccoon(&st_single, &reg, None, &mut xs, &mut xg, &mut sm);
        let mut logits = [0.0f32; NUM_ACTIONS];
        let mut vv = [0.0f32; MAX_PLAYERS];
        net.forward_one(&xs, &xg, &sm, rl_subphase_of(&st_single, None), &mut logits, &mut vv);
        let mut mask = [false; NUM_ACTIONS];
        fill_action_mask_with_raccoon(&st_single, &reg, None, &mut mask);
        let probs = legal_softmax(&logits, &mask);

        let expected_card_p = probs[crate::rl::ACT_RACCOON_CARD_START
            + crate::rl::local_card_idx(st_single.season, CardId::CRAB)]
            .max(1e-7);
        assert!(
            expected_card_p > 1e-4,
            "single-pile Raccoon card prob should be non-trivial, got {expected_card_p}"
        );
        let mut cache: [Option<[f32; NUM_ACTIONS]>; MAX_PLAYERS] = [None; MAX_PLAYERS];
        let mut evals = 0u32;
        let got_single = canonical_action_prob(
            &st_single,
            Action::RaccoonChoose(Some((0, 0))),
            &probs,
            &reg,
            &net,
            &mut cache,
            &mut evals,
        );
        assert!(
            (got_single - expected_card_p).abs() < 1e-6,
            "single-pile Raccoon prob mismatch: got {got_single}, expected {expected_card_p}"
        );
        assert_eq!(evals, 0, "single-pile Raccoon should not need a 2nd NN eval");

        // 2. Multi-pile Raccoon with hero != 0: canonical_action_prob must use relative seat index.
        let mut st_multi = st_single;
        st_multi.active_player = 2; // hero = 2 in 3P; owner = 0 -> rel = 1, owner = 1 -> rel = 2
        st_multi.subphase = SubPhase::RaccoonHire { seat: 2 };
        st_multi.players[1]
            .dismissed
            .push(crate::deck::CardInstance::new(CardId::ZEBRA, 9002));
        // Seat 2 (rel = 0) has empty dismissed pile, so probs[ACT_RACCOON_PILE_START + 0] == 0.0!
        let mut mask_m = [false; NUM_ACTIONS];
        fill_action_mask_with_raccoon(&st_multi, &reg, None, &mut mask_m);
        assert!(!mask_m[ACT_RACCOON_PILE_START + 0]);
        assert!(mask_m[ACT_RACCOON_PILE_START + 1]);
        assert!(mask_m[ACT_RACCOON_PILE_START + 2]);

        let mut probs_m = [0.0f32; NUM_ACTIONS];
        probs_m[ACT_RACCOON_PILE_START + 1] = 0.70; // owner 0 (rel 1)
        probs_m[ACT_RACCOON_PILE_START + 2] = 0.25; // owner 1 (rel 2)
        probs_m[ACT_PASS] = 0.05;

        let mut cache_m: [Option<[f32; NUM_ACTIONS]>; MAX_PLAYERS] = [None; MAX_PLAYERS];
        let mut evals_m = 0u32;
        let p_owner0 = canonical_action_prob(
            &st_multi,
            Action::RaccoonChoose(Some((0, 0))),
            &probs_m,
            &reg,
            &net,
            &mut cache_m,
            &mut evals_m,
        );
        // Previously owner=0 indexed ACT_RACCOON_PILE_START + 0 (0.0 -> 1e-7)!
        assert!(
            p_owner0 > 1e-4,
            "multi-pile Raccoon for hero=2, owner=0 must read rel=1 (0.70), got {p_owner0}"
        );

        // 3. build_greedy_pv when hero != 0 hires Raccoon into multi-pile RaccoonHire must produce a legal PV.
        let mut st_hire = advance_to_market(&reg, 3, 502);
        st_hire.phase = Phase::Market;
        st_hire.subphase = SubPhase::MarketAction;
        st_hire.active_player = 2;
        st_hire.players[2].spendable_fame = 20;
        st_hire.players[2].actions_performed = 0;
        st_hire.players[2].total_actions = 2;
        st_hire.players[2].actions_remaining = 2;
        st_hire.market[0] = Some(crate::deck::CardInstance::new(CardId::RACCOON, 9010));
        st_hire.players[0].dismissed.clear();
        st_hire.players[1].dismissed.clear();
        st_hire.players[2].dismissed.clear();
        st_hire.players[0]
            .dismissed
            .push(crate::deck::CardInstance::new(CardId::CRAB, 9011));
        st_hire.players[1]
            .dismissed
            .push(crate::deck::CardInstance::new(CardId::ZEBRA, 9012));

        let mut pv_evals = 0u32;
        let (pv, _) = build_greedy_pv(&st_hire, Action::HireMarketSlot(0), &reg, &net, &mut pv_evals);
        assert!(pv.len() >= 2, "PV after hiring Raccoon must include RaccoonChoose follow-up");
        let mut cur = st_hire;
        for &act in &pv {
            assert!(cur.is_action_legal(&reg, act).is_ok(), "PV action {act:?} must be legal");
            cur.apply_action(&reg, act).unwrap();
        }
    }

    #[test]
    fn final_market_pmf_recomputes_modified_opponent_deck_for_pig() {
        let reg = CardRegistry::new();
        let net = make_dummy_net_v3();
        let mut st = advance_to_market(&reg, 2, 601);
        st.final_flip_triggered = true;
        st.first_player = 0;
        st.active_player = 1;
        st.players[0].acted_this_market = true;
        st.players[1].acted_this_market = false;
        st.players[1].actions_performed = st.players[1].total_actions;
        st.players[1].actions_remaining = 0;
        st.critics_choice = None;
        st.subphase = SubPhase::PigPlacement { seat: 1, card: crate::deck::CardInstance::new(CardId::PIG, 9999) };

        // Opponent has 6 Grasshoppers (12 Fame deterministic); hero has 5 Grasshoppers + 1 Mosquito (11 Fame).
        // Without Pig in opp's deck, hero loses 100% (11 < 12). With Pig (-2 Fame) in opp's deck,
        // opp draws Pig in 6/7 flips (scoring 8 < 11), so hero's win prob jumps from 0.0 to ~6/7!
        for s in 0..2 {
            st.players[s].deck.clear();
            st.players[s].grid.clear();
            st.players[s].dismissed.clear();
            for i in 0..6 {
                let cid = if s == 1 && i == 5 {
                    CardId::MOSQUITO
                } else {
                    CardId::GRASSHOPPER
                };
                st.players[s]
                    .deck
                    .push_bottom(crate::deck::CardInstance::new(cid, (s * 10 + i) as u16 + 1));
            }
        }

        let cfg = SearchV3Config::fast_only(24);
        let adv = advise_search_v3(&st, &reg, &net, &cfg, 777);
        assert_eq!(adv.mode, SearchMode::FinalMarketExactPmf);

        let wp_opp = adv
            .candidates
            .iter()
            .find(|c| c.actions.first() == Some(&Action::PigPlaceInDeck(Some(0))))
            .expect("PigPlaceInDeck(Some(0)) must be evaluated")
            .win_prob;
        let wp_toon = adv
            .candidates
            .iter()
            .find(|c| c.actions.first() == Some(&Action::PigPlaceInDeck(None)))
            .expect("PigPlaceInDeck(None) must be evaluated")
            .win_prob;
        assert!(
            wp_opp > wp_toon + 0.15,
            "Placing Pig in opponent's deck must strictly beat toon deck in Final Market PMF DP: opp={wp_opp:.4}, toon={wp_toon:.4}"
        );
    }

    #[test]
    fn final_market_opponent_rollout_uses_crn_coupled_mc_seeds() {
        let reg = CardRegistry::new();
        let net = make_dummy_net_v3();
        let mut st = advance_to_market(&reg, 2, 701);
        st.phase = Phase::FinalFlip;
        st.is_final_flip = true;
        for s in 0..2 {
            st.players[s].in_tiebreaker = true;
            // Ensure > EXACT_PERM_LIMIT so MC flips are used.
            st.players[s].deck.push_bottom(crate::deck::CardInstance::new(CardId::CRAB, 8001));
            st.players[s].deck.push_bottom(crate::deck::CardInstance::new(CardId::ZEBRA, 8002));
            st.players[s].deck.push_bottom(crate::deck::CardInstance::new(CardId::RHINOCEROS, 8003));
            st.players[s].deck.push_bottom(crate::deck::CardInstance::new(CardId::SHARK, 8004));
            st.players[s].deck.push_bottom(crate::deck::CardInstance::new(CardId::CRAB, 8005));
            st.players[s].deck.push_bottom(crate::deck::CardInstance::new(CardId::SLOTH, 8006));
        }

        let states = [st, st, st];
        let world_seeds = [0xCAFE_BABEu64, 0xCAFE_BABEu64, 0xCAFE_BABEu64];
        let mut evals = 0u32;
        let vals = eval_afterstates_batched(&states, &world_seeds, &reg, &net, 0, 128, &mut evals);
        assert_eq!(vals[0], vals[1], "identical states with identical world_seed must get identical CRN MC win_prob");
        assert_eq!(vals[1], vals[2], "identical states with identical world_seed must get identical CRN MC win_prob");
    }

    #[test]
    fn deep_cv_mean_fixed_vs_legacy_shrinkage_behavior() {
        let make_cand = |w: usize, v_after: f64, v_dec: f64, s_r1: f64| RootCandV3 {
            root_action: Action::PassMarketTurn,
            pv_actions: vec![Action::PassMarketTurn],
            truncated_at_reveal: false,
            log_prior: 0.0,
            force_included: false,
            root_world_invariant: true,
            cached_second_top: None,
            second_action_v_sum: Vec::new(),
            second_action_counts: Vec::new(),
            fast_v_sum: v_after,
            fast_worlds: 1,
            fast_flip_stats: None,
            final_is_exact: false,
            deep_active: true,
            deep_search_r1: vec![s_r1; w],
            deep_v_after: vec![v_after; w],
            deep_v_dec: vec![v_dec; w],
        };

        // Scenario: analytical V_after = 0.50, lucky Flip shock V_dec = 0.65,
        // modest Round r+1 search surplus S - V_dec = +0.02 (S = 0.67).
        // True CV value should stay anchored at V_after = 0.50 plus shrunk surplus <= +0.02!
        let m0 = 8.0;
        let c1 = make_cand(1, 0.50, 0.65, 0.67);
        let c64 = make_cand(64, 0.50, 0.65, 0.67);

        let fixed_1 = c1.deep_cv_mean(m0, true, true);
        let fixed_64 = c64.deep_cv_mean(m0, true, true);
        let expected_1 = 0.50 + (1.0 / 9.0) * 0.02;
        let expected_64 = 0.50 + (64.0 / 72.0) * 0.02;
        assert!((fixed_1 - expected_1).abs() < 1e-12);
        assert!((fixed_64 - expected_64).abs() < 1e-12);
        // As W -> 0, surplus shrinks to 0 while V_after weight stays 1.0 (zero Flip-shock leak).
        assert!(fixed_1 < 0.505 && fixed_64 < 0.525);
        // Mean of per-world deep_world_sample must equal deep_cv_mean.
        let sample_mean_64: f64 =
            (0..64).map(|i| c64.deep_world_sample(i, m0, true)).sum::<f64>() / 64.0;
        assert!((sample_mean_64 - fixed_64).abs() < 1e-12);

        // Legacy formula leaks (1 - m0/(W+m0)) of the +0.15 Flip shock into the estimate!
        let legacy_64 = c64.deep_cv_mean(m0, false, true);
        assert!(
            legacy_64 > 0.63,
            "legacy CV leaks Flip shock at W=64: got {legacy_64:.4}"
        );
    }

    #[test]
    fn deep_full_turn_halving_and_unbiased_early_stop() {
        let reg = CardRegistry::new();
        let net = make_dummy_net_v3();

        // 1. select_top_k_with_pass must force-include Pass when legal even if ranked below top-3.
        let mut mask = [false; NUM_ACTIONS];
        mask[0] = true;
        mask[1] = true;
        mask[2] = true;
        mask[ACT_PASS] = true;
        let mut probs = [0.0f32; NUM_ACTIONS];
        probs[0] = 0.40;
        probs[1] = 0.35;
        probs[2] = 0.24;
        probs[ACT_PASS] = 0.01;
        let top = select_top_k_with_pass(&probs, &mask, 3);
        assert_eq!(top.len(), 3);
        assert!(top.iter().any(|&(a, _)| a == ACT_PASS));

        // 2. Mid Sequential Halving (4 -> 2 at W=16) and effective_tau_phase == 0.0 at W >= 32.
        let st = advance_to_market(&reg, 2, 808);
        let cfg = SearchV3Config {
            fast_worlds: 4,
            max_deep_worlds: 32,
            deep_batch_worlds: 16,
            tau_phase: 0.015,
            m0_crn: 8.0,
            early_stop_se: 0.0, // disable early stop so we reach W=32 deterministically
            instant_flip_rollouts: 32,
            cv_fixed: true,
            deep_full_turn: true,
            deep_halving: true,
            ..SearchV3Config::default()
        };
        let mut sess = SearchSessionV3::new(&st, &reg, &net, cfg, 999);
        assert!(sess.candidates.len() >= 3, "widened nucleus must keep >= 3 candidates");

        while sess.phase() == SearchV3Phase::Fast && !sess.is_done() {
            sess.step_unit(&reg, &net);
        }
        assert_eq!(sess.phase(), SearchV3Phase::Deep);
        let active_initial = sess.candidates.iter().filter(|c| c.deep_active).count();
        assert!(active_initial <= 4, "Mid halving promotes at most 4 candidates, got {active_initial}");

        while sess.deep_worlds_done() < 16 && !sess.is_done() {
            sess.step_unit(&reg, &net);
        }
        let active_after_16 = sess.candidates.iter().filter(|c| c.deep_active).count();
        assert!(
            active_after_16 <= 2,
            "Mid halving must prune to <= 2 active candidates at W=16, got {active_after_16}"
        );

        while !sess.is_done() {
            sess.step_unit(&reg, &net);
        }
        assert_eq!(sess.deep_worlds_done(), 32);
        // Round 1..=3 retains small prior floor (<= 0.003); Round >= 4 drops to 0.0.
        assert_eq!(
            sess.effective_tau_phase(),
            0.003,
            "Deep effective_tau_phase must keep 0.003 floor in R1-R3"
        );
        sess.sanitized_root.round = 4;
        assert_eq!(
            sess.effective_tau_phase(),
            0.0,
            "Deep effective_tau_phase must be 0.0 in R4+ once W >= 32"
        );

        // 3. Unbiased early-stop: equal unbiased win_probs with large prior gap must NOT early-stop.
        let mut sess_es = SearchSessionV3::new(&st, &reg, &net, cfg, 1001);
        sess_es.phase = SearchV3Phase::Deep;
        sess_es.deep_worlds_done = 32;
        sess_es.config.early_stop_se = 0.05;
        sess_es.config.tau_phase = 0.05;
        for c in &mut sess_es.candidates {
            c.deep_active = false;
        }
        assert!(sess_es.candidates.len() >= 2);
        for k in 0..2 {
            let c = &mut sess_es.candidates[k];
            c.deep_active = true;
            c.log_prior = if k == 0 { -0.05 } else { -4.0 };
            c.deep_v_after = vec![0.50; 32];
            c.deep_v_dec = vec![0.50; 32];
            // Tiny symmetric noise so se_diff > 0 and < early_stop_se, while mean win_prob is identical (0.50).
            c.deep_search_r1 = (0..32)
                .map(|i| if (i + k) % 2 == 0 { 0.501 } else { 0.499 })
                .collect();
        }
        assert!(
            !sess_es.check_deep_early_stop(),
            "prior gap alone must not trigger unbiased early stop when win_probs are equal"
        );
    }

    #[test]
    fn puct_determinism_1t_vs_2t_and_chunked_wasm_cancel() {
        let reg = Arc::new(CardRegistry::new());
        let net = Arc::new(make_dummy_net_v3());
        let st = advance_to_market(&reg, 3, 1234);
        let cfg = SearchV3Config {
            fast_budget_ms: 400.0,
            max_budget_ms: 2_500.0,
            fast_worlds: 4,
            deep_algo: DeepAlgo::Puct,
            puct_worlds: 8,
            puct_sims: 9,
            puct_c: 0.65,
            puct_fpu_penalty: 0.03,
            m0_crn: 8.0,
            tau_phase: 0.005,
            instant_flip_rollouts: 32,
            ..SearchV3Config::default()
        };

        // 1. 1T vs 2T determinism check.
        let adv_1t = advise_search_v3(&st, &reg, &net, &cfg, 202612);
        let handles: Vec<_> = (0..2)
            .map(|_| {
                let reg_c = Arc::clone(&reg);
                let net_c = Arc::clone(&net);
                std::thread::spawn(move || advise_search_v3(&st, &reg_c, &net_c, &cfg, 202612))
            })
            .collect();
        for h in handles {
            let adv_t = h.join().expect("thread join");
            assert_eq!(adv_1t.nn_evals, adv_t.nn_evals);
            assert_eq!(adv_1t.candidates.len(), adv_t.candidates.len());
            for (a, b) in adv_1t.candidates.iter().zip(adv_t.candidates.iter()) {
                assert_eq!(a.actions, b.actions);
                assert_eq!(a.win_prob.to_bits(), b.win_prob.to_bits());
                assert_eq!(a.score.to_bits(), b.score.to_bits());
            }
        }

        // 2. Chunked WASM-style search_start -> search_step(40ms) -> snapshot -> search_cancel (drop).
        let mut sess = SearchSessionV3::new(&st, &reg, &net, cfg, 202612);
        let clock = std::cell::Cell::new(0.0f64);
        let mut steps = 0u32;
        let mut saw_fast_done = false;
        let mut saw_deep_mid = false;
        while !sess.is_done() && steps < 100 {
            let outcome = sess.step_with_budget(
                &reg,
                &net,
                || {
                    let next = clock.get() + 25.0;
                    clock.set(next);
                    next
                },
                40.0,
                0.0,
            );
            steps += 1;
            if outcome.fast_just_finished {
                saw_fast_done = true;
            }
            if outcome.phase == SearchV3Phase::Deep && !outcome.done {
                saw_deep_mid = true;
                let snap = sess.snapshot();
                assert!(!snap.candidates.is_empty());
                assert!(snap.candidates[0].win_prob.is_finite());
            }
        }
        assert!(saw_fast_done, "must cleanly signal fast_just_finished");
        assert!(saw_deep_mid, "must yield mid-Deep across 40ms slices");
        assert!(sess.is_done(), "must complete within step budget");
        assert_eq!(sess.deep_worlds_done(), 8);
        assert_eq!(sess.puct_ensemble.as_ref().unwrap().sims_done(), 9);
        assert!(sess.puct_halved, "Sequential Halving must trigger at Stage 1");

        // Mid-search cancel (dropping an in-progress PUCT session) must be clean.
        let mut sess_cancel = SearchSessionV3::new(&st, &reg, &net, cfg, 202612);
        let _ = sess_cancel.step_unit(&reg, &net);
        let _ = sess_cancel.step_unit(&reg, &net);
        let snap_cancel = sess_cancel.snapshot();
        assert!(!snap_cancel.candidates.is_empty());
        drop(sess_cancel);
    }

    #[test]
    fn puct_final_market_opps_yet_to_act_routes_to_64_worlds_and_stage1_schedule() {
        let reg = CardRegistry::new();
        let net = make_dummy_net_v3();

        // 1. Verify puct_stage1_sims schedule: 16 at 48 (mid-puct), 26 at 80 (deep-puct).
        let st_normal = advance_to_market(&reg, 4, 2026);
        let cfg_mid_puct = SearchV3Config {
            fast_budget_ms: 400.0,
            max_budget_ms: 2_500.0,
            fast_worlds: 4,
            max_deep_worlds: 64,
            deep_algo: DeepAlgo::Puct,
            puct_worlds: 16,
            puct_sims: 48,
            ..SearchV3Config::default()
        };
        let sess_mid = SearchSessionV3::new(&st_normal, &reg, &net, cfg_mid_puct, 101);
        assert_eq!(sess_mid.puct_stage1_sims(), 16);
        assert!(sess_mid.use_puct_deep());

        let cfg_deep_puct = SearchV3Config {
            max_deep_worlds: 256,
            puct_worlds: 32,
            puct_sims: 80,
            ..cfg_mid_puct
        };
        let sess_deep = SearchSessionV3::new(&st_normal, &reg, &net, cfg_deep_puct, 102);
        assert_eq!(sess_deep.puct_stage1_sims(), 26);

        // 2. Verify Final Market with opps_yet_to_act > 0 routes DeepAlgo::Puct to W=64 Phase A worlds.
        let mut st_final = advance_to_market(&reg, 3, 4040);
        st_final.final_flip_triggered = true;
        for s in 0..3 {
            st_final.players[s].acted_this_market = false;
        }
        let cfg_final = SearchV3Config {
            fast_budget_ms: 400.0,
            max_budget_ms: 2_500.0,
            fast_worlds: 4,
            max_deep_worlds: 512,
            deep_algo: DeepAlgo::Puct,
            puct_worlds: 16,
            puct_sims: 48,
            early_stop_se: 0.0,
            instant_flip_rollouts: 32,
            ..SearchV3Config::default()
        };
        let mut sess_final = SearchSessionV3::new(&st_final, &reg, &net, cfg_final, 202612);
        assert!(sess_final.is_final_market);
        assert!(sess_final.opps_yet_to_act > 0);
        assert!(!sess_final.use_puct_deep());
        assert_eq!(sess_final.effective_two_round_worlds(), 64);

        let mut steps = 0u32;
        while !sess_final.is_done() && steps < 64 {
            sess_final.step_unit(&reg, &net);
            steps += 1;
        }
        assert!(sess_final.is_done());
        assert!(
            sess_final.puct_ensemble.is_none(),
            "Final Market with opponents yet to act must bypass PUCT trees"
        );
        assert!(
            sess_final.deep_worlds_done() >= 64,
            "Final Market with opponents yet to act must run W>=64 worlds, got {}",
            sess_final.deep_worlds_done()
        );
        assert!(
            sess_final.deep_halving_stage >= 1,
            "Sequential Halving 4->2 at W=16 must trigger"
        );
        let snap = sess_final.snapshot();
        assert_eq!(snap.mode, SearchMode::FinalMarketOpponentRollout);
        assert!(!snap.candidates.is_empty());
        assert!(snap.candidates[0].win_prob.is_finite());
    }

    #[test]
    fn deep_cv_mean_pools_fast_and_deep_v_after_worlds() {
        let cand = RootCandV3 {
            root_action: Action::PassMarketTurn,
            pv_actions: vec![Action::PassMarketTurn],
            truncated_at_reveal: false,
            log_prior: 0.0,
            force_included: false,
            root_world_invariant: true,
            cached_second_top: None,
            second_action_v_sum: Vec::new(),
            second_action_counts: Vec::new(),
            fast_v_sum: 16.0 * 0.40,
            fast_worlds: 16,
            fast_flip_stats: None,
            final_is_exact: false,
            deep_active: true,
            deep_search_r1: vec![0.62; 16],
            deep_v_after: vec![0.60; 16],
            deep_v_dec: vec![0.60; 16],
        };
        let m0 = 8.0;
        let pooled = cand.deep_cv_mean(m0, true, true);
        let unpooled = cand.deep_cv_mean(m0, true, false);
        // Pooled anchor averages 16 fast worlds (0.40) + 16 deep worlds (0.60) = 0.50,
        // plus shrunk surplus (16/24) * 0.02.
        let expected_pooled = 0.50 + (16.0 / 24.0) * 0.02;
        let expected_unpooled = 0.60 + (16.0 / 24.0) * 0.02;
        assert!((pooled - expected_pooled).abs() < 1e-12);
        assert!((unpooled - expected_unpooled).abs() < 1e-12);
    }

    #[test]
    fn snapshot_strictly_ranks_surviving_deep_active_above_halved_and_fast_only() {
        let reg = CardRegistry::new();
        let net = make_dummy_net_v3();
        let st = advance_to_market(&reg, 2, 707);
        let cfg = SearchV3Config {
            tau_phase: 0.0,
            ..SearchV3Config::default()
        };
        let mut sess = SearchSessionV3::new(&st, &reg, &net, cfg, 707);
        assert!(sess.candidates.len() >= 3);

        sess.phase = SearchV3Phase::Deep;
        sess.deep_worlds_done = 16;

        // Candidate 0: unpromoted Fast-only with artificially high score 0.95.
        sess.candidates[0].deep_active = false;
        sess.candidates[0].fast_v_sum = 16.0 * 0.95;
        sess.candidates[0].fast_worlds = 16;
        sess.candidates[0].deep_search_r1.clear();
        sess.candidates[0].deep_v_after.clear();
        sess.candidates[0].deep_v_dec.clear();

        // Candidate 1: halved-out Stage-1 deep candidate with artificially high score 0.85.
        sess.candidates[1].deep_active = false;
        sess.candidates[1].fast_v_sum = 16.0 * 0.85;
        sess.candidates[1].fast_worlds = 16;
        sess.candidates[1].deep_search_r1 = vec![0.85; 16];
        sess.candidates[1].deep_v_after = vec![0.85; 16];
        sess.candidates[1].deep_v_dec = vec![0.85; 16];

        // Candidate 2: surviving deep_active candidate with lower score 0.55.
        sess.candidates[2].deep_active = true;
        sess.candidates[2].fast_v_sum = 16.0 * 0.55;
        sess.candidates[2].fast_worlds = 16;
        sess.candidates[2].deep_search_r1 = vec![0.55; 16];
        sess.candidates[2].deep_v_after = vec![0.55; 16];
        sess.candidates[2].deep_v_dec = vec![0.55; 16];

        for c in sess.candidates.iter_mut().skip(3) {
            c.deep_active = false;
            c.fast_v_sum = 16.0 * 0.10;
            c.fast_worlds = 16;
            c.deep_search_r1.clear();
            c.deep_v_after.clear();
            c.deep_v_dec.clear();
        }

        let snap = sess.snapshot();
        assert_eq!(
            snap.candidates[0].actions, sess.candidates[2].pv_actions,
            "surviving deep_active candidate must rank #1 over halved and fast-only candidates"
        );
        assert_eq!(
            snap.candidates[1].actions, sess.candidates[1].pv_actions,
            "halved-out deep candidate must rank #2 over unpromoted fast-only candidate"
        );
        assert_eq!(
            snap.candidates[2].actions, sess.candidates[0].pv_actions,
            "unpromoted fast-only candidate must rank below deep-evaluated candidates"
        );
    }

    #[test]
    fn evaluate_round_r_full_turn_updates_pv_actions_to_searched_best_second_action() {
        let reg = CardRegistry::new();
        let net = make_dummy_net_v3();
        let mut st = advance_to_market(&reg, 2, 808);
        let hero = st.active_player as usize;
        st.players[hero].spendable_fame = 20;
        st.players[hero].actions_remaining = 2;

        let cfg = SearchV3Config::fast_only(4);
        let mut sess = SearchSessionV3::new(&st, &reg, &net, cfg, 808);

        // Pick a root_world_invariant non-Pass candidate whose 2nd step has >= 2 legal actions.
        let ci = sess
            .candidates
            .iter()
            .position(|c| c.root_world_invariant && c.root_action != Action::PassMarketTurn)
            .expect("expected a non-Pass root_world_invariant candidate");
        let root_act = sess.candidates[ci].root_action;

        // Run Fast pass so evaluate_round_r_full_turn populates cached_second_top & pv_actions.
        while !sess.is_done() {
            sess.step_unit(&reg, &net);
        }

        let top = sess.candidates[ci]
            .cached_second_top
            .clone()
            .expect("root_world_invariant candidate with 2nd decision must cache top 2nd actions");
        assert!(top.len() >= 2, "expected at least 2 candidate 2nd actions");

        // Verify pv_actions[1] matches the highest-mean searched 2nd action in second_action_v_sum.
        let mut best_k = 0usize;
        let mut best_mean = f64::NEG_INFINITY;
        for k in 0..top.len() {
            let cnt = sess.candidates[ci].second_action_counts[k];
            assert!(cnt > 0);
            let m = sess.candidates[ci].second_action_v_sum[k] / (cnt as f64);
            if m > best_mean {
                best_mean = m;
                best_k = k;
            }
        }
        let mut after_root = sess.sanitized_root;
        after_root.apply_action(&reg, root_act).unwrap();
        let mut rl_after = RlState::new(after_root);
        let _ = rl_after.advance_to_decision_or_terminal(&reg);
        let expected_a2 = decode_canonical_action(
            &rl_after.game,
            &reg,
            rl_after.raccoon_selected_pile,
            top[best_k].0,
        )
        .unwrap();
        assert_eq!(
            sess.candidates[ci].pv_actions.get(1).copied(),
            Some(expected_a2),
            "pv_actions[1] must equal the searched best 2nd action"
        );

        // Now force a synthetic case where the non-argmax 2nd action (k = 1) beats NN argmax (k = 0)
        // by seeding second_action_v_sum strongly in favor of k = 1 and running 1 more world chunk.
        let nn_argmax_a2 = decode_canonical_action(
            &rl_after.game,
            &reg,
            rl_after.raccoon_selected_pile,
            top[0].0,
        )
        .unwrap();
        let alt_a2 = decode_canonical_action(
            &rl_after.game,
            &reg,
            rl_after.raccoon_selected_pile,
            top[1].0,
        )
        .unwrap();
        assert_ne!(nn_argmax_a2, alt_a2);

        sess.candidates[ci].second_action_v_sum[0] = 0.0;
        sess.candidates[ci].second_action_counts[0] = 100;
        sess.candidates[ci].second_action_v_sum[1] = 100.0;
        sess.candidates[ci].second_action_counts[1] = 100;
        sess.candidates[ci].pv_actions = vec![root_act, nn_argmax_a2];
        sess.run_fast_worlds_chunk(&reg, &net, 1);

        assert_eq!(
            sess.candidates[ci].pv_actions.get(1).copied(),
            Some(alt_a2),
            "pv_actions[1] must update to searched best_b when best_b != nn_argmax"
        );
    }


    #[test]
    fn regime_split_routes_early_mid_late_final_and_is_deterministic() {
        let reg = CardRegistry::new();
        let net = make_dummy_net_v3();

        // 1. Round 1 (low p_any_triggers_30): Regime 1 early bounded search, <= 6 cands, tau=0, no Deep Pass.
        let mut st_r1 = advance_to_market(&reg, 2, 1101);
        st_r1.round = 1;
        let cfg_r4 = SearchV3Config::regime_split_r4_w48();
        let mut sess_r1 = SearchSessionV3::new(&st_r1, &reg, &net, cfg_r4, 4242);
        assert_eq!(sess_r1.regime(), SearchRegime::Regime1Early);
        assert!(sess_r1.p_any_triggers_30() < cfg_r4.trigger_p30_thresh);
        assert!(
            sess_r1.candidates.len() <= cfg_r4.regime1_max_cands + 4,
            "Regime 1 caps non-forced nucleus candidates at 6"
        );
        assert_eq!(sess_r1.effective_tau_phase(), 0.0);
        assert!(!sess_r1.allows_deep_session());
        while !sess_r1.is_done() {
            sess_r1.step_unit(&reg, &net);
        }
        assert_eq!(sess_r1.phase(), SearchV3Phase::Fast);
        assert_eq!(sess_r1.deep_worlds_done(), 0);
        let snap1 = sess_r1.snapshot();
        let snap2 = advise_search_v3(&st_r1, &reg, &net, &cfg_r4, 4242);
        assert_eq!(snap1.nn_evals, snap2.nn_evals);
        assert_eq!(snap1.candidates[0].actions, snap2.candidates[0].actions);
        assert_eq!(
            snap1.candidates[0].win_prob.to_bits(),
            snap2.candidates[0].win_prob.to_bits()
        );

        // 2. Round 3 with R3+ preset: 2P -> Regime 2 flat TwoRound W=48; 3P -> Regime 2 Mid-PUCT W=32 s=16.
        let mut st_r3_2p = st_r1;
        st_r3_2p.round = 3;
        let cfg_r3 = SearchV3Config::regime_split_r3_w48();
        let sess_r3_2p = SearchSessionV3::new(&st_r3_2p, &reg, &net, cfg_r3, 4243);
        assert_eq!(sess_r3_2p.regime(), SearchRegime::Regime2MidLate);
        assert!(sess_r3_2p.allows_deep_session());
        assert!(!sess_r3_2p.use_puct_deep());
        assert_eq!(sess_r3_2p.effective_two_round_worlds(), 48);

        let mut st_r4_3p = advance_to_market(&reg, 3, 1102);
        st_r4_3p.round = 4;
        let sess_r4_3p = SearchSessionV3::new(&st_r4_3p, &reg, &net, cfg_r4, 4244);
        assert_eq!(sess_r4_3p.regime(), SearchRegime::Regime2MidLate);
        assert!(sess_r4_3p.allows_deep_session());
        assert!(sess_r4_3p.use_puct_deep());
        assert_eq!(sess_r4_3p.effective_puct_worlds(), 32);
        assert_eq!(sess_r4_3p.effective_puct_sims(), 16);

        let cfg_r4_w64 = SearchV3Config::regime_split_r4_w64();
        let sess_r4_2p_w64 = SearchSessionV3::new(&st_r3_2p, &reg, &net, cfg_r4_w64, 4245);
        assert_eq!(sess_r4_2p_w64.regime(), SearchRegime::Regime1Early);
        let mut st_r4_2p = st_r3_2p;
        st_r4_2p.round = 4;
        let sess_r4_2p = SearchSessionV3::new(&st_r4_2p, &reg, &net, cfg_r4_w64, 4246);
        assert_eq!(sess_r4_2p.regime(), SearchRegime::Regime2MidLate);
        assert_eq!(sess_r4_2p.effective_two_round_worlds(), 64);

        // 3. Early-round escalation when p_any_triggers_30 >= 0.15 (stacked high-Fame deck).
        let mut st_hot = advance_to_market(&reg, 2, 1103);
        st_hot.round = 2;
        st_hot.players[0].deck.clear();
        st_hot.players[0].grid.clear();
        for i in 0..6 {
            st_hot.players[0]
                .deck
                .push_bottom(crate::deck::CardInstance::new(CardId::VULTURE, 500 + i));
        }
        let sess_hot = SearchSessionV3::new(&st_hot, &reg, &net, cfg_r4, 4247);
        assert!(
            sess_hot.p_any_triggers_30() >= cfg_r4.trigger_p30_thresh,
            "stacked high-Fame deck must exceed trigger_p30_thresh, got {}",
            sess_hot.p_any_triggers_30()
        );
        assert_eq!(sess_hot.regime(), SearchRegime::Regime2MidLate);

        // 4. Regime 3 Final Market with opps_yet_to_act > 0 uses W_refill = 32.
        let mut st_final = advance_to_market(&reg, 3, 1104);
        st_final.final_flip_triggered = true;
        for s in 0..3 {
            st_final.players[s].acted_this_market = false;
        }
        let sess_final = SearchSessionV3::new(&st_final, &reg, &net, cfg_r4, 4248);
        assert_eq!(sess_final.regime(), SearchRegime::Regime3FinalMarket);
        assert!(!sess_final.use_puct_deep());
        assert_eq!(sess_final.effective_two_round_worlds(), 32);
    }

    #[test]
    fn regime1_uses_w1_deterministic_shortcut_for_last_actor_without_reveals() {
        let reg = CardRegistry::new();
        let net = make_dummy_net_v3();
        let mut st = advance_to_market(&reg, 2, 1201);
        st.round = 1;
        let hero = st.active_player as usize;
        let opp = 1 - hero;
        st.players[opp].acted_this_market = true;
        st.players[hero].acted_this_market = false;
        // Spendable Fame = 2 (< min market price 3): Hero can only Dismiss or Pass (no market hire/refill).
        st.players[hero].spendable_fame = 2;
        st.players[hero].actions_remaining = 1;

        let cfg = SearchV3Config::regime_split_r4_w48();
        let mut sess_det = SearchSessionV3::new(&st, &reg, &net, cfg, 5001);
        assert_eq!(sess_det.regime(), SearchRegime::Regime1Early);
        assert!(
            sess_det.is_deterministic_no_reveals(),
            "last actor with full market and no affordable hires must trigger W=1 shortcut"
        );
        assert_eq!(sess_det.effective_fast_worlds(), 1);
        while !sess_det.is_done() {
            sess_det.step_unit(&reg, &net);
        }
        assert_eq!(sess_det.fast_worlds_done, 1);
        assert_eq!(sess_det.deep_worlds_done(), 0);

        // Give Hero enough spendable Fame to hire from market -> unseen refill possible -> W = 16.
        st.players[hero].spendable_fame = 20;
        let sess_refill = SearchSessionV3::new(&st, &reg, &net, cfg, 5001);
        assert_eq!(sess_refill.regime(), SearchRegime::Regime1Early);
        assert!(!sess_refill.is_deterministic_no_reveals());
        assert_eq!(sess_refill.effective_fast_worlds(), 16);
    }

    fn make_dummy_net_v4(seed: u64, arch_variant: u32) -> PolicyValueNetV4 {
        PolicyValueNetV4::new_deterministic(seed, arch_variant).expect("valid v4 dummy net")
    }

    fn advance_to_market_season(
        reg: &CardRegistry,
        season: Season,
        num_players: u8,
        seed: u64,
    ) -> GameState {
        let mut st = GameState::new(reg, season, num_players, seed, seed ^ 0x9E37_79B9_7F4A_7C15);
        let mut rl = RlState::new(st);
        let _ = advance_to_decision_or_terminal_for(&mut rl, reg, true);
        st = rl.game;
        if st.phase != Phase::Market {
            // Advance any AfterFlip specials greedily to reach Market.
            for _ in 0..16 {
                if st.phase == Phase::Market {
                    break;
                }
                let legal = st.legal_actions(reg, false);
                if legal.is_empty() {
                    break;
                }
                st.apply_action(reg, legal[0]).unwrap();
                let mut rl2 = RlState::new(st);
                let _ = advance_to_decision_or_terminal_for(&mut rl2, reg, true);
                st = rl2.game;
            }
        }
        st
    }

    #[test]
    fn ftn4_search_legal_and_finite_across_seasons_and_player_counts() {
        let reg = CardRegistry::new();
        let net_std = make_dummy_net_v4(40401, 0);
        let net_mix = make_dummy_net_v4(40402, 1);

        let cfg_fast = SearchV3Config::fast_only(4);

        for (s_idx, season) in [Season::Season1, Season::Season2, Season::Combined]
            .into_iter()
            .enumerate()
        {
            for &np in &[2u8, 3u8, 4u8] {
                let st = advance_to_market_season(&reg, season, np, 8100 + (s_idx as u64) * 10 + np as u64);
                if season == Season::Combined {
                    assert_eq!(st.market_slot_count(), 7);
                } else {
                    assert_eq!(st.market_slot_count(), 5);
                }

                // Test both Standard (arch_variant=0) and F7 K=3 Mixture (arch_variant=1).
                let net = if (s_idx + np as usize) % 2 == 0 {
                    &net_std
                } else {
                    &net_mix
                };
                let advice = advise_search_v3_v4(&st, &reg, net, &cfg_fast, 9001 + np as u64);
                assert!(
                    !advice.candidates.is_empty(),
                    "season={season:?} np={np}: expected non-empty candidates"
                );
                assert!(advice.nn_evals > 0);
                for s in 0..(np as usize) {
                    assert!(
                        advice.v_vec[s].is_finite(),
                        "season={season:?} np={np}: non-finite v_vec[{s}]={}",
                        advice.v_vec[s]
                    );
                }
                for cand in &advice.candidates {
                    assert!(
                        cand.win_prob.is_finite() && (0.0..=1.0).contains(&cand.win_prob),
                        "season={season:?} np={np}: invalid win_prob={}",
                        cand.win_prob
                    );
                    assert!(
                        cand.score.is_finite(),
                        "season={season:?} np={np}: invalid score={}",
                        cand.score
                    );
                    let a0 = cand.actions[0];
                    assert!(
                        st.is_action_legal(&reg, a0).is_ok(),
                        "season={season:?} np={np}: illegal root action {a0:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn ftn4_search_regime_split_2p_two_round_3p_puct_and_final_market() {
        let reg = CardRegistry::new();
        let net = make_dummy_net_v4(40403, 0);

        // Keep world/sim counts small for fast unit test execution while exercising every branch.
        let mut cfg = SearchV3Config::regime_split_r4_w48();
        cfg.fast_worlds = 4;
        cfg.regime1_worlds = 4;
        cfg.regime2_2p_worlds = 4;
        cfg.regime2_mp_puct_worlds = 2;
        cfg.regime2_mp_puct_sims = 4;
        cfg.final_opp_worlds = 4;

        // 1. 2P Combined Round 4 -> Regime 2 Two-Round deep search.
        let mut st_2p = advance_to_market_season(&reg, Season::Combined, 2, 8201);
        st_2p.round = 4;
        let mut sess_2p = SearchSessionV3::new_v4(&st_2p, &reg, &net, cfg, 9101);
        assert_eq!(sess_2p.regime(), SearchRegime::Regime2MidLate);
        assert!(!sess_2p.use_puct_deep());
        while !sess_2p.is_done() {
            sess_2p.step_unit_v4(&reg, &net);
        }
        assert!(sess_2p.deep_worlds_done() > 0);
        let adv_2p = sess_2p.snapshot();
        assert!(!adv_2p.candidates.is_empty());
        assert!(adv_2p.candidates[0].win_prob.is_finite());
        assert!(st_2p.is_action_legal(&reg, adv_2p.candidates[0].actions[0]).is_ok());

        // Determinism check for V4.
        let adv_2p_repeat = advise_search_v3_v4(&st_2p, &reg, &net, &cfg, 9101);
        assert_eq!(adv_2p.nn_evals, adv_2p_repeat.nn_evals);
        assert_eq!(adv_2p.candidates[0].actions, adv_2p_repeat.candidates[0].actions);
        assert_eq!(
            adv_2p.candidates[0].win_prob.to_bits(),
            adv_2p_repeat.candidates[0].win_prob.to_bits()
        );

        // 2. 3P Combined Round 4 -> Regime 2 PUCT deep search (PuctEnsembleV4).
        let mut st_3p = advance_to_market_season(&reg, Season::Combined, 3, 8202);
        st_3p.round = 4;
        let mut sess_3p = SearchSessionV3::new_v4(&st_3p, &reg, &net, cfg, 9102);
        assert_eq!(sess_3p.regime(), SearchRegime::Regime2MidLate);
        assert!(sess_3p.use_puct_deep());
        while !sess_3p.is_done() {
            sess_3p.step_unit_v4(&reg, &net);
        }
        assert!(sess_3p.puct_ensemble_v4.is_some());
        assert!(sess_3p.puct_ensemble.is_none());
        let adv_3p = sess_3p.snapshot();
        assert!(!adv_3p.candidates.is_empty());
        assert!(adv_3p.candidates[0].win_prob.is_finite());
        assert!(st_3p.is_action_legal(&reg, adv_3p.candidates[0].actions[0]).is_ok());

        // 2b. 3P Combined Round 4 with regime2_mp_use_puct = false -> Regime 2 Two-Round deep search.
        let mut cfg_2r = SearchV3Config::regime_split_r4_2r_w64();
        cfg_2r.fast_worlds = 2;
        cfg_2r.regime1_worlds = 2;
        cfg_2r.regime2_2p_worlds = 4;
        cfg_2r.max_deep_worlds = 4;
        let mut sess_3p_2r = SearchSessionV3::new_v4(&st_3p, &reg, &net, cfg_2r, 9104);
        assert_eq!(sess_3p_2r.regime(), SearchRegime::Regime2MidLate);
        assert!(!sess_3p_2r.use_puct_deep());
        while !sess_3p_2r.is_done() {
            sess_3p_2r.step_unit_v4(&reg, &net);
        }
        assert!(sess_3p_2r.puct_ensemble_v4.is_none());
        assert!(sess_3p_2r.deep_worlds_done() > 0);
        let adv_3p_2r = sess_3p_2r.snapshot();
        assert!(!adv_3p_2r.candidates.is_empty());
        assert!(adv_3p_2r.candidates[0].win_prob.is_finite());
        assert!(st_3p.is_action_legal(&reg, adv_3p_2r.candidates[0].actions[0]).is_ok());

        // 3. 4P Combined Final Market (0 opps yet to act -> FinalMarketExactPmf).
        let mut st_4p_final = advance_to_market_season(&reg, Season::Combined, 4, 8203);
        st_4p_final.final_flip_triggered = true;
        let hero = st_4p_final.active_player as usize;
        for s in 0..4 {
            st_4p_final.players[s].acted_this_market = s != hero;
        }
        let adv_final = advise_search_v3_v4(&st_4p_final, &reg, &net, &cfg, 9103);
        assert_eq!(adv_final.mode, SearchMode::FinalMarketExactPmf);
        assert!(!adv_final.candidates.is_empty());
        assert!(adv_final.candidates[0].win_prob.is_finite());
        assert!(st_4p_final.is_action_legal(&reg, adv_final.candidates[0].actions[0]).is_ok());

        // 4. SearchV3BotV4 trait wrapper returns a valid legal action.
        let mut bot = SearchV3BotV4::new(Arc::new(net), cfg, "v3-v4-test");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(77);
        let chosen = bot.choose_action(&st_2p, &reg, &mut rng);
        assert!(st_2p.is_action_legal(&reg, chosen).is_ok());
    }

    #[test]
    fn ftn4_search_hybrid_preset_routes_2p_4p_two_round_and_3p_puct() {
        let reg = CardRegistry::new();
        let net = make_dummy_net_v4(40409, 0);

        for base_cfg in [
            SearchV3Config::regime_split_r4_hybrid(),
            SearchV3Config::regime_split_r4_hybrid_max(),
        ] {
            let mut cfg = base_cfg;
            let expect_4p_puct = base_cfg.regime2_4p_use_puct;
            if expect_4p_puct {
                assert_eq!(base_cfg.regime2_4p_puct_worlds, 48);
                assert_eq!(base_cfg.regime2_4p_puct_sims, 16);
                cfg.regime2_4p_puct_worlds = 2;
                cfg.regime2_4p_puct_sims = 4;
            }
            cfg.fast_worlds = 2;
            cfg.regime1_worlds = 2;
            cfg.regime2_2p_worlds = 4;
            cfg.max_deep_worlds = 4;
            cfg.regime2_mp_puct_worlds = 2;
            cfg.regime2_mp_puct_sims = 4;
            cfg.final_opp_worlds = 4;

            let mut st_2p = advance_to_market_season(&reg, Season::Combined, 2, 8301);
            st_2p.round = 4;
            let s2 = SearchSessionV3::new_v4(&st_2p, &reg, &net, cfg, 9201);
            assert_eq!(s2.regime(), SearchRegime::Regime2MidLate);
            assert!(!s2.use_puct_deep());

            let mut st_3p = advance_to_market_season(&reg, Season::Combined, 3, 8302);
            st_3p.round = 4;
            let s3 = SearchSessionV3::new_v4(&st_3p, &reg, &net, cfg, 9202);
            assert_eq!(s3.regime(), SearchRegime::Regime2MidLate);
            assert!(s3.use_puct_deep());

            let mut st_4p = advance_to_market_season(&reg, Season::Combined, 4, 8303);
            st_4p.round = 4;
            let mut s4 = SearchSessionV3::new_v4(&st_4p, &reg, &net, cfg, 9203);
            assert_eq!(s4.regime(), SearchRegime::Regime2MidLate);
            assert_eq!(s4.use_puct_deep(), expect_4p_puct);
            while !s4.is_done() {
                s4.step_unit_v4(&reg, &net);
            }
            assert_eq!(s4.puct_ensemble_v4.is_some(), expect_4p_puct);
            assert!(s4.deep_worlds_done() > 0);
            let adv_4p = s4.snapshot();
            assert!(st_4p.is_action_legal(&reg, adv_4p.candidates[0].actions[0]).is_ok());
        }
    }

    #[test]
    fn ftn4_search_puct_all_and_dismiss_protection() {
        let reg = CardRegistry::new();
        let net = make_dummy_net_v4(40411, 1);

        // 1. Verify regime_split_r4_puct_all and regime_split_r4_teacher_max route 2P/3P/4P to PUCT.
        for base_cfg in [
            SearchV3Config::regime_split_r4_puct_all(),
            SearchV3Config::regime_split_r4_teacher_max(),
        ] {
            let mut cfg = base_cfg;
            cfg.fast_worlds = 2;
            cfg.regime1_worlds = 2;
            cfg.regime2_2p_puct_worlds = 2;
            cfg.regime2_2p_puct_sims = 4;
            cfg.regime2_mp_puct_worlds = 2;
            cfg.regime2_mp_puct_sims = 4;
            cfg.regime2_4p_puct_worlds = 2;
            cfg.regime2_4p_puct_sims = 4;
            cfg.final_opp_worlds = 2;

            for (np, seed) in [(2u8, 8401u64), (3u8, 8402u64), (4u8, 8403u64)] {
                let mut st = advance_to_market_season(&reg, Season::Combined, np, seed);
                st.round = 4;
                let mut sess = SearchSessionV3::new_v4(&st, &reg, &net, cfg, seed + 100);
                assert_eq!(sess.regime(), SearchRegime::Regime2MidLate);
                assert!(sess.use_puct_deep());
                while !sess.is_done() {
                    sess.step_unit_v4(&reg, &net);
                }
                assert!(sess.puct_ensemble_v4.is_some());
                let adv = sess.snapshot();
                assert!(st.is_action_legal(&reg, adv.candidates[0].actions[0]).is_ok());
            }
        }

        // 2. Verify top-1 legal Dismiss survives select_top_b_actions_v4 even when 5 hires dominate probs.
        let mut st = advance_to_market_season(&reg, Season::Combined, 2, 8409);
        let hero = st.active_player as usize;
        st.players[hero].spendable_fame = 30;
        let rl = RlState::new(st);
        let mut mask = [false; NUM_ACTIONS_V4];
        fill_legal_action_mask_v4(&rl.game, None, &reg, &mut mask);
        let mut probs = [0.0f32; NUM_ACTIONS_V4];
        for slot in 0..7 {
            if mask[ACT_MARKET_START_V4 + slot] {
                probs[ACT_MARKET_START_V4 + slot] = 0.19 - (slot as f32) * 0.01;
            }
        }
        let mut best_dismiss_aid = None;
        for aid in ACT_GRID_TARGET_START_V4..(ACT_GRID_TARGET_START_V4 + NUM_CARDS) {
            if mask[aid] {
                if best_dismiss_aid.is_none() {
                    probs[aid] = 0.002;
                    best_dismiss_aid = Some(aid);
                } else {
                    probs[aid] = 0.0005;
                }
            }
        }
        let best_dismiss_aid = best_dismiss_aid.expect("expected at least one legal dismiss");
        let chosen = select_top_b_actions_v4(&rl, &probs, &mask);
        assert!(
            chosen.iter().any(|&(a, _)| a == best_dismiss_aid),
            "top-1 legal Dismiss must be protected in select_top_b_actions_v4"
        );
    }

    #[test]
    fn ftn4_search_combined_slot6_and_raccoon_two_step() {
        let reg = CardRegistry::new();
        let net = make_dummy_net_v4(40404, 1);
        let cfg = SearchV3Config::fast_only(4);

        // 1. Combined 7-slot market where slot 6 is populated and affordable.
        let mut st = advance_to_market_season(&reg, Season::Combined, 2, 8301);
        assert_eq!(st.market_slot_count(), 7);
        let hero = st.active_player as usize;
        st.players[hero].spendable_fame = 25;
        assert!(st.market[6].is_some());
        assert!(st.is_action_legal(&reg, Action::HireMarketSlot(6)).is_ok());
        let adv_slot6 = advise_search_v3_v4(&st, &reg, &net, &cfg, 9201);
        assert!(!adv_slot6.candidates.is_empty());
        for cand in &adv_slot6.candidates {
            assert!(cand.win_prob.is_finite());
            assert!(st.is_action_legal(&reg, cand.actions[0]).is_ok());
        }

        // 2. Raccoon 2-step subphase with multiple dismissed piles.
        let mut st_rac = advance_to_market_season(&reg, Season::Combined, 3, 8302);
        let h = st_rac.active_player;
        for s in 0..3 {
            st_rac.players[s]
                .dismissed
                .push(crate::deck::CardInstance::new(CardId::CAT, 900 + s as u16));
        }
        st_rac.phase = Phase::Market;
        st_rac.subphase = SubPhase::RaccoonHire { seat: h };
        let adv_rac = advise_search_v3_v4(&st_rac, &reg, &net, &cfg, 9202);
        assert!(!adv_rac.candidates.is_empty());
        for cand in &adv_rac.candidates {
            assert!(cand.win_prob.is_finite());
            assert!(st_rac.is_action_legal(&reg, cand.actions[0]).is_ok());
        }
    }

    #[test]
    fn alligator_covered_dismiss_pruned_and_duplicate_market_canonicalized_v3() {
        let reg = CardRegistry::new();
        let mut st = advance_to_market_season(&reg, Season::Combined, 2, 8401);
        let hero = st.active_player as usize;
        st.players[hero].spendable_fame = 24;
        st.players[hero].actions_remaining = 2;
        st.players[hero].grid.clear();
        // Top row: TURKEY (slot 0), ALLIGATOR (slot 1), DRAGONFLY (slot 2 -> auto-dismissed!)
        // Bottom row: DONKEY (slot 3 -> auto-dismissed!), ELEPHANT (slot 4), DRAGONFLY (slot 5 -> NOT auto-dismissed)
        let s0 = crate::grid::bga_slot_to_idx(0).unwrap();
        let s1 = crate::grid::bga_slot_to_idx(1).unwrap();
        let s2 = crate::grid::bga_slot_to_idx(2).unwrap();
        let s3 = crate::grid::bga_slot_to_idx(3).unwrap();
        let s4 = crate::grid::bga_slot_to_idx(4).unwrap();
        let s5 = crate::grid::bga_slot_to_idx(5).unwrap();
        let _ = st.players[hero].grid.stacks[s0]
            .push(crate::grid::GridCard::new(CardId::TURKEY, 501));
        let _ = st.players[hero].grid.stacks[s1]
            .push(crate::grid::GridCard::new(CardId::ALLIGATOR, 502));
        let _ = st.players[hero].grid.stacks[s2]
            .push(crate::grid::GridCard::new(CardId::DRAGONFLY, 503));
        let _ = st.players[hero].grid.stacks[s3]
            .push(crate::grid::GridCard::new(CardId::DONKEY, 504));
        let _ = st.players[hero].grid.stacks[s4]
            .push(crate::grid::GridCard::new(CardId::ELEPHANT, 505));
        let _ = st.players[hero].grid.stacks[s5]
            .push(crate::grid::GridCard::new(CardId::DRAGONFLY, 506));
        // Duplicate DOG in market slots 0 (3F) and 2 (4F)
        st.market[0] = Some(crate::deck::CardInstance::new(CardId::DOG, 601));
        st.market[1] = Some(crate::deck::CardInstance::new(CardId::SHEEP, 602));
        st.market[2] = Some(crate::deck::CardInstance::new(CardId::DOG, 603));

        let dedup = deduplicated_legal_actions(&st, &reg);
        // Must NOT recommend paying 5F to dismiss Alligator-covered DRAGONFLY (s2) or lower-row DONKEY (s3).
        assert!(!dedup.contains(&Action::DismissGridCard { slot_idx: s2, depth: 0 }));
        assert!(!dedup.contains(&Action::DismissGridCard { slot_idx: s3, depth: 0 }));
        // Must KEEP non-covered DRAGONFLY (s5) so player can dismiss both copies.
        assert!(dedup.contains(&Action::DismissGridCard { slot_idx: s5, depth: 0 }));
        // Must keep cheapest DOG (slot 0) and drop duplicate pricier DOG (slot 2).
        assert!(dedup.contains(&Action::HireMarketSlot(0)));
        assert!(!dedup.contains(&Action::HireMarketSlot(2)));

        // If s2 has a 2-card stack, Alligator only dismisses 1, so manual dismiss must remain legal.
        let _ = st.players[hero].grid.stacks[s2]
            .push(crate::grid::GridCard::new(CardId::BEE, 507));
        assert!(!st.is_guaranteed_free_after_market_dismiss(&reg, hero, s2, 0));
        assert!(!st.is_guaranteed_free_after_market_dismiss(&reg, hero, s2, 1));
    }

    #[test]
    fn final_market_horse_is_multi_world_and_not_marked_exact() {
        let reg = CardRegistry::new();
        let net = make_dummy_net_v4(50505, 1);
        let cfg = SearchV3Config::fast_only(8);

        let mut st = advance_to_market_season(&reg, Season::Combined, 2, 8501);
        st.final_flip_triggered = true;
        let hero = st.active_player as usize;
        for s in 0..2 {
            st.players[s].acted_this_market = s != hero;
        }
        st.players[hero].spendable_fame = 25;
        st.players[hero].actions_remaining = 2;
        st.market[2] = Some(crate::deck::CardInstance::new(CardId::HORSE, 701));

        let mut sess = SearchSessionV3::new_v4(&st, &reg, &net, cfg, 9501);
        while !sess.is_done() {
            sess.step_unit_v4(&reg, &net);
        }
        let horse_cand = sess
            .candidates
            .iter()
            .find(|c| c.root_action == Action::HireMarketSlot(2));
        if let Some(hc) = horse_cand {
            assert!(
                !hc.final_is_exact,
                "Hire HORSE in Final Market must not be marked exact because market refill is hidden"
            );
        }
    }

    #[test]
    fn non_final_full_turn_uses_pooled_non_clairvoyant_second_action() {
        let reg = CardRegistry::new();
        let net = make_dummy_net_v4(60606, 1);
        let cfg = SearchV3Config::fast_only(16);

        let mut st = advance_to_market_season(&reg, Season::Season1, 2, 8601);
        let hero = st.active_player as usize;
        st.round = 2;
        st.players[hero].spendable_fame = 10;
        st.players[hero].actions_remaining = 2;
        st.market[2] = Some(crate::deck::CardInstance::new(CardId::HORSE, 801));

        let mut sess = SearchSessionV3::new_v4(&st, &reg, &net, cfg, 9601);
        while !sess.is_done() {
            sess.step_unit_v4(&reg, &net);
        }

        let mut checked = 0usize;
        for c in &sess.candidates {
            if c.root_world_invariant && !c.second_action_counts.is_empty() && c.fast_worlds > 0 {
                let pooled_max = c
                    .second_action_v_sum
                    .iter()
                    .zip(c.second_action_counts.iter())
                    .filter(|&(_, &cnt)| cnt == c.fast_worlds)
                    .map(|(&s, &cnt)| s / (cnt as f64))
                    .fold(f64::NEG_INFINITY, f64::max);
                if pooled_max.is_finite() {
                    assert!(
                        (c.fast_mean() - pooled_max).abs() < 1e-9,
                        "root_world_invariant candidate {:?} has clairvoyance inflation: fast_mean={} vs pooled_max={}",
                        c.root_action,
                        c.fast_mean(),
                        pooled_max
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 0, "expected at least one 2-action root_world_invariant candidate");
    }
}
