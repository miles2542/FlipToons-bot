use crate::card::{AfterMarketKind, CardId, CardRegistry, Season};
use crate::deck::{DeckBuf, DismissedPile};
use crate::flip::{execute_player_flip, score_player_grid, ScoreContext};
use crate::grid::{is_lower_row, PlayerGrid, MAIN_SLOT_START, NUM_GRID_SLOTS};
use crate::rng::{splitmix64, Xoshiro256PlusPlus};
use crate::state::{
    Action, GameState, IllegalActionReason, Phase, SubPhase, CRITICS_CHOICE_BONUS, MARKET_PRICES,
    MARKET_SLOTS, MAX_PLAYERS, MIN_DECK_SIZE_FOR_MANUAL_DISMISS,
};

pub const NUM_ACTIONS: usize = 85;
pub const CARD_BINS: usize = 30;

pub const ACT_MARKET_START: usize = 0;
pub const ACT_GRID_TARGET_START: usize = 5;
pub const ACT_RACCOON_CARD_START: usize = 35;
pub const ACT_PIG_START: usize = 65;
pub const ACT_PIG_TOON_DECK: usize = 73;
pub const ACT_RACCOON_PILE_START: usize = 74;
pub const ACT_HORSE_KEEP: usize = 82;
pub const ACT_HORSE_DISCARD: usize = 83;
pub const ACT_PASS: usize = 84;

pub const NUM_RL_SUBPHASES: usize = 10;
pub const AFTER_FLIP_MOMENTS_DIM: usize = 4;
pub const AFTER_FLIP_K: u32 = 32;

/// Per-seat feature dimension:
/// 8 scalars + 30 owned_hist + 30 owned_prop + 30 undrawn_hist + 2 deck_scalars
/// + 30 dismissed_hist + 1 dismissed_count + 30 dismissable_face_up_hist = 161.
pub const F_SEAT: usize = 8 + CARD_BINS * 3 + 2 + CARD_BINS + 1 + CARD_BINS;

/// Per-market-slot features:
/// 7 scalars (present, price/15, active_can_afford, next_opp_can_afford,
/// num_yet_to_act_can_afford/N, rank/25, base_fame/10) + 30 card one-hot = 37.
pub const MARKET_SLOT_FEATURES: usize = 7 + CARD_BINS;

/// Global feature dimension:
/// 5 * 37 market + (30 unseen_hist + 30 unseen_prop + 1 unseen_count)
/// + (5 scalars + 10 subphase one-hot + 5 horse_slot one-hot + 8 raccoon_pile one-hot) = 274.
pub const F_GLOBAL: usize =
    MARKET_SLOTS * MARKET_SLOT_FEATURES + (CARD_BINS * 2 + 1) + (5 + NUM_RL_SUBPHASES + MARKET_SLOTS + MAX_PLAYERS);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum RlSubphase {
    MarketAction = 0,
    CrowHire = 1,
    PantherDismiss = 2,
    RaccoonPile = 3,
    RaccoonCard = 4,
    ButterflyDismiss = 5,
    SkunkDismiss = 6,
    HorseMarketCycle = 7,
    PigPlacement = 8,
    AlligatorDismiss = 9,
}

impl RlSubphase {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::MarketAction),
            1 => Some(Self::CrowHire),
            2 => Some(Self::PantherDismiss),
            3 => Some(Self::RaccoonPile),
            4 => Some(Self::RaccoonCard),
            5 => Some(Self::ButterflyDismiss),
            6 => Some(Self::SkunkDismiss),
            7 => Some(Self::HorseMarketCycle),
            8 => Some(Self::PigPlacement),
            9 => Some(Self::AlligatorDismiss),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RlState {
    pub game: GameState,
    pub raccoon_selected_pile: Option<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepMeta {
    pub done: bool,
    pub same_turn_next: bool,
    pub hidden_reveal_occurred: bool,
    pub flip_occurred: bool,
    pub last_flip_fame: [i16; MAX_PLAYERS],
}

impl RlState {
    pub fn new(game: GameState) -> Self {
        Self {
            game,
            raccoon_selected_pile: None,
        }
    }

    #[inline]
    pub fn is_terminal(&self) -> bool {
        matches!(self.game.phase, Phase::FinalFlip | Phase::GameOver)
    }

    /// Returns the effective selected Raccoon pile (explicit or auto-selected when only 1 pile is non-empty).
    #[inline]
    pub fn effective_raccoon_pile(&self) -> Option<u8> {
        effective_raccoon_pile(&self.game, self.raccoon_selected_pile)
    }

    #[inline]
    pub fn rl_subphase(&self) -> RlSubphase {
        rl_subphase_of(&self.game, self.raccoon_selected_pile)
    }

    #[inline]
    pub fn fill_action_mask(&self, registry: &CardRegistry, mask: &mut [bool; NUM_ACTIONS]) {
        fill_action_mask_with_raccoon(&self.game, registry, self.raccoon_selected_pile, mask);
    }

    #[inline]
    pub fn encode_observation(
        &self,
        registry: &CardRegistry,
        x_seat: &mut [[f32; F_SEAT]; MAX_PLAYERS],
        x_global: &mut [f32; F_GLOBAL],
        seat_mask: &mut [bool; MAX_PLAYERS],
    ) {
        encode_observation_with_raccoon(
            &self.game,
            registry,
            self.raccoon_selected_pile,
            x_seat,
            x_global,
            seat_mask,
        );
    }

    /// Advances automatic phases and auto-skips forced 1-action states until either
    /// a multi-action decision or terminal (`Phase::FinalFlip | Phase::GameOver`) is reached.
    pub fn advance_to_decision_or_terminal(&mut self, registry: &CardRegistry) -> StepMeta {
        let prev_round = self.game.round;
        let prev_phase = self.game.phase;
        let prev_active = self.game.active_player;
        let mut hidden_reveal = false;
        let mut flip_occurred = false;
        let mut last_flip_fame = [0i16; MAX_PLAYERS];
        let mut turn_finished = false;

        loop {
            let (flipped, fames) = advance_phases_until_decision_or_final_flip(&mut self.game, registry);
            if flipped {
                flip_occurred = true;
                last_flip_fame = fames;
                turn_finished = true;
            }
            if self.is_terminal() {
                self.raccoon_selected_pile = None;
                return StepMeta {
                    done: true,
                    same_turn_next: false,
                    hidden_reveal_occurred: hidden_reveal,
                    flip_occurred,
                    last_flip_fame,
                };
            }
            if !matches!(self.game.subphase, SubPhase::RaccoonHire { .. }) {
                self.raccoon_selected_pile = None;
            }

            let mut mask = [false; NUM_ACTIONS];
            self.fill_action_mask(registry, &mut mask);
            let mut count = 0usize;
            let mut sole_action = 0usize;
            for (i, &legal) in mask.iter().enumerate() {
                if legal {
                    count += 1;
                    sole_action = i;
                }
            }
            if count == 1 {
                let (rev, ended_turn) = self.apply_single_canonical_action(registry, sole_action)
                    .expect("sole legal canonical action must succeed");
                if rev {
                    hidden_reveal = true;
                }
                if ended_turn {
                    turn_finished = true;
                }
                continue;
            }

            let same_turn_next = !turn_finished
                && self.game.round == prev_round
                && self.game.phase == prev_phase
                && self.game.active_player == prev_active;
            return StepMeta {
                done: false,
                same_turn_next,
                hidden_reveal_occurred: hidden_reveal,
                flip_occurred,
                last_flip_fame,
            };
        }
    }

    /// Applies one canonical action (0..85), then advances to the next non-trivial decision or terminal state.
    pub fn step_until_decision_or_terminal(
        &mut self,
        registry: &CardRegistry,
        action_id: usize,
    ) -> Result<StepMeta, IllegalActionReason> {
        self.step_with_afterstate(registry, action_id)
            .map(|(meta, _)| meta)
    }

    /// Applies one canonical action (0..85), advancing to the next decision or terminal state
    /// while also capturing the pre-Flip Afterstate (`s_after`) right after Cleanup completes
    /// (whenever a Market round ended and triggered a regular Flip or Final Flip).
    pub fn step_with_afterstate(
        &mut self,
        registry: &CardRegistry,
        action_id: usize,
    ) -> Result<(StepMeta, Option<GameState>), IllegalActionReason> {
        if self.is_terminal() || action_id >= NUM_ACTIONS {
            return Err(IllegalActionReason::WrongPhase);
        }
        let prev_round = self.game.round;
        let prev_phase = self.game.phase;
        let prev_active = self.game.active_player;

        let (mut hidden_reveal, mut turn_finished) =
            self.apply_single_canonical_action(registry, action_id)?;
        let mut flip_occurred = false;
        let mut last_flip_fame = [0i16; MAX_PLAYERS];
        let mut captured_afterstate: Option<GameState> = None;

        loop {
            let (flipped, fames, after) =
                advance_phases_capturing_afterstate(&mut self.game, registry);
            if after.is_some() {
                captured_afterstate = after;
            }
            if flipped {
                flip_occurred = true;
                last_flip_fame = fames;
                turn_finished = true;
            }
            if self.is_terminal() {
                self.raccoon_selected_pile = None;
                return Ok((
                    StepMeta {
                        done: true,
                        same_turn_next: false,
                        hidden_reveal_occurred: hidden_reveal,
                        flip_occurred,
                        last_flip_fame,
                    },
                    captured_afterstate,
                ));
            }
            if !matches!(self.game.subphase, SubPhase::RaccoonHire { .. }) {
                self.raccoon_selected_pile = None;
            }

            let mut mask = [false; NUM_ACTIONS];
            self.fill_action_mask(registry, &mut mask);
            let mut count = 0usize;
            let mut sole_action = 0usize;
            for (i, &legal) in mask.iter().enumerate() {
                if legal {
                    count += 1;
                    sole_action = i;
                }
            }
            if count == 1 {
                let (rev, ended_turn) = self.apply_single_canonical_action(registry, sole_action)?;
                if rev {
                    hidden_reveal = true;
                }
                if ended_turn {
                    turn_finished = true;
                }
                continue;
            }

            let same_turn_next = !turn_finished
                && self.game.round == prev_round
                && self.game.phase == prev_phase
                && self.game.active_player == prev_active;
            return Ok((
                StepMeta {
                    done: false,
                    same_turn_next,
                    hidden_reveal_occurred: hidden_reveal,
                    flip_occurred,
                    last_flip_fame,
                },
                captured_afterstate,
            ));
        }
    }

    pub(crate) fn apply_single_canonical_action(
        &mut self,
        registry: &CardRegistry,
        action_id: usize,
    ) -> Result<(bool, bool), IllegalActionReason> {
        if let SubPhase::RaccoonHire { .. } = self.game.subphase {
            if (ACT_RACCOON_PILE_START..ACT_HORSE_KEEP).contains(&action_id) {
                let rel_seat = action_id - ACT_RACCOON_PILE_START;
                let n = self.game.num_players as usize;
                if rel_seat >= n || self.effective_raccoon_pile().is_some() {
                    return Err(IllegalActionReason::InvalidTarget);
                }
                let abs_seat = ((self.game.active_player as usize) + rel_seat) % n;
                if self.game.players[abs_seat].dismissed.is_empty() {
                    return Err(IllegalActionReason::InvalidTarget);
                }
                self.raccoon_selected_pile = Some(abs_seat as u8);
                return Ok((false, false));
            }
        }

        let engine_action = decode_canonical_action(
            &self.game,
            registry,
            self.raccoon_selected_pile,
            action_id,
        )?;
        let prev_toon_len = self.game.toon_deck.len();
        let is_pig_toon = matches!(engine_action, Action::PigPlaceInDeck(None));
        let is_crow_hire = matches!(engine_action, Action::CrowChoose(Some(_)));
        let is_horse_last = matches!(
            self.game.subphase,
            SubPhase::HorseMarketCycle { market_slot, .. } if (market_slot as usize) + 1 >= self.game.market_slot_count()
        );
        let is_pass_turn = matches!(engine_action, Action::PassMarketTurn);

        self.game.apply_action(registry, engine_action)?;
        // Step-1 pile selection returns early above; any engine action completes the current RaccoonHire.
        self.raccoon_selected_pile = None;

        let toon_drew = self.game.toon_deck.len() < prev_toon_len;
        let hidden_reveal = is_pig_toon || ((is_crow_hire || is_horse_last) && toon_drew);
        Ok((hidden_reveal, is_pass_turn))
    }
}

/// Advances non-decision phases like `GameState::advance_until_decision`, but stops at
/// `Phase::FinalFlip` (before executing the stochastic Final Flip) so Rao-Blackwellized
/// terminal evaluation sees the untouched post-cleanup state.
pub fn advance_phases_until_decision_or_final_flip(
    state: &mut GameState,
    registry: &CardRegistry,
) -> (bool, [i16; MAX_PLAYERS]) {
    let (flipped, fames, _) = advance_phases_capturing_afterstate(state, registry);
    (flipped, fames)
}

/// Like `advance_phases_until_decision_or_final_flip`, but also snapshots `s_after`
/// immediately after `resolve_cleanup` (right before the regular Flip or Final Flip executes).
pub fn advance_phases_capturing_afterstate(
    state: &mut GameState,
    registry: &CardRegistry,
) -> (bool, [i16; MAX_PLAYERS], Option<GameState>) {
    let mut flip_occurred = false;
    let mut last_flip_fame = [0i16; MAX_PLAYERS];
    let mut afterstate: Option<GameState> = None;
    loop {
        match state.phase {
            Phase::Flip => {
                state.run_flip_phase(registry);
            }
            Phase::CheckFame => {
                state.resolve_check_fame(registry);
                if !state.is_final_flip {
                    flip_occurred = true;
                    for s in 0..state.num_players as usize {
                        last_flip_fame[s] = state.players[s].fame;
                    }
                }
            }
            Phase::AfterMarket => {
                state.resolve_after_market(registry);
            }
            Phase::Cleanup => {
                state.resolve_cleanup(registry);
                afterstate = Some(*state);
            }
            Phase::AfterFlip | Phase::Market => {
                if state.subphase != SubPhase::None {
                    return (flip_occurred, last_flip_fame, afterstate);
                }
                if state.phase == Phase::AfterFlip {
                    state.phase = Phase::Market;
                    state.subphase = SubPhase::MarketAction;
                } else {
                    state.phase = Phase::AfterMarket;
                }
            }
            Phase::FinalFlip | Phase::GameOver => {
                return (flip_occurred, last_flip_fame, afterstate);
            }
        }
    }
}

/// Convenience free function matching spec signature: applies canonical action and advances
/// to next non-trivial decision or terminal state.
pub fn step_until_decision_or_terminal(
    rl_state: &mut RlState,
    registry: &CardRegistry,
    action_id: usize,
) -> Result<StepMeta, IllegalActionReason> {
    rl_state.step_until_decision_or_terminal(registry, action_id)
}

#[inline]
pub const fn local_card_idx(season: Season, card: CardId) -> usize {
    match season {
        Season::Season1 => (card.0 as usize) % CARD_BINS,
        Season::Season2 => {
            if card.0 >= 30 {
                (card.0 as usize) - 30
            } else {
                (card.0 as usize) % CARD_BINS
            }
        }
        Season::Combined => (card.0 as usize) % CARD_BINS,
    }
}

#[inline]
fn count_non_empty_dismissed_piles(state: &GameState) -> (usize, u8) {
    let mut count = 0usize;
    let mut sole = 0u8;
    for s in 0..state.num_players as usize {
        if !state.players[s].dismissed.is_empty() {
            count += 1;
            sole = s as u8;
        }
    }
    (count, sole)
}

#[inline]
pub fn effective_raccoon_pile(state: &GameState, selected_pile: Option<u8>) -> Option<u8> {
    if !matches!(state.subphase, SubPhase::RaccoonHire { .. }) {
        return None;
    }
    if let Some(owner) = selected_pile {
        if (owner as usize) < state.num_players as usize
            && !state.players[owner as usize].dismissed.is_empty()
        {
            return Some(owner);
        }
    }
    let (count, sole) = count_non_empty_dismissed_piles(state);
    if count == 1 {
        Some(sole)
    } else {
        None
    }
}

#[inline]
pub fn rl_subphase_of(state: &GameState, raccoon_selected_pile: Option<u8>) -> RlSubphase {
    match state.subphase {
        SubPhase::None | SubPhase::MarketAction => RlSubphase::MarketAction,
        SubPhase::CrowHire { .. } => RlSubphase::CrowHire,
        SubPhase::PantherDismiss { .. } => RlSubphase::PantherDismiss,
        SubPhase::RaccoonHire { .. } => {
            if effective_raccoon_pile(state, raccoon_selected_pile).is_some() {
                RlSubphase::RaccoonCard
            } else {
                RlSubphase::RaccoonPile
            }
        }
        SubPhase::ButterflyDismiss { .. } => RlSubphase::ButterflyDismiss,
        SubPhase::SkunkDismiss { .. } => RlSubphase::SkunkDismiss,
        SubPhase::HorseMarketCycle { .. } => RlSubphase::HorseMarketCycle,
        SubPhase::PigPlacement { .. } => RlSubphase::PigPlacement,
        SubPhase::AlligatorDismiss { .. } => RlSubphase::AlligatorDismiss,
    }
}

/// Auto-dismiss priority for deterministic grid target resolution:
/// 0 = card will NOT auto-dismiss in AfterMarket (prefer dismissing manually),
/// 1 = card WILL auto-dismiss in AfterMarket (dismiss last).
#[inline]
fn auto_dismiss_priority(registry: &CardRegistry, card: CardId, slot_idx: usize) -> u8 {
    match registry.get(card).after_market {
        AfterMarketKind::DismissSelfIfLowerRow => {
            if is_lower_row(slot_idx) { 1 } else { 0 }
        }
        AfterMarketKind::DismissSelfIfFirstOrLastSlot => {
            if slot_idx == MAIN_SLOT_START || slot_idx == NUM_GRID_SLOTS - 1 { 1 } else { 0 }
        }
        _ => 0,
    }
}

/// Deterministic minimum-cost legal copy resolver for `5..35` grid target actions.
pub fn resolve_grid_target(
    state: &GameState,
    registry: &CardRegistry,
    local_cid: usize,
) -> Option<(usize, usize)> {
    if local_cid >= CARD_BINS {
        return None;
    }
    match state.subphase {
        SubPhase::MarketAction => {
            if state.phase != Phase::Market {
                return None;
            }
            let p = &state.players[state.active_player as usize];
            if p.actions_remaining == 0 || p.total_owned_cards() < MIN_DECK_SIZE_FOR_MANUAL_DISMISS {
                return None;
            }
            let mut best: Option<(i16, u8, usize, usize)> = None;
            for slot_idx in 0..NUM_GRID_SLOTS {
                for (depth, gc) in p.grid.stacks[slot_idx].as_slice().iter().enumerate() {
                    if gc.face_down || local_card_idx(state.season, gc.card) != local_cid {
                        continue;
                    }
                    if let Some(cost) = p.grid.dismiss_cost(registry, slot_idx, depth) {
                        if p.spendable_fame >= cost {
                            let prio = auto_dismiss_priority(registry, gc.card, slot_idx);
                            let cand = (cost, prio, slot_idx, depth);
                            if best.map_or(true, |b| cand < b) {
                                best = Some(cand);
                            }
                        }
                    }
                }
            }
            best.map(|(_, _, s, d)| (s, d))
        }
        SubPhase::PantherDismiss { seat } | SubPhase::SkunkDismiss { seat } => {
            let grid = &state.players[seat as usize].grid;
            let mut best: Option<(u8, usize, usize)> = None;
            for slot_idx in 0..NUM_GRID_SLOTS {
                for (depth, gc) in grid.stacks[slot_idx].as_slice().iter().enumerate() {
                    if gc.face_down
                        || registry.get(gc.card).cannot_be_dismissed()
                        || local_card_idx(state.season, gc.card) != local_cid
                    {
                        continue;
                    }
                    let prio = auto_dismiss_priority(registry, gc.card, slot_idx);
                    let cand = (prio, slot_idx, depth);
                    if best.map_or(true, |b| cand < b) {
                        best = Some(cand);
                    }
                }
            }
            best.map(|(_, s, d)| (s, d))
        }
        SubPhase::ButterflyDismiss { seat } => {
            if local_card_idx(state.season, CardId::CATERPILLAR) != local_cid {
                return None;
            }
            let grid = &state.players[seat as usize].grid;
            for slot_idx in 0..NUM_GRID_SLOTS {
                for (depth, gc) in grid.stacks[slot_idx].as_slice().iter().enumerate() {
                    if !gc.face_down && gc.card == CardId::CATERPILLAR {
                        return Some((slot_idx, depth));
                    }
                }
            }
            None
        }
        SubPhase::AlligatorDismiss { seat, target_slot } => {
            let slot_idx = target_slot as usize;
            let stack = &state.players[seat as usize].grid.stacks[slot_idx];
            for (depth, gc) in stack.as_slice().iter().enumerate() {
                if !gc.face_down
                    && !registry.get(gc.card).cannot_be_dismissed()
                    && local_card_idx(state.season, gc.card) == local_cid
                {
                    return Some((slot_idx, depth));
                }
            }
            None
        }
        _ => None,
    }
}

/// Zero-allocation action mask filler (assumes no explicit Raccoon Step-1 pile selected yet).
pub fn fill_action_mask(
    state: &GameState,
    registry: &CardRegistry,
    mask: &mut [bool; NUM_ACTIONS],
) {
    fill_action_mask_with_raccoon(state, registry, None, mask);
}

/// Zero-allocation action mask filler supporting Raccoon 2-step pile selection.
pub fn fill_action_mask_with_raccoon(
    state: &GameState,
    registry: &CardRegistry,
    raccoon_selected_pile: Option<u8>,
    mask: &mut [bool; NUM_ACTIONS],
) {
    debug_assert_ne!(
        state.season,
        Season::Combined,
        "FTN2/FTN3 30-card 5-slot RL encoder does not support Season::Combined; use FTN4"
    );
    mask.fill(false);
    if matches!(state.phase, Phase::FinalFlip | Phase::GameOver) {
        return;
    }

    match state.subphase {
        SubPhase::None => {}
        SubPhase::MarketAction => {
            if state.phase != Phase::Market {
                return;
            }
            let p = &state.players[state.active_player as usize];
            if p.actions_remaining > 0 {
                for slot in 0..MARKET_SLOTS {
                    if state.market[slot].is_some() && p.spendable_fame >= MARKET_PRICES[slot] {
                        mask[ACT_MARKET_START + slot] = true;
                    }
                }
                if p.total_owned_cards() >= MIN_DECK_SIZE_FOR_MANUAL_DISMISS {
                    for slot_idx in 0..NUM_GRID_SLOTS {
                        for (depth, gc) in p.grid.stacks[slot_idx].as_slice().iter().enumerate() {
                            if gc.face_down {
                                continue;
                            }
                            if let Some(cost) = p.grid.dismiss_cost(registry, slot_idx, depth) {
                                if p.spendable_fame >= cost {
                                    let lcid = local_card_idx(state.season, gc.card);
                                    mask[ACT_GRID_TARGET_START + lcid] = true;
                                }
                            }
                        }
                    }
                }
            }
            mask[ACT_PASS] = true;
        }
        SubPhase::CrowHire { .. } => {
            for slot in 0..MARKET_SLOTS {
                if state.market[slot].is_some() {
                    mask[ACT_MARKET_START + slot] = true;
                }
            }
            mask[ACT_PASS] = true;
        }
        SubPhase::PantherDismiss { seat } => {
            let grid = &state.players[seat as usize].grid;
            let mut any = false;
            for stack in &grid.stacks {
                for gc in stack.as_slice() {
                    if !gc.face_down && !registry.get(gc.card).cannot_be_dismissed() {
                        let lcid = local_card_idx(state.season, gc.card);
                        mask[ACT_GRID_TARGET_START + lcid] = true;
                        any = true;
                    }
                }
            }
            if !any {
                mask[ACT_PASS] = true;
            }
        }
        SubPhase::SkunkDismiss { seat } => {
            let grid = &state.players[seat as usize].grid;
            for stack in &grid.stacks {
                for gc in stack.as_slice() {
                    if !gc.face_down && !registry.get(gc.card).cannot_be_dismissed() {
                        let lcid = local_card_idx(state.season, gc.card);
                        mask[ACT_GRID_TARGET_START + lcid] = true;
                    }
                }
            }
            mask[ACT_PASS] = true;
        }
        SubPhase::ButterflyDismiss { seat } => {
            let grid = &state.players[seat as usize].grid;
            if grid.has_face_up_card(CardId::CATERPILLAR) {
                let lcid = local_card_idx(state.season, CardId::CATERPILLAR);
                mask[ACT_GRID_TARGET_START + lcid] = true;
            }
            mask[ACT_PASS] = true;
        }
        SubPhase::AlligatorDismiss { seat, target_slot } => {
            let stack = &state.players[seat as usize].grid.stacks[target_slot as usize];
            for gc in stack.as_slice() {
                if !gc.face_down && !registry.get(gc.card).cannot_be_dismissed() {
                    let lcid = local_card_idx(state.season, gc.card);
                    mask[ACT_GRID_TARGET_START + lcid] = true;
                }
            }
        }
        SubPhase::RaccoonHire { .. } => {
            if let Some(owner) = effective_raccoon_pile(state, raccoon_selected_pile) {
                for ci in state.players[owner as usize].dismissed.as_slice() {
                    let lcid = local_card_idx(state.season, ci.card);
                    mask[ACT_RACCOON_CARD_START + lcid] = true;
                }
            } else {
                let n = state.num_players as usize;
                let active = state.active_player as usize;
                for rel in 0..n {
                    let abs_seat = (active + rel) % n;
                    if !state.players[abs_seat].dismissed.is_empty() {
                        mask[ACT_RACCOON_PILE_START + rel] = true;
                    }
                }
            }
            mask[ACT_PASS] = true;
        }
        SubPhase::HorseMarketCycle { market_slot, .. } => {
            mask[ACT_HORSE_KEEP] = true;
            if state.market[market_slot as usize].is_some() {
                mask[ACT_HORSE_DISCARD] = true;
            }
        }
        SubPhase::PigPlacement { .. } => {
            let n = state.num_players as usize;
            for rel in 0..n {
                mask[ACT_PIG_START + rel] = true;
            }
            mask[ACT_PIG_TOON_DECK] = true;
        }
    }
}

/// Decodes a canonical action ID (`0..85`) into a core engine `Action`.
/// Note: Raccoon Step-1 pile selection (`74..82`) is handled at the `RlState` layer.
pub fn decode_canonical_action(
    state: &GameState,
    registry: &CardRegistry,
    raccoon_selected_pile: Option<u8>,
    action_id: usize,
) -> Result<Action, IllegalActionReason> {
    if action_id >= NUM_ACTIONS {
        return Err(IllegalActionReason::InvalidTarget);
    }
    match state.subphase {
        SubPhase::MarketAction => {
            if action_id < ACT_GRID_TARGET_START {
                Ok(Action::HireMarketSlot(action_id - ACT_MARKET_START))
            } else if action_id < ACT_RACCOON_CARD_START {
                let lcid = action_id - ACT_GRID_TARGET_START;
                let (slot_idx, depth) = resolve_grid_target(state, registry, lcid)
                    .ok_or(IllegalActionReason::InvalidTarget)?;
                Ok(Action::DismissGridCard { slot_idx, depth })
            } else if action_id == ACT_PASS {
                Ok(Action::PassMarketTurn)
            } else {
                Err(IllegalActionReason::WrongPhase)
            }
        }
        SubPhase::CrowHire { .. } => {
            if action_id < ACT_GRID_TARGET_START {
                Ok(Action::CrowChoose(Some(action_id - ACT_MARKET_START)))
            } else if action_id == ACT_PASS {
                Ok(Action::CrowChoose(None))
            } else {
                Err(IllegalActionReason::WrongPhase)
            }
        }
        SubPhase::PantherDismiss { .. }
        | SubPhase::SkunkDismiss { .. }
        | SubPhase::ButterflyDismiss { .. }
        | SubPhase::AlligatorDismiss { .. } => {
            if (ACT_GRID_TARGET_START..ACT_RACCOON_CARD_START).contains(&action_id) {
                let lcid = action_id - ACT_GRID_TARGET_START;
                let (slot_idx, depth) = resolve_grid_target(state, registry, lcid)
                    .ok_or(IllegalActionReason::InvalidTarget)?;
                Ok(Action::TargetGridCard(Some((slot_idx, depth))))
            } else if action_id == ACT_PASS {
                Ok(Action::TargetGridCard(None))
            } else {
                Err(IllegalActionReason::WrongPhase)
            }
        }
        SubPhase::RaccoonHire { .. } => {
            if action_id == ACT_PASS {
                return Ok(Action::RaccoonChoose(None));
            }
            if (ACT_RACCOON_CARD_START..ACT_PIG_START).contains(&action_id) {
                let owner = effective_raccoon_pile(state, raccoon_selected_pile)
                    .ok_or(IllegalActionReason::InvalidTarget)?;
                let lcid = action_id - ACT_RACCOON_CARD_START;
                for (idx, ci) in state.players[owner as usize]
                    .dismissed
                    .as_slice()
                    .iter()
                    .enumerate()
                {
                    if local_card_idx(state.season, ci.card) == lcid {
                        return Ok(Action::RaccoonChoose(Some((owner, idx))));
                    }
                }
                Err(IllegalActionReason::InvalidTarget)
            } else {
                Err(IllegalActionReason::WrongPhase)
            }
        }
        SubPhase::HorseMarketCycle { .. } => {
            if action_id == ACT_HORSE_KEEP {
                Ok(Action::HorseDiscardSlot(false))
            } else if action_id == ACT_HORSE_DISCARD {
                Ok(Action::HorseDiscardSlot(true))
            } else {
                Err(IllegalActionReason::WrongPhase)
            }
        }
        SubPhase::PigPlacement { .. } => {
            if action_id == ACT_PIG_TOON_DECK {
                Ok(Action::PigPlaceInDeck(None))
            } else if (ACT_PIG_START..ACT_PIG_TOON_DECK).contains(&action_id) {
                let rel = action_id - ACT_PIG_START;
                let n = state.num_players as usize;
                if rel >= n {
                    return Err(IllegalActionReason::InvalidTarget);
                }
                let abs_seat = ((state.active_player as usize) + rel) % n;
                Ok(Action::PigPlaceInDeck(Some(abs_seat as u8)))
            } else {
                Err(IllegalActionReason::WrongPhase)
            }
        }
        SubPhase::None => Err(IllegalActionReason::WrongPhase),
    }
}

/// Encodes a core engine `Action` into its canonical Branch A action ID (`0..85`).
/// Returns `None` for `Action::UndoLast`.
pub fn encode_canonical_action(state: &GameState, action: Action) -> Option<usize> {
    match action {
        Action::HireMarketSlot(slot) | Action::CrowChoose(Some(slot)) => {
            (slot < MARKET_SLOTS).then_some(ACT_MARKET_START + slot)
        }
        Action::DismissGridCard { slot_idx, depth } => {
            let p = &state.players[state.active_player as usize];
            let gc = p.grid.stacks[slot_idx].get(depth)?;
            Some(ACT_GRID_TARGET_START + local_card_idx(state.season, gc.card))
        }
        Action::TargetGridCard(Some((slot_idx, depth))) => {
            let seat = match state.subphase {
                SubPhase::PantherDismiss { seat }
                | SubPhase::SkunkDismiss { seat }
                | SubPhase::ButterflyDismiss { seat }
                | SubPhase::AlligatorDismiss { seat, .. } => seat as usize,
                _ => state.active_player as usize,
            };
            let gc = state.players[seat].grid.stacks[slot_idx].get(depth)?;
            Some(ACT_GRID_TARGET_START + local_card_idx(state.season, gc.card))
        }
        Action::RaccoonChoose(Some((owner, idx))) => {
            let ci = state.players[owner as usize].dismissed.as_slice().get(idx)?;
            Some(ACT_RACCOON_CARD_START + local_card_idx(state.season, ci.card))
        }
        Action::PigPlaceInDeck(Some(abs_seat)) => {
            let n = state.num_players as usize;
            let rel = ((abs_seat as usize) + n - (state.active_player as usize)) % n;
            Some(ACT_PIG_START + rel)
        }
        Action::PigPlaceInDeck(None) => Some(ACT_PIG_TOON_DECK),
        Action::HorseDiscardSlot(false) => Some(ACT_HORSE_KEEP),
        Action::HorseDiscardSlot(true) => Some(ACT_HORSE_DISCARD),
        Action::PassMarketTurn
        | Action::CrowChoose(None)
        | Action::TargetGridCard(None)
        | Action::RaccoonChoose(None) => Some(ACT_PASS),
        Action::UndoLast => None,
    }
}

/// Zero-leakage observation encoder (active seat rotated to `k = 0`, zero-padded to `MAX_PLAYERS = 8`).
pub fn encode_observation(
    state: &GameState,
    registry: &CardRegistry,
    x_seat: &mut [[f32; F_SEAT]; MAX_PLAYERS],
    x_global: &mut [f32; F_GLOBAL],
    seat_mask: &mut [bool; MAX_PLAYERS],
) {
    encode_observation_with_raccoon(state, registry, None, x_seat, x_global, seat_mask);
}

/// Encodes a pre-Flip Afterstate in canonical seat order `0..N-1` (`perspective_seat = 0`, zero rotation).
pub fn encode_afterstate_observation(
    state: &GameState,
    registry: &CardRegistry,
    x_seat: &mut [[f32; F_SEAT]; MAX_PLAYERS],
    x_global: &mut [f32; F_GLOBAL],
    seat_mask: &mut [bool; MAX_PLAYERS],
) {
    encode_observation_from_seat(state, registry, 0, None, x_seat, x_global, seat_mask);
}

pub fn encode_observation_with_raccoon(
    state: &GameState,
    registry: &CardRegistry,
    raccoon_selected_pile: Option<u8>,
    x_seat: &mut [[f32; F_SEAT]; MAX_PLAYERS],
    x_global: &mut [f32; F_GLOBAL],
    seat_mask: &mut [bool; MAX_PLAYERS],
) {
    encode_observation_from_seat(
        state,
        registry,
        state.active_player as usize,
        raccoon_selected_pile,
        x_seat,
        x_global,
        seat_mask,
    );
}

pub fn encode_observation_from_seat(
    state: &GameState,
    registry: &CardRegistry,
    perspective_seat: usize,
    raccoon_selected_pile: Option<u8>,
    x_seat: &mut [[f32; F_SEAT]; MAX_PLAYERS],
    x_global: &mut [f32; F_GLOBAL],
    seat_mask: &mut [bool; MAX_PLAYERS],
) {
    debug_assert_ne!(
        state.season,
        Season::Combined,
        "FTN2/FTN3 30-card 5-slot RL encoder does not support Season::Combined; use FTN4"
    );
    let n = state.num_players as usize;
    let active = perspective_seat % n;
    let first = state.first_player as usize;
    let next_first = (first + 1) % n;
    let n_f = n as f32;

    for k in 0..MAX_PLAYERS {
        x_seat[k].fill(0.0);
        if k >= n {
            seat_mask[k] = false;
            continue;
        }
        seat_mask[k] = true;
        let abs_seat = (active + k) % n;
        let p = &state.players[abs_seat];
        let row = &mut x_seat[k];

        // 8 scalars
        row[0] = if k == 0 { 1.0 } else { 0.0 };
        row[1] = if p.acted_this_market { 1.0 } else { 0.0 };
        row[2] = if abs_seat == first { 1.0 } else { 0.0 };
        row[3] = (((abs_seat + n - first) % n) as f32) / n_f;
        row[4] = (((abs_seat + n - next_first) % n) as f32) / n_f;
        row[5] = (p.spendable_fame as f32) / 30.0;
        row[6] = (p.actions_remaining as f32) / 3.0;
        row[7] = if state.critics_choice == Some(abs_seat as u8) { 1.0 } else { 0.0 };

        // Multiset histograms (order-independent)
        let mut undrawn = [0u16; CARD_BINS];
        let mut owned = [0u16; CARD_BINS];
        let mut dismissable_grid = [0u16; CARD_BINS];

        for i in 0..p.deck.len() {
            if let Some(ci) = p.deck.get(i) {
                if ci.card.is_valid() {
                    let b = local_card_idx(state.season, ci.card);
                    undrawn[b] += 1;
                    owned[b] += 1;
                }
            }
        }
        for stack in &p.grid.stacks {
            for gc in stack.as_slice() {
                if gc.card.is_valid() {
                    let b = local_card_idx(state.season, gc.card);
                    owned[b] += 1;
                    if !gc.face_down && !registry.get(gc.card).cannot_be_dismissed() {
                        dismissable_grid[b] += 1;
                    }
                }
            }
        }

        let total_deck = p.total_owned_cards();
        let inv_total = if total_deck > 0 {
            1.0 / (total_deck as f32)
        } else {
            0.0
        };

        for b in 0..CARD_BINS {
            let oc = owned[b] as f32;
            row[8 + b] = oc;
            row[8 + CARD_BINS + b] = oc * inv_total;
            row[8 + CARD_BINS * 2 + b] = undrawn[b] as f32;
        }
        let off_deck_scalars = 8 + CARD_BINS * 3;
        row[off_deck_scalars] = (total_deck as f32) / 20.0;
        row[off_deck_scalars + 1] = if total_deck > 0 {
            (6.0 / (total_deck as f32)).min(1.0)
        } else {
            0.0
        };

        let off_dismissed = off_deck_scalars + 2;
        for ci in p.dismissed.as_slice() {
            if ci.card.is_valid() {
                let b = local_card_idx(state.season, ci.card);
                row[off_dismissed + b] += 1.0;
            }
        }
        row[off_dismissed + CARD_BINS] = (p.dismissed.len() as f32) / 20.0;

        let off_grid = off_dismissed + CARD_BINS + 1;
        for b in 0..CARD_BINS {
            row[off_grid + b] = dismissable_grid[b] as f32;
        }
    }

    // Global observation
    x_global.fill(0.0);
    let active_fame = state.players[active].spendable_fame;
    let next_opp_seat = {
        let cand = (active + 1) % n;
        if cand != active && !state.players[cand].acted_this_market {
            Some(cand)
        } else {
            None
        }
    };

    for s in 0..MARKET_SLOTS {
        let base = s * MARKET_SLOT_FEATURES;
        let price = MARKET_PRICES[s];
        if let Some(ci) = state.market[s] {
            let def = registry.get(ci.card);
            let mut yet_afford = 0usize;
            for seat in 0..n {
                if seat != active
                    && !state.players[seat].acted_this_market
                    && state.players[seat].spendable_fame >= price
                {
                    yet_afford += 1;
                }
            }
            x_global[base] = 1.0;
            x_global[base + 1] = (price as f32) / 15.0;
            x_global[base + 2] = if active_fame >= price { 1.0 } else { 0.0 };
            x_global[base + 3] = match next_opp_seat {
                Some(o) if state.players[o].spendable_fame >= price => 1.0,
                _ => 0.0,
            };
            x_global[base + 4] = (yet_afford as f32) / n_f;
            x_global[base + 5] = (def.rank as f32) / 25.0;
            x_global[base + 6] = (def.effective_base_fame() as f32) / 10.0;
            let lcid = local_card_idx(state.season, ci.card);
            x_global[base + 7 + lcid] = 1.0;
        }
    }

    // Public unseen Toon deck multiset (order-independent)
    let off_toon = MARKET_SLOTS * MARKET_SLOT_FEATURES;
    let unseen_len = state.toon_deck.len();
    let inv_unseen = if unseen_len > 0 {
        1.0 / (unseen_len as f32)
    } else {
        0.0
    };
    let mut unseen_counts = [0u16; CARD_BINS];
    for ci in state.toon_deck.as_slice() {
        if ci.card.is_valid() {
            unseen_counts[local_card_idx(state.season, ci.card)] += 1;
        }
    }
    for b in 0..CARD_BINS {
        let c = unseen_counts[b] as f32;
        x_global[off_toon + b] = c;
        x_global[off_toon + CARD_BINS + b] = c * inv_unseen;
    }
    x_global[off_toon + CARD_BINS * 2] = (unseen_len as f32) / 60.0;

    // Scalars & phase flags
    let off_scalars = off_toon + CARD_BINS * 2 + 1;
    x_global[off_scalars] = if state.final_flip_triggered { 1.0 } else { 0.0 };
    x_global[off_scalars + 1] = if n == 2 { 1.0 } else { 0.0 };
    x_global[off_scalars + 2] = (state.round as f32) / 10.0;
    x_global[off_scalars + 3] = 1.0 / n_f;
    x_global[off_scalars + 4] = n_f / (MAX_PLAYERS as f32);

    let off_sub = off_scalars + 5;
    let sub = rl_subphase_of(state, raccoon_selected_pile);
    x_global[off_sub + (sub as usize)] = 1.0;

    let off_horse = off_sub + NUM_RL_SUBPHASES;
    if let SubPhase::HorseMarketCycle { market_slot, .. } = state.subphase {
        if (market_slot as usize) < MARKET_SLOTS {
            x_global[off_horse + (market_slot as usize)] = 1.0;
        }
    }

    let off_racc = off_horse + MARKET_SLOTS;
    if let Some(owner) = effective_raccoon_pile(state, raccoon_selected_pile) {
        let rel = ((owner as usize) + n - active) % n;
        x_global[off_racc + rel] = 1.0;
    }
}

// ============================================================================
// Rao-Blackwellized Terminal Evaluator (1D PMF + O(2^N) Tie-Subset DP)
// ============================================================================

pub const FAME_MIN: i16 = -16;
pub const FAME_BINS: usize = 160; // covers Fame in [-16, 143]

#[inline]
fn is_coupling_card(card: CardId) -> bool {
    matches!(
        card,
        CardId::MONGOOSE | CardId::SNAKE | CardId::DOG | CardId::CAMEL | CardId::FOX
    )
}

/// Returns `true` iff no active/tiebreaker player owns any of the 5 Final-Flip coupling cards:
/// Mongoose (116), Snake (16), Dog (10), Camel (13), Fox (121).
pub fn final_flips_are_independent(state: &GameState) -> bool {
    let n = state.num_players as usize;
    for seat in 0..n {
        if state.is_final_flip && !state.players[seat].in_tiebreaker {
            continue;
        }
        let p = &state.players[seat];
        for i in 0..p.deck.len() {
            if let Some(ci) = p.deck.get(i) {
                if is_coupling_card(ci.card) {
                    return false;
                }
            }
        }
        for stack in &p.grid.stacks {
            for gc in stack.as_slice() {
                if is_coupling_card(gc.card) {
                    return false;
                }
            }
        }
    }
    true
}

/// Evaluates exact terminal win probabilities `p_vec[0..MAX_PLAYERS]` (absolute seat indexing).
/// - If `GameOver`: returns one-hot winner vector.
/// - If `final_flips_are_independent(state)`: runs `m_flips` per-seat flips to build 1D empirical
///   Fame PMFs (with `+3` Critic's Choice shift) and resolves exact win probabilities via
///   bottom-up $O(2^N)$ tie-subset DP.
/// - Otherwise (coupled cards present): runs `m_flips` joint Final Flip rollouts (with tiebreakers).
pub fn evaluate_terminal_win_probs(
    state: &GameState,
    registry: &CardRegistry,
    m_flips: u32,
    seed: u64,
) -> ([f32; MAX_PLAYERS], [f32; MAX_PLAYERS]) {
    let n = state.num_players as usize;
    let mut p_vec = [0.0f32; MAX_PLAYERS];
    let mut mean_fame = [0.0f32; MAX_PLAYERS];

    if state.phase == Phase::GameOver {
        if let Some(w) = state.winner {
            p_vec[w as usize] = 1.0;
        }
        for s in 0..n {
            mean_fame[s] = state.players[s].final_flip_fame as f32;
        }
        return (p_vec, mean_fame);
    }

    let m = m_flips.max(1);
    if final_flips_are_independent(state) {
        let mut active_seats = [0usize; MAX_PLAYERS];
        let mut num_active = 0usize;
        for s in 0..n {
            if !state.is_final_flip || state.players[s].in_tiebreaker {
                active_seats[num_active] = s;
                num_active += 1;
            }
        }
        if num_active == 1 {
            p_vec[active_seats[0]] = 1.0;
            return (p_vec, mean_fame);
        }

        let mut pmfs = [[0.0f64; FAME_BINS]; MAX_PLAYERS];
        let inv_m = 1.0 / (m as f64);

        for (local_i, &seat) in active_seats[..num_active].iter().enumerate() {
            let mut base_deck = state.players[seat].deck;
            for stack in &state.players[seat].grid.stacks {
                for gc in stack.as_slice() {
                    base_deck.push_bottom(gc.to_instance());
                }
            }
            base_deck.canonicalize();
            let base_dismissed = state.players[seat].dismissed;
            let cc_bonus = if state.critics_choice == Some(seat as u8) {
                CRITICS_CHOICE_BONUS
            } else {
                0
            };

            let seat_seed = splitmix64(seed ^ ((seat as u64).wrapping_mul(0x9E3779B97F4A7C15)));
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seat_seed);
            let mut sum_fame = 0.0f64;

            for _ in 0..m {
                let mut deck = base_deck;
                deck.shuffle(&mut rng);
                let mut grid = PlayerGrid::new();
                let mut dismissed = base_dismissed;
                let _ = execute_player_flip(registry, &mut deck, &mut grid, &mut dismissed, None);
                let ctx = ScoreContext {
                    market: &state.market,
                    other_grids: &[],
                    own_deck_remaining: deck.len(),
                    own_dismissed: &dismissed,
                };
                let score = score_player_grid(registry, &grid, &ctx) + cc_bonus;
                sum_fame += score as f64;
                let bin = (score - FAME_MIN).clamp(0, (FAME_BINS - 1) as i16) as usize;
                pmfs[local_i][bin] += inv_m;
            }
            mean_fame[seat] = (sum_fame * inv_m) as f32;
        }

        let cc_local = state
            .critics_choice
            .and_then(|cc| active_seats[..num_active].iter().position(|&s| s == cc as usize));
        let mut turn_order_rank = [0u8; MAX_PLAYERS];
        for (local_i, &seat) in active_seats[..num_active].iter().enumerate() {
            turn_order_rank[local_i] = ((seat + n - (state.first_player as usize)) % n) as u8;
        }

        let win_local = solve_independent_tie_dp(
            num_active,
            &pmfs[..num_active],
            cc_local,
            &turn_order_rank[..num_active],
        );
        for (local_i, &seat) in active_seats[..num_active].iter().enumerate() {
            p_vec[seat] = win_local[local_i] as f32;
        }
        (p_vec, mean_fame)
    } else {
        evaluate_coupled_joint_rollouts(state, registry, m, seed)
    }
}

/// Exact bottom-up $O(2^N)$ tie-subset DP over independent 1D Fame PMFs.
pub fn solve_independent_tie_dp(
    num_active: usize,
    pmfs: &[[f64; FAME_BINS]],
    critics_choice_local: Option<usize>,
    turn_order_rank: &[u8],
) -> [f64; MAX_PLAYERS] {
    debug_assert!(num_active >= 1 && num_active <= MAX_PLAYERS);
    let mut cdfs = [[0.0f64; FAME_BINS]; MAX_PLAYERS];
    for i in 0..num_active {
        let mut acc = 0.0f64;
        for x in 0..FAME_BINS {
            cdfs[i][x] = acc; // strictly less: P(X_i < x)
            acc += pmfs[i][x];
        }
    }

    let num_masks = 1usize << num_active;
    let mut dp = vec![[0.0f64; MAX_PLAYERS]; num_masks];

    // Base cases: single-player subsets.
    for i in 0..num_active {
        dp[1usize << i][i] = 1.0;
    }

    // Group masks by popcount (2..=num_active) for strict bottom-up order.
    let mut by_pop: [Vec<usize>; MAX_PLAYERS + 1] = Default::default();
    for mask in 1..num_masks {
        let pc = mask.count_ones() as usize;
        if pc >= 2 {
            by_pop[pc].push(mask);
        }
    }

    for pc in 2..=num_active {
        for &mask in &by_pop[pc] {
            let mut acc = [0.0f64; MAX_PLAYERS];
            let mut p_self = 0.0f64;

            for x in 0..FAME_BINS {
                let mut active_at_x = 0usize;
                for i in 0..num_active {
                    if (mask & (1usize << i)) != 0 && pmfs[i][x] > 0.0 {
                        active_at_x |= 1usize << i;
                    }
                }
                if active_at_x == 0 {
                    continue;
                }

                // Iterate over all non-empty tie subsets T of active_at_x.
                let mut sub = active_at_x;
                while sub != 0 {
                    let mut prob = 1.0f64;
                    let mut bit_scan = mask;
                    while bit_scan != 0 {
                        let i = bit_scan.trailing_zeros() as usize;
                        bit_scan &= bit_scan - 1;
                        if (sub & (1usize << i)) != 0 {
                            prob *= pmfs[i][x];
                        } else {
                            prob *= cdfs[i][x];
                        }
                    }
                    if prob > 0.0 {
                        if sub == mask {
                            p_self += prob;
                        } else if sub.count_ones() == 1 {
                            let winner = sub.trailing_zeros() as usize;
                            acc[winner] += prob;
                        } else {
                            let sub_w = dp[sub];
                            let mut t_scan = sub;
                            while t_scan != 0 {
                                let k = t_scan.trailing_zeros() as usize;
                                t_scan &= t_scan - 1;
                                acc[k] += prob * sub_w[k];
                            }
                        }
                    }
                    sub = (sub - 1) & active_at_x;
                }
            }

            let denom = 1.0 - p_self;
            if denom > 1e-12 {
                let inv_d = 1.0 / denom;
                let mut bit_scan = mask;
                while bit_scan != 0 {
                    let k = bit_scan.trailing_zeros() as usize;
                    bit_scan &= bit_scan - 1;
                    dp[mask][k] = acc[k] * inv_d;
                }
            } else {
                // Deterministic infinite tiebreaker fallback matching state.rs:481-497.
                let fallback = if let Some(cc) = critics_choice_local {
                    if (mask & (1usize << cc)) != 0 {
                        cc
                    } else {
                        earliest_turn_in_mask(mask, turn_order_rank)
                    }
                } else {
                    earliest_turn_in_mask(mask, turn_order_rank)
                };
                dp[mask][fallback] = 1.0;
            }
        }
    }

    dp[num_masks - 1]
}

#[inline]
fn earliest_turn_in_mask(mask: usize, turn_order_rank: &[u8]) -> usize {
    let mut best_i = mask.trailing_zeros() as usize;
    let mut best_rank = turn_order_rank[best_i];
    let mut scan = mask;
    while scan != 0 {
        let i = scan.trailing_zeros() as usize;
        scan &= scan - 1;
        if turn_order_rank[i] < best_rank {
            best_rank = turn_order_rank[i];
            best_i = i;
        }
    }
    best_i
}

fn evaluate_coupled_joint_rollouts(
    state: &GameState,
    registry: &CardRegistry,
    m_flips: u32,
    seed: u64,
) -> ([f32; MAX_PLAYERS], [f32; MAX_PLAYERS]) {
    let n = state.num_players as usize;
    let mut base_decks = [DeckBuf::new(); MAX_PLAYERS];
    let mut base_dismissed = [DismissedPile::new(); MAX_PLAYERS];
    let mut initial_tie = [false; MAX_PLAYERS];
    for s in 0..n {
        let mut d = state.players[s].deck;
        for stack in &state.players[s].grid.stacks {
            for gc in stack.as_slice() {
                d.push_bottom(gc.to_instance());
            }
        }
        d.canonicalize();
        base_decks[s] = d;
        base_dismissed[s] = state.players[s].dismissed;
        initial_tie[s] = !state.is_final_flip || state.players[s].in_tiebreaker;
    }
    let mut base_toon = state.toon_deck;
    base_toon.canonicalize();

    let mut wins = [0.0f64; MAX_PLAYERS];
    let mut fame_sum = [0.0f64; MAX_PLAYERS];
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(splitmix64(seed ^ 0xD1B54A32D192ED03));

    for _ in 0..m_flips {
        let mut decks = base_decks;
        let mut dismissed = base_dismissed;
        let mut toon = base_toon;
        toon.shuffle(&mut rng);
        let mut in_tie = initial_tie;
        let mut tie_round = state.tiebreaker_rounds;
        let mut first_flip = true;

        let winner = loop {
            let mut grids = [PlayerGrid::new(); MAX_PLAYERS];
            for offset in 0..n {
                let seat = ((state.first_player as usize) + offset) % n;
                if !in_tie[seat] {
                    continue;
                }
                decks[seat].shuffle(&mut rng);
                let _ = execute_player_flip(
                    registry,
                    &mut decks[seat],
                    &mut grids[seat],
                    &mut dismissed[seat],
                    Some(&mut toon),
                );
            }

            let mut fames = [i16::MIN; MAX_PLAYERS];
            let mut best_fame = i16::MIN;
            let mut best_count = 0usize;
            let mut best_seat = 0usize;

            for seat in 0..n {
                if !in_tie[seat] {
                    continue;
                }
                let mut others_buf: [&PlayerGrid; MAX_PLAYERS] = [&grids[0]; MAX_PLAYERS];
                let mut other_len = 0usize;
                for o in 0..n {
                    if o != seat {
                        others_buf[other_len] = &grids[o];
                        other_len += 1;
                    }
                }
                let ctx = ScoreContext {
                    market: &state.market,
                    other_grids: &others_buf[..other_len],
                    own_deck_remaining: decks[seat].len(),
                    own_dismissed: &dismissed[seat],
                };
                let mut score = score_player_grid(registry, &grids[seat], &ctx);
                if state.critics_choice == Some(seat as u8) {
                    score += CRITICS_CHOICE_BONUS;
                }
                fames[seat] = score;
                if first_flip {
                    fame_sum[seat] += score as f64;
                }
                if score > best_fame {
                    best_fame = score;
                    best_count = 1;
                    best_seat = seat;
                } else if score == best_fame {
                    best_count += 1;
                }
            }
            first_flip = false;

            if best_count == 1 {
                break best_seat;
            }
            if tie_round >= 32 {
                if let Some(cc) = state.critics_choice {
                    if in_tie[cc as usize] && fames[cc as usize] == best_fame {
                        break cc as usize;
                    }
                }
                let mut fallback = best_seat;
                for offset in 0..n {
                    let s = ((state.first_player as usize) + offset) % n;
                    if in_tie[s] && fames[s] == best_fame {
                        fallback = s;
                        break;
                    }
                }
                break fallback;
            }
            tie_round += 1;
            for seat in 0..n {
                in_tie[seat] = in_tie[seat] && fames[seat] == best_fame;
                if in_tie[seat] {
                    for s_idx in 0..NUM_GRID_SLOTS {
                        while let Some(gc) = grids[seat].stacks[s_idx].pop() {
                            decks[seat].push_bottom(gc.to_instance());
                        }
                    }
                }
            }
        };
        wins[winner] += 1.0;
    }

    let inv_m = 1.0 / (m_flips as f64);
    let mut p_vec = [0.0f32; MAX_PLAYERS];
    let mut mean_fame = [0.0f32; MAX_PLAYERS];
    for s in 0..n {
        p_vec[s] = (wins[s] * inv_m) as f32;
        mean_fame[s] = (fame_sum[s] * inv_m) as f32;
    }
    (p_vec, mean_fame)
}

// ============================================================================
// Pre-Flip Afterstate Moments (32-Flip) & Terminal Fame Margin
// ============================================================================

/// Computes Rao-Blackwellized analytical moments per active seat `0..N-1` from `k_flips`
/// deterministic Flips of `s_after`:
/// `[mean_fame / 30.0, std_fame / 15.0, p_ge_30, cond_mean_fame_ge_30 / 30.0]`
/// (`cond_mean_fame_ge_30 = 0.0` when `p_ge_30 == 0.0`; zeros for inactive seats `N..8`).
pub fn compute_after_flip_moments(
    state: &GameState,
    registry: &CardRegistry,
    k_flips: u32,
    seed: u64,
) -> [[f32; AFTER_FLIP_MOMENTS_DIM]; MAX_PLAYERS] {
    let n = state.num_players as usize;
    let k = k_flips.max(1);
    let inv_k = 1.0 / (k as f64);
    let mut out = [[0.0f32; AFTER_FLIP_MOMENTS_DIM]; MAX_PLAYERS];

    if final_flips_are_independent(state) {
        for seat in 0..n {
            let mut base_deck = state.players[seat].deck;
            for stack in &state.players[seat].grid.stacks {
                for gc in stack.as_slice() {
                    base_deck.push_bottom(gc.to_instance());
                }
            }
            base_deck.canonicalize();
            let base_dismissed = state.players[seat].dismissed;
            let cc_bonus = if state.is_final_flip && state.critics_choice == Some(seat as u8) {
                CRITICS_CHOICE_BONUS
            } else {
                0
            };

            let seat_seed = splitmix64(seed ^ ((seat as u64).wrapping_mul(0x9E3779B97F4A7C15)));
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seat_seed);

            let mut sum = 0.0f64;
            let mut sum_sq = 0.0f64;
            let mut ge_30_count = 0u32;
            let mut ge_30_sum = 0.0f64;

            for _ in 0..k {
                let mut deck = base_deck;
                deck.shuffle(&mut rng);
                let mut grid = PlayerGrid::new();
                let mut dismissed = base_dismissed;
                let _ = execute_player_flip(registry, &mut deck, &mut grid, &mut dismissed, None);
                let ctx = ScoreContext {
                    market: &state.market,
                    other_grids: &[],
                    own_deck_remaining: deck.len(),
                    own_dismissed: &dismissed,
                };
                let score = (score_player_grid(registry, &grid, &ctx) + cc_bonus) as f64;
                sum += score;
                sum_sq += score * score;
                if score >= 30.0 {
                    ge_30_count += 1;
                    ge_30_sum += score;
                }
            }

            let mean = sum * inv_k;
            let var = (sum_sq * inv_k - mean * mean).max(0.0);
            let std = var.sqrt();
            let p_ge_30 = (ge_30_count as f64) * inv_k;
            let cond_mean = if ge_30_count > 0 {
                ge_30_sum / (ge_30_count as f64)
            } else {
                0.0
            };
            out[seat] = [
                (mean / 30.0) as f32,
                (std / 15.0) as f32,
                p_ge_30 as f32,
                (cond_mean / 30.0) as f32,
            ];
        }
    } else {
        let mut base_decks = [DeckBuf::new(); MAX_PLAYERS];
        let mut base_dismissed = [DismissedPile::new(); MAX_PLAYERS];
        for s in 0..n {
            let mut d = state.players[s].deck;
            for stack in &state.players[s].grid.stacks {
                for gc in stack.as_slice() {
                    d.push_bottom(gc.to_instance());
                }
            }
            d.canonicalize();
            base_decks[s] = d;
            base_dismissed[s] = state.players[s].dismissed;
        }
        let mut base_toon = state.toon_deck;
        base_toon.canonicalize();

        let mut sums = [0.0f64; MAX_PLAYERS];
        let mut sum_sqs = [0.0f64; MAX_PLAYERS];
        let mut ge_30_counts = [0u32; MAX_PLAYERS];
        let mut ge_30_sums = [0.0f64; MAX_PLAYERS];
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(splitmix64(seed ^ 0xA24BAED4963EE407));

        for _ in 0..k {
            let mut decks = base_decks;
            let mut dismissed = base_dismissed;
            let mut toon = base_toon;
            toon.shuffle(&mut rng);
            let mut grids = [PlayerGrid::new(); MAX_PLAYERS];

            for offset in 0..n {
                let seat = ((state.first_player as usize) + offset) % n;
                decks[seat].shuffle(&mut rng);
                let _ = execute_player_flip(
                    registry,
                    &mut decks[seat],
                    &mut grids[seat],
                    &mut dismissed[seat],
                    Some(&mut toon),
                );
            }

            for seat in 0..n {
                let mut others_buf: [&PlayerGrid; MAX_PLAYERS] = [&grids[0]; MAX_PLAYERS];
                let mut other_len = 0usize;
                for o in 0..n {
                    if o != seat {
                        others_buf[other_len] = &grids[o];
                        other_len += 1;
                    }
                }
                let ctx = ScoreContext {
                    market: &state.market,
                    other_grids: &others_buf[..other_len],
                    own_deck_remaining: decks[seat].len(),
                    own_dismissed: &dismissed[seat],
                };
                let mut score = score_player_grid(registry, &grids[seat], &ctx);
                if state.is_final_flip && state.critics_choice == Some(seat as u8) {
                    score += CRITICS_CHOICE_BONUS;
                }
                let sf = score as f64;
                sums[seat] += sf;
                sum_sqs[seat] += sf * sf;
                if score >= 30 {
                    ge_30_counts[seat] += 1;
                    ge_30_sums[seat] += sf;
                }
            }
        }

        for seat in 0..n {
            let mean = sums[seat] * inv_k;
            let var = (sum_sqs[seat] * inv_k - mean * mean).max(0.0);
            let std = var.sqrt();
            let p_ge_30 = (ge_30_counts[seat] as f64) * inv_k;
            let cond_mean = if ge_30_counts[seat] > 0 {
                ge_30_sums[seat] / (ge_30_counts[seat] as f64)
            } else {
                0.0
            };
            out[seat] = [
                (mean / 30.0) as f32,
                (std / 15.0) as f32,
                p_ge_30 as f32,
                (cond_mean / 30.0) as f32,
            ];
        }
    }
    out
}

/// Computes `(expected_final_fame[s] - max_{j != s} expected_final_fame[j]).clamp(-20.0, 20.0)`
/// for each active seat `s in 0..num_players` (zeros for inactive seats `num_players..8`).
#[inline]
pub fn compute_final_fame_margin(
    num_players: usize,
    mean_fame: &[f32; MAX_PLAYERS],
) -> [f32; MAX_PLAYERS] {
    let mut margin = [0.0f32; MAX_PLAYERS];
    if num_players <= 1 {
        return margin;
    }
    for s in 0..num_players {
        let mut max_opp = f32::NEG_INFINITY;
        for j in 0..num_players {
            if j != s && mean_fame[j] > max_opp {
                max_opp = mean_fame[j];
            }
        }
        margin[s] = (mean_fame[s] - max_opp).clamp(-20.0, 20.0);
    }
    margin
}
