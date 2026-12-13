use crate::card::{
    AfterMarketKind, CardId, CardRegistry, CheckFameKind, MarketCostKind, OnDismissKind,
    OnFlipKind, OnHireKind, Season, NUM_CARDS,
};
use crate::deck_summary::{DeckEvalContext, DeckSummary, FameMoments};
use crate::grid::{is_lower_row, slot_col, PlayerGrid, MAIN_SLOT_START, NUM_GRID_SLOTS};
use crate::rl::{effective_raccoon_pile, rl_subphase_of};
use crate::state::{
    Action, GameState, Phase, SubPhase, MAX_PLAYERS, MIN_DECK_SIZE_FOR_MANUAL_DISMISS,
};

pub const CARD_BINS_V4: usize = NUM_CARDS;
pub const EMPTY_CARD_ID_V4: u8 = 60;
pub const MARKET_SLOTS_V4: usize = 7;
pub const NUM_ACTIONS_V4: usize = 147;
pub const F_SEAT_SCALARS_V4: usize = 32;
pub const F_MKT_SCALARS_V4: usize = 16;
pub const F_GLOBAL_SCALARS_V4: usize = 48;
pub const F_DISMISS_V4: usize = 4;
pub const STATIC_CARD_PROPS_DIM_V4: usize = 14;

pub const ACT_MARKET_START_V4: usize = 0;
pub const ACT_GRID_TARGET_START_V4: usize = 7;
pub const ACT_RACCOON_CARD_START_V4: usize = 67;
pub const ACT_PIG_START_V4: usize = 127;
pub const ACT_PIG_TOON_DECK_V4: usize = 135;
pub const ACT_RACCOON_PILE_START_V4: usize = 136;
pub const ACT_HORSE_KEEP_V4: usize = 144;
pub const ACT_HORSE_DISCARD_V4: usize = 145;
pub const ACT_PASS_V4: usize = 146;

#[derive(Clone, Debug, PartialEq)]
pub struct ObsV4 {
    pub seat_cards: [u8; MAX_PLAYERS * 4 * CARD_BINS_V4],
    pub seat_scalars: [f32; MAX_PLAYERS * F_SEAT_SCALARS_V4],
    pub mkt_cards: [u8; MARKET_SLOTS_V4],
    pub mkt_mask: [u8; MARKET_SLOTS_V4],
    pub mkt_scalars: [f32; MARKET_SLOTS_V4 * F_MKT_SCALARS_V4],
    pub unseen_cards: [u8; CARD_BINS_V4],
    pub global_scalars: [f32; F_GLOBAL_SCALARS_V4],
    pub obs_dismiss: [f32; CARD_BINS_V4 * F_DISMISS_V4],
    pub active_seats: u8,
}

impl Default for ObsV4 {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl ObsV4 {
    pub const fn zeroed() -> Self {
        Self {
            seat_cards: [0u8; MAX_PLAYERS * 4 * CARD_BINS_V4],
            seat_scalars: [0.0f32; MAX_PLAYERS * F_SEAT_SCALARS_V4],
            mkt_cards: [EMPTY_CARD_ID_V4; MARKET_SLOTS_V4],
            mkt_mask: [0u8; MARKET_SLOTS_V4],
            mkt_scalars: [0.0f32; MARKET_SLOTS_V4 * F_MKT_SCALARS_V4],
            unseen_cards: [0u8; CARD_BINS_V4],
            global_scalars: [0.0f32; F_GLOBAL_SCALARS_V4],
            obs_dismiss: [0.0f32; CARD_BINS_V4 * F_DISMISS_V4],
            active_seats: 0,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.seat_cards.fill(0);
        self.seat_scalars.fill(0.0);
        self.mkt_cards.fill(EMPTY_CARD_ID_V4);
        self.mkt_mask.fill(0);
        self.mkt_scalars.fill(0.0);
        self.unseen_cards.fill(0);
        self.global_scalars.fill(0.0);
        self.obs_dismiss.fill(0.0);
        self.active_seats = 0;
    }
}

#[inline]
const fn is_coupling_card_v4(card: CardId) -> bool {
    matches!(
        card,
        CardId::MONGOOSE | CardId::SNAKE | CardId::DOG | CardId::CAMEL | CardId::FOX
    )
}

#[inline]
fn auto_dismiss_priority_v4(registry: &CardRegistry, card: CardId, slot_idx: usize) -> u8 {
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

/// Deterministic minimum-cost legal copy resolver for `7..67` grid target actions (`CardId 0..60`).
pub fn resolve_grid_target_v4(
    state: &GameState,
    registry: &CardRegistry,
    cid: usize,
) -> Option<(usize, usize)> {
    if cid >= CARD_BINS_V4 {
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
                    if gc.face_down || gc.card.index() != cid {
                        continue;
                    }
                    if let Some(cost) = p.grid.dismiss_cost(registry, slot_idx, depth) {
                        if p.spendable_fame >= cost {
                            let prio = auto_dismiss_priority_v4(registry, gc.card, slot_idx);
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
                        || gc.card.index() != cid
                    {
                        continue;
                    }
                    let prio = auto_dismiss_priority_v4(registry, gc.card, slot_idx);
                    let cand = (prio, slot_idx, depth);
                    if best.map_or(true, |b| cand < b) {
                        best = Some(cand);
                    }
                }
            }
            best.map(|(_, s, d)| (s, d))
        }
        SubPhase::ButterflyDismiss { seat } => {
            if cid != CardId::CATERPILLAR.index() {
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
            if slot_idx >= NUM_GRID_SLOTS {
                return None;
            }
            let stack = &state.players[seat as usize].grid.stacks[slot_idx];
            for (depth, gc) in stack.as_slice().iter().enumerate() {
                if !gc.face_down
                    && !registry.get(gc.card).cannot_be_dismissed()
                    && gc.card.index() == cid
                {
                    return Some((slot_idx, depth));
                }
            }
            None
        }
        _ => None,
    }
}

/// Zero-allocation legal action mask filler supporting Raccoon 2-step pile selection.
pub fn fill_legal_action_mask_v4(
    state: &GameState,
    raccoon_selected_pile: Option<u8>,
    registry: &CardRegistry,
    mask: &mut [bool; NUM_ACTIONS_V4],
) {
    mask.fill(false);
    if matches!(state.phase, Phase::FinalFlip | Phase::GameOver) {
        return;
    }

    let m_slots = state.market_slot_count();

    match state.subphase {
        SubPhase::None => {}
        SubPhase::MarketAction => {
            if state.phase != Phase::Market {
                return;
            }
            let p = &state.players[state.active_player as usize];
            if p.actions_remaining > 0 {
                for slot in 0..m_slots {
                    if state.market[slot].is_some() && p.spendable_fame >= state.market_price(slot)
                    {
                        mask[ACT_MARKET_START_V4 + slot] = true;
                    }
                }
                if p.total_owned_cards() >= MIN_DECK_SIZE_FOR_MANUAL_DISMISS {
                    for slot_idx in 0..NUM_GRID_SLOTS {
                        for (depth, gc) in p.grid.stacks[slot_idx].as_slice().iter().enumerate() {
                            if gc.face_down || !gc.card.is_valid() {
                                continue;
                            }
                            if let Some(cost) = p.grid.dismiss_cost(registry, slot_idx, depth) {
                                if p.spendable_fame >= cost {
                                    mask[ACT_GRID_TARGET_START_V4 + gc.card.index()] = true;
                                }
                            }
                        }
                    }
                }
            }
            mask[ACT_PASS_V4] = true;
        }
        SubPhase::CrowHire { .. } => {
            for slot in 0..m_slots {
                if state.market[slot].is_some() {
                    mask[ACT_MARKET_START_V4 + slot] = true;
                }
            }
            mask[ACT_PASS_V4] = true;
        }
        SubPhase::PantherDismiss { seat } => {
            let grid = &state.players[seat as usize].grid;
            let mut any = false;
            for stack in &grid.stacks {
                for gc in stack.as_slice() {
                    if !gc.face_down
                        && gc.card.is_valid()
                        && !registry.get(gc.card).cannot_be_dismissed()
                    {
                        mask[ACT_GRID_TARGET_START_V4 + gc.card.index()] = true;
                        any = true;
                    }
                }
            }
            if !any {
                mask[ACT_PASS_V4] = true;
            }
        }
        SubPhase::SkunkDismiss { seat } => {
            let grid = &state.players[seat as usize].grid;
            for stack in &grid.stacks {
                for gc in stack.as_slice() {
                    if !gc.face_down
                        && gc.card.is_valid()
                        && !registry.get(gc.card).cannot_be_dismissed()
                    {
                        mask[ACT_GRID_TARGET_START_V4 + gc.card.index()] = true;
                    }
                }
            }
            mask[ACT_PASS_V4] = true;
        }
        SubPhase::ButterflyDismiss { seat } => {
            let grid = &state.players[seat as usize].grid;
            if grid.has_face_up_card(CardId::CATERPILLAR) {
                mask[ACT_GRID_TARGET_START_V4 + CardId::CATERPILLAR.index()] = true;
            }
            mask[ACT_PASS_V4] = true;
        }
        SubPhase::AlligatorDismiss { seat, target_slot } => {
            let ts = target_slot as usize;
            if ts < NUM_GRID_SLOTS {
                let stack = &state.players[seat as usize].grid.stacks[ts];
                for gc in stack.as_slice() {
                    if !gc.face_down
                        && gc.card.is_valid()
                        && !registry.get(gc.card).cannot_be_dismissed()
                    {
                        mask[ACT_GRID_TARGET_START_V4 + gc.card.index()] = true;
                    }
                }
            }
        }
        SubPhase::RaccoonHire { .. } => {
            if let Some(owner) = effective_raccoon_pile(state, raccoon_selected_pile) {
                for ci in state.players[owner as usize].dismissed.as_slice() {
                    if ci.card.is_valid() {
                        mask[ACT_RACCOON_CARD_START_V4 + ci.card.index()] = true;
                    }
                }
            } else {
                let n = state.num_players as usize;
                let active = (state.active_player as usize) % n;
                for rel in 0..n {
                    let abs_seat = (active + rel) % n;
                    if !state.players[abs_seat].dismissed.is_empty() {
                        mask[ACT_RACCOON_PILE_START_V4 + rel] = true;
                    }
                }
            }
            mask[ACT_PASS_V4] = true;
        }
        SubPhase::HorseMarketCycle { market_slot, .. } => {
            mask[ACT_HORSE_KEEP_V4] = true;
            let ms = market_slot as usize;
            if ms < m_slots && state.market[ms].is_some() {
                mask[ACT_HORSE_DISCARD_V4] = true;
            }
        }
        SubPhase::PigPlacement { .. } => {
            let n = state.num_players as usize;
            for rel in 0..n {
                mask[ACT_PIG_START_V4 + rel] = true;
            }
            mask[ACT_PIG_TOON_DECK_V4] = true;
        }
    }
}

pub fn legal_action_mask_v4(
    state: &GameState,
    registry: &CardRegistry,
) -> [bool; NUM_ACTIONS_V4] {
    let mut mask = [false; NUM_ACTIONS_V4];
    fill_legal_action_mask_v4(state, None, registry, &mut mask);
    mask
}

pub fn action_to_index_v4(
    state: &GameState,
    action: Action,
    perspective: usize,
    _registry: &CardRegistry,
) -> Option<usize> {
    let n = state.num_players as usize;
    if n == 0 || n > MAX_PLAYERS {
        return None;
    }
    let m_slots = state.market_slot_count();

    match action {
        Action::HireMarketSlot(slot) | Action::CrowChoose(Some(slot)) => {
            (slot < m_slots).then_some(ACT_MARKET_START_V4 + slot)
        }
        Action::DismissGridCard { slot_idx, depth } => {
            if slot_idx >= NUM_GRID_SLOTS {
                return None;
            }
            let p = &state.players[state.active_player as usize];
            let gc = p.grid.stacks[slot_idx].get(depth)?;
            gc.card
                .is_valid()
                .then_some(ACT_GRID_TARGET_START_V4 + gc.card.index())
        }
        Action::TargetGridCard(Some((slot_idx, depth))) => {
            if slot_idx >= NUM_GRID_SLOTS {
                return None;
            }
            let seat = match state.subphase {
                SubPhase::PantherDismiss { seat }
                | SubPhase::SkunkDismiss { seat }
                | SubPhase::ButterflyDismiss { seat }
                | SubPhase::AlligatorDismiss { seat, .. } => seat as usize,
                _ => state.active_player as usize,
            };
            let gc = state.players[seat].grid.stacks[slot_idx].get(depth)?;
            gc.card
                .is_valid()
                .then_some(ACT_GRID_TARGET_START_V4 + gc.card.index())
        }
        Action::RaccoonChoose(Some((owner, idx))) => {
            if (owner as usize) >= n {
                return None;
            }
            let ci = state.players[owner as usize].dismissed.as_slice().get(idx)?;
            ci.card
                .is_valid()
                .then_some(ACT_RACCOON_CARD_START_V4 + ci.card.index())
        }
        Action::PigPlaceInDeck(Some(abs_seat)) => {
            if (abs_seat as usize) >= n {
                return None;
            }
            let persp = perspective % n;
            let rel = ((abs_seat as usize) + n - persp) % n;
            Some(ACT_PIG_START_V4 + rel)
        }
        Action::PigPlaceInDeck(None) => Some(ACT_PIG_TOON_DECK_V4),
        Action::HorseDiscardSlot(false) => Some(ACT_HORSE_KEEP_V4),
        Action::HorseDiscardSlot(true) => Some(ACT_HORSE_DISCARD_V4),
        Action::PassMarketTurn
        | Action::CrowChoose(None)
        | Action::TargetGridCard(None)
        | Action::RaccoonChoose(None) => Some(ACT_PASS_V4),
        Action::UndoLast => None,
    }
}

pub fn index_to_action_v4_with_raccoon(
    state: &GameState,
    idx: usize,
    perspective: usize,
    raccoon_selected_pile: Option<u8>,
    registry: &CardRegistry,
) -> Option<Action> {
    if idx >= NUM_ACTIONS_V4 {
        return None;
    }
    let n = state.num_players as usize;
    if n == 0 || n > MAX_PLAYERS {
        return None;
    }
    let m_slots = state.market_slot_count();

    match state.subphase {
        SubPhase::MarketAction => {
            if idx < ACT_GRID_TARGET_START_V4 {
                let slot = idx - ACT_MARKET_START_V4;
                (slot < m_slots).then_some(Action::HireMarketSlot(slot))
            } else if idx < ACT_RACCOON_CARD_START_V4 {
                let cid = idx - ACT_GRID_TARGET_START_V4;
                let (slot_idx, depth) = resolve_grid_target_v4(state, registry, cid)?;
                Some(Action::DismissGridCard { slot_idx, depth })
            } else if idx == ACT_PASS_V4 {
                Some(Action::PassMarketTurn)
            } else {
                None
            }
        }
        SubPhase::CrowHire { .. } => {
            if idx < ACT_GRID_TARGET_START_V4 {
                let slot = idx - ACT_MARKET_START_V4;
                (slot < m_slots).then_some(Action::CrowChoose(Some(slot)))
            } else if idx == ACT_PASS_V4 {
                Some(Action::CrowChoose(None))
            } else {
                None
            }
        }
        SubPhase::PantherDismiss { .. }
        | SubPhase::SkunkDismiss { .. }
        | SubPhase::ButterflyDismiss { .. }
        | SubPhase::AlligatorDismiss { .. } => {
            if (ACT_GRID_TARGET_START_V4..ACT_RACCOON_CARD_START_V4).contains(&idx) {
                let cid = idx - ACT_GRID_TARGET_START_V4;
                let (slot_idx, depth) = resolve_grid_target_v4(state, registry, cid)?;
                Some(Action::TargetGridCard(Some((slot_idx, depth))))
            } else if idx == ACT_PASS_V4 {
                if matches!(state.subphase, SubPhase::AlligatorDismiss { .. }) {
                    None
                } else {
                    Some(Action::TargetGridCard(None))
                }
            } else {
                None
            }
        }
        SubPhase::RaccoonHire { .. } => {
            if idx == ACT_PASS_V4 {
                return Some(Action::RaccoonChoose(None));
            }
            if (ACT_RACCOON_CARD_START_V4..ACT_PIG_START_V4).contains(&idx) {
                let owner = effective_raccoon_pile(state, raccoon_selected_pile)?;
                let cid = idx - ACT_RACCOON_CARD_START_V4;
                for (d_idx, ci) in state.players[owner as usize]
                    .dismissed
                    .as_slice()
                    .iter()
                    .enumerate()
                {
                    if ci.card.index() == cid {
                        return Some(Action::RaccoonChoose(Some((owner, d_idx))));
                    }
                }
            }
            None
        }
        SubPhase::HorseMarketCycle { .. } => {
            if idx == ACT_HORSE_KEEP_V4 {
                Some(Action::HorseDiscardSlot(false))
            } else if idx == ACT_HORSE_DISCARD_V4 {
                Some(Action::HorseDiscardSlot(true))
            } else {
                None
            }
        }
        SubPhase::PigPlacement { .. } => {
            if idx == ACT_PIG_TOON_DECK_V4 {
                Some(Action::PigPlaceInDeck(None))
            } else if (ACT_PIG_START_V4..ACT_PIG_TOON_DECK_V4).contains(&idx) {
                let rel = idx - ACT_PIG_START_V4;
                if rel >= n {
                    return None;
                }
                let persp = perspective % n;
                let abs_seat = (persp + rel) % n;
                Some(Action::PigPlaceInDeck(Some(abs_seat as u8)))
            } else {
                None
            }
        }
        SubPhase::None => None,
    }
}

pub fn index_to_action_v4(
    state: &GameState,
    idx: usize,
    perspective: usize,
    registry: &CardRegistry,
) -> Option<Action> {
    index_to_action_v4_with_raccoon(state, idx, perspective, None, registry)
}

/// 14 verified static rules properties per card (`[60, 14]`):
/// 0: `rank/25`, 1: `base_fame/10`, 2: `is_s1`, 3: `is_s2`, 4: `is_starter`,
/// 5: `cannot_flip`, 6: `cannot_dismiss`, 7: `has_on_flip`, 8: `has_on_hire`,
/// 9: `has_on_dismiss`, 10: `has_after_mkt`, 11: `has_coupling`,
/// 12: `copy_count/6`, 13: `is_positional_or_stacker`.
pub fn static_card_props_v4(registry: &CardRegistry) -> [[f32; STATIC_CARD_PROPS_DIM_V4]; CARD_BINS_V4] {
    let mut out = [[0.0f32; STATIC_CARD_PROPS_DIM_V4]; CARD_BINS_V4];
    for cid_idx in 0..CARD_BINS_V4 {
        let def = registry.get(CardId(cid_idx as u8));
        let is_pos_or_stacker = matches!(
            def.on_flip,
            OnFlipKind::StackOnPrevious
                | OnFlipKind::StackNextOnSelf
                | OnFlipKind::FlipPreviousAndStackOnIt
                | OnFlipKind::StackAboveIfLowerRow
                | OnFlipKind::MoveSelfAboveIfUpperRow
                | OnFlipKind::PlaceNextAboveIfUpperRow
                | OnFlipKind::ReturnSelfIfMiddleColumn
                | OnFlipKind::StackOnFirstRabbitOrFaceDown
                | OnFlipKind::DismissTopDeckStackTopToon
        ) || matches!(
            def.check_fame,
            CheckFameKind::PerUniqueAdjacent(_)
                | CheckFameKind::IfInLowerRow(_)
                | CheckFameKind::IfInUpperRow(_)
                | CheckFameKind::IfInMiddleCol(_)
                | CheckFameKind::IfAllAdjacentRankLte { .. }
                | CheckFameKind::CopyOneAdjacentCardFame
                | CheckFameKind::PerCardInColumnAbove(_)
                | CheckFameKind::PerCardInColumnBelow(_)
                | CheckFameKind::IfAdjacentToFish(_)
                | CheckFameKind::PerAdjacentOddRank(_)
        ) || matches!(
            def.after_market,
            AfterMarketKind::DismissSelfIfLowerRow
                | AfterMarketKind::DismissAdjacentRight
                | AfterMarketKind::DismissSelfIfFirstOrLastSlot
        ) || matches!(
            def.market_cost,
            MarketCostKind::AdjacentDismissCost(_) | MarketCostKind::SameStackDismissDiscount(_)
        );

        out[cid_idx] = [
            (def.rank as f32) / 25.0,
            (def.effective_base_fame() as f32) / 10.0,
            if def.season == 1 { 1.0 } else { 0.0 },
            if def.season == 2 { 1.0 } else { 0.0 },
            if def.is_starter { 1.0 } else { 0.0 },
            if def.cannot_be_flipped() { 1.0 } else { 0.0 },
            if def.cannot_be_dismissed() { 1.0 } else { 0.0 },
            if def.on_flip != OnFlipKind::None { 1.0 } else { 0.0 },
            if def.on_hire != OnHireKind::None { 1.0 } else { 0.0 },
            if def.on_dismiss != OnDismissKind::None { 1.0 } else { 0.0 },
            if def.after_market != AfterMarketKind::None { 1.0 } else { 0.0 },
            if is_coupling_card_v4(def.id) { 1.0 } else { 0.0 },
            (def.card_count.unwrap_or(1) as f32) / 6.0,
            if is_pos_or_stacker { 1.0 } else { 0.0 },
        ];
    }
    out
}

/// Result of a 3-step `AfterMarket` dry-run on a single player's grid:
/// 1. Groundhog (`slot 6 | 11`) & Donkey (`lower row`)
/// 2. Vulture (lowest-rank face-up dismissible card)
/// 3. Alligator (adjacent right stack face-up dismissible card)
struct AfterMarketDryRun {
    dismissed_cards: [CardId; 16],
    dismissed_tags: [u16; 16],
    len: usize,
}

impl AfterMarketDryRun {
    #[inline]
    fn contains_tag(&self, tag: u16) -> bool {
        let mut i = 0;
        while i < self.len {
            if self.dismissed_tags[i] == tag {
                return true;
            }
            i += 1;
        }
        false
    }
}

/// Assigns unique synthetic tags (`1..`) to every card in `grid` and runs the 3-step `AfterMarket`
/// dry-run. Optionally removes `(remove_slot, remove_depth)` first before scanning triggers.
fn dry_run_after_market(
    src_grid: &PlayerGrid,
    registry: &CardRegistry,
    remove_first: Option<(usize, usize)>,
) -> (AfterMarketDryRun, [[u16; 12]; NUM_GRID_SLOTS]) {
    let mut grid = *src_grid;
    let mut tag_map = [[0u16; 12]; NUM_GRID_SLOTS];
    let mut next_tag: u16 = 1;
    for s_idx in 0..NUM_GRID_SLOTS {
        let slen = grid.stacks[s_idx].len();
        for d_idx in 0..slen {
            if let Some(gc) = grid.stacks[s_idx].get_mut(d_idx) {
                gc.instance_id = next_tag;
                tag_map[s_idx][d_idx] = next_tag;
                next_tag = next_tag.saturating_add(1);
            }
        }
    }

    if let Some((rs, rd)) = remove_first {
        let _ = grid.stacks[rs].remove_at(rd);
    }

    let mut out = AfterMarketDryRun {
        dismissed_cards: [CardId::NONE; 16],
        dismissed_tags: [0u16; 16],
        len: 0,
    };

    // Scan triggers from the pre-resolution grid snapshot (matching `GameState::resolve_after_market`).
    let mut gd_targets: [(usize, usize); 12] = [(0, 0); 12];
    let mut gd_len = 0usize;
    let mut vulture_count = 0usize;
    let mut alligator_targets: [usize; 6] = [0; 6];
    let mut alli_len = 0usize;

    for s_idx in 0..NUM_GRID_SLOTS {
        for (d_idx, gc) in grid.stacks[s_idx].as_slice().iter().enumerate() {
            if gc.face_down || !gc.card.is_valid() {
                continue;
            }
            match registry.get(gc.card).after_market {
                AfterMarketKind::DismissSelfIfFirstOrLastSlot => {
                    if (s_idx == MAIN_SLOT_START || s_idx == NUM_GRID_SLOTS - 1)
                        && gd_len < gd_targets.len()
                    {
                        gd_targets[gd_len] = (s_idx, d_idx);
                        gd_len += 1;
                    }
                }
                AfterMarketKind::DismissSelfIfLowerRow => {
                    if is_lower_row(s_idx) && gd_len < gd_targets.len() {
                        gd_targets[gd_len] = (s_idx, d_idx);
                        gd_len += 1;
                    }
                }
                AfterMarketKind::DismissLowestRankInGrid => {
                    vulture_count += 1;
                }
                AfterMarketKind::DismissAdjacentRight => {
                    if slot_col(s_idx) < 2 && alli_len < alligator_targets.len() {
                        alligator_targets[alli_len] = s_idx + 1;
                        alli_len += 1;
                    }
                }
                AfterMarketKind::None => {}
            }
        }
    }

    // Step 1: Groundhog & Donkey (reverse order so stack depths stay valid).
    for i in (0..gd_len).rev() {
        let (s_idx, d_idx) = gd_targets[i];
        if let Some(gc) = grid.stacks[s_idx].remove_at(d_idx) {
            if out.len < out.dismissed_cards.len() {
                out.dismissed_cards[out.len] = gc.card;
                out.dismissed_tags[out.len] = gc.instance_id;
                out.len += 1;
            }
        }
    }

    // Step 2: Vultures (lowest-rank face-up dismissible card).
    for _ in 0..vulture_count {
        if let Some((low_s, low_d)) = grid.find_lowest_rank_face_up(registry, None, true) {
            if let Some(gc) = grid.stacks[low_s].remove_at(low_d) {
                if out.len < out.dismissed_cards.len() {
                    out.dismissed_cards[out.len] = gc.card;
                    out.dismissed_tags[out.len] = gc.instance_id;
                    out.len += 1;
                }
            }
        }
    }

    // Step 3: Alligators (adjacent right stack; deterministic lowest-rank dismissible when multiple distinct).
    for i in 0..alli_len {
        let ts = alligator_targets[i];
        let stack = grid.stacks[ts].as_slice();
        let mut first_card: Option<CardId> = None;
        let mut has_distinct = false;
        let mut top_dismissible: Option<usize> = None;
        let mut best_low: Option<(u8, usize)> = None;
        for (d, c) in stack.iter().enumerate() {
            if !c.face_down && c.card.is_valid() && !registry.get(c.card).cannot_be_dismissed() {
                top_dismissible = Some(d);
                let r = registry.get(c.card).rank;
                if best_low.map_or(true, |(br, _)| r < br) {
                    best_low = Some((r, d));
                }
                if let Some(fc) = first_card {
                    if fc != c.card {
                        has_distinct = true;
                    }
                } else {
                    first_card = Some(c.card);
                }
            }
        }
        let chosen_d = if has_distinct {
            best_low.map(|(_, d)| d)
        } else {
            top_dismissible
        };
        if let Some(d) = chosen_d {
            if let Some(gc) = grid.stacks[ts].remove_at(d) {
                if out.len < out.dismissed_cards.len() {
                    out.dismissed_cards[out.len] = gc.card;
                    out.dismissed_tags[out.len] = gc.instance_id;
                    out.len += 1;
                }
            }
        }
    }

    (out, tag_map)
}

#[inline]
fn ctx_without_market_slot_mp(
    base_ctx: DeckEvalContext,
    state: &GameState,
    summaries: &[DeckSummary; MAX_PLAYERS],
    seat: usize,
    removed_slot: usize,
    removed_card: CardId,
) -> DeckEvalContext {
    if !matches!(
        removed_card,
        CardId::DOG | CardId::HEN | CardId::ROOSTER | CardId::CAMEL
    ) {
        return base_ctx;
    }

    let n = state.num_players as usize;
    let m_slots = state.market_slot_count();
    let mut dog = false;
    let mut hr = false;
    let mut mkt_camels = 0u32;

    for s in 0..m_slots {
        if s == removed_slot {
            continue;
        }
        if let Some(ci) = state.market[s] {
            match ci.card {
                CardId::DOG => dog = true,
                CardId::HEN | CardId::ROOSTER => hr = true,
                CardId::CAMEL => mkt_camels += 1,
                _ => {}
            }
        }
    }

    let mut max_other_camels = mkt_camels as f32;
    for o in 0..n {
        if o == seat {
            continue;
        }
        let os = &summaries[o];
        if os.counts[CardId::DOG.index()] > 0 {
            dog = true;
        }
        if os.counts[CardId::HEN.index()] > 0 || os.counts[CardId::ROOSTER.index()] > 0 {
            hr = true;
        }
        let opp_camels = os.counts[CardId::CAMEL.index()] as f32;
        if opp_camels > 0.0 {
            let opp_total = (os.total_cards.max(1)) as f32;
            let exp_opp_camels = opp_camels * (6.0 / opp_total).min(1.0);
            if exp_opp_camels > max_other_camels {
                max_other_camels = exp_opp_camels;
            }
        }
    }

    DeckEvalContext {
        dog_in_market_or_other: dog,
        hen_or_rooster_in_market_or_other: hr,
        max_other_camels,
        e_unseen_toon_fame: base_ctx.e_unseen_toon_fame,
        has_unseen_toon: base_ctx.has_unseen_toon,
    }
}

#[inline]
fn seat_has_s1_starter(summary: &DeckSummary, season: Season) -> bool {
    let mut s1 = 0u16;
    let mut s2 = 0u16;
    for i in 0..5 {
        s1 += (summary.counts[i] as u16) + (summary.dismissed_counts[i] as u16);
        s2 += (summary.counts[30 + i] as u16) + (summary.dismissed_counts[30 + i] as u16);
    }
    if s1 > 0 || s2 > 0 {
        s1 >= s2
    } else {
        season == Season::Season1
    }
}

fn encode_observation_v4_core(
    state: &GameState,
    perspective: usize,
    raccoon_selected_pile: Option<u8>,
    is_afterstate: bool,
    registry: &CardRegistry,
    structural_only: bool,
    out: &mut ObsV4,
) {
    out.clear();

    let n = (state.num_players as usize).clamp(1, MAX_PLAYERS);
    let persp = perspective % n;
    let first = (state.first_player as usize) % n;
    let next_first = (first + 1) % n;
    let active_abs = (state.active_player as usize) % n;
    let n_f = n as f32;
    let rank_denom = (n.saturating_sub(1)).max(1) as f32;

    out.active_seats = n as u8;

    // Precompute per-seat DeckSummary and (when !structural_only) DeckEvalContext & FameMoments.
    let mut summaries = [DeckSummary::empty(); MAX_PLAYERS];
    let mut ctxs = [DeckEvalContext::default(); MAX_PLAYERS];
    let mut moments = [FameMoments::default(); MAX_PLAYERS];

    for rel_s in 0..n {
        let abs_seat = (persp + rel_s) % n;
        summaries[abs_seat] = DeckSummary::from_player(&state.players[abs_seat], registry);
    }
    if !structural_only {
        for rel_s in 0..n {
            let abs_seat = (persp + rel_s) % n;
            ctxs[abs_seat] = DeckEvalContext::from_state_for_seat(state, abs_seat, registry);
            moments[abs_seat] = summaries[abs_seat].eval_fame_moments(&ctxs[abs_seat], registry);
        }
    }

    // 1 & 2. `seat_cards: [8, 4, 60]` and `seat_scalars: [8, 32]`.
    for rel_s in 0..n {
        let abs_seat = (persp + rel_s) % n;
        let p = &state.players[abs_seat];
        let summary = &summaries[abs_seat];

        let sc_base = rel_s * 4 * CARD_BINS_V4;
        let ch0_off = sc_base;
        let ch1_off = sc_base + CARD_BINS_V4;
        let ch2_off = sc_base + 2 * CARD_BINS_V4;
        let ch3_off = sc_base + 3 * CARD_BINS_V4;

        for cid in 0..CARD_BINS_V4 {
            out.seat_cards[ch0_off + cid] = summary.counts[cid];
            out.seat_cards[ch2_off + cid] = summary.dismissed_counts[cid];
        }
        for i in 0..p.deck.len() {
            if let Some(ci) = p.deck.get(i) {
                if ci.card.is_valid() {
                    let idx = ch1_off + ci.card.index();
                    out.seat_cards[idx] = out.seat_cards[idx].saturating_add(1);
                }
            }
        }

        let mut free_after_mkt_cnt = 0u16;
        let mut min_dismiss_cost: Option<i16> = None;
        let can_manual_dismiss = p.total_owned_cards() >= MIN_DECK_SIZE_FOR_MANUAL_DISMISS;

        for slot_idx in 0..NUM_GRID_SLOTS {
            for (depth, gc) in p.grid.stacks[slot_idx].as_slice().iter().enumerate() {
                if gc.face_down || !gc.card.is_valid() {
                    continue;
                }
                let idx = ch3_off + gc.card.index();
                out.seat_cards[idx] = out.seat_cards[idx].saturating_add(1);

                if registry.get(gc.card).after_market != AfterMarketKind::None {
                    free_after_mkt_cnt += 1;
                }
                if can_manual_dismiss {
                    if let Some(cost) = p.grid.dismiss_cost(registry, slot_idx, depth) {
                        min_dismiss_cost = Some(match min_dismiss_cost {
                            Some(cur) => cur.min(cost),
                            None => cost,
                        });
                    }
                }
            }
        }

        let row = &mut out.seat_scalars[rel_s * F_SEAT_SCALARS_V4..(rel_s + 1) * F_SEAT_SCALARS_V4];
        let total_deck = summary.total_cards as usize;
        let d_f = (total_deck.max(1)) as f32;

        // 0..11 (11 legacy)
        row[0] = if is_afterstate {
            0.0
        } else if abs_seat == active_abs {
            1.0
        } else {
            0.0
        };
        row[1] = if p.acted_this_market { 1.0 } else { 0.0 };
        row[2] = if abs_seat == first { 1.0 } else { 0.0 };
        row[3] = (((abs_seat + n - first) % n) as f32) / rank_denom;
        row[4] = (((abs_seat + n - next_first) % n) as f32) / rank_denom;
        row[5] = (p.spendable_fame as f32) / 30.0;
        row[6] = (p.actions_remaining as f32) / 3.0;
        row[7] = if state.critics_choice == Some(abs_seat as u8) {
            1.0
        } else {
            0.0
        };
        row[8] = (total_deck as f32) / 20.0;
        row[9] = (6.0 / d_f).min(1.0);
        row[10] = (p.dismissed.len() as f32) / 20.0;

        // 11..26 (15 exact structural)
        let has_coupling = summary.counts[CardId::MONGOOSE.index()] > 0
            || summary.counts[CardId::SNAKE.index()] > 0
            || summary.counts[CardId::DOG.index()] > 0
            || summary.counts[CardId::CAMEL.index()] > 0
            || summary.counts[CardId::FOX.index()] > 0;

        row[11] = (summary.unique_cards as f32) / d_f;
        row[12] = (summary.dup_pairs as f32) / 6.0;
        row[13] = (summary.rank_lte_13 as f32) / d_f;
        row[14] = (summary.rank_gte_6 as f32) / d_f;
        row[15] = (summary.rank_gt_16 as f32) / d_f;
        row[16] = (summary.odd_rank as f32) / d_f;
        row[17] = (summary.unflippable as f32) / d_f;
        row[18] = (summary.fish_count as f32) / 6.0;
        row[19] = ((summary.flip_1_enablers + summary.flip_2_enablers) as f32) / d_f;
        row[20] = (summary.starters_in_deck as f32) / 6.0;
        row[21] = (summary.dismissed_starters as f32) / 6.0;
        row[22] = (summary.dismissed_pairs as f32) / 6.0;
        row[23] = if has_coupling { 1.0 } else { 0.0 };
        row[24] = (free_after_mkt_cnt as f32) / 3.0;
        row[25] = match min_dismiss_cost {
            Some(c) => (c as f32) / 5.0,
            None => 1.0,
        };

        // 26..32 (6 smooth analytical EV — zeroed in structural_only mode)
        if !structural_only {
            let m = moments[abs_seat];
            let mut best_opp_ev = f32::NEG_INFINITY;
            for o_rel in 0..n {
                let o_abs = (persp + o_rel) % n;
                if o_abs != abs_seat && moments[o_abs].mean_fame > best_opp_ev {
                    best_opp_ev = moments[o_abs].mean_fame;
                }
            }
            let ev_vs_best_opp = if best_opp_ev.is_finite() {
                m.mean_fame - best_opp_ev
            } else {
                0.0
            };
            row[26] = m.mean_fame / 30.0;
            row[27] = m.std_fame / 15.0;
            row[28] = m.p_ge_30;
            row[29] = m.k_draw / 12.0;
            row[30] = m.p_fd;
            row[31] = ev_vs_best_opp / 15.0;
        }
    }

    // Legal action mask (only for decision states).
    let mut legal_mask = [false; NUM_ACTIONS_V4];
    if !is_afterstate {
        fill_legal_action_mask_v4(state, raccoon_selected_pile, registry, &mut legal_mask);
    }

    // 3, 4, 5. `mkt_cards`, `mkt_mask`, `mkt_scalars: [7, 16]`.
    let m_slots = state.market_slot_count();
    let hero_seat = persp;
    let hero_fame = state.players[hero_seat].spendable_fame;
    let hero_summary = &summaries[hero_seat];
    let hero_owns_deer = hero_summary.counts[CardId::DEER.index()] > 0;
    let hero_owns_lion = hero_summary.counts[CardId::LION.index()] > 0;

    let next_opp_seat = {
        let cand = (hero_seat + 1) % n;
        if cand != hero_seat && !state.players[cand].acted_this_market {
            Some(cand)
        } else {
            None
        }
    };

    let mut hero_can_afford_any_market = false;
    let mut max_legal_delta_ev = f32::NEG_INFINITY;

    for s in 0..m_slots {
        out.mkt_mask[s] = 1;
        let Some(ci) = state.market[s] else {
            out.mkt_cards[s] = EMPTY_CARD_ID_V4;
            continue;
        };
        if !ci.card.is_valid() {
            out.mkt_cards[s] = EMPTY_CARD_ID_V4;
            continue;
        }
        out.mkt_cards[s] = ci.card.0;

        let def = registry.get(ci.card);
        let price = state.market_price(s);
        let active_can_afford = hero_fame >= price;
        if active_can_afford {
            hero_can_afford_any_market = true;
        }

        let mut yet_afford = 0usize;
        let mut opp_owns_max = 0u8;
        for o_rel in 1..n {
            let o_abs = (persp + o_rel) % n;
            if !state.players[o_abs].acted_this_market
                && state.players[o_abs].spendable_fame >= price
            {
                yet_afford += 1;
            }
            let c = summaries[o_abs].counts[ci.card.index()];
            if c > opp_owns_max {
                opp_owns_max = c;
            }
        }

        let hero_owns_copy = hero_summary.counts[ci.card.index()] > 0;
        let on_hire_tempo = matches!(
            ci.card,
            CardId::PEACOCK
                | CardId::PANTHER
                | CardId::RACCOON
                | CardId::BUTTERFLY
                | CardId::HORSE
                | CardId::SNAKE
        );
        let breaks_deer_or_lion =
            (hero_owns_deer && hero_owns_copy) || (hero_owns_lion && def.rank > 16);

        let mrow = &mut out.mkt_scalars[s * F_MKT_SCALARS_V4..(s + 1) * F_MKT_SCALARS_V4];
        // 0..7 (7 legacy)
        mrow[0] = 1.0;
        mrow[1] = (price as f32) / 15.0;
        mrow[2] = if active_can_afford { 1.0 } else { 0.0 };
        mrow[3] = match next_opp_seat {
            Some(o) if state.players[o].spendable_fame >= price => 1.0,
            _ => 0.0,
        };
        mrow[4] = (yet_afford as f32) / n_f;
        mrow[5] = (def.rank as f32) / 25.0;
        mrow[6] = (def.effective_base_fame() as f32) / 10.0;

        // 7..13 (6 exact structural)
        mrow[7] = if hero_owns_copy { 1.0 } else { 0.0 };
        mrow[8] = (opp_owns_max as f32) / 3.0;
        mrow[9] = if def.rank <= 16 { 1.0 } else { 0.0 };
        mrow[10] = ((price as f32) / (hero_fame.max(1) as f32)).clamp(0.0, 1.0);
        mrow[11] = if on_hire_tempo { 1.0 } else { 0.0 };
        mrow[12] = if breaks_deer_or_lion { 1.0 } else { 0.0 };

        // 13..16 (3 smooth analytical EV — zeroed in structural_only mode)
        if !structural_only {
            let hero_ctx_after = ctx_without_market_slot_mp(
                ctxs[hero_seat],
                state,
                &summaries,
                hero_seat,
                s,
                ci.card,
            );
            let after_m = hero_summary
                .with_added(ci.card, registry)
                .eval_fame_moments(&hero_ctx_after, registry);
            let delta_ev_fame = after_m.mean_fame - moments[hero_seat].mean_fame;
            let delta_p_ge_30 = after_m.p_ge_30 - moments[hero_seat].p_ge_30;

            let denial_ev = match next_opp_seat {
                Some(opp) if state.players[opp].spendable_fame >= price => {
                    let opp_ctx_after = ctx_without_market_slot_mp(
                        ctxs[opp], state, &summaries, opp, s, ci.card,
                    );
                    let opp_after_m = summaries[opp]
                        .with_added(ci.card, registry)
                        .eval_fame_moments(&opp_ctx_after, registry);
                    opp_after_m.mean_fame - moments[opp].mean_fame
                }
                _ => 0.0,
            };

            mrow[13] = delta_ev_fame / 10.0;
            mrow[14] = delta_p_ge_30;
            mrow[15] = denial_ev / 10.0;

            if !is_afterstate && legal_mask[ACT_MARKET_START_V4 + s] && delta_ev_fame > max_legal_delta_ev
            {
                max_legal_delta_ev = delta_ev_fame;
            }
        }
    }

    // 6. `unseen_cards: [60]`.
    for ci in state.toon_deck.as_slice() {
        if ci.card.is_valid() {
            let idx = ci.card.index();
            out.unseen_cards[idx] = out.unseen_cards[idx].saturating_add(1);
        }
    }

    // 8. `obs_dismiss: [60, 4]` (zero at afterstates and for non-dismissible CardIds).
    if !is_afterstate {
        let dismiss_seat_opt = match state.subphase {
            SubPhase::MarketAction if state.phase == Phase::Market => Some(active_abs),
            SubPhase::PantherDismiss { seat }
            | SubPhase::SkunkDismiss { seat }
            | SubPhase::ButterflyDismiss { seat }
            | SubPhase::AlligatorDismiss { seat, .. } => Some((seat as usize) % n),
            _ => None,
        };

        if let Some(d_seat) = dismiss_seat_opt {
            let is_free_subphase = !matches!(state.subphase, SubPhase::MarketAction);
            let p_grid = &state.players[d_seat].grid;

            // Baseline 3-step AfterMarket dry-run on unmodified grid.
            let (base_am, base_tags) = dry_run_after_market(p_grid, registry, None);
            let base_post_am_ev = if !structural_only {
                let mut base_post_sum = summaries[d_seat];
                for i in 0..base_am.len {
                    base_post_sum = base_post_sum.with_dismissed(base_am.dismissed_cards[i], registry);
                }
                base_post_sum
                    .eval_fame_moments(&ctxs[d_seat], registry)
                    .mean_fame
            } else {
                0.0
            };

            for cid in 0..CARD_BINS_V4 {
                let Some((slot_idx, depth)) = resolve_grid_target_v4(state, registry, cid) else {
                    continue;
                };
                let exact_cost = if is_free_subphase {
                    0.0
                } else {
                    (p_grid.dismiss_cost(registry, slot_idx, depth).unwrap_or(5) as f32) / 5.0
                };
                let target_tag = base_tags[slot_idx][depth];
                let will_auto_dismiss = if target_tag != 0 && base_am.contains_tag(target_tag) {
                    1.0
                } else {
                    0.0
                };
                let has_on_dismiss =
                    if registry.get(CardId(cid as u8)).on_dismiss != OnDismissKind::None {
                        1.0
                    } else {
                        0.0
                    };

                let cascade_delta_ev = if !structural_only {
                    let (mod_am, _) =
                        dry_run_after_market(p_grid, registry, Some((slot_idx, depth)));
                    let mut mod_sum = summaries[d_seat].with_dismissed(CardId(cid as u8), registry);
                    for i in 0..mod_am.len {
                        mod_sum = mod_sum.with_dismissed(mod_am.dismissed_cards[i], registry);
                    }
                    let mod_ev = mod_sum
                        .eval_fame_moments(&ctxs[d_seat], registry)
                        .mean_fame;
                    let delta = mod_ev - base_post_am_ev;
                    if legal_mask[ACT_GRID_TARGET_START_V4 + cid] && delta > max_legal_delta_ev {
                        max_legal_delta_ev = delta;
                    }
                    delta / 10.0
                } else {
                    0.0
                };

                let dbase = cid * F_DISMISS_V4;
                out.obs_dismiss[dbase] = exact_cost;
                out.obs_dismiss[dbase + 1] = will_auto_dismiss;
                out.obs_dismiss[dbase + 2] = has_on_dismiss;
                out.obs_dismiss[dbase + 3] = cascade_delta_ev;
            }
        }
    }

    // 7. `global_scalars: [48]`.
    let g = &mut out.global_scalars;
    g[0] = (state.toon_deck.len() as f32) / 110.0;
    match state.season {
        Season::Season1 => g[1] = 1.0,
        Season::Season2 => g[2] = 1.0,
        Season::Combined => g[3] = 1.0,
    }
    g[4] = if state.include_pig { 1.0 } else { 0.0 };
    g[5] = (m_slots as f32) / (MARKET_SLOTS_V4 as f32);
    g[6] = if state.final_flip_triggered { 1.0 } else { 0.0 };
    g[7] = if is_afterstate { 1.0 } else { 0.0 };
    g[8] = if n == 2 { 1.0 } else { 0.0 };
    g[9] = (state.round as f32) / 10.0;
    g[10] = 1.0 / n_f;
    g[11] = n_f / (MAX_PLAYERS as f32);

    if !is_afterstate {
        let sub = rl_subphase_of(state, raccoon_selected_pile);
        g[12 + (sub as usize)] = 1.0;

        if let SubPhase::HorseMarketCycle { market_slot, .. } = state.subphase {
            let ms = market_slot as usize;
            if ms < MARKET_SLOTS_V4 {
                g[22 + ms] = 1.0;
            }
        }

        if let Some(owner) = effective_raccoon_pile(state, raccoon_selected_pile) {
            let rel = ((owner as usize) + n - persp) % n;
            g[29 + rel] = 1.0;
        }
    }

    g[37] = if seat_has_s1_starter(hero_summary, state.season) {
        1.0
    } else {
        0.0
    };

    // 38..41 (3 exact structural)
    if !is_afterstate {
        let mut hero_can_afford_any_dismiss = false;
        let hp = &state.players[hero_seat];
        if hp.total_owned_cards() >= MIN_DECK_SIZE_FOR_MANUAL_DISMISS {
            'dismiss_scan: for slot_idx in 0..NUM_GRID_SLOTS {
                for (depth, gc) in hp.grid.stacks[slot_idx].as_slice().iter().enumerate() {
                    if gc.face_down {
                        continue;
                    }
                    if let Some(cost) = hp.grid.dismiss_cost(registry, slot_idx, depth) {
                        if hp.spendable_fame >= cost {
                            hero_can_afford_any_dismiss = true;
                            break 'dismiss_scan;
                        }
                    }
                }
            }
        }
        if !hero_can_afford_any_dismiss
            && matches!(
                state.subphase,
                SubPhase::PantherDismiss { .. }
                    | SubPhase::SkunkDismiss { .. }
                    | SubPhase::ButterflyDismiss { .. }
                    | SubPhase::AlligatorDismiss { .. }
            )
        {
            for cid in 0..CARD_BINS_V4 {
                if legal_mask[ACT_GRID_TARGET_START_V4 + cid] {
                    hero_can_afford_any_dismiss = true;
                    break;
                }
            }
        }

        let mut num_legal_non_pass = 0usize;
        for i in 0..ACT_PASS_V4 {
            if legal_mask[i] {
                num_legal_non_pass += 1;
            }
        }

        g[38] = if hero_can_afford_any_market { 1.0 } else { 0.0 };
        g[39] = if hero_can_afford_any_dismiss { 1.0 } else { 0.0 };
        g[40] = (num_legal_non_pass as f32) / 12.0;
    }

    // 41..48 (7 smooth analytical EV — zeroed in structural_only mode)
    if !structural_only {
        let hero_m = moments[hero_seat];
        let mut max_opp_p30 = 0.0f32;
        let mut prod_opp_no_30 = 1.0f32;
        let mut max_all_ev = hero_m.mean_fame;
        let mut opps_yet_to_act = 0usize;

        for o_rel in 1..n {
            let o_abs = (persp + o_rel) % n;
            let om = moments[o_abs];
            if om.p_ge_30 > max_opp_p30 {
                max_opp_p30 = om.p_ge_30;
            }
            prod_opp_no_30 *= (1.0 - om.p_ge_30).clamp(0.0, 1.0);
            if om.mean_fame > max_all_ev {
                max_all_ev = om.mean_fame;
            }
            if !state.players[o_abs].acted_this_market {
                opps_yet_to_act += 1;
            }
        }

        let p_any_opp_30 = (1.0 - prod_opp_no_30).clamp(0.0, 1.0);
        let p_any_30 = (1.0 - prod_opp_no_30 * (1.0 - hero_m.p_ge_30).clamp(0.0, 1.0)).clamp(0.0, 1.0);

        g[41] = max_opp_p30;
        g[42] = p_any_opp_30;
        g[43] = p_any_30;
        g[44] = (30.0 - hero_m.mean_fame) / 15.0;
        g[45] = (max_all_ev - hero_m.mean_fame) / 15.0;
        g[46] = (opps_yet_to_act as f32) / rank_denom;
        g[47] = if !is_afterstate && max_legal_delta_ev.is_finite() {
            max_legal_delta_ev / 10.0
        } else {
            0.0
        };
    }
}

pub fn encode_observation_v4_with_raccoon_into(
    state: &GameState,
    perspective: usize,
    raccoon_selected_pile: Option<u8>,
    registry: &CardRegistry,
    structural_only: bool,
    out: &mut ObsV4,
) {
    encode_observation_v4_core(
        state,
        perspective,
        raccoon_selected_pile,
        false,
        registry,
        structural_only,
        out,
    );
}

pub fn encode_observation_v4_into(
    state: &GameState,
    perspective: usize,
    registry: &CardRegistry,
    structural_only: bool,
    out: &mut ObsV4,
) {
    encode_observation_v4_core(
        state,
        perspective,
        None,
        false,
        registry,
        structural_only,
        out,
    );
}

pub fn encode_observation_v4(
    state: &GameState,
    perspective: usize,
    registry: &CardRegistry,
    structural_only: bool,
) -> ObsV4 {
    let mut out = ObsV4::zeroed();
    encode_observation_v4_into(state, perspective, registry, structural_only, &mut out);
    out
}

/// Encodes a pre-Flip Afterstate enforcing the exact `V_after` canonical equivariance invariant:
/// - `perspective = state.first_player as usize`
/// - `seat_scalars[s][0]` (`is_active`) = `0.0` for all `s`
/// - `global_scalars[7]` (`is_afterstate`) = `1.0`
/// - `subphase_onehot`, `horse_slot_onehot`, `raccoon_pile_onehot`, and `obs_dismiss` zeroed
pub fn encode_afterstate_observation_v4_into(
    state: &GameState,
    registry: &CardRegistry,
    structural_only: bool,
    out: &mut ObsV4,
) {
    encode_observation_v4_core(
        state,
        state.first_player as usize,
        None,
        true,
        registry,
        structural_only,
        out,
    );
}

pub fn encode_afterstate_observation_v4(
    state: &GameState,
    registry: &CardRegistry,
    structural_only: bool,
) -> ObsV4 {
    let mut out = ObsV4::zeroed();
    encode_afterstate_observation_v4_into(state, registry, structural_only, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::CardInstance;
    use crate::grid::GridCard;
    use crate::rl::advance_phases_until_decision_or_final_flip;
    use crate::state::GameConfig;

    fn rotate_state_seats(state: &GameState, shift: usize) -> GameState {
        let mut rot = *state;
        let n = state.num_players as usize;
        let shift = shift % n;
        for s in 0..n {
            rot.players[(s + shift) % n] = state.players[s];
        }
        rot.first_player = (((state.first_player as usize) + shift) % n) as u8;
        rot.active_player = (((state.active_player as usize) + shift) % n) as u8;
        rot.critics_choice = state.critics_choice.map(|c| (((c as usize) + shift) % n) as u8);
        rot
    }

    #[test]
    fn action_roundtrip_s1_s2_combined_2p_3p_4p() {
        let registry = CardRegistry::new();
        let seasons = [Season::Season1, Season::Season2, Season::Combined];
        let player_counts = [2u8, 3u8, 4u8];

        for &season in &seasons {
            for &np in &player_counts {
                let mut cfg = GameConfig::new(season, np);
                cfg.include_pig = true;
                let mut state = GameState::new_with_config(&registry, cfg, 100 + np as u64, 200 + np as u64);
                let _ = advance_phases_until_decision_or_final_flip(&mut state, &registry);

                // Advance past any AfterFlip subphases (e.g., Pig/Horse/Dismiss) to MarketAction.
                let mut guard = 0;
                while state.subphase != SubPhase::MarketAction && guard < 32 {
                    let act = state.legal_actions(&registry, false)[0];
                    state.apply_action(&registry, act).unwrap();
                    let _ = advance_phases_until_decision_or_final_flip(&mut state, &registry);
                    guard += 1;
                }
                assert_eq!(state.subphase, SubPhase::MarketAction);
                let active = state.active_player as usize;
                state.players[active].spendable_fame = 30;
                state.players[active].actions_remaining = 2;

                let mask = legal_action_mask_v4(&state, &registry);
                assert!(mask[ACT_PASS_V4], "Pass must be legal in MarketAction");
                let m_slots = state.market_slot_count();
                for s in 0..m_slots {
                    assert!(mask[ACT_MARKET_START_V4 + s], "Market slot {s} should be legal");
                }
                for s in m_slots..MARKET_SLOTS_V4 {
                    assert!(!mask[ACT_MARKET_START_V4 + s], "Inactive market slot {s} must be illegal");
                }

                // Round-trip every legal action in mask.
                for idx in 0..NUM_ACTIONS_V4 {
                    if !mask[idx] {
                        continue;
                    }
                    let act = index_to_action_v4(&state, idx, active, &registry)
                        .expect("legal index must decode");
                    assert!(
                        state.is_action_legal(&registry, act).is_ok(),
                        "decoded action {:?} must be legal in engine",
                        act
                    );
                    let re_idx = action_to_index_v4(&state, act, active, &registry)
                        .expect("decoded action must re-encode");
                    assert_eq!(re_idx, idx, "round-trip mismatch for {:?} ({:?}, {}P)", act, season, np);
                }

                // Also test PigPlacement, HorseMarketCycle, CrowHire, and RaccoonHire round-trips.
                let mut pig_state = state;
                pig_state.subphase = SubPhase::PigPlacement {
                    seat: active as u8,
                    card: CardInstance::new(CardId::PIG, 999),
                };
                let pig_mask = legal_action_mask_v4(&pig_state, &registry);
                for rel in 0..np as usize {
                    let idx = ACT_PIG_START_V4 + rel;
                    assert!(pig_mask[idx]);
                    let act = index_to_action_v4(&pig_state, idx, active, &registry).unwrap();
                    assert_eq!(action_to_index_v4(&pig_state, act, active, &registry), Some(idx));
                }
                assert!(pig_mask[ACT_PIG_TOON_DECK_V4]);
                let toon_act = index_to_action_v4(&pig_state, ACT_PIG_TOON_DECK_V4, active, &registry).unwrap();
                assert_eq!(toon_act, Action::PigPlaceInDeck(None));
                assert_eq!(
                    action_to_index_v4(&pig_state, toon_act, active, &registry),
                    Some(ACT_PIG_TOON_DECK_V4)
                );

                let mut horse_state = state;
                horse_state.subphase = SubPhase::HorseMarketCycle {
                    seat: active as u8,
                    market_slot: (m_slots - 1) as u8,
                };
                let horse_mask = legal_action_mask_v4(&horse_state, &registry);
                assert!(horse_mask[ACT_HORSE_KEEP_V4]);
                assert!(horse_mask[ACT_HORSE_DISCARD_V4]);
                for &hidx in &[ACT_HORSE_KEEP_V4, ACT_HORSE_DISCARD_V4] {
                    let act = index_to_action_v4(&horse_state, hidx, active, &registry).unwrap();
                    assert_eq!(action_to_index_v4(&horse_state, act, active, &registry), Some(hidx));
                }

                let mut crow_state = state;
                crow_state.subphase = SubPhase::CrowHire {
                    seat: active as u8,
                    during_after_flip: false,
                };
                let crow_mask = legal_action_mask_v4(&crow_state, &registry);
                for s in 0..m_slots {
                    assert!(crow_mask[ACT_MARKET_START_V4 + s]);
                    let act = index_to_action_v4(&crow_state, ACT_MARKET_START_V4 + s, active, &registry).unwrap();
                    assert_eq!(act, Action::CrowChoose(Some(s)));
                    assert_eq!(action_to_index_v4(&crow_state, act, active, &registry), Some(ACT_MARKET_START_V4 + s));
                }

                let mut racc_state = state;
                for s in 0..np as usize {
                    racc_state.players[s].dismissed.clear();
                }
                let target_card = if season == Season::Season1 { CardId::LION } else { CardId::SLOTH };
                racc_state.players[0].dismissed.push(CardInstance::new(target_card, 888));
                racc_state.subphase = SubPhase::RaccoonHire { seat: active as u8 };
                let racc_mask = legal_action_mask_v4(&racc_state, &registry);
                let racc_idx = ACT_RACCOON_CARD_START_V4 + target_card.index();
                assert!(racc_mask[racc_idx]);
                let racc_act = index_to_action_v4(&racc_state, racc_idx, active, &registry).unwrap();
                assert_eq!(racc_act, Action::RaccoonChoose(Some((0, 0))));
                assert_eq!(action_to_index_v4(&racc_state, racc_act, active, &registry), Some(racc_idx));
            }
        }
    }

    #[test]
    fn structural_only_zeroes_all_smooth_ev_slots() {
        let registry = CardRegistry::new();
        let mut state = GameState::new(&registry, Season::Combined, 3, 42, 99);
        let _ = advance_phases_until_decision_or_final_flip(&mut state, &registry);
        let active = state.active_player as usize;
        state.players[active].spendable_fame = 25;
        state.players[active].actions_remaining = 2;

        let obs_struct = encode_observation_v4(&state, active, &registry, true);
        let obs_full = encode_observation_v4(&state, active, &registry, false);

        // Seat smooth EV slots: 26..32 for all 8 seats.
        for s in 0..MAX_PLAYERS {
            let base = s * F_SEAT_SCALARS_V4;
            for k in 26..32 {
                assert_eq!(
                    obs_struct.seat_scalars[base + k], 0.0,
                    "seat {s} smooth slot {k} must be 0 in structural_only"
                );
            }
            if s < state.num_players as usize {
                for k in 0..26 {
                    assert_eq!(obs_struct.seat_scalars[base + k], obs_full.seat_scalars[base + k]);
                }
            }
        }
        assert!(obs_full.seat_scalars[26] > 0.0, "full mode must populate analytic_ev");

        // Market smooth EV slots: 13..16 for all 7 market slots.
        for m in 0..MARKET_SLOTS_V4 {
            let base = m * F_MKT_SCALARS_V4;
            for k in 13..16 {
                assert_eq!(
                    obs_struct.mkt_scalars[base + k], 0.0,
                    "market {m} smooth slot {k} must be 0 in structural_only"
                );
            }
            for k in 0..13 {
                assert_eq!(obs_struct.mkt_scalars[base + k], obs_full.mkt_scalars[base + k]);
            }
        }

        // Global smooth EV slots: 41..48.
        for k in 41..48 {
            assert_eq!(
                obs_struct.global_scalars[k], 0.0,
                "global smooth slot {k} must be 0 in structural_only"
            );
        }
        for k in 0..41 {
            assert_eq!(obs_struct.global_scalars[k], obs_full.global_scalars[k]);
        }

        // obs_dismiss smooth EV slot: index 3 for all 60 cards.
        for cid in 0..CARD_BINS_V4 {
            let base = cid * F_DISMISS_V4;
            assert_eq!(
                obs_struct.obs_dismiss[base + 3], 0.0,
                "obs_dismiss card {cid} delta_ev slot must be 0 in structural_only"
            );
            for k in 0..3 {
                assert_eq!(obs_struct.obs_dismiss[base + k], obs_full.obs_dismiss[base + k]);
            }
        }
    }

    #[test]
    fn afterstate_canonical_rotation_invariance() {
        let registry = CardRegistry::new();
        let mut state = GameState::new(&registry, Season::Combined, 4, 777, 888);
        let _ = advance_phases_until_decision_or_final_flip(&mut state, &registry);

        // Give each seat distinct cards & dismissed piles, then run Cleanup to reach a real afterstate.
        state.players[0].deck.push_bottom(CardInstance::new(CardId::LION, 501));
        state.players[1].deck.push_bottom(CardInstance::new(CardId::DEER, 502));
        state.players[2].deck.push_bottom(CardInstance::new(CardId::SLOTH, 503));
        state.players[3].deck.push_bottom(CardInstance::new(CardId::BEAR, 504));
        state.players[2].dismissed.push(CardInstance::new(CardId::MOSQUITO, 505));
        state.critics_choice = Some(2);
        state.resolve_cleanup(&registry);

        for &structural_only in &[false, true] {
            let base = encode_afterstate_observation_v4(&state, &registry, structural_only);

            // Verify afterstate invariants.
            assert_eq!(base.global_scalars[7], 1.0, "is_afterstate must be 1.0");
            for s in 0..MAX_PLAYERS {
                assert_eq!(base.seat_scalars[s * F_SEAT_SCALARS_V4], 0.0, "is_active must be 0.0");
            }
            for k in 12..37 {
                assert_eq!(
                    base.global_scalars[k], 0.0,
                    "subphase/horse/raccoon onehots must be 0.0 at afterstate"
                );
            }
            assert_eq!(base.global_scalars[47], 0.0, "max_legal_delta_ev must be 0.0 at afterstate");
            assert!(base.obs_dismiss.iter().all(|&v| v == 0.0), "obs_dismiss must be zeroed at afterstate");

            // Exact bitwise equality under every cyclic seat rotation.
            for shift in 1..4 {
                let rotated = rotate_state_seats(&state, shift);
                let obs_rot = encode_afterstate_observation_v4(&rotated, &registry, structural_only);
                assert_eq!(
                    base, obs_rot,
                    "V_after encoding must be bit-for-bit invariant under seat rotation shift={shift} (structural_only={structural_only})"
                );
            }
        }
    }

    #[test]
    fn obs_dismiss_exact_cost_and_donkey_groundhog_auto_dismiss() {
        let registry = CardRegistry::new();
        let mut state = GameState::new(&registry, Season::Combined, 2, 11, 22);
        state.phase = Phase::Market;
        state.subphase = SubPhase::MarketAction;
        state.active_player = 0;

        let p = &mut state.players[0];
        p.spendable_fame = 15;
        p.actions_remaining = 2;
        p.grid.clear();

        // Slot 6 (upper-left, first main slot): GROUNDHOG -> auto-dismisses, cost 5c.
        p.grid.stacks[6].push(GridCard::new(CardId::GROUNDHOG, 1));
        // Slot 7 (upper-middle): CATERPILLAR -> self dismiss cost 3c, does NOT auto-dismiss.
        p.grid.stacks[7].push(GridCard::new(CardId::CATERPILLAR, 2));
        // Slot 8 (upper-right): BEE -> cost 5c (not adjacent to Ladybug), does NOT auto-dismiss.
        p.grid.stacks[8].push(GridCard::new(CardId::BEE, 3));
        // Slot 9 (lower-left): DONKEY -> lower row auto-dismisses, cost 3c because adjacent to Ladybug at slot 10?
        // Place Ladybug at slot 10 so slot 9 (DONKEY) is adjacent (3c) and slot 11 (CROW) is adjacent (3c).
        p.grid.stacks[9].push(GridCard::new(CardId::DONKEY, 4));
        p.grid.stacks[10].push(GridCard::new(CardId::LADYBUG, 5));
        p.grid.stacks[11].push(GridCard::new(CardId::CROW, 6));

        let obs = encode_observation_v4(&state, 0, &registry, false);

        // GROUNDHOG at slot 6: cost = 5/5 = 1.0, auto-dismiss = 1.0, on_dismiss = 0.0
        let gh = CardId::GROUNDHOG.index() * F_DISMISS_V4;
        assert!((obs.obs_dismiss[gh] - 1.0).abs() < 1e-6);
        assert_eq!(obs.obs_dismiss[gh + 1], 1.0);
        assert_eq!(obs.obs_dismiss[gh + 2], 0.0);
        assert!(
            obs.obs_dismiss[gh + 3].abs() < 1e-5,
            "manually dismissing an auto-dismissing Groundhog should have ~0 cascade delta EV"
        );

        // CATERPILLAR at slot 7: cost = 3/5 = 0.6, auto-dismiss = 0.0, on_dismiss = 0.0
        let cat = CardId::CATERPILLAR.index() * F_DISMISS_V4;
        assert!((obs.obs_dismiss[cat] - 0.6).abs() < 1e-6);
        assert_eq!(obs.obs_dismiss[cat + 1], 0.0);
        assert_eq!(obs.obs_dismiss[cat + 2], 0.0);

        // BEE at slot 8: cost = 5/5 = 1.0, auto-dismiss = 0.0
        let bee = CardId::BEE.index() * F_DISMISS_V4;
        assert!((obs.obs_dismiss[bee] - 1.0).abs() < 1e-6);
        assert_eq!(obs.obs_dismiss[bee + 1], 0.0);

        // DONKEY at slot 9 (lower row, adjacent to Ladybug at slot 10): cost = 3/5 = 0.6, auto-dismiss = 1.0
        let dnk = CardId::DONKEY.index() * F_DISMISS_V4;
        assert!((obs.obs_dismiss[dnk] - 0.6).abs() < 1e-6);
        assert_eq!(obs.obs_dismiss[dnk + 1], 1.0);
        assert!(
            obs.obs_dismiss[dnk + 3].abs() < 1e-5,
            "manually dismissing an auto-dismissing Donkey should have ~0 cascade delta EV"
        );

        // CROW at slot 11 (adjacent to Ladybug at slot 10): cost = 3/5 = 0.6, on_dismiss = 1.0
        let crow = CardId::CROW.index() * F_DISMISS_V4;
        assert!((obs.obs_dismiss[crow] - 0.6).abs() < 1e-6);
        assert_eq!(obs.obs_dismiss[crow + 1], 0.0);
        assert_eq!(obs.obs_dismiss[crow + 2], 1.0);
    }

    #[test]
    fn static_card_props_matches_rules() {
        let registry = CardRegistry::new();
        let props = static_card_props_v4(&registry);

        // CATERPILLAR (S1 starter, rank 0, base 0, count 2)
        let cat = props[CardId::CATERPILLAR.index()];
        assert_eq!(cat[0], 0.0);
        assert_eq!(cat[2], 1.0);
        assert_eq!(cat[3], 0.0);
        assert_eq!(cat[4], 1.0);
        assert!((cat[12] - 2.0 / 6.0).abs() < 1e-6);

        // CROW (S2, rank 13, on_dismiss)
        let crow = props[CardId::CROW.index()];
        assert!((crow[0] - 13.0 / 25.0).abs() < 1e-6);
        assert_eq!(crow[3], 1.0);
        assert_eq!(crow[9], 1.0);

        // SNAKE (S1, on_flip, coupling, stacker)
        let snake = props[CardId::SNAKE.index()];
        assert_eq!(snake[7], 1.0);
        assert_eq!(snake[11], 1.0);
        assert_eq!(snake[13], 1.0);
    }
}
