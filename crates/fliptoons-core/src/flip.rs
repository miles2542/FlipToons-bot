use crate::card::{CardId, CardRegistry, CheckFameKind, OnDismissKind, OnFlipKind, OnHireKind};
use crate::deck::{CardInstance, DeckBuf, DismissedPile, ToonDeck, DISMISSED_CAP, PLAYER_DECK_CAP};
use crate::grid::{
    is_lower_row, is_upper_row, slot_col, GridCard, PlayerGrid, MAIN_SLOT_START, MAX_STACK,
    NUM_GRID_SLOTS,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PendingNext {
    None,
    StackOnSlot(usize),
    FlipNext,
    PlaceAbove(usize),
    ReturnIfRankLte(u8),
}

/// Deferred post-flip interactive trigger queued during Flip (e.g., Mongoose/Snake dismissing Crow/Pig,
/// or Snake stacking Horse/Butterfly/Panther/Raccoon/Pig).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PendingAfterFlip {
    CrowHire,
    HorseMarketCycle,
    ButterflyDismiss,
    PantherDismiss,
    RaccoonHire,
    PigPlacement(CardInstance),
}

/// Deferred post-flip effects triggered during Flip (e.g., Mongoose dismissing Crow/Pig,
/// or Snake stacking Peacock/Horse/Butterfly/Pig/Panther/Raccoon).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlipOutcome {
    pub deferred_after_flip_count: u8,
    pub deferred_after_flip: [Option<PendingAfterFlip>; 8],
    pub bonus_fame_from_snake_peacock: i16,
    pub bonus_actions_from_snake_peacock: u8,
}

impl Default for FlipOutcome {
    fn default() -> Self {
        Self {
            deferred_after_flip_count: 0,
            deferred_after_flip: [None; 8],
            bonus_fame_from_snake_peacock: 0,
            bonus_actions_from_snake_peacock: 0,
        }
    }
}

impl FlipOutcome {
    #[inline]
    pub fn push_after_flip(&mut self, item: PendingAfterFlip) {
        let idx = self.deferred_after_flip_count as usize;
        if idx < self.deferred_after_flip.len() {
            self.deferred_after_flip[idx] = Some(item);
            self.deferred_after_flip_count += 1;
        }
    }
}

/// Executes a single player's Flip phase completely allocation-free.
/// Expects `grid` to be empty and `deck` to already be shuffled (or in deterministic order).
pub fn execute_player_flip(
    registry: &CardRegistry,
    deck: &mut DeckBuf,
    grid: &mut PlayerGrid,
    dismissed: &mut DismissedPile,
    mut toon_deck: Option<&mut ToonDeck>,
) -> FlipOutcome {
    let mut outcome = FlipOutcome::default();
    let mut last_placed: Option<(usize, usize)> = None;
    let mut pending_next = PendingNext::None;
    let mut consecutive_returns: usize = 0;

    while let Some(main_slot) = grid.first_empty_main_slot() {
        let Some(inst) = deck.pop_top() else {
            break;
        };
        let def = registry.get(inst.card);

        // Step 1: Resolve previous card's pending next-card modifier.
        let mut placed_slot = main_slot;
        let mut flipped_by_prev = false;
        let mut returned_by_prev = false;

        match pending_next {
            PendingNext::None => {}
            PendingNext::StackOnSlot(target_slot) => {
                placed_slot = target_slot;
            }
            PendingNext::FlipNext => {
                if !def.cannot_be_flipped() {
                    flipped_by_prev = true;
                }
            }
            PendingNext::PlaceAbove(gorilla_slot) => {
                if let Some(extra_slot) = grid.find_empty_slot_above(gorilla_slot) {
                    placed_slot = extra_slot;
                }
            }
            PendingNext::ReturnIfRankLte(max_rank) => {
                if def.rank <= max_rank && !def.cannot_be_returned() {
                    returned_by_prev = true;
                }
            }
        }
        pending_next = PendingNext::None;

        if returned_by_prev {
            deck.push_bottom(inst);
            consecutive_returns += 1;
            if consecutive_returns > deck.len() {
                break;
            }
            continue;
        }

        let mut gcard = GridCard::from_instance(inst);
        gcard.face_down = flipped_by_prev;

        let Some(placed_depth) = grid.stacks[placed_slot].push(gcard) else {
            deck.push_bottom(inst);
            break;
        };

        // If flipped face-down on entry (Eagle / Swordfish), its on_flip ability does not activate.
        if flipped_by_prev {
            last_placed = Some((placed_slot, placed_depth));
            consecutive_returns = 0;
            continue;
        }

        // Step 2: Resolve newly placed card's own on_flip ability.
        if resolve_placed_card_on_flip(
            registry,
            deck,
            grid,
            dismissed,
            &mut toon_deck,
            &mut outcome,
            &mut last_placed,
            &mut pending_next,
            &mut consecutive_returns,
            placed_slot,
            placed_depth,
            inst.card,
            false,
            0,
        ) {
            break;
        }
    }

    outcome
}

#[allow(clippy::too_many_arguments)]
fn resolve_placed_card_on_flip(
    registry: &CardRegistry,
    deck: &mut DeckBuf,
    grid: &mut PlayerGrid,
    dismissed: &mut DismissedPile,
    toon_deck: &mut Option<&mut ToonDeck>,
    outcome: &mut FlipOutcome,
    last_placed: &mut Option<(usize, usize)>,
    pending_next: &mut PendingNext,
    consecutive_returns: &mut usize,
    placed_slot: usize,
    placed_depth: usize,
    card_id: CardId,
    is_snake_stacked: bool,
    recursion_depth: u8,
) -> bool {
    let def = registry.get(card_id);
    match def.on_flip {
        OnFlipKind::None => {
            *last_placed = Some((placed_slot, placed_depth));
            *consecutive_returns = 0;
        }
        OnFlipKind::StackOnPrevious => {
            if let Some((prev_slot, _)) = *last_placed {
                if prev_slot != placed_slot && grid.stacks[prev_slot].len() < MAX_STACK {
                    if let Some(moved) = grid.stacks[placed_slot].remove_at(placed_depth) {
                        if let Some(new_depth) = grid.stacks[prev_slot].push(moved) {
                            *last_placed = Some((prev_slot, new_depth));
                        }
                    }
                } else {
                    *last_placed = Some((placed_slot, placed_depth));
                }
            } else {
                *last_placed = Some((placed_slot, placed_depth));
            }
            *consecutive_returns = 0;
        }
        OnFlipKind::StackNextOnSelf => {
            *last_placed = Some((placed_slot, placed_depth));
            *pending_next = PendingNext::StackOnSlot(placed_slot);
            *consecutive_returns = 0;
        }
        OnFlipKind::FlipNextPlaced => {
            *last_placed = Some((placed_slot, placed_depth));
            *pending_next = PendingNext::FlipNext;
            *consecutive_returns = 0;
        }
        OnFlipKind::FlipPreviousPlaced => {
            if let Some((prev_slot, prev_depth)) = *last_placed {
                if let Some(prev_card) = grid.stacks[prev_slot].get_mut(prev_depth) {
                    if !registry.get(prev_card.card).cannot_be_flipped() {
                        prev_card.face_down = !prev_card.face_down;
                    }
                }
            }
            *last_placed = Some((placed_slot, placed_depth));
            *consecutive_returns = 0;
        }
        OnFlipKind::FlipPreviousAndStackOnIt => {
            if let Some((prev_slot, prev_depth)) = *last_placed {
                if let Some(prev_card) = grid.stacks[prev_slot].get_mut(prev_depth) {
                    if !registry.get(prev_card.card).cannot_be_flipped() {
                        prev_card.face_down = !prev_card.face_down;
                    }
                }
                if prev_slot != placed_slot && grid.stacks[prev_slot].len() < MAX_STACK {
                    if let Some(moved) = grid.stacks[placed_slot].remove_at(placed_depth) {
                        if let Some(new_depth) = grid.stacks[prev_slot].push(moved) {
                            *last_placed = Some((prev_slot, new_depth));
                        }
                    }
                } else {
                    *last_placed = Some((placed_slot, placed_depth));
                }
            } else {
                *last_placed = Some((placed_slot, placed_depth));
            }
            *consecutive_returns = 0;
        }
        OnFlipKind::FlipPreviousAndNext => {
            if let Some((prev_slot, prev_depth)) = *last_placed {
                if let Some(prev_card) = grid.stacks[prev_slot].get_mut(prev_depth) {
                    if !registry.get(prev_card.card).cannot_be_flipped() {
                        prev_card.face_down = !prev_card.face_down;
                    }
                }
            }
            *last_placed = Some((placed_slot, placed_depth));
            *pending_next = PendingNext::FlipNext;
            *consecutive_returns = 0;
        }
        OnFlipKind::StackAboveIfLowerRow => {
            if is_lower_row(placed_slot) {
                let target_slot = placed_slot - 3;
                if grid.stacks[target_slot].len() < MAX_STACK {
                    if let Some(moved) = grid.stacks[placed_slot].remove_at(placed_depth) {
                        if let Some(new_depth) = grid.stacks[target_slot].push(moved) {
                            *last_placed = Some((target_slot, new_depth));
                        }
                    }
                } else {
                    *last_placed = Some((placed_slot, placed_depth));
                }
            } else {
                *last_placed = Some((placed_slot, placed_depth));
            }
            *consecutive_returns = 0;
        }
        OnFlipKind::MoveSelfAboveIfUpperRow => {
            if is_upper_row(placed_slot) {
                let target_slot = grid
                    .find_empty_slot_above(placed_slot)
                    .unwrap_or(placed_slot - 3);
                if target_slot != placed_slot && grid.stacks[target_slot].len() < MAX_STACK {
                    if let Some(moved) = grid.stacks[placed_slot].remove_at(placed_depth) {
                        if let Some(new_depth) = grid.stacks[target_slot].push(moved) {
                            *last_placed = Some((target_slot, new_depth));
                        }
                    }
                } else {
                    *last_placed = Some((placed_slot, placed_depth));
                }
            } else {
                *last_placed = Some((placed_slot, placed_depth));
            }
            *consecutive_returns = 0;
        }
        OnFlipKind::PlaceNextAboveIfUpperRow => {
            *last_placed = Some((placed_slot, placed_depth));
            if is_upper_row(placed_slot) {
                *pending_next = PendingNext::PlaceAbove(placed_slot);
            }
            *consecutive_returns = 0;
        }
        OnFlipKind::ReturnNextIfRankLte(max_rank) => {
            *last_placed = Some((placed_slot, placed_depth));
            *pending_next = PendingNext::ReturnIfRankLte(max_rank);
            *consecutive_returns = 0;
        }
        OnFlipKind::ReturnSelfIfMiddleColumn => {
            if slot_col(placed_slot) == 1 {
                if let Some(removed) = grid.stacks[placed_slot].remove_at(placed_depth) {
                    deck.push_bottom(removed.to_instance());
                }
                if !is_snake_stacked {
                    // End Flip immediately if deck is empty or contains only Crab cards.
                    if deck.is_empty() || deck.all_match_card(CardId::CRAB) {
                        return true;
                    }
                    *consecutive_returns += 1;
                    if *consecutive_returns > deck.len() + 1 {
                        return true;
                    }
                }
            } else {
                *last_placed = Some((placed_slot, placed_depth));
                *consecutive_returns = 0;
            }
        }
        OnFlipKind::ReturnPreviousAndTakeSpace => {
            if let Some((prev_slot, prev_depth)) = *last_placed {
                let prev_cannot_return = grid.stacks[prev_slot]
                    .get(prev_depth)
                    .map(|c| !c.face_down && registry.get(c.card).cannot_be_returned())
                    .unwrap_or(false);
                if prev_slot == placed_slot {
                    if !prev_cannot_return && prev_depth < placed_depth {
                        if let Some(ret) = grid.stacks[prev_slot].remove_at(prev_depth) {
                            deck.push_bottom(ret.to_instance());
                            *last_placed = Some((placed_slot, placed_depth - 1));
                        } else {
                            *last_placed = Some((placed_slot, placed_depth));
                        }
                    } else {
                        *last_placed = Some((placed_slot, placed_depth));
                    }
                } else if !prev_cannot_return || grid.stacks[prev_slot].len() < MAX_STACK {
                    if let Some(moved) = grid.stacks[placed_slot].remove_at(placed_depth) {
                        if !prev_cannot_return {
                            if let Some(ret) = grid.stacks[prev_slot].remove_at(prev_depth) {
                                deck.push_bottom(ret.to_instance());
                            }
                        }
                        if let Some(new_depth) = grid.stacks[prev_slot].push(moved) {
                            *last_placed = Some((prev_slot, new_depth));
                        }
                    }
                } else {
                    *last_placed = Some((placed_slot, placed_depth));
                }
            } else {
                *last_placed = Some((placed_slot, placed_depth));
            }
            *consecutive_returns = 0;
        }
        OnFlipKind::ReturnLowestRankAndTakeSpace => {
            if last_placed.is_none() {
                *last_placed = Some((placed_slot, placed_depth));
            } else if let Some((low_slot, low_depth)) =
                grid.find_lowest_rank_face_up(registry, Some((placed_slot, placed_depth)), false)
            {
                let low_cannot_return = grid.stacks[low_slot]
                    .get(low_depth)
                    .map(|c| !c.face_down && registry.get(c.card).cannot_be_returned())
                    .unwrap_or(false);
                if low_slot == placed_slot {
                    if !low_cannot_return && low_depth < placed_depth {
                        if let Some(ret) = grid.stacks[low_slot].remove_at(low_depth) {
                            deck.push_bottom(ret.to_instance());
                            *last_placed = Some((placed_slot, placed_depth - 1));
                        } else {
                            *last_placed = Some((placed_slot, placed_depth));
                        }
                    } else {
                        *last_placed = Some((placed_slot, placed_depth));
                    }
                } else if !low_cannot_return || grid.stacks[low_slot].len() < MAX_STACK {
                    if let Some(moved) = grid.stacks[placed_slot].remove_at(placed_depth) {
                        if !low_cannot_return {
                            if let Some(ret) = grid.stacks[low_slot].remove_at(low_depth) {
                                deck.push_bottom(ret.to_instance());
                            }
                        }
                        if let Some(new_depth) = grid.stacks[low_slot].push(moved) {
                            *last_placed = Some((low_slot, new_depth));
                        }
                    }
                } else {
                    *last_placed = Some((placed_slot, placed_depth));
                }
            } else {
                *last_placed = Some((placed_slot, placed_depth));
            }
            *consecutive_returns = 0;
        }
        OnFlipKind::StackOnFirstRabbitOrFaceDown => {
            if is_snake_stacked {
                // Per Snake's rules, Rabbit stacked by Snake stays stacked on Snake.
                *last_placed = Some((placed_slot, placed_depth));
                *consecutive_returns = 0;
                return false;
            }
            let mut target: Option<usize> = None;
            'search: for s_idx in 0..NUM_GRID_SLOTS {
                for (d_idx, c) in grid.stacks[s_idx].as_slice().iter().enumerate() {
                    if s_idx == placed_slot && d_idx == placed_depth {
                        continue;
                    }
                    if c.face_down || c.card == CardId::RABBIT {
                        target = Some(s_idx);
                        break 'search;
                    }
                }
            }
            if let Some(target_slot) = target {
                if target_slot != placed_slot && grid.stacks[target_slot].len() < MAX_STACK {
                    if let Some(moved) = grid.stacks[placed_slot].remove_at(placed_depth) {
                        if let Some(new_depth) = grid.stacks[target_slot].push(moved) {
                            *last_placed = Some((target_slot, new_depth));
                        }
                    }
                } else {
                    *last_placed = Some((placed_slot, placed_depth));
                }
            } else {
                *last_placed = Some((placed_slot, placed_depth));
            }
            *consecutive_returns = 0;
        }
        OnFlipKind::DismissBottomDeckAddTopToon => {
            if let Some(bottom) = deck.peek_bottom() {
                let bdef = registry.get(bottom.card);
                if !bdef.cannot_be_dismissed() {
                    if bdef.on_dismiss == OnDismissKind::PlaceInAnyDeck {
                        let popped = deck.pop_bottom().unwrap();
                        outcome.push_after_flip(PendingAfterFlip::PigPlacement(popped));
                    } else if dismissed.len() < DISMISSED_CAP {
                        let popped = deck.pop_bottom().unwrap();
                        dismissed.push(popped);
                        if bdef.on_dismiss == OnDismissKind::HireFromMarketAndRefillFree {
                            outcome.push_after_flip(PendingAfterFlip::CrowHire);
                        }
                    }
                }
            }
            if let Some(td) = toon_deck.as_deref_mut() {
                if deck.len() < PLAYER_DECK_CAP {
                    if let Some(top_toon) = td.pop_top() {
                        deck.push_top(top_toon);
                    }
                }
            }
            *last_placed = Some((placed_slot, placed_depth));
            *consecutive_returns = 0;
        }
        OnFlipKind::DismissTopDeckStackTopToon => {
            let mut dismissed_trigger: Option<PendingAfterFlip> = None;
            if let Some(top) = deck.pop_top() {
                let tdef = registry.get(top.card);
                if !tdef.cannot_be_dismissed() {
                    if tdef.on_dismiss == OnDismissKind::PlaceInAnyDeck {
                        dismissed_trigger = Some(PendingAfterFlip::PigPlacement(top));
                    } else if dismissed.len() < DISMISSED_CAP {
                        dismissed.push(top);
                        if tdef.on_dismiss == OnDismissKind::HireFromMarketAndRefillFree {
                            dismissed_trigger = Some(PendingAfterFlip::CrowHire);
                        }
                    } else {
                        deck.push_bottom(top);
                    }
                } else if placed_slot < NUM_GRID_SLOTS - 1
                    && grid.stacks[placed_slot + 1].is_empty()
                {
                    if grid.stacks[placed_slot + 1]
                        .push(GridCard::from_instance(top))
                        .is_none()
                    {
                        deck.push_bottom(top);
                    }
                } else {
                    deck.push_bottom(top);
                }
            }

            // Record Snake as last_placed BEFORE resolving the stacked Toon's on_flip.
            *last_placed = Some((placed_slot, placed_depth));
            let mut should_break = false;

            let popped_toon = if grid.stacks[placed_slot].len() < MAX_STACK {
                toon_deck.as_deref_mut().and_then(|td| td.pop_top())
            } else {
                None
            };

            if let Some(top_toon) = popped_toon {
                let tt_def = registry.get(top_toon.card);
                if let Some(new_depth) =
                    grid.stacks[placed_slot].push(GridCard::from_instance(top_toon))
                {
                    if recursion_depth < 8 {
                        should_break = resolve_placed_card_on_flip(
                            registry,
                            deck,
                            grid,
                            dismissed,
                            toon_deck,
                            outcome,
                            last_placed,
                            pending_next,
                            consecutive_returns,
                            placed_slot,
                            new_depth,
                            top_toon.card,
                            true,
                            recursion_depth + 1,
                        );
                    } else {
                        *last_placed = Some((placed_slot, new_depth));
                    }
                    // Queue stacked Toon's on_hire BEFORE any dismissed Crow/Pig trigger.
                    match tt_def.on_hire {
                        OnHireKind::None => {}
                        OnHireKind::GainFameAndBonusAction {
                            bonus_fame,
                            bonus_actions,
                        } => {
                            outcome.bonus_fame_from_snake_peacock +=
                                bonus_fame.unwrap_or(0) as i16;
                            outcome.bonus_actions_from_snake_peacock += bonus_actions;
                        }
                        OnHireKind::DiscardAnyMarketAndRefill => {
                            outcome.push_after_flip(PendingAfterFlip::HorseMarketCycle);
                        }
                        OnHireKind::DismissCaterpillarInGrid => {
                            outcome.push_after_flip(PendingAfterFlip::ButterflyDismiss);
                        }
                        OnHireKind::DismissFaceUpInGridFree => {
                            outcome.push_after_flip(PendingAfterFlip::PantherDismiss);
                        }
                        OnHireKind::HireAnyDismissedFree => {
                            outcome.push_after_flip(PendingAfterFlip::RaccoonHire);
                        }
                        OnHireKind::PlaceInAnyDeck => {
                            outcome.push_after_flip(PendingAfterFlip::PigPlacement(top_toon));
                        }
                    }
                } else {
                    deck.push_bottom(top_toon);
                }
            }

            if let Some(trig) = dismissed_trigger {
                outcome.push_after_flip(trig);
            }
            *consecutive_returns = 0;
            return should_break;
        }
    }
    false
}

/// Shared board context needed when evaluating Check Fame for a player's grid.
pub struct ScoreContext<'a> {
    pub market: &'a [Option<CardInstance>],
    pub other_grids: &'a [&'a PlayerGrid],
    pub own_deck_remaining: usize,
    pub own_dismissed: &'a DismissedPile,
}

impl<'a> ScoreContext<'a> {
    pub const EMPTY_MARKET: [Option<CardInstance>; 0] = [];
}

/// Scores a single player's grid during Check Fame.
/// Allocation-free, matches BGA `fameChecked` (excludes Firefly's `after_check_fame` +2).
pub fn score_player_grid(
    registry: &CardRegistry,
    grid: &PlayerGrid,
    ctx: &ScoreContext<'_>,
) -> i16 {
    let mut card_fames = [[0i16; MAX_STACK]; NUM_GRID_SLOTS];
    let mut has_cow = false;

    // Precompute cheap grid-wide stats once.
    let total_cards = grid.total_cards();
    let mut face_up_count = 0usize;
    let mut fish_count = 0usize;
    let mut has_face_down = false;
    let mut has_duplicate_face_up = false;
    let mut seen_mask: u64 = 0;

    for s_idx in 0..NUM_GRID_SLOTS {
        for c in grid.stacks[s_idx].as_slice() {
            if c.face_down {
                has_face_down = true;
            } else {
                face_up_count += 1;
                let bit = 1u64 << (c.card.0 as u32);
                if (seen_mask & bit) != 0 {
                    has_duplicate_face_up = true;
                }
                seen_mask |= bit;
                if registry.get(c.card).is_fish() {
                    fish_count += 1;
                }
            }
        }
    }

    let mut total_fame: i16 = 0;

    // Pass 1: score every non-Cow face-up card.
    for s_idx in 0..NUM_GRID_SLOTS {
        let stack = grid.stacks[s_idx].as_slice();
        for (d_idx, c) in stack.iter().enumerate() {
            if c.face_down {
                continue;
            }
            let def = registry.get(c.card);
            let mut fame = def.effective_base_fame();

            match def.check_fame {
                CheckFameKind::None => {}
                CheckFameKind::PerUniqueAdjacent(per) => {
                    let mut adj_mask: u64 = 0;
                    for &n_idx in PlayerGrid::adjacent_neighbors(s_idx) {
                        for nc in grid.stacks[n_idx as usize].as_slice() {
                            if !nc.face_down {
                                adj_mask |= 1u64 << (nc.card.0 as u32);
                            }
                        }
                    }
                    fame += (adj_mask.count_ones() as i16) * (per as i16);
                }
                CheckFameKind::IfInLowerRow(bonus) => {
                    if is_lower_row(s_idx) {
                        fame += bonus as i16;
                    }
                }
                CheckFameKind::IfInUpperRow(bonus) => {
                    // Goat activates in upper row (0..2) even if Monkey created an extra row above.
                    if is_upper_row(s_idx) {
                        fame += bonus.unwrap_or(0) as i16;
                    }
                }
                CheckFameKind::IfInMiddleCol(bonus) => {
                    if slot_col(s_idx) == 1 {
                        fame += bonus as i16;
                    }
                }
                CheckFameKind::IfDogInMarketOrOtherGrid(bonus) => {
                    let in_market = ctx
                        .market
                        .iter()
                        .any(|m| m.map(|inst| inst.card == CardId::DOG).unwrap_or(false));
                    let in_other = in_market
                        || ctx.other_grids.iter().any(|og| og.has_face_up_card(CardId::DOG));
                    if in_other {
                        fame += bonus as i16;
                    }
                }
                CheckFameKind::IfMostCamels(bonus) => {
                    let own_camels = grid.count_face_up_card(CardId::CAMEL);
                    let market_camels = ctx
                        .market
                        .iter()
                        .filter(|m| m.map(|inst| inst.card == CardId::CAMEL).unwrap_or(false))
                        .count();
                    let mut max_other = market_camels;
                    for og in ctx.other_grids {
                        let oc = og.count_face_up_card(CardId::CAMEL);
                        if oc > max_other {
                            max_other = oc;
                        }
                    }
                    if own_camels >= max_other {
                        fame += bonus as i16;
                    }
                }
                CheckFameKind::PerRankLte {
                    max_rank,
                    fame: per,
                } => {
                    let mut matches = 0i16;
                    for os in &grid.stacks {
                        for oc in os.as_slice() {
                            if !oc.face_down && registry.get(oc.card).rank <= max_rank {
                                matches += 1;
                            }
                        }
                    }
                    fame += matches * (per as i16);
                }
                CheckFameKind::PerRankGte {
                    min_rank,
                    fame: per,
                } => {
                    let mut matches = 0i16;
                    for os in &grid.stacks {
                        for oc in os.as_slice() {
                            if !oc.face_down && registry.get(oc.card).rank >= min_rank {
                                matches += 1;
                            }
                        }
                    }
                    fame += matches * (per as i16);
                }
                CheckFameKind::PerStarterInDismissed(per) => {
                    let mut matches = 0i16;
                    for dc in ctx.own_dismissed.as_slice() {
                        if registry.get(dc.card).is_starter {
                            matches += 1;
                        }
                    }
                    fame += matches * (per.unwrap_or(0) as i16);
                }
                CheckFameKind::PerCardInDismissed(per) => {
                    fame += (ctx.own_dismissed.len() as i16) * (per as i16);
                }
                CheckFameKind::PerIdenticalPairInDismissed(per) => {
                    let mut counts = [0u8; crate::card::NUM_CARDS];
                    for dc in ctx.own_dismissed.as_slice() {
                        if dc.card.is_valid() {
                            counts[dc.card.index()] += 1;
                        }
                    }
                    let mut pairs = 0i16;
                    for &cnt in &counts {
                        pairs += (cnt / 2) as i16;
                    }
                    fame += pairs * (per as i16);
                }
                CheckFameKind::IfAllAdjacentRankLte { max_rank, bonus } => {
                    let mut ok = true;
                    'adj_lion: for &n_idx in PlayerGrid::adjacent_neighbors(s_idx) {
                        for nc in grid.stacks[n_idx as usize].as_slice() {
                            if !nc.face_down && registry.get(nc.card).rank > max_rank {
                                ok = false;
                                break 'adj_lion;
                            }
                        }
                    }
                    if ok {
                        fame += bonus.unwrap_or(0) as i16;
                    }
                }
                CheckFameKind::IfAnyFaceDownInGrid(bonus) => {
                    if has_face_down {
                        fame += bonus.unwrap_or(0) as i16;
                    }
                }
                CheckFameKind::IfAllFaceUpUnique(bonus) => {
                    if !has_duplicate_face_up {
                        fame += bonus.unwrap_or(0) as i16;
                    }
                }
                CheckFameKind::PerFaceUpInGrid(per) => {
                    fame += (face_up_count as i16) * (per as i16);
                }
                CheckFameKind::CopyOneAdjacentCardFame => {
                    has_cow = true;
                }
                CheckFameKind::PerCardInColumnAbove(per) => {
                    fame += (grid.count_in_column_above(s_idx) as i16) * (per as i16);
                }
                CheckFameKind::PerCardInColumnBelow(per) => {
                    fame += (grid.count_in_column_below(s_idx) as i16) * (per as i16);
                }
                CheckFameKind::PerFishInGrid {
                    fame: per,
                    include_self,
                } => {
                    let cnt = if include_self {
                        fish_count
                    } else if def.is_fish() {
                        fish_count.saturating_sub(1)
                    } else {
                        fish_count
                    };
                    fame += (cnt as i16) * (per as i16);
                }
                CheckFameKind::IfAdjacentToFish(bonus) => {
                    let mut adj_fish = false;
                    'adj_f: for &n_idx in PlayerGrid::adjacent_neighbors(s_idx) {
                        for nc in grid.stacks[n_idx as usize].as_slice() {
                            if !nc.face_down && registry.get(nc.card).is_fish() {
                                adj_fish = true;
                                break 'adj_f;
                            }
                        }
                    }
                    if adj_fish {
                        fame += bonus as i16;
                    }
                }
                CheckFameKind::IfHenOrRoosterInMarketOrAnyGrid(bonus) => {
                    let in_own = grid.has_face_up_card(CardId::HEN)
                        || grid.has_face_up_card(CardId::ROOSTER);
                    let in_market = in_own
                        || ctx.market.iter().any(|m| {
                            m.map(|inst| inst.card == CardId::HEN || inst.card == CardId::ROOSTER)
                                .unwrap_or(false)
                        });
                    let found = in_market
                        || ctx.other_grids.iter().any(|og| {
                            og.has_face_up_card(CardId::HEN) || og.has_face_up_card(CardId::ROOSTER)
                        });
                    if found {
                        fame += bonus as i16;
                    }
                }
                CheckFameKind::IfDeckRemainingGte { min_cards, bonus } => {
                    if ctx.own_deck_remaining >= min_cards as usize {
                        fame += bonus as i16;
                    }
                }
                CheckFameKind::PerAdjacentOddRank(per) => {
                    let mut matches = 0i16;
                    for &n_idx in PlayerGrid::adjacent_neighbors(s_idx) {
                        for nc in grid.stacks[n_idx as usize].as_slice() {
                            if !nc.face_down && (registry.get(nc.card).rank & 1) == 1 {
                                matches += 1;
                            }
                        }
                    }
                    fame += matches * (per as i16);
                }
                CheckFameKind::PerCardRemainingInDeck(per) => {
                    fame += (ctx.own_deck_remaining as i16) * (per as i16);
                }
                CheckFameKind::IfGridCardCountGte { min_cards, bonus } => {
                    if total_cards >= min_cards as usize {
                        fame += bonus as i16;
                    }
                }
            }

            card_fames[s_idx][d_idx] = fame;
            total_fame += fame;
        }
    }

    // Pass 2: Cow copies the highest-fame orthogonally adjacent face-up card (including any card in an adjacent stack).
    if has_cow {
        for s_idx in 0..NUM_GRID_SLOTS {
            let stack = grid.stacks[s_idx].as_slice();
            for (d_idx, c) in stack.iter().enumerate() {
                if !c.face_down && registry.get(c.card).check_fame == CheckFameKind::CopyOneAdjacentCardFame {
                    let mut best_adj: i16 = 0;
                    for &n_idx in PlayerGrid::adjacent_neighbors(s_idx) {
                        let ns = grid.stacks[n_idx as usize].as_slice();
                        for (nd, nc) in ns.iter().enumerate() {
                            if !nc.face_down {
                                let nf = card_fames[n_idx as usize][nd];
                                if nf > best_adj {
                                    best_adj = nf;
                                }
                            }
                        }
                    }
                    card_fames[s_idx][d_idx] += best_adj;
                    total_fame += best_adj;
                }
            }
        }
    }

    total_fame
}

/// Fast single-player Flip + Check Fame entry point for benchmarking and Final-Flip Monte Carlo rollouts.
/// Zero heap allocations.
#[inline]
pub fn simulate_single_player_flip(
    registry: &CardRegistry,
    deck: &mut DeckBuf,
    dismissed: &DismissedPile,
    rng: &mut crate::rng::Xoshiro256PlusPlus,
) -> i16 {
    let mut scratch_deck = *deck;
    scratch_deck.shuffle(rng);
    let mut grid = PlayerGrid::new();
    let mut scratch_dismissed = *dismissed;
    let _ = execute_player_flip(registry, &mut scratch_deck, &mut grid, &mut scratch_dismissed, None);
    let ctx = ScoreContext {
        market: &ScoreContext::EMPTY_MARKET,
        other_grids: &[],
        own_deck_remaining: scratch_deck.len(),
        own_dismissed: &scratch_dismissed,
    };
    score_player_grid(registry, &grid, &ctx)
}

pub const fn main_slot_index(slot_0_to_5: usize) -> usize {
    MAIN_SLOT_START + slot_0_to_5
}
