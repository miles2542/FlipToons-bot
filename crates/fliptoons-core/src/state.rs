use crate::card::{
    AfterCheckFameKind, AfterMarketKind, CardId, CardRegistry, OnDismissKind, OnHireKind, Season,
};
pub use crate::card::StarterMode;
use crate::deck::{CardInstance, DeckBuf, DismissedPile, ToonDeck};
use crate::flip::{execute_player_flip, score_player_grid, ScoreContext};
pub use crate::flip::PendingAfterFlip;
use crate::grid::{
    is_lower_row, slot_col, GridCard, PlayerGrid, MAIN_SLOT_START, NUM_GRID_SLOTS,
};
use crate::rng::SplitRng;

pub const MAX_PLAYERS: usize = 8;
pub const MARKET_SLOTS: usize = 5;
pub const MARKET_PRICES: [i16; MARKET_SLOTS] = [3, 4, 7, 10, 15];
pub const SINGLE_SEASON_MARKET_SLOTS: usize = 5;
pub const COMBINED_MARKET_SLOTS: usize = 7;
pub const MAX_MARKET_SLOTS: usize = 7;
pub const MARKET_PRICES_5: [i16; SINGLE_SEASON_MARKET_SLOTS] = [3, 4, 7, 10, 15];
pub const MARKET_PRICES_7: [i16; COMBINED_MARKET_SLOTS] = [3, 3, 4, 7, 10, 15, 15];
pub const FINAL_FLIP_THRESHOLD: i16 = 30;
pub const CRITICS_CHOICE_BONUS: i16 = 3;
pub const MIN_DECK_SIZE_FOR_MANUAL_DISMISS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GameConfig {
    pub season: Season,
    pub num_players: u8,
    pub starter_mode: StarterMode,
    pub include_pig: bool,
    pub verified_only: bool,
}

impl GameConfig {
    pub const fn new(season: Season, num_players: u8) -> Self {
        Self {
            season,
            num_players,
            starter_mode: StarterMode::Default,
            include_pig: false,
            verified_only: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PendingAfterMarket {
    VultureDismiss { seat: u8 },
    AlligatorDismiss { seat: u8, target_slot: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Flip,
    AfterFlip,
    CheckFame,
    Market,
    AfterMarket,
    Cleanup,
    FinalFlip,
    GameOver,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubPhase {
    None,
    MarketAction,
    CrowHire { seat: u8, during_after_flip: bool },
    PantherDismiss { seat: u8 },
    RaccoonHire { seat: u8 },
    ButterflyDismiss { seat: u8 },
    SkunkDismiss { seat: u8 },
    HorseMarketCycle { seat: u8, market_slot: u8 },
    PigPlacement { seat: u8, card: CardInstance },
    AlligatorDismiss { seat: u8, target_slot: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    HireMarketSlot(usize),
    DismissGridCard { slot_idx: usize, depth: usize },
    PassMarketTurn,
    UndoLast,
    /// Crow free hire from market (Some(slot)) or skip (None).
    CrowChoose(Option<usize>),
    /// Panther / Skunk / Butterfly / Alligator grid dismiss target (None = skip when optional).
    TargetGridCard(Option<(usize, usize)>),
    /// Raccoon free hire from `(owner_seat, dismissed_idx)` or skip (None).
    RaccoonChoose(Option<(u8, usize)>),
    /// Horse binary decision for current market slot (`true` = discard, `false` = keep).
    HorseDiscardSlot(bool),
    /// Pig destination: `Some(seat)` for player deck, `None` for Toon deck.
    PigPlaceInDeck(Option<u8>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IllegalActionReason {
    WrongPhase,
    InvalidSlot,
    EmptyMarketSlot,
    InsufficientFame,
    NoActionsRemaining,
    CardFaceDown,
    CannotBeDismissed,
    DeckTooSmallToDismiss,
    InvalidTarget,
    CannotUndo,
    MandatoryActionCannotSkip,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UndoEntry {
    Hired {
        market_slot: usize,
        card: CardInstance,
        prev_spendable_fame: i16,
        prev_actions_remaining: u8,
        prev_actions_performed: u8,
    },
    Dismissed {
        slot_idx: usize,
        depth: usize,
        grid_card: GridCard,
        prev_spendable_fame: i16,
        prev_actions_remaining: u8,
        prev_actions_performed: u8,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UndoStack {
    entries: [Option<UndoEntry>; 8],
    len: u8,
}

impl Default for UndoStack {
    fn default() -> Self {
        Self::new()
    }
}

impl UndoStack {
    pub const fn new() -> Self {
        Self {
            entries: [None; 8],
            len: 0,
        }
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn push(&mut self, entry: UndoEntry) {
        let idx = self.len as usize;
        if idx < 8 {
            self.entries[idx] = Some(entry);
            self.len += 1;
        }
    }

    pub fn pop(&mut self) -> Option<UndoEntry> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        self.entries[self.len as usize].take()
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlayerState {
    pub grid: PlayerGrid,
    pub deck: DeckBuf,
    pub dismissed: DismissedPile,
    /// Locked Check Fame total (matches BGA `fameChecked`, excludes Firefly +2).
    pub fame: i16,
    /// Spendable Market Fame (includes Firefly +2 and Peacock on-hire bonus).
    pub spendable_fame: i16,
    pub actions_remaining: u8,
    pub actions_performed: u8,
    pub total_actions: u8,
    pub score: u16,
    pub final_flip_fame: i16,
    pub acted_this_market: bool,
    pub in_tiebreaker: bool,
}

impl Default for PlayerState {
    fn default() -> Self {
        Self::new()
    }
}

impl PlayerState {
    pub const fn new() -> Self {
        Self {
            grid: PlayerGrid::new(),
            deck: DeckBuf::new(),
            dismissed: DismissedPile::new(),
            fame: 0,
            spendable_fame: 0,
            actions_remaining: 0,
            actions_performed: 0,
            total_actions: 2,
            score: 0,
            final_flip_fame: 0,
            acted_this_market: false,
            in_tiebreaker: true,
        }
    }

    /// Total cards currently owned by this player (unrevealed deck + revealed grid).
    #[inline]
    pub fn total_owned_cards(&self) -> usize {
        self.deck.len() + self.grid.total_cards()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GameState {
    pub season: Season,
    pub num_players: u8,
    pub starter_mode: StarterMode,
    pub include_pig: bool,
    pub players: [PlayerState; MAX_PLAYERS],
    pub market: [Option<CardInstance>; MAX_MARKET_SLOTS],
    pub toon_deck: ToonDeck,
    pub market_discard_count: u16,
    pub first_player: u8,
    pub active_player: u8,
    pub critics_choice: Option<u8>,
    pub final_flip_triggered: bool,
    pub is_final_flip: bool,
    pub round: u32,
    pub phase: Phase,
    pub subphase: SubPhase,
    pub undo_stack: UndoStack,
    pub winner: Option<u8>,
    pub rng: SplitRng,
    pub horse_discard_mask: u8,
    pub pending_after_flip: [[Option<PendingAfterFlip>; 8]; MAX_PLAYERS],
    pub pending_after_flip_len: [u8; MAX_PLAYERS],
    pub pending_skunk_seat: Option<u8>,
    pub pending_after_market: [Option<PendingAfterMarket>; 16],
    pub pending_after_market_len: u8,
    pub after_market_scanned: bool,
    pub tiebreaker_rounds: u8,
    pub stale_rounds: u8,
    pub any_market_action_this_round: bool,
}

impl GameState {
    pub fn new(
        registry: &CardRegistry,
        season: Season,
        num_players: u8,
        market_seed: u64,
        flip_seed: u64,
    ) -> Self {
        Self::new_with_config(
            registry,
            GameConfig::new(season, num_players),
            market_seed,
            flip_seed,
        )
    }

    pub fn new_with_options(
        registry: &CardRegistry,
        season: Season,
        num_players: u8,
        market_seed: u64,
        flip_seed: u64,
        verified_only: bool,
    ) -> Self {
        let mut cfg = GameConfig::new(season, num_players);
        cfg.verified_only = verified_only;
        Self::new_with_config(registry, cfg, market_seed, flip_seed)
    }

    pub fn new_with_config(
        registry: &CardRegistry,
        config: GameConfig,
        market_seed: u64,
        flip_seed: u64,
    ) -> Self {
        let num_players = config.num_players;
        let season = config.season;
        assert!(
            (2..=MAX_PLAYERS as u8).contains(&num_players),
            "num_players must be in 2..=8"
        );
        let mut rng = SplitRng::new(market_seed, flip_seed);
        let mut players = [PlayerState::new(); MAX_PLAYERS];
        let mut next_inst_id: u16 = 1;

        for p in 0..num_players as usize {
            let starter_season = match config.starter_mode {
                StarterMode::Default => season,
                StarterMode::Season1 => Season::Season1,
                StarterMode::Season2 => Season::Season2,
                StarterMode::RandomPerPlayer => {
                    if (rng.market_rng.next_u64() & 1) == 0 {
                        Season::Season1
                    } else {
                        Season::Season2
                    }
                }
            };
            let starters = registry.starter_deck(starter_season);
            for &cid in &starters {
                players[p].deck.push_bottom(CardInstance::new(cid, next_inst_id));
                next_inst_id += 1;
            }
        }

        let mut toon_deck = ToonDeck::new();
        for def in registry.all_cards() {
            if def.is_starter {
                continue;
            }
            if config.verified_only && !def.verified {
                continue;
            }
            if def.id == CardId::PIG && !config.include_pig {
                continue;
            }
            let include = match season {
                Season::Season1 => def.season == 1,
                Season::Season2 => def.season == 2,
                Season::Combined => true,
            };
            if !include {
                continue;
            }
            let count = def.card_count.unwrap_or(1);
            for _ in 0..count {
                toon_deck.push(CardInstance::new(def.id, next_inst_id));
                next_inst_id += 1;
            }
        }
        toon_deck.shuffle(&mut rng.market_rng);

        let mut state = Self {
            season,
            num_players,
            starter_mode: config.starter_mode,
            include_pig: config.include_pig,
            players,
            market: [None; MAX_MARKET_SLOTS],
            toon_deck,
            market_discard_count: 0,
            first_player: 0,
            active_player: 0,
            critics_choice: None,
            final_flip_triggered: false,
            is_final_flip: false,
            round: 1,
            phase: Phase::Flip,
            subphase: SubPhase::None,
            undo_stack: UndoStack::new(),
            winner: None,
            rng,
            horse_discard_mask: 0,
            pending_after_flip: [[None; 8]; MAX_PLAYERS],
            pending_after_flip_len: [0; MAX_PLAYERS],
            pending_skunk_seat: None,
            pending_after_market: [None; 16],
            pending_after_market_len: 0,
            after_market_scanned: false,
            tiebreaker_rounds: 0,
            stale_rounds: 0,
            any_market_action_this_round: false,
        };
        state.refill_and_sort_market(registry);
        state
    }

    #[inline]
    pub const fn market_slot_count(&self) -> usize {
        match self.season {
            Season::Combined => COMBINED_MARKET_SLOTS,
            Season::Season1 | Season::Season2 => SINGLE_SEASON_MARKET_SLOTS,
        }
    }

    #[inline]
    pub fn market_price(&self, slot: usize) -> i16 {
        match self.season {
            Season::Combined => MARKET_PRICES_7[slot],
            Season::Season1 | Season::Season2 => MARKET_PRICES_5[slot],
        }
    }

    #[inline]
    pub fn active_market(&self) -> &[Option<CardInstance>] {
        &self.market[..self.market_slot_count()]
    }

    #[inline]
    pub fn market_count(&self) -> usize {
        self.active_market().iter().filter(|s| s.is_some()).count()
    }

    #[inline]
    pub fn clear_pending_after_flip(&mut self) {
        self.pending_after_flip = [[None; 8]; MAX_PLAYERS];
        self.pending_after_flip_len = [0; MAX_PLAYERS];
    }

    #[inline]
    pub fn push_pending_after_flip(&mut self, seat: usize, item: PendingAfterFlip) {
        let len = self.pending_after_flip_len[seat] as usize;
        if len < 8 {
            self.pending_after_flip[seat][len] = Some(item);
            self.pending_after_flip_len[seat] += 1;
        }
    }

    #[inline]
    pub fn pop_pending_after_flip(&mut self, seat: usize) -> Option<PendingAfterFlip> {
        let len = self.pending_after_flip_len[seat] as usize;
        if len == 0 {
            return None;
        }
        let item = self.pending_after_flip[seat][0].take();
        for i in 1..len {
            self.pending_after_flip[seat][i - 1] = self.pending_after_flip[seat][i];
        }
        self.pending_after_flip[seat][len - 1] = None;
        self.pending_after_flip_len[seat] -= 1;
        item
    }

    #[inline]
    pub fn push_pending_after_market(&mut self, item: PendingAfterMarket) {
        let len = self.pending_after_market_len as usize;
        if len < 16 {
            self.pending_after_market[len] = Some(item);
            self.pending_after_market_len += 1;
        }
    }

    #[inline]
    pub fn pop_pending_after_market(&mut self) -> Option<PendingAfterMarket> {
        let len = self.pending_after_market_len as usize;
        if len == 0 {
            return None;
        }
        let item = self.pending_after_market[0].take();
        for i in 1..len {
            self.pending_after_market[i - 1] = self.pending_after_market[i];
        }
        self.pending_after_market[len - 1] = None;
        self.pending_after_market_len -= 1;
        item
    }

    fn grid_contains_instance(&self, seat: usize, instance_id: u16) -> bool {
        for s_idx in 0..NUM_GRID_SLOTS {
            for c in self.players[seat].grid.stacks[s_idx].as_slice() {
                if c.instance_id == instance_id {
                    return true;
                }
            }
        }
        false
    }

    fn remove_card_from_grid_by_id(&mut self, seat: usize, instance_id: u16) -> Option<GridCard> {
        for s_idx in 0..NUM_GRID_SLOTS {
            let len = self.players[seat].grid.stacks[s_idx].len();
            for d in 0..len {
                if let Some(c) = self.players[seat].grid.stacks[s_idx].get(d) {
                    if c.instance_id == instance_id {
                        return self.players[seat].grid.stacks[s_idx].remove_at(d);
                    }
                }
            }
        }
        None
    }

    fn flush_final_flip_pending_after_flip(&mut self) {
        let n = self.num_players as usize;
        for seat in 0..n {
            let len = self.pending_after_flip_len[seat] as usize;
            for i in 0..len {
                if let Some(PendingAfterFlip::PigPlacement(card)) = self.pending_after_flip[seat][i] {
                    if !self.grid_contains_instance(seat, card.instance_id) {
                        self.players[seat].dismissed.push(card);
                    }
                }
            }
        }
        self.clear_pending_after_flip();
    }

    /// Refills empty market slots from `toon_deck` and sorts ascending by Rank.
    /// Depletion invariant: if fewer than `m` cards exist, slides them under the
    /// rightmost (highest-price) active slots in ascending Rank order.
    pub fn refill_and_sort_market(&mut self, registry: &CardRegistry) {
        let m = self.market_slot_count();
        let mut cards = [CardInstance::EMPTY; MAX_MARKET_SLOTS];
        let mut count = 0usize;
        for slot in &self.market[..m] {
            if let Some(c) = *slot {
                cards[count] = c;
                count += 1;
            }
        }
        while count < m {
            let Some(drawn) = self.toon_deck.pop_top() else {
                break;
            };
            cards[count] = drawn;
            count += 1;
        }
        self.sort_market_slice(registry, &mut cards[..count]);
        self.market = [None; MAX_MARKET_SLOTS];
        let start = m - count;
        for i in 0..count {
            self.market[start + i] = Some(cards[i]);
        }
    }

    /// Re-sorts currently present market cards without drawing from `toon_deck`.
    pub fn sort_existing_market(&mut self, registry: &CardRegistry) {
        let m = self.market_slot_count();
        let mut cards = [CardInstance::EMPTY; MAX_MARKET_SLOTS];
        let mut count = 0usize;
        for slot in &self.market[..m] {
            if let Some(c) = *slot {
                cards[count] = c;
                count += 1;
            }
        }
        self.sort_market_slice(registry, &mut cards[..count]);
        self.market = [None; MAX_MARKET_SLOTS];
        let start = m - count;
        for i in 0..count {
            self.market[start + i] = Some(cards[i]);
        }
    }

    fn sort_market_slice(&self, registry: &CardRegistry, slice: &mut [CardInstance]) {
        // Insertion sort on <= 7 items: stable and zero allocations.
        for i in 1..slice.len() {
            let key = slice[i];
            let key_rank = registry.get(key.card).rank;
            let mut j = i;
            while j > 0 && registry.get(slice[j - 1].card).rank > key_rank {
                slice[j] = slice[j - 1];
                j -= 1;
            }
            slice[j] = key;
        }
    }

    /// Runs simultaneous Flip for all active players (or tied players in Final Flip tiebreaker).
    pub fn run_flip_phase(&mut self, registry: &CardRegistry) {
        let n = self.num_players as usize;
        self.clear_pending_after_flip();
        self.pending_skunk_seat = None;

        for offset in 0..n {
            let seat = ((self.first_player as usize) + offset) % n;
            if self.is_final_flip && !self.players[seat].in_tiebreaker {
                continue;
            }
            let mut seat_rng = self.rng.flip_rng_for_seat(self.round, seat as u8);
            self.players[seat].grid.clear();
            self.players[seat].deck.shuffle(&mut seat_rng);
            let outcome = execute_player_flip(
                registry,
                &mut self.players[seat].deck,
                &mut self.players[seat].grid,
                &mut self.players[seat].dismissed,
                Some(&mut self.toon_deck),
            );
            for i in 0..outcome.deferred_after_flip_count as usize {
                if let Some(item) = outcome.deferred_after_flip[i] {
                    self.push_pending_after_flip(seat, item);
                }
            }
            self.players[seat].total_actions = 2 + outcome.bonus_actions_from_snake_peacock;
            self.players[seat].spendable_fame = outcome.bonus_fame_from_snake_peacock;
        }

        if self.is_final_flip {
            self.flush_final_flip_pending_after_flip();
        }
        // BGA executes Check Fame before After-Flip triggers (Snake on_hire / Crow hire / Skunk dismiss).
        self.phase = Phase::CheckFame;
        self.subphase = SubPhase::None;
    }

    /// Runs the Flip phase using per-physical-card CRN shuffle keys so adding/removing
    /// a card preserves the relative draw order of all other cards across sibling rollouts.
    pub fn run_flip_phase_with_crn(
        &mut self,
        registry: &CardRegistry,
        rollout_seed: u64,
        reshuffle_epoch: u32,
    ) {
        let n = self.num_players as usize;
        self.clear_pending_after_flip();
        self.pending_skunk_seat = None;

        for offset in 0..n {
            let seat = ((self.first_player as usize) + offset) % n;
            if self.is_final_flip && !self.players[seat].in_tiebreaker {
                continue;
            }
            self.players[seat].grid.clear();
            let seat_seed = crate::rng::splitmix64(rollout_seed ^ ((seat as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)));
            self.players[seat].deck.shuffle_by_crn_key(seat_seed, reshuffle_epoch);
            let outcome = execute_player_flip(
                registry,
                &mut self.players[seat].deck,
                &mut self.players[seat].grid,
                &mut self.players[seat].dismissed,
                Some(&mut self.toon_deck),
            );
            for i in 0..outcome.deferred_after_flip_count as usize {
                if let Some(item) = outcome.deferred_after_flip[i] {
                    self.push_pending_after_flip(seat, item);
                }
            }
            self.players[seat].total_actions = 2 + outcome.bonus_actions_from_snake_peacock;
            self.players[seat].spendable_fame = outcome.bonus_fame_from_snake_peacock;
        }

        if self.is_final_flip {
            self.flush_final_flip_pending_after_flip();
        }
        self.phase = Phase::CheckFame;
        self.subphase = SubPhase::None;
    }

    /// Evaluates Check Fame for all players, handles Critic's Choice and Final Flip trigger,
    /// and applies `after_check_fame` effects (Firefly +2 to `spendable_fame`, Skunk dismiss).
    pub fn resolve_check_fame(&mut self, registry: &CardRegistry) {
        let n = self.num_players as usize;
        let mut fames = [0i16; MAX_PLAYERS];

        for seat in 0..n {
            if self.is_final_flip && !self.players[seat].in_tiebreaker {
                continue;
            }
            let mut others_buf: [&PlayerGrid; MAX_PLAYERS] = [&self.players[0].grid; MAX_PLAYERS];
            let mut other_len = 0usize;
            for o in 0..n {
                if o != seat {
                    others_buf[other_len] = &self.players[o].grid;
                    other_len += 1;
                }
            }
            let ctx = ScoreContext {
                market: self.active_market(),
                other_grids: &others_buf[..other_len],
                own_deck_remaining: self.players[seat].deck.len(),
                own_dismissed: &self.players[seat].dismissed,
            };
            let mut score = score_player_grid(registry, &self.players[seat].grid, &ctx);
            if self.is_final_flip && self.critics_choice == Some(seat as u8) {
                score += CRITICS_CHOICE_BONUS;
            }
            fames[seat] = score;
        }

        for seat in 0..n {
            if self.is_final_flip && !self.players[seat].in_tiebreaker {
                continue;
            }
            self.players[seat].fame = fames[seat];
            // Add to spendable_fame (which may already contain Snake-Peacock bonus).
            self.players[seat].spendable_fame += fames[seat];
            self.players[seat].acted_this_market = false;
        }

        if self.is_final_flip {
            let mut best_fame = i16::MIN;
            let mut best_count = 0usize;
            let mut best_seat = 0u8;
            for seat in 0..n {
                if !self.players[seat].in_tiebreaker {
                    continue;
                }
                self.players[seat].final_flip_fame = fames[seat];
                if fames[seat] > best_fame {
                    best_fame = fames[seat];
                    best_count = 1;
                    best_seat = seat as u8;
                } else if fames[seat] == best_fame {
                    best_count += 1;
                }
            }
            if best_count == 1 {
                self.players[best_seat as usize].score += 1;
                self.winner = Some(best_seat);
                self.phase = Phase::GameOver;
                self.subphase = SubPhase::None;
            } else if self.tiebreaker_rounds >= 32 {
                // Guard against deterministic infinite tiebreakers (e.g. identical 4-card decks).
                let mut fallback_seat = best_seat;
                if let Some(cc) = self.critics_choice {
                    if self.players[cc as usize].in_tiebreaker && fames[cc as usize] == best_fame {
                        fallback_seat = cc;
                    }
                } else {
                    for offset in 0..n {
                        let s = ((self.first_player as usize) + offset) % n;
                        if self.players[s].in_tiebreaker && fames[s] == best_fame {
                            fallback_seat = s as u8;
                            break;
                        }
                    }
                }
                self.players[fallback_seat as usize].score += 1;
                self.winner = Some(fallback_seat);
                self.phase = Phase::GameOver;
                self.subphase = SubPhase::None;
            } else {
                // Tiebreaker: only tied players collect & reshuffle for another Final Flip.
                self.tiebreaker_rounds += 1;
                for seat in 0..n {
                    self.players[seat].in_tiebreaker =
                        self.players[seat].in_tiebreaker && fames[seat] == best_fame;
                    if self.players[seat].in_tiebreaker {
                        self.collect_player_grid(seat);
                    }
                }
                self.round += 1;
                self.phase = Phase::FinalFlip;
                self.subphase = SubPhase::None;
            }
            return;
        }

        // Standard round: check 30-Fame endgame trigger and Critic's Choice.
        let mut max_fame = i16::MIN;
        let mut max_count = 0usize;
        let mut max_seat = 0u8;
        for seat in 0..n {
            if fames[seat] > max_fame {
                max_fame = fames[seat];
                max_count = 1;
                max_seat = seat as u8;
            } else if fames[seat] == max_fame {
                max_count += 1;
            }
        }
        if max_fame >= FINAL_FLIP_THRESHOLD {
            self.final_flip_triggered = true;
            if max_count == 1 {
                self.critics_choice = Some(max_seat);
            } else {
                self.critics_choice = None;
            }
        }

        // After Check Fame: strictly lowest Fame player triggers Firefly (+2 spendable only) or Skunk.
        let mut min_fame = i16::MAX;
        let mut min_count = 0usize;
        let mut min_seat = 0usize;
        for seat in 0..n {
            if fames[seat] < min_fame {
                min_fame = fames[seat];
                min_count = 1;
                min_seat = seat;
            } else if fames[seat] == min_fame {
                min_count += 1;
            }
        }

        let mut skunk_seat: Option<u8> = None;
        if min_count == 1 {
            let mut firefly_bonus: i16 = 0;
            for stack in &self.players[min_seat].grid.stacks {
                for c in stack.as_slice() {
                    if c.face_down {
                        continue;
                    }
                    match registry.get(c.card).after_check_fame {
                        AfterCheckFameKind::LeastFameGain(bonus) => {
                            firefly_bonus += bonus as i16;
                        }
                        AfterCheckFameKind::LeastFameDismiss => {
                            skunk_seat = Some(min_seat as u8);
                        }
                        AfterCheckFameKind::None => {}
                    }
                }
            }
            // Firefly +2 is added to spendable_fame only; does NOT alter `fame` (fameChecked).
            self.players[min_seat].spendable_fame += firefly_bonus;
        }

        self.pending_skunk_seat =
            skunk_seat.filter(|&ss| self.has_any_dismissible_in_grid(registry, ss as usize));
        self.advance_after_flip_or_start_market(registry);
    }

    fn advance_after_flip_or_start_market(&mut self, registry: &CardRegistry) {
        let n = self.num_players as usize;
        for offset in 0..n {
            let seat = ((self.first_player as usize) + offset) % n;
            while let Some(item) = self.pop_pending_after_flip(seat) {
                match item {
                    PendingAfterFlip::CrowHire => {
                        if self.market_count() > 0 {
                            self.phase = Phase::AfterFlip;
                            self.active_player = seat as u8;
                            self.subphase = SubPhase::CrowHire {
                                seat: seat as u8,
                                during_after_flip: true,
                            };
                            return;
                        }
                    }
                    PendingAfterFlip::HorseMarketCycle => {
                        self.phase = Phase::AfterFlip;
                        self.active_player = seat as u8;
                        self.horse_discard_mask = 0;
                        self.subphase = SubPhase::HorseMarketCycle {
                            seat: seat as u8,
                            market_slot: 0,
                        };
                        return;
                    }
                    PendingAfterFlip::ButterflyDismiss => {
                        if self.has_face_up_caterpillar(seat) {
                            self.phase = Phase::AfterFlip;
                            self.active_player = seat as u8;
                            self.subphase = SubPhase::ButterflyDismiss { seat: seat as u8 };
                            return;
                        }
                    }
                    PendingAfterFlip::PantherDismiss => {
                        if self.has_any_dismissible_in_grid(registry, seat) {
                            self.phase = Phase::AfterFlip;
                            self.active_player = seat as u8;
                            self.subphase = SubPhase::PantherDismiss { seat: seat as u8 };
                            return;
                        }
                    }
                    PendingAfterFlip::RaccoonHire => {
                        if self.any_player_has_dismissed() {
                            self.phase = Phase::AfterFlip;
                            self.active_player = seat as u8;
                            self.subphase = SubPhase::RaccoonHire { seat: seat as u8 };
                            return;
                        }
                    }
                    PendingAfterFlip::PigPlacement(card) => {
                        // If Pig is currently on the player's grid (stacked by Snake), remove it first.
                        let _ = self.remove_card_from_grid_by_id(seat, card.instance_id);
                        self.phase = Phase::AfterFlip;
                        self.active_player = seat as u8;
                        self.subphase = SubPhase::PigPlacement {
                            seat: seat as u8,
                            card,
                        };
                        return;
                    }
                }
            }
        }
        if let Some(ss) = self.pending_skunk_seat.take() {
            if self.has_any_dismissible_in_grid(registry, ss as usize) {
                self.phase = Phase::AfterFlip;
                self.active_player = ss;
                self.subphase = SubPhase::SkunkDismiss { seat: ss };
                return;
            }
        }
        self.phase = Phase::Market;
        self.start_player_market_turn(self.first_player);
    }

    fn return_from_subphase(&mut self, registry: &CardRegistry) {
        match self.phase {
            Phase::AfterFlip => self.advance_after_flip_or_start_market(registry),
            Phase::AfterMarket => {
                self.subphase = SubPhase::None;
                self.resolve_after_market(registry);
            }
            _ => {
                self.subphase = SubPhase::MarketAction;
            }
        }
    }

    fn resolve_on_hire(&mut self, registry: &CardRegistry, seat: u8, card: CardInstance) {
        let def = registry.get(card.card);
        match def.on_hire {
            OnHireKind::None => {
                self.players[seat as usize].deck.push_bottom(card);
                self.return_from_subphase(registry);
            }
            OnHireKind::DismissFaceUpInGridFree => {
                self.players[seat as usize].deck.push_bottom(card);
                if self.has_any_dismissible_in_grid(registry, seat as usize) {
                    self.active_player = seat;
                    self.subphase = SubPhase::PantherDismiss { seat };
                } else {
                    self.return_from_subphase(registry);
                }
            }
            OnHireKind::HireAnyDismissedFree => {
                self.players[seat as usize].deck.push_bottom(card);
                if self.any_player_has_dismissed() {
                    self.active_player = seat;
                    self.subphase = SubPhase::RaccoonHire { seat };
                } else {
                    self.return_from_subphase(registry);
                }
            }
            OnHireKind::DismissCaterpillarInGrid => {
                self.players[seat as usize].deck.push_bottom(card);
                if self.has_face_up_caterpillar(seat as usize) {
                    self.active_player = seat;
                    self.subphase = SubPhase::ButterflyDismiss { seat };
                } else {
                    self.return_from_subphase(registry);
                }
            }
            OnHireKind::DiscardAnyMarketAndRefill => {
                self.players[seat as usize].deck.push_bottom(card);
                self.horse_discard_mask = 0;
                self.active_player = seat;
                self.subphase = SubPhase::HorseMarketCycle {
                    seat,
                    market_slot: 0,
                };
            }
            OnHireKind::PlaceInAnyDeck => {
                self.active_player = seat;
                self.subphase = SubPhase::PigPlacement { seat, card };
            }
            OnHireKind::GainFameAndBonusAction {
                bonus_fame,
                bonus_actions,
            } => {
                let p = &mut self.players[seat as usize];
                p.deck.push_bottom(card);
                p.spendable_fame += bonus_fame.unwrap_or(0) as i16;
                p.total_actions += bonus_actions;
                if self.phase == Phase::Market {
                    p.actions_remaining += bonus_actions;
                }
                self.return_from_subphase(registry);
            }
        }
    }

    fn resolve_free_dismiss(
        &mut self,
        registry: &CardRegistry,
        seat: u8,
        slot_idx: usize,
        depth: usize,
    ) {
        let gc = self.players[seat as usize].grid.stacks[slot_idx]
            .remove_at(depth)
            .unwrap();
        let def = registry.get(gc.card);
        match def.on_dismiss {
            OnDismissKind::HireFromMarketAndRefillFree => {
                self.players[seat as usize].dismissed.push(gc.to_instance());
                if self.market_count() > 0 {
                    self.active_player = seat;
                    self.subphase = SubPhase::CrowHire {
                        seat,
                        during_after_flip: false,
                    };
                } else {
                    self.return_from_subphase(registry);
                }
            }
            OnDismissKind::PlaceInAnyDeck => {
                self.active_player = seat;
                self.subphase = SubPhase::PigPlacement {
                    seat,
                    card: gc.to_instance(),
                };
            }
            OnDismissKind::None => {
                self.players[seat as usize].dismissed.push(gc.to_instance());
                self.return_from_subphase(registry);
            }
        }
    }

    fn start_player_market_turn(&mut self, seat: u8) {
        let p = &mut self.players[seat as usize];
        p.actions_remaining = p.total_actions;
        p.actions_performed = 0;
        self.undo_stack.clear();
        self.active_player = seat;
        self.subphase = SubPhase::MarketAction;
    }

    fn has_any_dismissible_in_grid(&self, registry: &CardRegistry, seat: usize) -> bool {
        for stack in &self.players[seat].grid.stacks {
            for c in stack.as_slice() {
                if !c.face_down && !registry.get(c.card).cannot_be_dismissed() {
                    return true;
                }
            }
        }
        false
    }

    fn has_face_up_caterpillar(&self, seat: usize) -> bool {
        self.players[seat].grid.has_face_up_card(CardId::CATERPILLAR)
    }

    fn any_player_has_dismissed(&self) -> bool {
        for s in 0..self.num_players as usize {
            if !self.players[s].dismissed.is_empty() {
                return true;
            }
        }
        false
    }

    pub fn is_action_legal(
        &self,
        registry: &CardRegistry,
        action: Action,
    ) -> Result<(), IllegalActionReason> {
        match (self.subphase, action) {
            (SubPhase::MarketAction, Action::HireMarketSlot(slot)) => {
                if self.phase != Phase::Market {
                    return Err(IllegalActionReason::WrongPhase);
                }
                if slot >= self.market_slot_count() {
                    return Err(IllegalActionReason::InvalidSlot);
                }
                if self.market[slot].is_none() {
                    return Err(IllegalActionReason::EmptyMarketSlot);
                }
                let p = &self.players[self.active_player as usize];
                if p.actions_remaining == 0 {
                    return Err(IllegalActionReason::NoActionsRemaining);
                }
                if p.spendable_fame < self.market_price(slot) {
                    return Err(IllegalActionReason::InsufficientFame);
                }
                Ok(())
            }
            (SubPhase::MarketAction, Action::DismissGridCard { slot_idx, depth }) => {
                if self.phase != Phase::Market {
                    return Err(IllegalActionReason::WrongPhase);
                }
                if slot_idx >= NUM_GRID_SLOTS {
                    return Err(IllegalActionReason::InvalidSlot);
                }
                let p = &self.players[self.active_player as usize];
                if p.actions_remaining == 0 {
                    return Err(IllegalActionReason::NoActionsRemaining);
                }
                if p.total_owned_cards() < MIN_DECK_SIZE_FOR_MANUAL_DISMISS {
                    return Err(IllegalActionReason::DeckTooSmallToDismiss);
                }
                let Some(gc) = p.grid.stacks[slot_idx].get(depth) else {
                    return Err(IllegalActionReason::InvalidTarget);
                };
                if gc.face_down {
                    return Err(IllegalActionReason::CardFaceDown);
                }
                if registry.get(gc.card).cannot_be_dismissed() {
                    return Err(IllegalActionReason::CannotBeDismissed);
                }
                let cost = p
                    .grid
                    .dismiss_cost(registry, slot_idx, depth)
                    .ok_or(IllegalActionReason::InvalidTarget)?;
                if p.spendable_fame < cost {
                    return Err(IllegalActionReason::InsufficientFame);
                }
                Ok(())
            }
            (SubPhase::MarketAction, Action::PassMarketTurn) => {
                if self.phase != Phase::Market {
                    return Err(IllegalActionReason::WrongPhase);
                }
                Ok(())
            }
            (SubPhase::MarketAction, Action::UndoLast) => {
                if self.phase != Phase::Market {
                    return Err(IllegalActionReason::WrongPhase);
                }
                if self.undo_stack.is_empty() {
                    return Err(IllegalActionReason::CannotUndo);
                }
                Ok(())
            }
            (SubPhase::CrowHire { .. }, Action::CrowChoose(opt_slot)) => {
                if let Some(slot) = opt_slot {
                    if slot >= self.market_slot_count() {
                        return Err(IllegalActionReason::InvalidSlot);
                    }
                    if self.market[slot].is_none() {
                        return Err(IllegalActionReason::EmptyMarketSlot);
                    }
                }
                Ok(())
            }
            (SubPhase::PantherDismiss { seat }, Action::TargetGridCard(opt_target)) => {
                let Some((slot_idx, depth)) = opt_target else {
                    if self.has_any_dismissible_in_grid(registry, seat as usize) {
                        return Err(IllegalActionReason::MandatoryActionCannotSkip);
                    }
                    return Ok(());
                };
                if slot_idx >= NUM_GRID_SLOTS {
                    return Err(IllegalActionReason::InvalidSlot);
                }
                let Some(gc) = self.players[seat as usize].grid.stacks[slot_idx].get(depth) else {
                    return Err(IllegalActionReason::InvalidTarget);
                };
                if gc.face_down {
                    return Err(IllegalActionReason::CardFaceDown);
                }
                if registry.get(gc.card).cannot_be_dismissed() {
                    return Err(IllegalActionReason::CannotBeDismissed);
                }
                Ok(())
            }
            (SubPhase::SkunkDismiss { seat }, Action::TargetGridCard(opt_target)) => {
                let Some((slot_idx, depth)) = opt_target else {
                    if self.has_any_dismissible_in_grid(registry, seat as usize) {
                        return Err(IllegalActionReason::MandatoryActionCannotSkip);
                    }
                    return Ok(());
                };
                if slot_idx >= NUM_GRID_SLOTS {
                    return Err(IllegalActionReason::InvalidSlot);
                }
                let Some(gc) = self.players[seat as usize].grid.stacks[slot_idx].get(depth) else {
                    return Err(IllegalActionReason::InvalidTarget);
                };
                if gc.face_down {
                    return Err(IllegalActionReason::CardFaceDown);
                }
                if registry.get(gc.card).cannot_be_dismissed() {
                    return Err(IllegalActionReason::CannotBeDismissed);
                }
                Ok(())
            }
            (SubPhase::ButterflyDismiss { seat }, Action::TargetGridCard(opt_target)) => {
                if let Some((slot_idx, depth)) = opt_target {
                    if slot_idx >= NUM_GRID_SLOTS {
                        return Err(IllegalActionReason::InvalidSlot);
                    }
                    let Some(gc) = self.players[seat as usize].grid.stacks[slot_idx].get(depth) else {
                        return Err(IllegalActionReason::InvalidTarget);
                    };
                    if gc.face_down || gc.card != CardId::CATERPILLAR {
                        return Err(IllegalActionReason::InvalidTarget);
                    }
                }
                Ok(())
            }
            (SubPhase::AlligatorDismiss { seat, target_slot }, Action::TargetGridCard(opt_target)) => {
                let Some((slot_idx, depth)) = opt_target else {
                    return Err(IllegalActionReason::MandatoryActionCannotSkip);
                };
                if slot_idx != target_slot as usize {
                    return Err(IllegalActionReason::InvalidTarget);
                }
                let Some(gc) = self.players[seat as usize].grid.stacks[slot_idx].get(depth) else {
                    return Err(IllegalActionReason::InvalidTarget);
                };
                if gc.face_down {
                    return Err(IllegalActionReason::CardFaceDown);
                }
                if registry.get(gc.card).cannot_be_dismissed() {
                    return Err(IllegalActionReason::CannotBeDismissed);
                }
                Ok(())
            }
            (SubPhase::RaccoonHire { .. }, Action::RaccoonChoose(opt_choice)) => {
                if let Some((owner_seat, idx)) = opt_choice {
                    if owner_seat >= self.num_players {
                        return Err(IllegalActionReason::InvalidTarget);
                    }
                    if idx >= self.players[owner_seat as usize].dismissed.len() {
                        return Err(IllegalActionReason::InvalidTarget);
                    }
                }
                Ok(())
            }
            (SubPhase::HorseMarketCycle { .. }, Action::HorseDiscardSlot(_)) => Ok(()),
            (SubPhase::PigPlacement { .. }, Action::PigPlaceInDeck(opt_seat)) => {
                if let Some(seat) = opt_seat {
                    if seat >= self.num_players {
                        return Err(IllegalActionReason::InvalidTarget);
                    }
                }
                Ok(())
            }
            _ => Err(IllegalActionReason::WrongPhase),
        }
    }

    pub fn apply_action(
        &mut self,
        registry: &CardRegistry,
        action: Action,
    ) -> Result<(), IllegalActionReason> {
        self.is_action_legal(registry, action)?;

        match (self.subphase, action) {
            (SubPhase::MarketAction, Action::HireMarketSlot(slot)) => {
                let seat = self.active_player;
                let card = self.market[slot].take().unwrap();
                let price = self.market_price(slot);
                let p = &mut self.players[seat as usize];
                let prev_fame = p.spendable_fame;
                let prev_rem = p.actions_remaining;
                let prev_perf = p.actions_performed;
                p.spendable_fame -= price;
                p.actions_remaining -= 1;
                p.actions_performed += 1;
                self.any_market_action_this_round = true;

                if registry.get(card.card).on_hire == OnHireKind::None {
                    p.deck.push_bottom(card);
                    self.undo_stack.push(UndoEntry::Hired {
                        market_slot: slot,
                        card,
                        prev_spendable_fame: prev_fame,
                        prev_actions_remaining: prev_rem,
                        prev_actions_performed: prev_perf,
                    });
                } else {
                    self.undo_stack.clear();
                    self.resolve_on_hire(registry, seat, card);
                }
            }
            (SubPhase::MarketAction, Action::DismissGridCard { slot_idx, depth }) => {
                let seat = self.active_player;
                let cost = self.players[seat as usize]
                    .grid
                    .dismiss_cost(registry, slot_idx, depth)
                    .unwrap();
                let p = &mut self.players[seat as usize];
                let prev_fame = p.spendable_fame;
                let prev_rem = p.actions_remaining;
                let prev_perf = p.actions_performed;
                let gc = p.grid.stacks[slot_idx].remove_at(depth).unwrap();
                p.spendable_fame -= cost;
                p.actions_remaining -= 1;
                p.actions_performed += 1;
                self.any_market_action_this_round = true;

                let def = registry.get(gc.card);
                match def.on_dismiss {
                    OnDismissKind::None => {
                        p.dismissed.push(gc.to_instance());
                        self.undo_stack.push(UndoEntry::Dismissed {
                            slot_idx,
                            depth,
                            grid_card: gc,
                            prev_spendable_fame: prev_fame,
                            prev_actions_remaining: prev_rem,
                            prev_actions_performed: prev_perf,
                        });
                    }
                    OnDismissKind::HireFromMarketAndRefillFree => {
                        p.dismissed.push(gc.to_instance());
                        self.undo_stack.clear();
                        if self.market_count() > 0 {
                            self.subphase = SubPhase::CrowHire {
                                seat,
                                during_after_flip: false,
                            };
                        }
                    }
                    OnDismissKind::PlaceInAnyDeck => {
                        self.undo_stack.clear();
                        self.subphase = SubPhase::PigPlacement {
                            seat,
                            card: gc.to_instance(),
                        };
                    }
                }
            }
            (SubPhase::MarketAction, Action::UndoLast) => {
                let seat = self.active_player as usize;
                let entry = self.undo_stack.pop().unwrap();
                match entry {
                    UndoEntry::Hired {
                        market_slot,
                        card,
                        prev_spendable_fame,
                        prev_actions_remaining,
                        prev_actions_performed,
                    } => {
                        let p = &mut self.players[seat];
                        let _ = p.deck.remove_by_instance_id(card.instance_id);
                        self.market[market_slot] = Some(card);
                        p.spendable_fame = prev_spendable_fame;
                        p.actions_remaining = prev_actions_remaining;
                        p.actions_performed = prev_actions_performed;
                    }
                    UndoEntry::Dismissed {
                        slot_idx,
                        depth,
                        grid_card,
                        prev_spendable_fame,
                        prev_actions_remaining,
                        prev_actions_performed,
                    } => {
                        let p = &mut self.players[seat];
                        let _ = p.dismissed.remove_by_instance_id(grid_card.instance_id);
                        p.grid.stacks[slot_idx].insert(depth, grid_card);
                        p.spendable_fame = prev_spendable_fame;
                        p.actions_remaining = prev_actions_remaining;
                        p.actions_performed = prev_actions_performed;
                    }
                }
            }
            (SubPhase::MarketAction, Action::PassMarketTurn) => {
                self.finish_current_market_turn(registry);
            }
            (
                SubPhase::CrowHire {
                    seat,
                    during_after_flip: _,
                },
                Action::CrowChoose(opt_slot),
            ) => {
                if let Some(slot) = opt_slot {
                    let card = self.market[slot].take().unwrap();
                    self.refill_and_sort_market(registry);
                    self.resolve_on_hire(registry, seat, card);
                } else {
                    self.return_from_subphase(registry);
                }
            }
            (SubPhase::PantherDismiss { seat }, Action::TargetGridCard(opt_target)) => {
                if let Some((slot_idx, depth)) = opt_target {
                    self.resolve_free_dismiss(registry, seat, slot_idx, depth);
                } else {
                    self.return_from_subphase(registry);
                }
            }
            (SubPhase::SkunkDismiss { seat }, Action::TargetGridCard(opt_target)) => {
                if let Some((slot_idx, depth)) = opt_target {
                    self.resolve_free_dismiss(registry, seat, slot_idx, depth);
                } else {
                    self.return_from_subphase(registry);
                }
            }
            (SubPhase::ButterflyDismiss { seat }, Action::TargetGridCard(opt_target)) => {
                if let Some((slot_idx, depth)) = opt_target {
                    self.resolve_free_dismiss(registry, seat, slot_idx, depth);
                } else {
                    self.return_from_subphase(registry);
                }
            }
            (SubPhase::RaccoonHire { seat }, Action::RaccoonChoose(opt_choice)) => {
                if let Some((owner, idx)) = opt_choice {
                    let card = self.players[owner as usize].dismissed.remove_at(idx).unwrap();
                    self.resolve_on_hire(registry, seat, card);
                } else {
                    self.return_from_subphase(registry);
                }
            }
            (SubPhase::HorseMarketCycle { seat, market_slot }, Action::HorseDiscardSlot(discard)) => {
                let m = self.market_slot_count();
                if discard && self.market[market_slot as usize].is_some() {
                    self.horse_discard_mask |= 1 << market_slot;
                }
                if (market_slot as usize) + 1 < m {
                    self.subphase = SubPhase::HorseMarketCycle {
                        seat,
                        market_slot: market_slot + 1,
                    };
                } else {
                    for s in 0..m {
                        if (self.horse_discard_mask & (1 << s)) != 0 && self.market[s].take().is_some() {
                            self.market_discard_count += 1;
                        }
                    }
                    self.horse_discard_mask = 0;
                    self.refill_and_sort_market(registry);
                    self.return_from_subphase(registry);
                }
            }
            (SubPhase::PigPlacement { card, .. }, Action::PigPlaceInDeck(opt_dest)) => {
                if let Some(dest_seat) = opt_dest {
                    self.players[dest_seat as usize].deck.push_bottom(card);
                } else {
                    self.toon_deck.push(card);
                    self.toon_deck.shuffle(&mut self.rng.market_rng);
                }
                self.return_from_subphase(registry);
            }
            (SubPhase::AlligatorDismiss { seat, .. }, Action::TargetGridCard(Some((slot_idx, depth)))) => {
                self.resolve_free_dismiss(registry, seat, slot_idx, depth);
            }
            _ => return Err(IllegalActionReason::WrongPhase),
        }

        Ok(())
    }

    fn finish_current_market_turn(&mut self, registry: &CardRegistry) {
        let seat = self.active_player as usize;
        self.players[seat].acted_this_market = true;
        self.undo_stack.clear();
        // Refill market after EACH player's Market turn.
        self.refill_and_sort_market(registry);

        let n = self.num_players as usize;
        let next_seat = (seat + 1) % n;
        if !self.players[next_seat].acted_this_market {
            self.start_player_market_turn(next_seat as u8);
        } else {
            self.phase = Phase::AfterMarket;
            self.subphase = SubPhase::None;
            self.after_market_scanned = false;
            self.pending_after_market_len = 0;
        }
    }

    /// Returns `true` if paying Fame + a Market action to dismiss `(slot_idx, depth)` during
    /// `SubPhase::MarketAction` is strictly redundant because `resolve_after_market` is guaranteed
    /// to dismiss that exact card for free (Groundhog in first/last slot, Donkey in lower row, or
    /// sole dismissible card right-adjacent to a face-up Alligator), and the card has no `on_dismiss`
    /// trigger (Crow/Pig) whose mid-Market timing matters.
    pub fn is_guaranteed_free_after_market_dismiss(
        &self,
        registry: &CardRegistry,
        seat: usize,
        slot_idx: usize,
        depth: usize,
    ) -> bool {
        let Some(gc) = self.players[seat].grid.stacks[slot_idx].get(depth) else {
            return false;
        };
        if gc.face_down {
            return false;
        }
        let def = registry.get(gc.card);
        if def.cannot_be_dismissed() || def.on_dismiss != OnDismissKind::None {
            return false;
        }
        match def.after_market {
            AfterMarketKind::DismissSelfIfFirstOrLastSlot
                if slot_idx == MAIN_SLOT_START || slot_idx == NUM_GRID_SLOTS - 1 =>
            {
                return true;
            }
            AfterMarketKind::DismissSelfIfLowerRow if is_lower_row(slot_idx) => {
                return true;
            }
            _ => {}
        }
        if slot_col(slot_idx) > 0 {
            let left_slot = slot_idx - 1;
            let alligator_count = self.players[seat].grid.stacks[left_slot]
                .as_slice()
                .iter()
                .filter(|c| {
                    !c.face_down
                        && registry.get(c.card).after_market
                            == AfterMarketKind::DismissAdjacentRight
                })
                .count();
            if alligator_count > 0 {
                let dismissible_count = self.players[seat].grid.stacks[slot_idx]
                    .as_slice()
                    .iter()
                    .filter(|c| !c.face_down && !registry.get(c.card).cannot_be_dismissed())
                    .count();
                if alligator_count >= dismissible_count {
                    return true;
                }
            }
        }
        false
    }

    /// Resolves mandatory `after_market` abilities (Groundhog, Donkey, Vulture, Alligator).
    /// May pause in `Phase::AfterMarket` with `SubPhase::AlligatorDismiss`, `SubPhase::CrowHire`,
    /// or `SubPhase::PigPlacement` when player choice is required, resuming cleanly on completion.
    pub fn resolve_after_market(&mut self, registry: &CardRegistry) {
        if !self.after_market_scanned {
            self.after_market_scanned = true;
            self.pending_after_market = [None; 16];
            self.pending_after_market_len = 0;

            let n = self.num_players as usize;
            for offset in 0..n {
                let seat = ((self.first_player as usize) + offset) % n;

                // Collect triggers first so mutations don't shift indices while scanning.
                let mut dismiss_groundhog_donkey: [(usize, usize); 12] = [(0, 0); 12];
                let mut gd_len = 0usize;
                let mut vulture_count = 0usize;
                let mut alligator_targets: [usize; 6] = [0; 6];
                let mut alli_len = 0usize;

                for s_idx in 0..NUM_GRID_SLOTS {
                    for (d_idx, gc) in self.players[seat].grid.stacks[s_idx].as_slice().iter().enumerate() {
                        if gc.face_down {
                            continue;
                        }
                        match registry.get(gc.card).after_market {
                            AfterMarketKind::DismissSelfIfFirstOrLastSlot => {
                                // Groundhog checks only the 6 main slots (slot 0 = idx 6, slot 5 = idx 11).
                                if s_idx == MAIN_SLOT_START || s_idx == NUM_GRID_SLOTS - 1 {
                                    if gd_len < dismiss_groundhog_donkey.len() {
                                        dismiss_groundhog_donkey[gd_len] = (s_idx, d_idx);
                                        gd_len += 1;
                                    }
                                }
                            }
                            AfterMarketKind::DismissSelfIfLowerRow => {
                                if is_lower_row(s_idx) && gd_len < dismiss_groundhog_donkey.len() {
                                    dismiss_groundhog_donkey[gd_len] = (s_idx, d_idx);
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

                // Dismiss Groundhog / Donkey in reverse depth order so indices stay valid.
                for i in (0..gd_len).rev() {
                    let (s_idx, d_idx) = dismiss_groundhog_donkey[i];
                    if let Some(gc) = self.players[seat].grid.stacks[s_idx].remove_at(d_idx) {
                        self.players[seat].dismissed.push(gc.to_instance());
                    }
                }

                for _ in 0..vulture_count {
                    self.push_pending_after_market(PendingAfterMarket::VultureDismiss {
                        seat: seat as u8,
                    });
                }
                for i in 0..alli_len {
                    self.push_pending_after_market(PendingAfterMarket::AlligatorDismiss {
                        seat: seat as u8,
                        target_slot: alligator_targets[i] as u8,
                    });
                }
            }
        }

        while let Some(item) = self.pop_pending_after_market() {
            match item {
                PendingAfterMarket::VultureDismiss { seat } => {
                    if let Some((low_s, low_d)) = self.players[seat as usize]
                        .grid
                        .find_lowest_rank_face_up(registry, None, true)
                    {
                        let gc = self.players[seat as usize].grid.stacks[low_s]
                            .remove_at(low_d)
                            .unwrap();
                        match registry.get(gc.card).on_dismiss {
                            OnDismissKind::HireFromMarketAndRefillFree => {
                                self.players[seat as usize].dismissed.push(gc.to_instance());
                                if self.market_count() > 0 {
                                    self.active_player = seat;
                                    self.subphase = SubPhase::CrowHire {
                                        seat,
                                        during_after_flip: false,
                                    };
                                    return;
                                }
                            }
                            OnDismissKind::PlaceInAnyDeck => {
                                self.active_player = seat;
                                self.subphase = SubPhase::PigPlacement {
                                    seat,
                                    card: gc.to_instance(),
                                };
                                return;
                            }
                            OnDismissKind::None => {
                                self.players[seat as usize].dismissed.push(gc.to_instance());
                            }
                        }
                    }
                }
                PendingAfterMarket::AlligatorDismiss { seat, target_slot } => {
                    let ts = target_slot as usize;
                    let stack = self.players[seat as usize].grid.stacks[ts].as_slice();
                    let mut first_card: Option<CardId> = None;
                    let mut has_distinct = false;
                    let mut top_dismissible: Option<usize> = None;
                    for (d, c) in stack.iter().enumerate() {
                        if !c.face_down && !registry.get(c.card).cannot_be_dismissed() {
                            top_dismissible = Some(d);
                            if let Some(fc) = first_card {
                                if fc != c.card {
                                    has_distinct = true;
                                }
                            } else {
                                first_card = Some(c.card);
                            }
                        }
                    }
                    if has_distinct {
                        self.active_player = seat;
                        self.subphase = SubPhase::AlligatorDismiss { seat, target_slot };
                        return;
                    } else if let Some(d) = top_dismissible {
                        let gc = self.players[seat as usize].grid.stacks[ts]
                            .remove_at(d)
                            .unwrap();
                        match registry.get(gc.card).on_dismiss {
                            OnDismissKind::HireFromMarketAndRefillFree => {
                                self.players[seat as usize].dismissed.push(gc.to_instance());
                                if self.market_count() > 0 {
                                    self.active_player = seat;
                                    self.subphase = SubPhase::CrowHire {
                                        seat,
                                        during_after_flip: false,
                                    };
                                    return;
                                }
                            }
                            OnDismissKind::PlaceInAnyDeck => {
                                self.active_player = seat;
                                self.subphase = SubPhase::PigPlacement {
                                    seat,
                                    card: gc.to_instance(),
                                };
                                return;
                            }
                            OnDismissKind::None => {
                                self.players[seat as usize].dismissed.push(gc.to_instance());
                            }
                        }
                    }
                }
            }
        }

        self.after_market_scanned = false;
        self.phase = Phase::Cleanup;
        self.subphase = SubPhase::None;
    }

    fn collect_player_grid(&mut self, seat: usize) {
        for s_idx in 0..NUM_GRID_SLOTS {
            while let Some(gc) = self.players[seat].grid.stacks[s_idx].pop() {
                self.players[seat].deck.push_bottom(gc.to_instance());
            }
        }
    }

    /// Executes Cleanup: returns grid cards to decks, resets fame, applies 2P market discard,
    /// rotates first player, and transitions to next Flip or Final Flip.
    pub fn resolve_cleanup(&mut self, registry: &CardRegistry) {
        let n = self.num_players as usize;
        for seat in 0..n {
            self.collect_player_grid(seat);
            self.players[seat].fame = 0;
            self.players[seat].spendable_fame = 0;
            self.players[seat].actions_remaining = 0;
            self.players[seat].actions_performed = 0;
            self.players[seat].total_actions = 2;
            self.players[seat].acted_this_market = false;
        }

        // 2-Player special rule: discard leftmost and rightmost occupied market cards, then refill & re-sort.
        if self.num_players == 2 {
            let m = self.market_slot_count();
            let first_occ = self.market[..m].iter().position(|s| s.is_some());
            let last_occ = self.market[..m].iter().rposition(|s| s.is_some());
            if let Some(l) = first_occ {
                self.market[l] = None;
                self.market_discard_count += 1;
            }
            if let Some(r) = last_occ {
                if Some(r) != first_occ {
                    self.market[r] = None;
                    self.market_discard_count += 1;
                }
            }
            self.refill_and_sort_market(registry);
        }

        if self.any_market_action_this_round {
            self.stale_rounds = 0;
        } else {
            self.stale_rounds = self.stale_rounds.saturating_add(1);
        }
        self.any_market_action_this_round = false;

        let stalemate = (self.toon_deck.is_empty() && self.stale_rounds >= 3)
            || self.stale_rounds >= 10;

        self.first_player = ((self.first_player as usize + 1) % n) as u8;
        self.round += 1;

        if self.final_flip_triggered || self.market_count() == 0 || stalemate {
            self.is_final_flip = true;
            for seat in 0..n {
                self.players[seat].in_tiebreaker = true;
            }
            self.phase = Phase::FinalFlip;
        } else {
            self.phase = Phase::Flip;
        }
        self.subphase = SubPhase::None;
    }

    /// Exact total number of cards across all zones (including any in-flight Pig card).
    pub fn total_card_count(&self) -> usize {
        let mut total = self.market_count() + self.toon_deck.len() + self.market_discard_count as usize;
        for seat in 0..self.num_players as usize {
            let p = &self.players[seat];
            total += p.deck.len() + p.grid.total_cards() + p.dismissed.len();
        }
        if matches!(self.subphase, SubPhase::PigPlacement { .. }) {
            total += 1;
        }
        for seat in 0..self.num_players as usize {
            let len = self.pending_after_flip_len[seat] as usize;
            for i in 0..len {
                if let Some(PendingAfterFlip::PigPlacement(card)) = self.pending_after_flip[seat][i] {
                    if !self.grid_contains_instance(seat, card.instance_id) {
                        total += 1;
                    }
                }
            }
        }
        total
    }

    /// Enumerates all legal actions for the active player in the current phase/subphase.
    pub fn legal_actions(&self, registry: &CardRegistry, include_undo: bool) -> Vec<Action> {
        let mut out = Vec::with_capacity(20);
        match self.subphase {
            SubPhase::None => {}
            SubPhase::MarketAction => {
                if self.phase != Phase::Market {
                    return out;
                }
                let p = &self.players[self.active_player as usize];
                if p.actions_remaining > 0 {
                    for slot in 0..self.market_slot_count() {
                        if self.market[slot].is_some() && p.spendable_fame >= self.market_price(slot) {
                            out.push(Action::HireMarketSlot(slot));
                        }
                    }
                    if p.total_owned_cards() >= MIN_DECK_SIZE_FOR_MANUAL_DISMISS {
                        for slot_idx in 0..NUM_GRID_SLOTS {
                            let slen = p.grid.stacks[slot_idx].len();
                            for depth in 0..slen {
                                if let Some(cost) = p.grid.dismiss_cost(registry, slot_idx, depth) {
                                    if p.spendable_fame >= cost {
                                        out.push(Action::DismissGridCard { slot_idx, depth });
                                    }
                                }
                            }
                        }
                    }
                }
                if include_undo && !self.undo_stack.is_empty() {
                    out.push(Action::UndoLast);
                }
                out.push(Action::PassMarketTurn);
            }
            SubPhase::CrowHire { .. } => {
                for slot in 0..self.market_slot_count() {
                    if self.market[slot].is_some() {
                        out.push(Action::CrowChoose(Some(slot)));
                    }
                }
                out.push(Action::CrowChoose(None));
            }
            SubPhase::PantherDismiss { seat } => {
                let grid = &self.players[seat as usize].grid;
                for slot_idx in 0..NUM_GRID_SLOTS {
                    for (depth, gc) in grid.stacks[slot_idx].as_slice().iter().enumerate() {
                        if !gc.face_down && !registry.get(gc.card).cannot_be_dismissed() {
                            out.push(Action::TargetGridCard(Some((slot_idx, depth))));
                        }
                    }
                }
                if out.is_empty() {
                    out.push(Action::TargetGridCard(None));
                }
            }
            SubPhase::SkunkDismiss { seat } => {
                let grid = &self.players[seat as usize].grid;
                for slot_idx in 0..NUM_GRID_SLOTS {
                    for (depth, gc) in grid.stacks[slot_idx].as_slice().iter().enumerate() {
                        if !gc.face_down && !registry.get(gc.card).cannot_be_dismissed() {
                            out.push(Action::TargetGridCard(Some((slot_idx, depth))));
                        }
                    }
                }
                if out.is_empty() {
                    out.push(Action::TargetGridCard(None));
                }
            }
            SubPhase::ButterflyDismiss { seat } => {
                let grid = &self.players[seat as usize].grid;
                for slot_idx in 0..NUM_GRID_SLOTS {
                    for (depth, gc) in grid.stacks[slot_idx].as_slice().iter().enumerate() {
                        if !gc.face_down && gc.card == CardId::CATERPILLAR {
                            out.push(Action::TargetGridCard(Some((slot_idx, depth))));
                        }
                    }
                }
                out.push(Action::TargetGridCard(None));
            }
            SubPhase::AlligatorDismiss { seat, target_slot } => {
                let slot_idx = target_slot as usize;
                let stack = &self.players[seat as usize].grid.stacks[slot_idx];
                for (depth, gc) in stack.as_slice().iter().enumerate() {
                    if !gc.face_down && !registry.get(gc.card).cannot_be_dismissed() {
                        out.push(Action::TargetGridCard(Some((slot_idx, depth))));
                    }
                }
            }
            SubPhase::RaccoonHire { .. } => {
                for owner in 0..self.num_players {
                    let dlen = self.players[owner as usize].dismissed.len();
                    for idx in 0..dlen {
                        out.push(Action::RaccoonChoose(Some((owner, idx))));
                    }
                }
                out.push(Action::RaccoonChoose(None));
            }
            SubPhase::HorseMarketCycle { .. } => {
                out.push(Action::HorseDiscardSlot(false));
                out.push(Action::HorseDiscardSlot(true));
            }
            SubPhase::PigPlacement { .. } => {
                for seat in 0..self.num_players {
                    out.push(Action::PigPlaceInDeck(Some(seat)));
                }
                out.push(Action::PigPlaceInDeck(None));
            }
        }
        out
    }

    /// Advances all automatic (non-decision) phases until either `Phase::GameOver`
    /// or a player decision is required (`subphase != SubPhase::None`).
    pub fn advance_until_decision(&mut self, registry: &CardRegistry) {
        loop {
            match self.phase {
                Phase::Flip | Phase::FinalFlip => {
                    self.run_flip_phase(registry);
                }
                Phase::CheckFame => {
                    self.resolve_check_fame(registry);
                }
                Phase::AfterMarket => {
                    if self.subphase != SubPhase::None {
                        return;
                    }
                    self.resolve_after_market(registry);
                }
                Phase::Cleanup => {
                    self.resolve_cleanup(registry);
                }
                Phase::AfterFlip | Phase::Market => {
                    if self.subphase != SubPhase::None {
                        return;
                    }
                    // Defensive fallback if subphase is None in Market/AfterFlip.
                    if self.phase == Phase::AfterFlip {
                        self.advance_after_flip_or_start_market(registry);
                    } else {
                        self.phase = Phase::AfterMarket;
                    }
                }
                Phase::GameOver => return,
            }
        }
    }
}
