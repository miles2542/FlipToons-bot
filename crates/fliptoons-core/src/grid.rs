use crate::card::{CardId, CardRegistry};
use crate::deck::CardInstance;

/// Total grid slots: BGA slots `-6..=5` mapped to `idx = (slot + 6) as usize`.
/// - `0..3`: extra row 2 (`-6, -5, -4`)
/// - `3..6`: extra row 1 (`-3, -2, -1`)
/// - `6..9`: upper row (`0, 1, 2`)
/// - `9..12`: lower row (`3, 4, 5`)
pub const NUM_GRID_SLOTS: usize = 12;
pub const MAIN_SLOT_START: usize = 6;
pub const UPPER_ROW_START: usize = 6;
pub const LOWER_ROW_START: usize = 9;
pub const MAX_STACK: usize = 12;

/// Precomputed orthogonal neighbor slot indices for each of the 12 grid slots.
pub const ADJACENT_SLOTS: [[u8; 4]; NUM_GRID_SLOTS] = [
    [1, 3, 255, 255],   // 0 (-6): right=1, down=3
    [0, 2, 4, 255],     // 1 (-5): left=0, right=2, down=4
    [1, 5, 255, 255],   // 2 (-4): left=1, down=5
    [0, 4, 6, 255],     // 3 (-3): up=0, right=4, down=6
    [1, 3, 5, 7],       // 4 (-2): up=1, left=3, right=5, down=7
    [2, 4, 8, 255],     // 5 (-1): up=2, left=4, down=8
    [3, 7, 9, 255],     // 6 (0):  up=3, right=7, down=9
    [4, 6, 8, 10],      // 7 (1):  up=4, left=6, right=8, down=10
    [5, 7, 11, 255],    // 8 (2):  up=5, left=7, down=11
    [6, 10, 255, 255],  // 9 (3):  up=6, right=10
    [7, 9, 11, 255],    // 10 (4): up=7, left=9, right=11
    [8, 10, 255, 255],  // 11 (5): up=8, left=10
];

pub const ADJACENT_COUNTS: [u8; NUM_GRID_SLOTS] = [2, 3, 2, 3, 4, 3, 3, 4, 3, 2, 3, 2];

#[inline]
pub const fn bga_slot_to_idx(slot: i8) -> Option<usize> {
    if slot >= -6 && slot <= 5 {
        Some((slot + 6) as usize)
    } else {
        None
    }
}

#[inline]
pub const fn idx_to_bga_slot(idx: usize) -> i8 {
    (idx as i8) - 6
}

#[inline]
pub const fn slot_row(idx: usize) -> usize {
    idx / 3
}

#[inline]
pub const fn slot_col(idx: usize) -> usize {
    idx % 3
}

#[inline]
pub const fn is_upper_row(idx: usize) -> bool {
    idx >= 6 && idx <= 8
}

#[inline]
pub const fn is_lower_row(idx: usize) -> bool {
    idx >= 9 && idx <= 11
}

#[inline]
pub const fn is_main_slot(idx: usize) -> bool {
    idx >= 6 && idx < 12
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GridCard {
    pub card: CardId,
    pub face_down: bool,
    pub instance_id: u16,
}

impl GridCard {
    pub const EMPTY: GridCard = GridCard {
        card: CardId::NONE,
        face_down: false,
        instance_id: 0,
    };

    #[inline]
    pub const fn new(card: CardId, instance_id: u16) -> Self {
        Self {
            card,
            face_down: false,
            instance_id,
        }
    }

    #[inline]
    pub const fn from_instance(inst: CardInstance) -> Self {
        Self {
            card: inst.card,
            face_down: false,
            instance_id: inst.instance_id,
        }
    }

    #[inline]
    pub const fn to_instance(self) -> CardInstance {
        CardInstance {
            card: self.card,
            instance_id: self.instance_id,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotStack {
    cards: [GridCard; MAX_STACK],
    len: u8,
}

impl Default for SlotStack {
    fn default() -> Self {
        Self::new()
    }
}

impl SlotStack {
    pub const fn new() -> Self {
        Self {
            cards: [GridCard::EMPTY; MAX_STACK],
            len: 0,
        }
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn push(&mut self, card: GridCard) -> Option<usize> {
        let idx = self.len as usize;
        if idx >= MAX_STACK {
            return None;
        }
        self.cards[idx] = card;
        self.len += 1;
        Some(idx)
    }

    #[inline]
    pub fn insert(&mut self, depth: usize, card: GridCard) -> bool {
        let n = self.len as usize;
        if n >= MAX_STACK || depth > n {
            return false;
        }
        let mut i = n;
        while i > depth {
            self.cards[i] = self.cards[i - 1];
            i -= 1;
        }
        self.cards[depth] = card;
        self.len += 1;
        true
    }

    #[inline]
    pub fn pop(&mut self) -> Option<GridCard> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        Some(self.cards[self.len as usize])
    }

    #[inline]
    pub fn remove_at(&mut self, depth: usize) -> Option<GridCard> {
        let n = self.len as usize;
        if depth >= n {
            return None;
        }
        let item = self.cards[depth];
        for i in depth..(n - 1) {
            self.cards[i] = self.cards[i + 1];
        }
        self.len -= 1;
        Some(item)
    }

    #[inline]
    pub fn get(&self, depth: usize) -> Option<&GridCard> {
        if depth < self.len as usize {
            Some(&self.cards[depth])
        } else {
            None
        }
    }

    #[inline]
    pub fn get_mut(&mut self, depth: usize) -> Option<&mut GridCard> {
        if depth < self.len as usize {
            Some(&mut self.cards[depth])
        } else {
            None
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[GridCard] {
        &self.cards[..self.len as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlayerGrid {
    pub stacks: [SlotStack; NUM_GRID_SLOTS],
}

impl Default for PlayerGrid {
    fn default() -> Self {
        Self::new()
    }
}

impl PlayerGrid {
    pub const fn new() -> Self {
        Self {
            stacks: [SlotStack::new(); NUM_GRID_SLOTS],
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        for s in &mut self.stacks {
            s.clear();
        }
    }

    #[inline]
    pub fn first_empty_main_slot(&self) -> Option<usize> {
        let mut i = MAIN_SLOT_START;
        while i < NUM_GRID_SLOTS {
            if self.stacks[i].is_empty() {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    #[inline]
    pub fn total_cards(&self) -> usize {
        let mut total = 0;
        let mut i = 0;
        while i < NUM_GRID_SLOTS {
            total += self.stacks[i].len();
            i += 1;
        }
        total
    }

    #[inline]
    pub fn face_up_cards(&self) -> usize {
        let mut total = 0;
        for s in &self.stacks {
            for c in s.as_slice() {
                if !c.face_down {
                    total += 1;
                }
            }
        }
        total
    }

    #[inline]
    pub fn has_any_face_down(&self) -> bool {
        for s in &self.stacks {
            for c in s.as_slice() {
                if c.face_down {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    pub fn has_face_up_card(&self, card: CardId) -> bool {
        for s in &self.stacks {
            for c in s.as_slice() {
                if !c.face_down && c.card == card {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    pub fn count_face_up_card(&self, card: CardId) -> usize {
        let mut count = 0;
        for s in &self.stacks {
            for c in s.as_slice() {
                if !c.face_down && c.card == card {
                    count += 1;
                }
            }
        }
        count
    }

    /// Grasshopper: counts all cards (including face-down and stacked) in rows strictly
    /// above `slot_idx` in the same column, excluding cards in `slot_idx`'s own stack.
    #[inline]
    pub fn count_in_column_above(&self, slot_idx: usize) -> usize {
        let col = slot_col(slot_idx);
        let row = slot_row(slot_idx);
        let mut count = 0;
        let mut r = 0;
        while r < row {
            count += self.stacks[r * 3 + col].len();
            r += 1;
        }
        count
    }

    /// Spider: counts all cards (including face-down and stacked) in rows strictly
    /// below `slot_idx` in the same column, excluding cards in `slot_idx`'s own stack.
    #[inline]
    pub fn count_in_column_below(&self, slot_idx: usize) -> usize {
        let col = slot_col(slot_idx);
        let row = slot_row(slot_idx);
        let mut count = 0;
        let mut r = row + 1;
        while r < 4 {
            count += self.stacks[r * 3 + col].len();
            r += 1;
        }
        count
    }

    #[inline]
    pub fn adjacent_neighbors(slot_idx: usize) -> &'static [u8] {
        let count = ADJACENT_COUNTS[slot_idx] as usize;
        &ADJACENT_SLOTS[slot_idx][..count]
    }

    /// Find the first slot above `slot_idx` (stepping by -3) that is empty.
    /// Used by Gorilla when placing next revealed card in an extra row above.
    #[inline]
    pub fn find_empty_slot_above(&self, slot_idx: usize) -> Option<usize> {
        let mut cur = slot_idx;
        while cur >= 3 {
            cur -= 3;
            if self.stacks[cur].is_empty() {
                return Some(cur);
            }
        }
        None
    }

    pub fn find_by_instance_id(&self, instance_id: u16) -> Option<(usize, usize)> {
        for s_idx in 0..NUM_GRID_SLOTS {
            for (d_idx, c) in self.stacks[s_idx].as_slice().iter().enumerate() {
                if c.instance_id == instance_id {
                    return Some((s_idx, d_idx));
                }
            }
        }
        None
    }

    pub fn remove_by_instance_id(&mut self, instance_id: u16) -> Option<(usize, usize, GridCard)> {
        let (s_idx, d_idx) = self.find_by_instance_id(instance_id)?;
        let card = self.stacks[s_idx].remove_at(d_idx)?;
        Some((s_idx, d_idx, card))
    }

    /// Finds lowest-rank face-up card in grid, optionally excluding a specific `(slot_idx, depth)`.
    /// Used by Zebra (on_flip) and Vulture (after_market).
    pub fn find_lowest_rank_face_up(
        &self,
        registry: &CardRegistry,
        exclude: Option<(usize, usize)>,
        require_dismissible: bool,
    ) -> Option<(usize, usize)> {
        let mut best: Option<(u8, usize, usize)> = None;
        for s_idx in 0..NUM_GRID_SLOTS {
            for (d_idx, c) in self.stacks[s_idx].as_slice().iter().enumerate() {
                if c.face_down {
                    continue;
                }
                if exclude == Some((s_idx, d_idx)) {
                    continue;
                }
                let def = registry.get(c.card);
                if require_dismissible && def.cannot_be_dismissed() {
                    continue;
                }
                match best {
                    None => best = Some((def.rank, s_idx, d_idx)),
                    Some((best_rank, _, _)) if def.rank < best_rank => {
                        best = Some((def.rank, s_idx, d_idx));
                    }
                    _ => {}
                }
            }
        }
        best.map(|(_, s, d)| (s, d))
    }

    /// Returns the dismiss cost of a face-up card at `(slot_idx, depth)` in this grid,
    /// applying Caterpillar (3), Ladybug (adjacent -> 3), and Rat (same-stack -1 per face-up Rat, floor 0).
    pub fn dismiss_cost(&self, registry: &CardRegistry, slot_idx: usize, depth: usize) -> Option<i16> {
        let target = self.stacks[slot_idx].get(depth)?;
        if target.face_down {
            return None;
        }
        let target_def = registry.get(target.card);
        if target_def.cannot_be_dismissed() {
            return None;
        }

        let mut cost: i16 = 5;
        if let crate::card::MarketCostKind::SelfDismissCost(c) = target_def.market_cost {
            cost = cost.min(c);
        }

        // Ladybug: orthogonally adjacent face-up Ladybug overrides base cost to 3.
        for &n_idx in Self::adjacent_neighbors(slot_idx) {
            for c in self.stacks[n_idx as usize].as_slice() {
                if !c.face_down {
                    if let crate::card::MarketCostKind::AdjacentDismissCost(adj_cost) =
                        registry.get(c.card).market_cost
                    {
                        cost = cost.min(adj_cost);
                    }
                }
            }
        }

        // Rat: each face-up Rat in the same stack reduces dismiss cost by 1 (min 0).
        let mut discount: i16 = 0;
        for c in self.stacks[slot_idx].as_slice() {
            if !c.face_down {
                if let crate::card::MarketCostKind::SameStackDismissDiscount(d) =
                    registry.get(c.card).market_cost
                {
                    discount += d;
                }
            }
        }

        Some((cost - discount).max(0))
    }
}
