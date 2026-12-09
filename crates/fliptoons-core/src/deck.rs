use crate::card::CardId;
use crate::rng::{splitmix64, Xoshiro256PlusPlus};

pub const PLAYER_DECK_CAP: usize = 64;
const PLAYER_DECK_MASK: usize = PLAYER_DECK_CAP - 1;
pub const TOON_DECK_CAP: usize = 128;
pub const DISMISSED_CAP: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CardInstance {
    pub card: CardId,
    pub instance_id: u16,
}

impl CardInstance {
    pub const EMPTY: CardInstance = CardInstance {
        card: CardId::NONE,
        instance_id: 0,
    };

    #[inline]
    pub const fn new(card: CardId, instance_id: u16) -> Self {
        Self { card, instance_id }
    }
}

/// Fixed-capacity ring buffer for a player's deck.
/// Supports O(1) draw from top, push to top (Mongoose), push to bottom (return),
/// and pop from bottom (Mongoose) with zero heap allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeckBuf {
    buf: [CardInstance; PLAYER_DECK_CAP],
    head: u8,
    len: u8,
}

impl Default for DeckBuf {
    fn default() -> Self {
        Self::new()
    }
}

impl DeckBuf {
    pub const fn new() -> Self {
        Self {
            buf: [CardInstance::EMPTY; PLAYER_DECK_CAP],
            head: 0,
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
        self.head = 0;
        self.len = 0;
    }

    #[inline]
    pub fn get(&self, idx_from_top: usize) -> Option<CardInstance> {
        if idx_from_top < self.len as usize {
            Some(self.buf[(self.head as usize + idx_from_top) & PLAYER_DECK_MASK])
        } else {
            None
        }
    }

    #[inline]
    pub fn push_bottom(&mut self, item: CardInstance) -> bool {
        if (self.len as usize) >= PLAYER_DECK_CAP {
            return false;
        }
        let tail = (self.head as usize + self.len as usize) & PLAYER_DECK_MASK;
        self.buf[tail] = item;
        self.len += 1;
        true
    }

    #[inline]
    pub fn push_top(&mut self, item: CardInstance) -> bool {
        if (self.len as usize) >= PLAYER_DECK_CAP {
            return false;
        }
        self.head = ((self.head as usize).wrapping_sub(1) & PLAYER_DECK_MASK) as u8;
        self.buf[self.head as usize] = item;
        self.len += 1;
        true
    }

    #[inline]
    pub fn pop_top(&mut self) -> Option<CardInstance> {
        if self.len == 0 {
            return None;
        }
        let item = self.buf[self.head as usize];
        self.head = ((self.head as usize + 1) & PLAYER_DECK_MASK) as u8;
        self.len -= 1;
        Some(item)
    }

    #[inline]
    pub fn pop_bottom(&mut self) -> Option<CardInstance> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        let tail = (self.head as usize + self.len as usize) & PLAYER_DECK_MASK;
        Some(self.buf[tail])
    }

    #[inline]
    pub fn peek_bottom(&self) -> Option<CardInstance> {
        if self.len == 0 {
            return None;
        }
        let tail = (self.head as usize + self.len as usize - 1) & PLAYER_DECK_MASK;
        Some(self.buf[tail])
    }

    #[inline]
    pub fn shuffle(&mut self, rng: &mut Xoshiro256PlusPlus) {
        let n = self.len as usize;
        if n <= 1 {
            return;
        }
        if self.head == 0 {
            rng.shuffle(&mut self.buf[..n]);
            return;
        }
        let mut i = n;
        while i > 1 {
            let j = rng.gen_range_usize(i);
            i -= 1;
            let idx_i = (self.head as usize + i) & PLAYER_DECK_MASK;
            let idx_j = (self.head as usize + j) & PLAYER_DECK_MASK;
            self.buf.swap(idx_i, idx_j);
        }
    }

    /// Deterministic CRN permutation keyed by `(rollout_seed, reshuffle_epoch, card_instance_id)`.
    /// Adding or removing a card preserves the relative order of all other physical cards.
    pub fn shuffle_by_crn_key(&mut self, rollout_seed: u64, reshuffle_epoch: u32) {
        let n = self.len as usize;
        if n <= 1 {
            self.canonicalize();
            return;
        }
        self.canonicalize();
        self.buf[..n].sort_unstable_by_key(|c| {
            let key = splitmix64(
                rollout_seed
                    ^ ((reshuffle_epoch as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                    ^ ((c.instance_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ ((c.card.0 as u64) << 48),
            );
            (key, c.instance_id, c.card.0)
        });
    }

    #[inline]
    pub fn all_match_card(&self, card: CardId) -> bool {
        for i in 0..self.len as usize {
            if self.buf[(self.head as usize + i) & PLAYER_DECK_MASK].card != card {
                return false;
            }
        }
        true
    }

    pub fn remove_by_instance_id(&mut self, instance_id: u16) -> Option<CardInstance> {
        let n = self.len as usize;
        for i in 0..n {
            let pos = (self.head as usize + i) & PLAYER_DECK_MASK;
            if self.buf[pos].instance_id == instance_id {
                let removed = self.buf[pos];
                for k in i..(n - 1) {
                    let dst = (self.head as usize + k) & PLAYER_DECK_MASK;
                    let src = (self.head as usize + k + 1) & PLAYER_DECK_MASK;
                    self.buf[dst] = self.buf[src];
                }
                self.len -= 1;
                return Some(removed);
            }
        }
        None
    }

    pub fn canonicalize(&mut self) {
        let n = self.len as usize;
        if n == 0 {
            self.head = 0;
            self.buf = [CardInstance::EMPTY; PLAYER_DECK_CAP];
            return;
        }
        if self.head != 0 {
            let mut tmp = [CardInstance::EMPTY; PLAYER_DECK_CAP];
            for i in 0..n {
                tmp[i] = self.buf[(self.head as usize + i) & PLAYER_DECK_MASK];
            }
            self.buf = tmp;
            self.head = 0;
        } else {
            for slot in &mut self.buf[n..] {
                *slot = CardInstance::EMPTY;
            }
        }
        self.buf[..n].sort_unstable_by_key(|c| (c.card.0, c.instance_id));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ToonDeck {
    buf: [CardInstance; TOON_DECK_CAP],
    len: u8,
}

impl Default for ToonDeck {
    fn default() -> Self {
        Self::new()
    }
}

impl ToonDeck {
    pub const fn new() -> Self {
        Self {
            buf: [CardInstance::EMPTY; TOON_DECK_CAP],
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
    pub fn push(&mut self, item: CardInstance) -> bool {
        if (self.len as usize) >= TOON_DECK_CAP {
            return false;
        }
        self.buf[self.len as usize] = item;
        self.len += 1;
        true
    }

    #[inline]
    pub fn pop_top(&mut self) -> Option<CardInstance> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        Some(self.buf[self.len as usize])
    }

    #[inline]
    pub fn shuffle(&mut self, rng: &mut Xoshiro256PlusPlus) {
        let n = self.len as usize;
        if n > 1 {
            rng.shuffle(&mut self.buf[..n]);
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[CardInstance] {
        &self.buf[..self.len as usize]
    }

    pub fn canonicalize(&mut self) {
        let n = self.len as usize;
        self.buf[..n].sort_unstable_by_key(|c| (c.card.0, c.instance_id));
        for slot in &mut self.buf[n..] {
            *slot = CardInstance::EMPTY;
        }
    }

    /// Deterministic CRN permutation for the shared Toon deck keyed by `(rollout_seed, reshuffle_epoch, instance_id)`.
    pub fn shuffle_by_crn_key(&mut self, rollout_seed: u64, reshuffle_epoch: u32) {
        let n = self.len as usize;
        self.canonicalize();
        if n <= 1 {
            return;
        }
        self.buf[..n].sort_unstable_by_key(|c| {
            let key = splitmix64(
                rollout_seed
                    ^ 0x700D_EC00_0000_0000
                    ^ ((reshuffle_epoch as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
                    ^ ((c.instance_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ ((c.card.0 as u64) << 48),
            );
            (key, c.instance_id, c.card.0)
        });
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DismissedPile {
    buf: [CardInstance; DISMISSED_CAP],
    len: u8,
}

impl Default for DismissedPile {
    fn default() -> Self {
        Self::new()
    }
}

impl DismissedPile {
    pub const fn new() -> Self {
        Self {
            buf: [CardInstance::EMPTY; DISMISSED_CAP],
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
    pub fn push(&mut self, item: CardInstance) -> bool {
        if (self.len as usize) >= DISMISSED_CAP {
            return false;
        }
        self.buf[self.len as usize] = item;
        self.len += 1;
        true
    }

    #[inline]
    pub fn remove_at(&mut self, idx: usize) -> Option<CardInstance> {
        let n = self.len as usize;
        if idx >= n {
            return None;
        }
        let item = self.buf[idx];
        for i in idx..(n - 1) {
            self.buf[i] = self.buf[i + 1];
        }
        self.len -= 1;
        Some(item)
    }

    pub fn remove_by_instance_id(&mut self, instance_id: u16) -> Option<CardInstance> {
        let n = self.len as usize;
        for i in 0..n {
            if self.buf[i].instance_id == instance_id {
                return self.remove_at(i);
            }
        }
        None
    }

    #[inline]
    pub fn as_slice(&self) -> &[CardInstance] {
        &self.buf[..self.len as usize]
    }
}
