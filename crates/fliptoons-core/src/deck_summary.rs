use crate::card::{CardId, CardRegistry, NUM_CARDS};
use crate::deck::{CardInstance, DeckBuf, DismissedPile, ToonDeck};
use crate::state::{GameState, PlayerState};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FameMoments {
    pub mean_fame: f32,
    pub std_fame: f32,
    pub p_ge_30: f32,
    pub k_draw: f32,
    pub p_fd: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeckEvalContext {
    pub dog_in_market_or_other: bool,
    pub hen_or_rooster_in_market_or_other: bool,
    pub max_other_camels: f32,
    pub e_unseen_toon_fame: f32,
    pub has_unseen_toon: bool,
}

impl Default for DeckEvalContext {
    fn default() -> Self {
        Self {
            dog_in_market_or_other: false,
            hen_or_rooster_in_market_or_other: false,
            max_other_camels: 0.0,
            e_unseen_toon_fame: 3.0,
            has_unseen_toon: false,
        }
    }
}

impl DeckEvalContext {
    pub fn from_market_and_toon(
        market: &[Option<CardInstance>],
        toon_deck: Option<&ToonDeck>,
        registry: &CardRegistry,
    ) -> Self {
        let mut dog_in_market = false;
        let mut hr_in_market = false;
        let mut market_camels: u32 = 0;

        for slot in market {
            if let Some(ci) = slot {
                match ci.card {
                    CardId::DOG => dog_in_market = true,
                    CardId::HEN | CardId::ROOSTER => hr_in_market = true,
                    CardId::CAMEL => market_camels += 1,
                    _ => {}
                }
            }
        }

        let (e_unseen_toon_fame, has_unseen_toon) = match toon_deck {
            Some(td) if !td.is_empty() => {
                let mut sum = 0.0f32;
                let mut cnt = 0u32;
                for ci in td.as_slice() {
                    if ci.card.is_valid() {
                        sum += quick_toon_card_ev(ci.card, registry);
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    (sum / (cnt as f32), true)
                } else {
                    (0.0, false)
                }
            }
            _ => (0.0, false),
        };

        Self {
            dog_in_market_or_other: dog_in_market,
            hen_or_rooster_in_market_or_other: hr_in_market,
            max_other_camels: market_camels as f32,
            e_unseen_toon_fame,
            has_unseen_toon,
        }
    }

    pub fn from_state_solo(state: &GameState, registry: &CardRegistry) -> Self {
        Self::from_market_and_toon(state.active_market(), Some(&state.toon_deck), registry)
    }

    pub fn from_state_for_seat(state: &GameState, seat: usize, registry: &CardRegistry) -> Self {
        let mut ctx = Self::from_state_solo(state, registry);
        let n = state.num_players as usize;
        let mut max_opp_camels = ctx.max_other_camels;

        for s in 0..n {
            if s == seat {
                continue;
            }
            let p = &state.players[s];
            let mut opp_camels = 0u32;
            for i in 0..p.deck.len() {
                if let Some(ci) = p.deck.get(i) {
                    match ci.card {
                        CardId::DOG => ctx.dog_in_market_or_other = true,
                        CardId::HEN | CardId::ROOSTER => {
                            ctx.hen_or_rooster_in_market_or_other = true;
                        }
                        CardId::CAMEL => opp_camels += 1,
                        _ => {}
                    }
                }
            }
            for stack in &p.grid.stacks {
                for gc in stack.as_slice() {
                    match gc.card {
                        CardId::DOG => ctx.dog_in_market_or_other = true,
                        CardId::HEN | CardId::ROOSTER => {
                            ctx.hen_or_rooster_in_market_or_other = true;
                        }
                        CardId::CAMEL => opp_camels += 1,
                        _ => {}
                    }
                }
            }
            let opp_total = p.total_owned_cards().max(1) as f32;
            let opp_p_draw = (6.0 / opp_total).min(1.0);
            let exp_opp_camels = (opp_camels as f32) * opp_p_draw;
            if exp_opp_camels > max_opp_camels {
                max_opp_camels = exp_opp_camels;
            }
        }

        ctx.max_other_camels = max_opp_camels;
        ctx
    }

    pub fn without_market_slot(
        mut self,
        removed_card: CardId,
        remaining_market: &[Option<CardInstance>],
    ) -> Self {
        if matches!(
            removed_card,
            CardId::DOG | CardId::HEN | CardId::ROOSTER | CardId::CAMEL
        ) {
            let mut dog = false;
            let mut hr = false;
            let mut camels = 0u32;
            for slot in remaining_market {
                if let Some(ci) = slot {
                    match ci.card {
                        CardId::DOG => dog = true,
                        CardId::HEN | CardId::ROOSTER => hr = true,
                        CardId::CAMEL => camels += 1,
                        _ => {}
                    }
                }
            }
            self.dog_in_market_or_other = dog;
            self.hen_or_rooster_in_market_or_other = hr;
            self.max_other_camels = camels as f32;
        }
        self
    }
}

#[inline]
fn quick_toon_card_ev(card: CardId, registry: &CardRegistry) -> f32 {
    let base = registry.get(card).effective_base_fame() as f32;
    match card {
        CardId::DONKEY => base + 2.5,
        CardId::GOAT => base + 1.5,
        CardId::SHEEP => base + 1.33,
        CardId::CAMEL => base + 1.5,
        CardId::ROOSTER => base + 4.0,
        CardId::HEN => base + 3.5,
        CardId::LION => base + 3.0,
        CardId::DEER => base + 2.5,
        CardId::BEAR => base + 6.0,
        CardId::COW => 4.5,
        CardId::GOLDFISH => base + 1.5,
        CardId::RHINOCEROS => base + 2.5,
        CardId::HIPPOPOTAMUS => 4.0,
        CardId::SLOTH => base + 1.5,
        _ => base,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeckSummary {
    pub counts: [u8; NUM_CARDS],
    pub dismissed_counts: [u8; NUM_CARDS],
    pub total_cards: u16,
    pub dismissed_total: u16,
    pub dismissed_starters: u16,
    pub dismissed_pairs: u16,
    pub unique_cards: u16,
    pub dup_pairs: u16,
    pub rank_lte_13: u16,
    pub rank_gte_6: u16,
    pub rank_gt_16: u16,
    pub rank_gt_16_flippable: u16,
    pub rank_gt_16_unflippable: u16,
    pub odd_rank: u16,
    pub odd_rank_flippable: u16,
    pub odd_rank_unflippable: u16,
    pub unflippable: u16,
    pub fish_count: u16,
    pub starters_in_deck: u16,
    pub flip_1_enablers: u16,
    pub flip_2_enablers: u16,
    pub stacker_always: u16,
    pub stacker_half: u16,
    pub rank_lte_1: u16,
}

impl Default for DeckSummary {
    fn default() -> Self {
        Self::empty()
    }
}

impl DeckSummary {
    pub const fn empty() -> Self {
        Self {
            counts: [0; NUM_CARDS],
            dismissed_counts: [0; NUM_CARDS],
            total_cards: 0,
            dismissed_total: 0,
            dismissed_starters: 0,
            dismissed_pairs: 0,
            unique_cards: 0,
            dup_pairs: 0,
            rank_lte_13: 0,
            rank_gte_6: 0,
            rank_gt_16: 0,
            rank_gt_16_flippable: 0,
            rank_gt_16_unflippable: 0,
            odd_rank: 0,
            odd_rank_flippable: 0,
            odd_rank_unflippable: 0,
            unflippable: 0,
            fish_count: 0,
            starters_in_deck: 0,
            flip_1_enablers: 0,
            flip_2_enablers: 0,
            stacker_always: 0,
            stacker_half: 0,
            rank_lte_1: 0,
        }
    }

    pub fn from_player(player: &PlayerState, registry: &CardRegistry) -> Self {
        let mut s = Self::empty();
        for i in 0..player.deck.len() {
            if let Some(ci) = player.deck.get(i) {
                if ci.card.is_valid() {
                    s.add_card_in_place(ci.card, registry);
                }
            }
        }
        for stack in &player.grid.stacks {
            for gc in stack.as_slice() {
                if gc.card.is_valid() {
                    s.add_card_in_place(gc.card, registry);
                }
            }
        }
        for ci in player.dismissed.as_slice() {
            if ci.card.is_valid() {
                s.add_dismissed_in_place(ci.card, registry);
            }
        }
        s
    }

    pub fn from_deck_and_dismissed(
        deck: &DeckBuf,
        dismissed: &DismissedPile,
        registry: &CardRegistry,
    ) -> Self {
        let mut s = Self::empty();
        for i in 0..deck.len() {
            if let Some(ci) = deck.get(i) {
                if ci.card.is_valid() {
                    s.add_card_in_place(ci.card, registry);
                }
            }
        }
        for ci in dismissed.as_slice() {
            if ci.card.is_valid() {
                s.add_dismissed_in_place(ci.card, registry);
            }
        }
        s
    }

    #[inline]
    pub fn with_added(mut self, card_id: CardId, registry: &CardRegistry) -> Self {
        if card_id.is_valid() {
            self.add_card_in_place(card_id, registry);
        }
        self
    }

    #[inline]
    pub fn with_dismissed(mut self, card_id: CardId, registry: &CardRegistry) -> Self {
        if card_id.is_valid() && self.counts[card_id.index()] > 0 {
            self.remove_card_in_place(card_id, registry);
            if card_id != CardId::PIG {
                self.add_dismissed_in_place(card_id, registry);
            }
        }
        self
    }

    #[inline]
    fn add_card_in_place(&mut self, card_id: CardId, registry: &CardRegistry) {
        let idx = card_id.index();
        let prev = self.counts[idx];
        let next = prev.saturating_add(1);
        self.counts[idx] = next;
        self.total_cards += 1;

        if prev == 0 {
            self.unique_cards += 1;
        }
        if (next & 1) == 0 {
            self.dup_pairs += 1;
        }

        let def = registry.get(card_id);
        let unflip = def.cannot_be_flipped();
        if def.is_starter {
            self.starters_in_deck += 1;
        }
        if def.rank <= 1 {
            self.rank_lte_1 += 1;
        }
        if def.rank <= 13 {
            self.rank_lte_13 += 1;
        }
        if def.rank >= 6 {
            self.rank_gte_6 += 1;
        }
        if def.rank > 16 {
            self.rank_gt_16 += 1;
            if unflip {
                self.rank_gt_16_unflippable += 1;
            } else {
                self.rank_gt_16_flippable += 1;
            }
        }
        if (def.rank & 1) == 1 {
            self.odd_rank += 1;
            if unflip {
                self.odd_rank_unflippable += 1;
            } else {
                self.odd_rank_flippable += 1;
            }
        }
        if unflip {
            self.unflippable += 1;
        }
        if def.is_fish() {
            self.fish_count += 1;
        }
        match card_id {
            CardId::EAGLE | CardId::ELEPHANT | CardId::STARFISH => self.flip_1_enablers += 1,
            CardId::SWORDFISH => self.flip_2_enablers += 1,
            _ => {}
        }
        match card_id {
            CardId::OSTRICH
            | CardId::TURKEY
            | CardId::RAT
            | CardId::STARFISH
            | CardId::PANTHER
            | CardId::SLOTH => self.stacker_always += 1,
            CardId::MONKEY | CardId::MOLE | CardId::GORILLA => self.stacker_half += 1,
            _ => {}
        }
    }

    #[inline]
    fn remove_card_in_place(&mut self, card_id: CardId, registry: &CardRegistry) {
        let idx = card_id.index();
        let prev = self.counts[idx];
        if prev == 0 {
            return;
        }
        let next = prev - 1;
        self.counts[idx] = next;
        self.total_cards -= 1;

        if next == 0 {
            self.unique_cards -= 1;
        }
        if (prev & 1) == 0 {
            self.dup_pairs -= 1;
        }

        let def = registry.get(card_id);
        let unflip = def.cannot_be_flipped();
        if def.is_starter {
            self.starters_in_deck -= 1;
        }
        if def.rank <= 1 {
            self.rank_lte_1 -= 1;
        }
        if def.rank <= 13 {
            self.rank_lte_13 -= 1;
        }
        if def.rank >= 6 {
            self.rank_gte_6 -= 1;
        }
        if def.rank > 16 {
            self.rank_gt_16 -= 1;
            if unflip {
                self.rank_gt_16_unflippable -= 1;
            } else {
                self.rank_gt_16_flippable -= 1;
            }
        }
        if (def.rank & 1) == 1 {
            self.odd_rank -= 1;
            if unflip {
                self.odd_rank_unflippable -= 1;
            } else {
                self.odd_rank_flippable -= 1;
            }
        }
        if unflip {
            self.unflippable -= 1;
        }
        if def.is_fish() {
            self.fish_count -= 1;
        }
        match card_id {
            CardId::EAGLE | CardId::ELEPHANT | CardId::STARFISH => self.flip_1_enablers -= 1,
            CardId::SWORDFISH => self.flip_2_enablers -= 1,
            _ => {}
        }
        match card_id {
            CardId::OSTRICH
            | CardId::TURKEY
            | CardId::RAT
            | CardId::STARFISH
            | CardId::PANTHER
            | CardId::SLOTH => self.stacker_always -= 1,
            CardId::MONKEY | CardId::MOLE | CardId::GORILLA => self.stacker_half -= 1,
            _ => {}
        }
    }

    #[inline]
    fn add_dismissed_in_place(&mut self, card_id: CardId, registry: &CardRegistry) {
        let idx = card_id.index();
        let next = self.dismissed_counts[idx].saturating_add(1);
        self.dismissed_counts[idx] = next;
        self.dismissed_total += 1;
        if registry.get(card_id).is_starter {
            self.dismissed_starters += 1;
        }
        if (next & 1) == 0 {
            self.dismissed_pairs += 1;
        }
    }

    pub fn eval_fame_moments(
        &self,
        ctx: &DeckEvalContext,
        registry: &CardRegistry,
    ) -> FameMoments {
        let d_u16 = self.total_cards;
        if d_u16 == 0 {
            return FameMoments::default();
        }
        let d = d_u16 as f32;
        let d_m1 = (d - 1.0).max(1.0);

        let n_snake = self.counts[CardId::SNAKE.index()] as f32;
        let n_mongoose = self.counts[CardId::MONGOOSE.index()] as f32;
        let n_rabbit = self.counts[CardId::RABBIT.index()] as f32;
        let n_crab = self.counts[CardId::CRAB.index()] as f32;
        let n_zebra = self.counts[CardId::ZEBRA.index()] as f32;
        let n_coyote = self.counts[CardId::COYOTE.index()] as f32;
        let n_salamander = self.counts[CardId::SALAMANDER.index()] as f32;
        let n_monkey = self.counts[CardId::MONKEY.index()] as f32;
        let n_gorilla = self.counts[CardId::GORILLA.index()] as f32;

        // First-pass estimate of draw rate to compute Rabbit stacking probability.
        let p_draw_0 = (6.0 / d).min(1.0);
        let f1 = self.flip_1_enablers as f32;
        let f2 = self.flip_2_enablers as f32;
        let p_fd_0 = if d_u16 <= 1 || (f1 + f2) == 0.0 {
            0.0
        } else {
            (1.0 - (1.0 - 1.0 / d_m1).powf(p_draw_0 * (0.83 * f1 + 1.67 * f2))).clamp(0.0, 0.80)
        };

        // Expected Rabbit stacks: each Rabbit after the first (or when face-down exists) stacks.
        let rabbit_stack_equiv = if n_rabbit > 0.0 {
            let p_fd_present = 1.0 - (1.0 - p_fd_0).powf(3.0);
            let extra_from_pairs = (n_rabbit - 1.0).max(0.0) * 0.80;
            let extra_from_fd = n_rabbit.min(1.0) * p_fd_present * 0.5;
            extra_from_pairs + extra_from_fd
        } else {
            0.0
        };

        // Coyote/Zebra stacking when hitting CANNOT_BE_RETURNED cards (rare, tiny correction).
        let unreturnable_stack = if n_coyote + n_zebra >= 2.0 {
            0.25 * (n_coyote + n_zebra - 1.0) / d_m1
        } else {
            0.0
        };

        let stack_rate = ((0.8333333 * (self.stacker_always as f32)
            + 0.5 * (self.stacker_half as f32)
            + rabbit_stack_equiv
            + unreturnable_stack)
            / d)
            .clamp(0.0, 0.72);

        let k_unclamped = 6.0 / (1.0 - stack_rate);
        let k_player_raw = k_unclamped.min(d);
        let p_snake_drawn = (k_player_raw / d).min(1.0) * n_snake;
        let k_player = k_unclamped.min((d - p_snake_drawn * 0.5).max(1.0));
        let p_draw = (k_player / d).clamp(0.0, 1.0);

        let snake_toon_cards = if ctx.has_unseen_toon {
            p_draw * n_snake
        } else {
            0.0
        };
        let k_grid = k_player + snake_toon_cards;

        // Mandatory boundary-adjusted face-down probability formula.
        let p_fd = if d_u16 <= 1 || (f1 + f2) == 0.0 {
            0.0
        } else {
            (1.0 - (1.0 - 1.0 / d_m1).powf(p_draw * (0.83 * f1 + 1.67 * f2))).clamp(0.0, 0.80)
        };
        let p_up_flippable = 1.0 - p_fd;

        // Mandatory adjacency count formula.
        let n_adj = 2.33 * (k_grid / 6.0);

        let p_draw_other = if d_u16 <= 1 {
            0.0
        } else {
            ((k_player - 1.0).max(0.0) / d_m1).clamp(0.0, 1.0)
        };

        let flippable_total = (d_u16.saturating_sub(self.unflippable)) as f32;
        let unflippable_total = self.unflippable as f32;
        let e_face_up_player =
            p_draw * (unflippable_total + flippable_total * p_up_flippable);
        let e_face_up_total = e_face_up_player + snake_toon_cards;

        // Expected remaining cards in player deck after Flip.
        let e_rem = (d - k_player - p_draw * n_snake).max(0.0);

        // Precompute dismissed_boost for Snake and Mongoose (one extra card dismissed during Flip).
        let dismissed_boost = self.compute_dismissed_boost(p_draw, d, registry);

        // Precompute Deer exact falling-ratio uniqueness probability (conditioned on Deer face-up).
        let p_deer_unique = if self.counts[CardId::DEER.index()] > 0 {
            self.compute_deer_unique_prob(d_u16, k_player, p_fd, registry)
        } else {
            0.0
        };

        // Precompute Lion adjacency safety probability (ignoring face-down rank > 16).
        let p_lion_bonus = if self.counts[CardId::LION.index()] > 0 {
            let eff_high = (self.rank_gt_16_unflippable as f32)
                + (self.rank_gt_16_flippable as f32) * p_up_flippable;
            let q_high = (eff_high / d_m1).clamp(0.0, 1.0);
            (1.0 - q_high).powf(n_adj)
        } else {
            0.0
        };

        // Precompute Bull face-down presence probability (conditioned on Bull drawn).
        let p_bull_fd = if self.counts[CardId::BULL.index()] > 0
            && (f1 + f2) > 0.0
            && flippable_total > 0.0
            && d_u16 > 1
        {
            let p_fd_cond = (1.0
                - (1.0 - 1.0 / d_m1).powf(p_draw_other * (0.83 * f1 + 1.67 * f2)))
            .clamp(0.0, 0.80);
            let n_flippable_drawn = p_draw_other * flippable_total;
            (1.0 - (1.0 - p_fd_cond).powf(n_flippable_drawn)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Precompute Dragonfly uniqueness discount among neighbors.
        let dragonfly_ev = if self.counts[CardId::DRAGONFLY.index()] > 0 {
            let n_adj_up = n_adj * (e_face_up_total / k_grid.max(1.0));
            let mut same_pairs = 0.0f32;
            for &cnt in &self.counts {
                if cnt >= 2 {
                    let c = cnt as f32;
                    same_pairs += c * (c - 1.0);
                }
            }
            let p_dup_pair = if d_u16 >= 2 {
                (same_pairs / (d * d_m1)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (n_adj_up * (1.0 - 0.5 * p_dup_pair * (n_adj_up - 1.0).max(0.0))).max(0.0)
        } else {
            0.0
        };

        // Precompute extra-row contribution per column (Monkey/Gorilla) for Grasshopper/Spider.
        let extra_row_per_col = (p_draw * 0.5 * (n_monkey + n_gorilla)) / 3.0;
        let col_stack_avg = k_grid / 6.0;

        // Precompute Capybara P(remaining >= 3).
        let p_capybara = if self.counts[CardId::CAPYBARA.index()] > 0 {
            if self.stacker_always == 0 && self.stacker_half == 0 && n_snake == 0.0 && n_rabbit == 0.0 {
                if d_u16 >= 9 { 1.0 } else { 0.0 }
            } else if d_u16 < 9 {
                0.0
            } else {
                let sigma_rem = ((k_player - 6.0).max(0.0) * 0.5 + 0.35).sqrt();
                1.0 - norm_cdf((2.5 - e_rem) / sigma_rem)
            }
        } else {
            0.0
        };

        // Precompute Sloth P(grid_cards >= 8 | Sloth drawn).
        let p_sloth = if self.counts[CardId::SLOTH.index()] > 0 {
            if d_u16 < 8 && (!ctx.has_unseen_toon || n_snake == 0.0) {
                0.0
            } else {
                // Conditioned on Sloth drawn, Sloth adds ~0.8333 grid cards itself.
                let e_grid_given_sloth = (k_grid + 0.8333 * (1.0 - p_draw))
                    .min(d + snake_toon_cards);
                let sigma_grid = ((e_grid_given_sloth - 6.0).max(0.25) * 0.65).sqrt();
                1.0 - norm_cdf((7.5 - e_grid_given_sloth) / sigma_grid)
            }
        } else {
            0.0
        };

        // Pass 1: Expected face-up fame and internal conditional variance for every non-Cow card.
        let mut e_fame = [0.0f32; NUM_CARDS];
        let mut cond_var = [0.0f32; NUM_CARDS];
        let mut sum_non_cow_ev = 0.0f32;
        let mut non_cow_count = 0.0f32;
        let mut low_rank_fame_sum = 0.0f32;
        let mut low_rank_count = 0.0f32;

        for cid_idx in 0..NUM_CARDS {
            let cnt = self.counts[cid_idx];
            if cnt == 0 {
                continue;
            }
            let cid = CardId(cid_idx as u8);
            if cid == CardId::COW {
                continue;
            }
            let def = registry.get(cid);
            let base = def.effective_base_fame() as f32;

            let (ev, cvar) = match cid {
                CardId::DRAGONFLY => (dragonfly_ev, 0.6),
                CardId::DONKEY => (base + 2.5, 6.25),
                CardId::DOG => {
                    if ctx.dog_in_market_or_other {
                        (5.0, 0.0)
                    } else {
                        (0.0, 0.0)
                    }
                }
                CardId::GOAT => (base + 1.5, 2.25),
                CardId::SHEEP => (base + 4.0 / 3.0, (2.0 / 9.0) * 16.0),
                CardId::CAMEL => {
                    let p_most = self.compute_camel_most_prob(
                        ctx.max_other_camels,
                        p_draw_other * p_up_flippable,
                    );
                    (base + 2.0 * p_most, 4.0 * p_most * (1.0 - p_most))
                }
                CardId::SNAKE => {
                    let toon_ev = if ctx.has_unseen_toon {
                        ctx.e_unseen_toon_fame
                    } else {
                        0.0
                    };
                    (1.0 + toon_ev + dismissed_boost, 4.0)
                }
                CardId::ROOSTER => {
                    // Rooster (rank 13) counts itself + other face-up rank <= 13 cards.
                    let other_lte13_up =
                        ((self.rank_lte_13.saturating_sub(1)) as f32) * p_up_flippable;
                    // Adjust slightly for unflippable rank <= 13 cards (Eagle=2, Rabbit=9, Elephant=12, Goldfish=4, Starfish=7).
                    let unflip_lte13 = (self.counts[CardId::EAGLE.index()]
                        + self.counts[CardId::RABBIT.index()]
                        + self.counts[CardId::ELEPHANT.index()]
                        + self.counts[CardId::GOLDFISH.index()]
                        + self.counts[CardId::STARFISH.index()])
                        as f32;
                    let adj_lte13_up = other_lte13_up + unflip_lte13 * p_fd;
                    (1.0 + p_draw_other * adj_lte13_up, 1.0)
                }
                CardId::CAT => (base + (self.dismissed_starters as f32), 0.0),
                CardId::LION => (
                    base + 4.0 * p_lion_bonus,
                    16.0 * p_lion_bonus * (1.0 - p_lion_bonus),
                ),
                CardId::PIG => (-1.0, 0.0),
                CardId::BULL => (
                    base + 7.0 * p_bull_fd,
                    49.0 * p_bull_fd * (1.0 - p_bull_fd),
                ),
                CardId::TIGER => (base + (self.dismissed_total as f32), 0.0),
                CardId::DEER => (
                    base + 5.0 * p_deer_unique,
                    25.0 * p_deer_unique * (1.0 - p_deer_unique),
                ),
                CardId::BEAR => {
                    let other_up = (e_face_up_total - p_up_flippable).max(0.0);
                    (base + 1.0 + other_up, 1.0)
                }
                CardId::GRASSHOPPER => {
                    let above = 0.5 * col_stack_avg + 0.5 * extra_row_per_col;
                    (base + above, 0.35)
                }
                CardId::SPIDER => {
                    let below = 0.5 * col_stack_avg + 0.5 * extra_row_per_col;
                    (base + below, 0.35)
                }
                CardId::GOLDFISH => {
                    let other_fish = (self.fish_count.saturating_sub(1)) as f32;
                    (base + 1.0 + p_draw_other * other_fish, 0.5)
                }
                CardId::HEN => {
                    // Hen (rank 6) counts itself + other face-up rank >= 6 cards.
                    let unflip_gte6 = (self.counts[CardId::RABBIT.index()]
                        + self.counts[CardId::ELEPHANT.index()]
                        + self.counts[CardId::BULL.index()]
                        + self.counts[CardId::STARFISH.index()]
                        + self.counts[CardId::CLOWNFISH.index()]
                        + self.counts[CardId::SWORDFISH.index()]
                        + self.counts[CardId::SHARK.index()])
                        as f32;
                    let flip_gte6 = ((self.rank_gte_6.saturating_sub(1)) as f32 - unflip_gte6).max(0.0);
                    let other_gte6_up = unflip_gte6 + flip_gte6 * p_up_flippable;
                    (1.0 + p_draw_other * other_gte6_up, 1.0)
                }
                CardId::OPOSSUM => (base + 2.0 * (self.dismissed_pairs as f32), 0.0),
                CardId::MONGOOSE => (base + dismissed_boost, 2.0),
                CardId::CAPYBARA => (
                    base + 4.0 * p_capybara,
                    16.0 * p_capybara * (1.0 - p_capybara),
                ),
                CardId::CLOWNFISH => {
                    let other_fish = (self.fish_count.saturating_sub(1)) as f32;
                    let q_fish = (other_fish / d_m1).clamp(0.0, 1.0);
                    let p_adj_fish = 1.0 - (1.0 - q_fish).powf(n_adj);
                    (base + 2.0 * p_adj_fish, 4.0 * p_adj_fish * (1.0 - p_adj_fish))
                }
                CardId::FOX => {
                    let p_fox = if ctx.hen_or_rooster_in_market_or_other {
                        1.0
                    } else {
                        let n_hr = (self.counts[CardId::HEN.index()]
                            + self.counts[CardId::ROOSTER.index()])
                            as f32;
                        if n_hr > 0.0 {
                            1.0 - (1.0 - p_draw_other * p_up_flippable).powf(n_hr)
                        } else {
                            0.0
                        }
                    };
                    (base + 3.0 * p_fox, 9.0 * p_fox * (1.0 - p_fox))
                }
                CardId::VULTURE => (6.0, 0.0),
                CardId::SHARK => (base + p_draw_other * (self.fish_count as f32), 0.5),
                CardId::RHINOCEROS => {
                    // Rhino (rank 23, odd, flippable) excludes itself from adjacent odd-rank pool.
                    let other_odd_up = (self.odd_rank_unflippable as f32)
                        + ((self.odd_rank_flippable.saturating_sub(1)) as f32) * p_up_flippable;
                    let q_odd = (other_odd_up / d_m1).clamp(0.0, 1.0);
                    let exp_adj_odd = n_adj * q_odd;
                    (base + 3.0 * exp_adj_odd, 9.0 * exp_adj_odd * (1.0 - q_odd))
                }
                CardId::HIPPOPOTAMUS => (2.0 * e_rem, 2.0),
                CardId::SLOTH => (
                    base + 5.0 * p_sloth,
                    25.0 * p_sloth * (1.0 - p_sloth),
                ),
                _ => (base, 0.0),
            };

            e_fame[cid_idx] = ev;
            cond_var[cid_idx] = cvar;

            let c_f = cnt as f32;
            sum_non_cow_ev += c_f * ev;
            non_cow_count += c_f;
            if def.rank <= 1 {
                low_rank_fame_sum += c_f * ev;
                low_rank_count += c_f;
            }
        }

        let avg_deck_ev = if non_cow_count > 0.0 {
            sum_non_cow_ev / non_cow_count
        } else {
            0.0
        };

        // Add Mongoose's Toon replacement delta now that avg_deck_ev is known.
        if n_mongoose > 0.0 && ctx.has_unseen_toon {
            let delta = (5.0 / 6.0) * (ctx.e_unseen_toon_fame - avg_deck_ev);
            e_fame[CardId::MONGOOSE.index()] += delta;
        }

        // Pass 2: Cow adjacency-weighted top-3 order statistic.
        if self.counts[CardId::COW.index()] > 0 {
            let (cow_ev, cow_var) =
                self.compute_cow_top3(d_u16, n_adj, p_up_flippable, &e_fame, registry);
            e_fame[CardId::COW.index()] = cow_ev;
            cond_var[CardId::COW.index()] = cow_var;
        }

        // Aggregate E[fame] and variance across all cards in deck.
        let mut mean_fame = 0.0f32;
        let mut sum_x = 0.0f32;
        let mut sum_x2 = 0.0f32;
        let mut var_internal = 0.0f32;

        // Crab returns itself from middle column (prob 1/3); if D > K, another card replaces it.
        let crab_stay = 2.0 / 3.0;
        let crab_removed_slots = if n_crab > 0.0 && d_u16 > 6 {
            p_draw * n_crab * (1.0 / 3.0)
        } else {
            0.0
        };
        let other_draw_boost = if d > n_crab && crab_removed_slots > 0.0 {
            (crab_removed_slots / (d - n_crab)).min(1.0 - p_draw)
        } else {
            0.0
        };

        for cid_idx in 0..NUM_CARDS {
            let cnt = self.counts[cid_idx];
            if cnt == 0 {
                continue;
            }
            let cid = CardId(cid_idx as u8);
            let def = registry.get(cid);
            let p_up = if def.cannot_be_flipped() {
                1.0
            } else {
                p_up_flippable
            };
            let p_eff_draw = if cid == CardId::CRAB {
                p_draw * crab_stay
            } else {
                (p_draw + other_draw_boost).min(1.0)
            };

            let ev = e_fame[cid_idx];
            let x = p_up * ev;
            let c_f = cnt as f32;

            mean_fame += c_f * p_eff_draw * x;
            sum_x += c_f * x;
            sum_x2 += c_f * x * x;

            let flip_var = p_up * (1.0 - p_up) * ev * ev;
            var_internal += c_f * p_eff_draw * (flip_var + p_up * cond_var[cid_idx]);
        }

        // Small upgrade adjustments for Zebra (returns lowest-rank card) and Salamander (returns rank <= 1).
        if n_zebra > 0.0 && d > k_player && low_rank_count > 0.0 {
            let low_ev = low_rank_fame_sum / low_rank_count;
            let p_zebra_drawn = (p_draw * n_zebra).min(1.0);
            let p_has_low_drawn = 1.0 - (1.0 - p_draw).powf(low_rank_count);
            let upgrade = (avg_deck_ev - low_ev).max(0.0);
            mean_fame += p_zebra_drawn * (5.0 / 6.0) * p_has_low_drawn * (1.0 - p_draw) * upgrade;
        }
        if n_salamander > 0.0 && d > k_player && self.rank_lte_1 > 0 {
            let low_ev = if low_rank_count > 0.0 {
                low_rank_fame_sum / low_rank_count
            } else {
                0.5
            };
            let p_sal = (p_draw * n_salamander).min(1.0);
            let q_low = (self.rank_lte_1 as f32) / d_m1;
            let upgrade = (avg_deck_ev - low_ev).max(0.0);
            mean_fame += p_sal * (5.0 / 6.0) * q_low * (1.0 - p_draw) * upgrade;
        }

        // Finite-population hypergeometric sampling variance.
        let mu_x = sum_x / d;
        let var_x = (sum_x2 / d - mu_x * mu_x).max(0.0);
        let fpc = ((d - k_player) / d_m1).clamp(0.0, 1.0);
        let var_sampling = k_player * var_x * fpc;

        let std_fame = (var_sampling + var_internal).max(0.0).sqrt();
        let p_ge_30 = if std_fame < 1e-4 {
            if mean_fame >= 30.0 { 1.0 } else { 0.0 }
        } else {
            (1.0 - norm_cdf((29.5 - mean_fame) / std_fame)).clamp(0.0, 1.0)
        };

        FameMoments {
            mean_fame,
            std_fame,
            p_ge_30,
            k_draw: k_grid,
            p_fd,
        }
    }

    fn compute_dismissed_boost(&self, p_draw: f32, d: f32, registry: &CardRegistry) -> f32 {
        let mut boost = 0.0f32;
        let n_cat = self.counts[CardId::CAT.index()] as f32;
        let n_tiger = self.counts[CardId::TIGER.index()] as f32;
        let n_opossum = self.counts[CardId::OPOSSUM.index()] as f32;

        if n_cat > 0.0 {
            let p_starter = (self.starters_in_deck as f32) / d;
            boost += p_draw * n_cat * p_starter;
        }
        if n_tiger > 0.0 {
            let undismissable = (self.counts[CardId::CAT.index()]
                + self.counts[CardId::TIGER.index()]
                + self.counts[CardId::OPOSSUM.index()]) as f32;
            let p_dismissable = ((d - undismissable) / d).clamp(0.0, 1.0);
            boost += p_draw * n_tiger * p_dismissable;
        }
        if n_opossum > 0.0 {
            let mut match_copies = 0u16;
            for cid_idx in 0..NUM_CARDS {
                if self.counts[cid_idx] > 0
                    && (self.dismissed_counts[cid_idx] & 1) == 1
                    && !registry.get(CardId(cid_idx as u8)).cannot_be_dismissed()
                {
                    match_copies += self.counts[cid_idx] as u16;
                }
            }
            let p_pair = (match_copies as f32) / d;
            boost += p_draw * n_opossum * 2.0 * p_pair;
        }
        boost
    }

    /// Exact falling-ratio product over all card types with `n_c >= 2` for Deer uniqueness.
    fn compute_deer_unique_prob(
        &self,
        d_u16: u16,
        k_player: f32,
        p_fd: f32,
        registry: &CardRegistry,
    ) -> f32 {
        if d_u16 <= 1 {
            return 1.0;
        }
        let n_rem = (d_u16 - 1) as f32;
        let k_other = (k_player - 1.0).clamp(0.0, n_rem);
        let mut p_unique = 1.0f32;

        for cid_idx in 0..NUM_CARDS {
            let raw_cnt = self.counts[cid_idx];
            let n_c = if cid_idx == CardId::DEER.index() {
                raw_cnt.saturating_sub(1)
            } else {
                raw_cnt
            };
            if n_c < 2 {
                continue;
            }
            let def = registry.get(CardId(cid_idx as u8));
            let m = if def.cannot_be_flipped() {
                k_other
            } else {
                k_other * (1.0 - p_fd)
            };

            let mut p0 = 1.0f32;
            for j in 0..n_c {
                let jf = j as f32;
                let num = (n_rem - m - jf).max(0.0);
                let den = (n_rem - jf).max(1.0);
                p0 *= num / den;
            }

            let mut p1 = (n_c as f32) * (m / n_rem.max(1.0));
            for j in 0..(n_c - 1) {
                let jf = j as f32;
                let num = (n_rem - m - jf).max(0.0);
                let den = (n_rem - 1.0 - jf).max(1.0);
                p1 *= num / den;
            }

            p_unique *= (p0 + p1).clamp(0.0, 1.0);
        }

        p_unique.clamp(0.0, 1.0)
    }

    fn compute_camel_most_prob(&self, max_other: f32, p_other_up: f32) -> f32 {
        if max_other <= 1.0 {
            return 1.0;
        }
        let extra_camels = self.counts[CardId::CAMEL.index()].saturating_sub(1) as usize;
        let needed = (max_other.ceil() as usize).saturating_sub(1);
        if needed == 0 {
            return 1.0;
        }
        if extra_camels < needed {
            return 0.0;
        }
        let p = p_other_up.clamp(0.0, 1.0);
        let q = 1.0 - p;
        let mut prob = 0.0f32;
        for k in needed..=extra_camels {
            let comb = binom_small(extra_camels, k) as f32;
            prob += comb * p.powi(k as i32) * q.powi((extra_camels - k) as i32);
        }
        prob.clamp(0.0, 1.0)
    }

    /// Adjacency-weighted top-3 order statistic for Cow (`CopyOneAdjacentCardFame`).
    fn compute_cow_top3(
        &self,
        d_u16: u16,
        n_adj: f32,
        p_up_flippable: f32,
        e_fame: &[f32; NUM_CARDS],
        registry: &CardRegistry,
    ) -> (f32, f32) {
        if d_u16 <= 1 {
            return (0.0, 0.0);
        }
        let d_m1 = (d_u16 - 1) as f32;
        let p_adj_each = (n_adj / d_m1).clamp(0.0, 1.0);

        // Track top-3 individual card copies (fame, face-up weight).
        let mut top_f = [0.0f32; 3];
        let mut top_w = [0.0f32; 3];
        let mut rest_sum = 0.0f32;
        let mut rest_cnt = 0u32;

        for cid_idx in 0..NUM_CARDS {
            let cnt = self.counts[cid_idx];
            if cnt == 0 || cid_idx == CardId::COW.index() {
                continue;
            }
            let f = e_fame[cid_idx].max(0.0);
            let w = if registry.get(CardId(cid_idx as u8)).cannot_be_flipped() {
                1.0
            } else {
                p_up_flippable
            };
            for _ in 0..cnt {
                if f > top_f[0] {
                    if top_f[2] > 0.0 {
                        rest_sum += top_f[2] * top_w[2];
                        rest_cnt += 1;
                    }
                    top_f[2] = top_f[1];
                    top_w[2] = top_w[1];
                    top_f[1] = top_f[0];
                    top_w[1] = top_w[0];
                    top_f[0] = f;
                    top_w[0] = w;
                } else if f > top_f[1] {
                    if top_f[2] > 0.0 {
                        rest_sum += top_f[2] * top_w[2];
                        rest_cnt += 1;
                    }
                    top_f[2] = top_f[1];
                    top_w[2] = top_w[1];
                    top_f[1] = f;
                    top_w[1] = w;
                } else if f > top_f[2] {
                    if top_f[2] > 0.0 {
                        rest_sum += top_f[2] * top_w[2];
                        rest_cnt += 1;
                    }
                    top_f[2] = f;
                    top_w[2] = w;
                } else {
                    rest_sum += f * w;
                    rest_cnt += 1;
                }
            }
        }

        let q1 = (p_adj_each * top_w[0]).clamp(0.0, 1.0);
        let q2_raw = (p_adj_each * top_w[1]).clamp(0.0, 1.0);
        let q3_raw = (p_adj_each * top_w[2]).clamp(0.0, 1.0);

        let p1 = q1;
        let p2 = (1.0 - q1) * q2_raw;
        let p3 = (1.0 - q1) * (1.0 - q2_raw) * q3_raw;
        let p_rem = (1.0 - q1) * (1.0 - q2_raw) * (1.0 - q3_raw);

        let rest_ev = if rest_cnt > 0 {
            let mean_rest = rest_sum / (rest_cnt as f32);
            let p_any_rest = 1.0 - (1.0 - p_adj_each).powf(rest_cnt as f32);
            mean_rest * p_any_rest
        } else {
            0.0
        };

        let mean = p1 * top_f[0] + p2 * top_f[1] + p3 * top_f[2] + p_rem * rest_ev;
        let e2 = p1 * top_f[0] * top_f[0]
            + p2 * top_f[1] * top_f[1]
            + p3 * top_f[2] * top_f[2]
            + p_rem * rest_ev * rest_ev;
        let var = (e2 - mean * mean).max(0.0);
        (mean, var)
    }
}

#[inline]
const fn binom_small(n: usize, k: usize) -> u32 {
    if k > n {
        return 0;
    }
    let k = if k > n - k { n - k } else { k };
    let mut num = 1u32;
    let mut den = 1u32;
    let mut i = 0usize;
    while i < k {
        num *= (n - i) as u32;
        den *= (i + 1) as u32;
        i += 1;
    }
    num / den
}

/// Pure-Rust standard normal CDF via Abramowitz & Stegun 7.1.26 (`|err| < 1.5e-7`).
#[inline]
fn norm_cdf(x: f32) -> f32 {
    let z = x * core::f32::consts::FRAC_1_SQRT_2;
    let sign = if z < 0.0 { -1.0 } else { 1.0 };
    let a = z.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = t
        * (0.254829592
            + t * (-0.284496736
                + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erf = sign * (1.0 - poly * (-a * a).exp());
    (0.5 * (1.0 + erf)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::Season;

    fn make_deck(cards: &[CardId]) -> DeckBuf {
        let mut d = DeckBuf::new();
        for (i, &c) in cards.iter().enumerate() {
            d.push_bottom(CardInstance::new(c, (i + 1) as u16));
        }
        d
    }

    fn make_dismissed(cards: &[CardId]) -> DismissedPile {
        let mut p = DismissedPile::new();
        for (i, &c) in cards.iter().enumerate() {
            p.push(CardInstance::new(c, (100 + i) as u16));
        }
        p
    }

    #[test]
    fn zero_nan_and_copy_invariants() {
        let reg = CardRegistry::default();
        let ctx = DeckEvalContext::default();

        // Empty deck
        let empty = DeckSummary::empty();
        let m0 = empty.eval_fame_moments(&ctx, &reg);
        assert!(m0.mean_fame.is_finite() && m0.mean_fame == 0.0);
        assert!(m0.std_fame.is_finite() && m0.p_ge_30.is_finite());

        // Single-card decks for all 60 cards
        for idx in 0..NUM_CARDS {
            let cid = CardId(idx as u8);
            let s = DeckSummary::empty().with_added(cid, &reg);
            let m = s.eval_fame_moments(&ctx, &reg);
            assert!(
                m.mean_fame.is_finite()
                    && m.std_fame.is_finite()
                    && m.p_ge_30.is_finite()
                    && m.k_draw.is_finite()
                    && m.p_fd.is_finite(),
                "Non-finite output for card {:?}",
                cid
            );
        }

        // Verify with_added + with_dismissed matches from_deck_and_dismissed
        let base_cards = reg.starter_deck(Season::Season1);
        let d = make_deck(&base_cards);
        let dis = make_dismissed(&[]);
        let s1 = DeckSummary::from_deck_and_dismissed(&d, &dis, &reg)
            .with_added(CardId::LION, &reg)
            .with_dismissed(CardId::CATERPILLAR, &reg);

        let d2 = make_deck(&[
            CardId::CATERPILLAR,
            CardId::SKUNK,
            CardId::DRAGONFLY,
            CardId::BEE,
            CardId::SNAIL,
            CardId::LION,
        ]);
        let dis2 = make_dismissed(&[CardId::CATERPILLAR]);
        let s2 = DeckSummary::from_deck_and_dismissed(&d2, &dis2, &reg);
        assert_eq!(s1, s2);
    }

    #[test]
    fn deer_uniqueness_synergy() {
        let reg = CardRegistry::default();
        let ctx = DeckEvalContext::default();

        // All unique 6-card deck with Deer: Deer gets full +5 bonus (3 + 5 = 8)
        let unique_deck = make_deck(&[
            CardId::DEER,
            CardId::BEE,
            CardId::SNAIL,
            CardId::HORSE,
            CardId::PEACOCK,
            CardId::VULTURE,
        ]);
        let s_uniq = DeckSummary::from_deck_and_dismissed(&unique_deck, &DismissedPile::new(), &reg);
        let m_uniq = s_uniq.eval_fame_moments(&ctx, &reg);

        // Duplicate 6-card deck (2 Bees instead of Bee + Snail): Deer gets 0 bonus
        let dup_deck = make_deck(&[
            CardId::DEER,
            CardId::BEE,
            CardId::BEE,
            CardId::HORSE,
            CardId::PEACOCK,
            CardId::VULTURE,
        ]);
        let s_dup = DeckSummary::from_deck_and_dismissed(&dup_deck, &DismissedPile::new(), &reg);
        let m_dup = s_dup.eval_fame_moments(&ctx, &reg);

        // Difference should be ~6.0 (1 from Snail vs Bee + 5 from Deer bonus)
        assert!(
            m_uniq.mean_fame - m_dup.mean_fame > 5.5,
            "Expected Deer uniqueness delta > 5.5, got uniq={} dup={}",
            m_uniq.mean_fame,
            m_dup.mean_fame
        );
    }

    #[test]
    fn lion_rank_threshold_synergy() {
        let reg = CardRegistry::default();
        let ctx = DeckEvalContext::default();

        let low_rank_deck = make_deck(&[
            CardId::LION,
            CardId::BEE,
            CardId::SNAIL,
            CardId::HORSE,
            CardId::ALLIGATOR,
            CardId::BUTTERFLY,
        ]);
        let high_rank_deck = make_deck(&[
            CardId::LION,
            CardId::PEACOCK,
            CardId::VULTURE,
            CardId::GORILLA,
            CardId::ZEBRA,
            CardId::CRAB,
        ]);

        let s_low = DeckSummary::from_deck_and_dismissed(&low_rank_deck, &DismissedPile::new(), &reg);
        let s_high = DeckSummary::from_deck_and_dismissed(&high_rank_deck, &DismissedPile::new(), &reg);

        // Adding Lion to a low-rank deck should yield higher Delta E[fame] than to a high-rank deck
        let base_low = s_low.with_dismissed(CardId::LION, &reg);
        let base_high = s_high.with_dismissed(CardId::LION, &reg);
        let delta_low = s_low.eval_fame_moments(&ctx, &reg).mean_fame
            - base_low.eval_fame_moments(&ctx, &reg).mean_fame;
        let delta_high = s_high.eval_fame_moments(&ctx, &reg).mean_fame
            - base_high.eval_fame_moments(&ctx, &reg).mean_fame;

        assert!(
            delta_low > delta_high + 2.0,
            "Lion delta should be much larger in low-rank deck: low={} high={}",
            delta_low,
            delta_high
        );
    }

    #[test]
    fn bull_swordfish_synergy() {
        let reg = CardRegistry::default();
        let ctx = DeckEvalContext::default();

        // Deck with Bull + 5 starters (no flip enablers)
        let base = make_deck(&[
            CardId::BULL,
            CardId::CATERPILLAR,
            CardId::SKUNK,
            CardId::BEE,
            CardId::SNAIL,
            CardId::MOSQUITO,
        ]);
        let s_no_sf = DeckSummary::from_deck_and_dismissed(&base, &DismissedPile::new(), &reg);
        let s_with_sf = s_no_sf.with_added(CardId::SWORDFISH, &reg);

        let m_no = s_no_sf.eval_fame_moments(&ctx, &reg);
        let m_yes = s_with_sf.eval_fame_moments(&ctx, &reg);
        assert!(m_no.p_fd == 0.0);
        assert!(m_yes.p_fd > 0.10);
        // Swordfish brings 8 base fame + activates Bull's +7 bonus
        assert!(
            m_yes.mean_fame > m_no.mean_fame + 7.0,
            "Bull + Swordfish synergy too small: no={} yes={}",
            m_no.mean_fame,
            m_yes.mean_fame
        );
    }

    #[test]
    fn cat_and_tiger_dismissed_monotonicity() {
        let reg = CardRegistry::default();
        let ctx = DeckEvalContext::default();

        let d = make_deck(&[
            CardId::CAT,
            CardId::TIGER,
            CardId::BEE,
            CardId::SNAIL,
            CardId::HORSE,
            CardId::PEACOCK,
        ]);
        let s0 = DeckSummary::from_deck_and_dismissed(&d, &DismissedPile::new(), &reg);
        let dis = make_dismissed(&[CardId::CATERPILLAR, CardId::MOSQUITO, CardId::HORSE]);
        let s3 = DeckSummary::from_deck_and_dismissed(&d, &dis, &reg);

        let m0 = s0.eval_fame_moments(&ctx, &reg);
        let m3 = s3.eval_fame_moments(&ctx, &reg);
        // 2 dismissed starters (+2 for Cat) + 3 dismissed total (+3 for Tiger) = +5.0 exact
        let diff = m3.mean_fame - m0.mean_fame;
        assert!(
            (diff - 5.0).abs() < 0.05,
            "Expected Cat+Tiger dismissed gain ~5.0, got {}",
            diff
        );
    }

    #[test]
    fn cow_and_snake_synergies() {
        let reg = CardRegistry::default();
        let mut ctx = DeckEvalContext::default();
        ctx.has_unseen_toon = true;
        ctx.e_unseen_toon_fame = 4.0;

        // Cow copies high-fame neighbor (Vulture=6, Alligator=6)
        let cow_weak = make_deck(&[
            CardId::COW,
            CardId::CATERPILLAR,
            CardId::CATERPILLAR,
            CardId::SKUNK,
            CardId::BEE,
            CardId::BEE,
        ]);
        let cow_strong = make_deck(&[
            CardId::COW,
            CardId::VULTURE,
            CardId::ALLIGATOR,
            CardId::PEACOCK,
            CardId::HORSE,
            CardId::SNAIL,
        ]);
        let m_weak = DeckSummary::from_deck_and_dismissed(&cow_weak, &DismissedPile::new(), &reg)
            .eval_fame_moments(&ctx, &reg);
        let m_strong =
            DeckSummary::from_deck_and_dismissed(&cow_strong, &DismissedPile::new(), &reg)
                .eval_fame_moments(&ctx, &reg);
        assert!(m_strong.mean_fame > m_weak.mean_fame + 20.0);

        // Snake scales with E_unseen_toon_fame
        let snake_deck = make_deck(&[
            CardId::SNAKE,
            CardId::BEE,
            CardId::SNAIL,
            CardId::HORSE,
            CardId::PEACOCK,
            CardId::VULTURE,
            CardId::ALLIGATOR,
        ]);
        let s_snake = DeckSummary::from_deck_and_dismissed(&snake_deck, &DismissedPile::new(), &reg);
        let m_toon_high = s_snake.eval_fame_moments(&ctx, &reg);
        let mut ctx_low = ctx;
        ctx_low.e_unseen_toon_fame = 1.0;
        let m_toon_low = s_snake.eval_fame_moments(&ctx_low, &reg);
        assert!(
            m_toon_high.mean_fame > m_toon_low.mean_fame + 1.5,
            "Snake should reflect unseen toon EV: high={} low={}",
            m_toon_high.mean_fame,
            m_toon_low.mean_fame
        );
    }
}
