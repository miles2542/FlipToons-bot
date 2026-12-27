use crate::card::{CardId, CardRegistry, CheckFameKind, Season, NUM_CARDS};
use crate::deck::{CardInstance, DeckBuf, DismissedPile, ToonDeck};
use crate::flip::{execute_player_flip, score_player_grid, simulate_single_player_flip, ScoreContext};
use crate::grid::{bga_slot_to_idx, GridCard, PlayerGrid};
use crate::rng::SplitRng;
use crate::state::{Action, GameState, IllegalActionReason, PendingAfterFlip, Phase, SubPhase, MARKET_PRICES};

fn reg() -> CardRegistry {
    CardRegistry::default()
}

fn deck_of(cards: &[CardId]) -> DeckBuf {
    let mut d = DeckBuf::new();
    for (i, &c) in cards.iter().enumerate() {
        d.push_bottom(CardInstance::new(c, (i + 1) as u16));
    }
    d
}

fn place(grid: &mut PlayerGrid, bga_slot: i8, card: CardId, face_down: bool) {
    let idx = bga_slot_to_idx(bga_slot).unwrap();
    let mut gc = GridCard::new(card, (idx as u16) * 10 + (grid.stacks[idx].len() as u16) + 1);
    gc.face_down = face_down;
    grid.stacks[idx].push(gc).unwrap();
}

fn score_alone(r: &CardRegistry, grid: &PlayerGrid, deck_rem: usize, dismissed: &DismissedPile) -> i16 {
    let ctx = ScoreContext {
        market: &ScoreContext::EMPTY_MARKET,
        other_grids: &[],
        own_deck_remaining: deck_rem,
        own_dismissed: dismissed,
    };
    score_player_grid(r, grid, &ctx)
}

#[test]
fn registry_has_all_60_cards_and_s2_counts_sum_to_53() {
    let r = reg();
    assert_eq!(r.all_cards().len(), NUM_CARDS);
    let mut s2_toon_sum = 0u16;
    for def in r.all_cards() {
        assert_eq!(CardId::from_type_arg(def.type_arg), Some(def.id));
        assert_eq!(CardId::from_name(def.name), Some(def.id));
        if def.season == 2 && !def.is_starter {
            s2_toon_sum += def.card_count.expect("all S2 toon counts known") as u16;
        }
    }
    assert_eq!(s2_toon_sum, 53);
    // 125 Vulture sentinel check
    assert_eq!(r.get(CardId::VULTURE).base_fame, Some(6));
    assert!(r.get(CardId::VULTURE).verified);
    // 127 Shark is NOT a fish
    assert!(!r.get(CardId::SHARK).is_fish());
    assert!(r.get(CardId::SHARK).cannot_be_flipped());
}

#[test]
fn s2_starters_ladybug_mosquito_grasshopper_spider_firefly() {
    let r = reg();
    // Ladybug: adjacent cards cost 3 to dismiss instead of 5; Mosquito base=0, Ladybug base=1.
    let mut grid = PlayerGrid::new();
    place(&mut grid, 0, CardId::LADYBUG, false);
    place(&mut grid, 1, CardId::MOSQUITO, false); // adjacent right
    place(&mut grid, 4, CardId::MOSQUITO, false); // diagonal from slot 0, NOT adjacent
    assert_eq!(grid.dismiss_cost(&r, bga_slot_to_idx(1).unwrap(), 0), Some(3));
    assert_eq!(grid.dismiss_cost(&r, bga_slot_to_idx(4).unwrap(), 0), Some(5));

    // Grasshopper & Spider column counting across extra rows, stacks, and facedown cards, excluding own stack.
    let mut g2 = PlayerGrid::new();
    place(&mut g2, -4, CardId::MOSQUITO, true); // extra row 2, col 2 (face-down)
    place(&mut g2, -1, CardId::MOSQUITO, false); // extra row 1, col 2
    place(&mut g2, 2, CardId::SPIDER, false); // upper row, col 2 (base 1 + 2 below = 3)
    place(&mut g2, 2, CardId::MOSQUITO, false); // same stack as Spider -> NOT counted by Spider or Grasshopper
    place(&mut g2, 5, CardId::GRASSHOPPER, false); // lower row, col 2 (base 1 + 4 above = 5)
    place(&mut g2, 5, CardId::MOSQUITO, false); // same stack as Grasshopper -> NOT counted by Grasshopper, IS counted by Spider!
    // Spider at slot 2 sees 2 cards strictly below in col 2 (slot 5 has Grasshopper + Mosquito) => 1 + 2 = 3.
    // Grasshopper at slot 5 sees 4 cards strictly above in col 2 (-4, -1, and 2 cards at slot 2) => 1 + 4 = 5.
    // All Mosquitos = 0. Total = 3 + 5 = 8.
    assert_eq!(score_alone(&r, &g2, 0, &DismissedPile::new()), 8);
}

#[test]
fn s2_firefly_excluded_from_fame_checked_and_30_trigger_but_in_spendable_fame() {
    let r = reg();
    let mut gs = GameState::new(&r, Season::Season2, 2, 1, 2);
    gs.players[0].grid.clear();
    gs.players[1].grid.clear();
    // P0 has 29 Fame + Firefly (base 1 -> total 29). Even with Firefly +2 -> 31 spendable,
    // P0 must NOT trigger 30-Fame Final Flip because Firefly is after_check_fame!
    place(&mut gs.players[0].grid, 0, CardId::FIREFLY, false); // 1
    place(&mut gs.players[0].grid, 1, CardId::SWORDFISH, false); // 8
    place(&mut gs.players[0].grid, 2, CardId::SWORDFISH, false); // 8
    place(&mut gs.players[0].grid, 3, CardId::COYOTE, false); // 5
    place(&mut gs.players[0].grid, 4, CardId::CRAB, false); // 5
    place(&mut gs.players[0].grid, 5, CardId::PANTHER, false); // 2 -> sum = 29

    // P1 has 30 Fame (higher than P0, so P0 is strictly lowest and triggers Firefly +2).
    place(&mut gs.players[1].grid, 0, CardId::SWORDFISH, false); // 8
    place(&mut gs.players[1].grid, 1, CardId::SWORDFISH, false); // 8
    place(&mut gs.players[1].grid, 2, CardId::SWORDFISH, false); // 8
    place(&mut gs.players[1].grid, 3, CardId::GROUNDHOG, false); // 3
    place(&mut gs.players[1].grid, 4, CardId::GROUNDHOG, false); // 3 -> sum = 30

    gs.resolve_check_fame(&r);
    assert_eq!(gs.players[0].fame, 29);
    assert_eq!(gs.players[0].spendable_fame, 31); // 29 + 2 Firefly!
    assert_eq!(gs.players[1].fame, 30);
    assert_eq!(gs.critics_choice, Some(1)); // P1 wins Critic's Choice (30 > 29)
    assert!(gs.final_flip_triggered);

    // Tie case: if both players tie on lowest fame, Firefly has NO effect.
    let mut gs2 = GameState::new(&r, Season::Season2, 2, 1, 2);
    gs2.players[0].grid.clear();
    gs2.players[1].grid.clear();
    place(&mut gs2.players[0].grid, 0, CardId::FIREFLY, false); // 1
    place(&mut gs2.players[1].grid, 0, CardId::LADYBUG, false); // 1
    gs2.resolve_check_fame(&r);
    assert_eq!(gs2.players[0].fame, 1);
    assert_eq!(gs2.players[0].spendable_fame, 1);
}

#[test]
fn s2_salamander_groundhog_rat_goldfish_mole_hen_starfish() {
    let r = reg();
    // Salamander returns next revealed card if rank <= 1 (e.g., Mosquito rank 0).
    let mut d = deck_of(&[
        CardId::SALAMANDER,
        CardId::MOSQUITO, // returned to bottom!
        CardId::GROUNDHOG,
        CardId::LADYBUG,
        CardId::LADYBUG,
        CardId::LADYBUG,
        CardId::LADYBUG,
    ]);
    let mut g = PlayerGrid::new();
    execute_player_flip(&r, &mut d, &mut g, &mut DismissedPile::new(), None);
    assert_eq!(g.stacks[bga_slot_to_idx(0).unwrap()].get(0).unwrap().card, CardId::SALAMANDER);
    assert_eq!(g.stacks[bga_slot_to_idx(1).unwrap()].get(0).unwrap().card, CardId::GROUNDHOG);
    assert_eq!(d.len(), 1); // Mosquito returned to bottom and stayed in deck

    // Mole in lower row stacks onto upper row card above it; Rat stacks on previous and discounts stack dismiss by 1.
    let mut d2 = deck_of(&[
        CardId::LADYBUG, // slot 0
        CardId::LADYBUG, // slot 1
        CardId::LADYBUG, // slot 2
        CardId::MOLE,    // slot 3 -> stacks onto slot 0!
        CardId::RAT,     // slot 3 -> stacks onto previous (slot 0, depth 3)!
        CardId::GOLDFISH, // slot 3
        CardId::HEN,      // slot 4
        CardId::STARFISH, // slot 5 -> flips Hen at slot 4 and stacks on slot 4!
        CardId::MOSQUITO, // slot 5
    ]);
    let mut g2 = PlayerGrid::new();
    execute_player_flip(&r, &mut d2, &mut g2, &mut DismissedPile::new(), None);
    assert_eq!(g2.stacks[bga_slot_to_idx(0).unwrap()].len(), 3); // Ladybug, Mole, Rat
    assert_eq!(g2.stacks[bga_slot_to_idx(4).unwrap()].len(), 2); // flipped Hen + Starfish
    assert!(g2.stacks[bga_slot_to_idx(4).unwrap()].get(0).unwrap().face_down);
    assert_eq!(g2.stacks[bga_slot_to_idx(4).unwrap()].get(1).unwrap().card, CardId::STARFISH);
    // Dismiss cost of Mole in slot 0: adjacent to Ladybug at slot 1 => base 3, minus 1 for Rat in same stack => 2!
    assert_eq!(g2.dismiss_cost(&r, bga_slot_to_idx(0).unwrap(), 1), Some(2));
    // Goldfish (+1 per fish including self: Goldfish + Starfish = 2 -> base 1 + 2 = 3).
    // Hen is face-down (0).
    let mut g_hen = PlayerGrid::new();
    place(&mut g_hen, 0, CardId::HEN, false); // rank 6 -> counts self + Starfish(7) = +2
    place(&mut g_hen, 1, CardId::STARFISH, false); // rank 7, base 4
    place(&mut g_hen, 2, CardId::GOLDFISH, false); // rank 4, fish: base 1 + 2 fish = 3
    assert_eq!(score_alone(&r, &g_hen, 0, &DismissedPile::new()), 2 + 4 + 3);
}

#[test]
fn s2_gorilla_rat_chaining_and_extra_rows() {
    let r = reg();
    // Verified BGA 960578538 seq 542-545: Gorilla in slot 2 places next card (Rat) at -1,
    // THEN Rat's on_flip stacks Rat onto Gorilla at slot 2[2].
    let mut d = deck_of(&[
        CardId::MOSQUITO, // 0
        CardId::MOSQUITO, // 1
        CardId::GORILLA,  // 2 (upper row -> sets PlaceAbove(2))
        CardId::RAT,      // placed at -1, then stacks on Gorilla at slot 2!
        CardId::MOSQUITO, // 3
        CardId::MOSQUITO, // 4
        CardId::MOSQUITO, // 5
    ]);
    let mut g = PlayerGrid::new();
    execute_player_flip(&r, &mut d, &mut g, &mut DismissedPile::new(), None);
    assert!(g.stacks[bga_slot_to_idx(-1).unwrap()].is_empty());
    assert_eq!(g.stacks[bga_slot_to_idx(2).unwrap()].len(), 2);
    assert_eq!(g.stacks[bga_slot_to_idx(2).unwrap()].get(0).unwrap().card, CardId::GORILLA);
    assert_eq!(g.stacks[bga_slot_to_idx(2).unwrap()].get(1).unwrap().card, CardId::RAT);

    // Non-stacking card after Gorilla stays in extra row -1; second Gorilla in same col stacks at -4!
    let mut d2 = deck_of(&[
        CardId::GORILLA,  // 0
        CardId::LADYBUG,  // placed at -3!
        CardId::MOSQUITO, // 1
        CardId::MOSQUITO, // 2
        CardId::MOSQUITO, // 3
        CardId::MOSQUITO, // 4
        CardId::MOSQUITO, // 5
    ]);
    let mut g2 = PlayerGrid::new();
    execute_player_flip(&r, &mut d2, &mut g2, &mut DismissedPile::new(), None);
    assert_eq!(g2.stacks[bga_slot_to_idx(-3).unwrap()].get(0).unwrap().card, CardId::LADYBUG);
}

#[test]
fn s2_raccoon_panther_opossum_mongoose_capybara_crow() {
    let r = reg();
    // Opossum: +2 per disjoint pair in dismissed (3 Mosquitos = 1 pair = +2; base 2 -> 4). Cannot be dismissed.
    assert!(r.get(CardId::OPOSSUM).cannot_be_dismissed());
    let mut dis = DismissedPile::new();
    dis.push(CardInstance::new(CardId::MOSQUITO, 1));
    dis.push(CardInstance::new(CardId::MOSQUITO, 2));
    dis.push(CardInstance::new(CardId::MOSQUITO, 3));
    dis.push(CardInstance::new(CardId::LADYBUG, 4));
    dis.push(CardInstance::new(CardId::LADYBUG, 5));
    let mut g = PlayerGrid::new();
    place(&mut g, 0, CardId::OPOSSUM, false); // base 2 + 2 pairs * 2 = 6
    place(&mut g, 1, CardId::CAPYBARA, false); // base 2 + 4 (if deck >= 3) = 6
    assert_eq!(score_alone(&r, &g, 3, &dis), 12);
    assert_eq!(score_alone(&r, &g, 2, &dis), 8); // Capybara bonus off when deck < 3

    // Mongoose: dismisses bottom of deck (even if Crow -> defers Crow!) and adds top of Toon deck to top of player deck.
    let mut pdeck = deck_of(&[
        CardId::MONGOOSE,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::CROW, // bottom of deck -> dismissed by Mongoose!
    ]);
    let mut tdeck = ToonDeck::new();
    tdeck.push(CardInstance::new(CardId::GROUNDHOG, 99)); // top of Toon deck -> pushed to top of player deck!
    let mut mg = PlayerGrid::new();
    let mut mdis = DismissedPile::new();
    let out = execute_player_flip(&r, &mut pdeck, &mut mg, &mut mdis, Some(&mut tdeck));
    assert_eq!(mdis.len(), 1);
    assert_eq!(mdis.as_slice()[0].card, CardId::CROW);
    assert_eq!(out.deferred_after_flip_count, 1);
    assert_eq!(out.deferred_after_flip[0], Some(PendingAfterFlip::CrowHire));
    // Groundhog was pushed to top of player deck right after Mongoose, so it landed in slot 1!
    assert_eq!(mg.stacks[bga_slot_to_idx(1).unwrap()].get(0).unwrap().card, CardId::GROUNDHOG);

    // Market subphases: Panther (mandatory free dismiss), Raccoon (optional free hire from dismissed), Crow (optional free market hire + refill).
    let mut gs = GameState::new(&r, Season::Season2, 2, 10, 20);
    gs.phase = Phase::Market;
    gs.subphase = SubPhase::MarketAction;
    gs.active_player = 0;
    gs.players[0].spendable_fame = 20;
    gs.players[0].actions_remaining = 2;
    gs.players[0].total_actions = 2;
    place(&mut gs.players[0].grid, 0, CardId::MOSQUITO, false);
    place(&mut gs.players[0].grid, 1, CardId::CROW, false);
    place(&mut gs.players[0].grid, 2, CardId::LADYBUG, false);
    place(&mut gs.players[0].grid, 3, CardId::LADYBUG, false);
    gs.market[0] = Some(CardInstance::new(CardId::PANTHER, 500));
    gs.market[1] = Some(CardInstance::new(CardId::RACCOON, 501));

    // Hire Panther -> enters PantherDismiss; skipping is illegal!
    gs.apply_action(&r, Action::HireMarketSlot(0)).unwrap();
    assert_eq!(gs.subphase, SubPhase::PantherDismiss { seat: 0 });
    assert_eq!(
        gs.apply_action(&r, Action::TargetGridCard(None)),
        Err(IllegalActionReason::MandatoryActionCannotSkip)
    );
    // Dismiss Crow via Panther -> chains directly into CrowHire!
    gs.apply_action(&r, Action::TargetGridCard(Some((bga_slot_to_idx(1).unwrap(), 0))))
        .unwrap();
    assert_eq!(
        gs.subphase,
        SubPhase::CrowHire {
            seat: 0,
            during_after_flip: false
        }
    );
    // Skip CrowHire -> back to MarketAction
    gs.apply_action(&r, Action::CrowChoose(None)).unwrap();
    assert_eq!(gs.subphase, SubPhase::MarketAction);

    // Hire Raccoon -> enters RaccoonHire; hire the dismissed Crow back for 0!
    gs.apply_action(&r, Action::HireMarketSlot(1)).unwrap();
    assert_eq!(gs.subphase, SubPhase::RaccoonHire { seat: 0 });
    gs.apply_action(&r, Action::RaccoonChoose(Some((0, 0)))).unwrap();
    assert_eq!(gs.subphase, SubPhase::MarketAction);
    assert!(gs.players[0].dismissed.is_empty());
}

#[test]
fn s2_coyote_clownfish_fox_crab_swordfish_vulture_zebra_shark_rhino_hippo_sloth() {
    let mut r = reg();
    // Coyote replacing top of stack (Mole 1[1] + Rat 1[2] -> Coyote returns Rat, keeps Mole at 1[1]).
    let mut d = deck_of(&[
        CardId::MOSQUITO, // 0
        CardId::MOLE,     // 1
        CardId::RAT,      // stacks onto Mole at 1[2]
        CardId::COYOTE,   // returns Rat, takes 1[2]!
        CardId::ZEBRA,    // lowest rank is Mosquito (0) at slot 0 -> returns Mosquito, takes slot 0!
        CardId::MOSQUITO, // 2
        CardId::MOSQUITO, // 3
        CardId::MOSQUITO, // 4
        CardId::MOSQUITO, // 5
    ]);
    let mut g = PlayerGrid::new();
    execute_player_flip(&r, &mut d, &mut g, &mut DismissedPile::new(), None);
    assert_eq!(g.stacks[bga_slot_to_idx(1).unwrap()].len(), 2);
    assert_eq!(g.stacks[bga_slot_to_idx(1).unwrap()].get(0).unwrap().card, CardId::MOLE);
    assert_eq!(g.stacks[bga_slot_to_idx(1).unwrap()].get(1).unwrap().card, CardId::COYOTE);
    assert_eq!(g.stacks[bga_slot_to_idx(0).unwrap()].get(0).unwrap().card, CardId::ZEBRA);

    // Crab in middle column returns itself; if only Crabs left in deck, Flip terminates cleanly!
    let mut crab_deck = deck_of(&[CardId::MOSQUITO, CardId::CRAB, CardId::CRAB]);
    let mut cg = PlayerGrid::new();
    execute_player_flip(&r, &mut crab_deck, &mut cg, &mut DismissedPile::new(), None);
    assert_eq!(cg.total_cards(), 1);
    assert_eq!(crab_deck.len(), 2);

    // Swordfish flips previous & next unless cannotBeFlipped.
    let mut sf_deck = deck_of(&[
        CardId::MOSQUITO,  // 0 -> flipped by Swordfish
        CardId::SWORDFISH, // 1
        CardId::GOLDFISH,  // 2 -> cannotBeFlipped, stays face-up!
        CardId::MOSQUITO,  // 3
        CardId::MOSQUITO,  // 4
        CardId::MOSQUITO,  // 5
    ]);
    let mut sfg = PlayerGrid::new();
    execute_player_flip(&r, &mut sf_deck, &mut sfg, &mut DismissedPile::new(), None);
    assert!(sfg.stacks[bga_slot_to_idx(0).unwrap()].get(0).unwrap().face_down);
    assert!(!sfg.stacks[bga_slot_to_idx(2).unwrap()].get(0).unwrap().face_down);

    // Clownfish (+2 if adj fish), Fox (+3 if Hen/Rooster in market/any grid), Shark (+1 per fish, NOT self),
    // Rhinoceros (+3 per adj odd rank), Hippopotamus (+2 per card in deck), Sloth (+5 if >= 8 cards in grid).
    let mut sg = PlayerGrid::new();
    place(&mut sg, 0, CardId::CLOWNFISH, false); // base 3 + 2 (adj Goldfish at 1) = 5
    place(&mut sg, 1, CardId::GOLDFISH, false);  // base 1 + 2 fish (Clownfish, Goldfish; Shark is NOT fish!) = 3
    place(&mut sg, 2, CardId::SHARK, false);     // base 3 + 2 fish = 5
    place(&mut sg, 3, CardId::RHINOCEROS, false); // base 1 + 3*1 (Clownfish rank 15 is odd; Fox rank 16 is even) = 4
    place(&mut sg, 4, CardId::FOX, false);       // base 3 + 3 (Hen in market) = 6
    place(&mut sg, 5, CardId::HIPPOPOTAMUS, false); // base 0 + 2*4 (4 cards in deck) = 8
    place(&mut sg, 5, CardId::SLOTH, false);     // stacked at 5; total cards = 7 -> no bonus yet (base 3)
    place(&mut sg, 5, CardId::MOSQUITO, false);  // total cards = 8 -> Sloth bonus +5! (Sloth = 8)
    let mut market = [None; crate::state::MARKET_SLOTS];
    market[0] = Some(CardInstance::new(CardId::HEN, 77));
    let ctx = ScoreContext {
        market: &market,
        other_grids: &[],
        own_deck_remaining: 4,
        own_dismissed: &DismissedPile::new(),
    };
    assert_eq!(score_player_grid(&r, &sg, &ctx), 5 + 3 + 5 + 4 + 6 + 8 + 8);

    // Vulture: sentinel baseFame=None -> configurable via set_base_fame; after_market dismisses lowest rank face-up card.
    r.set_base_fame(CardId::VULTURE, 4);
    assert_eq!(r.get(CardId::VULTURE).effective_base_fame(), 4);
    let mut gs = GameState::new(&r, Season::Season2, 2, 1, 2);
    gs.players[0].grid.clear();
    place(&mut gs.players[0].grid, 0, CardId::VULTURE, false); // rank 20
    place(&mut gs.players[0].grid, 1, CardId::MOSQUITO, true); // face-down -> ignored by Vulture!
    place(&mut gs.players[0].grid, 2, CardId::GROUNDHOG, false); // rank 2 -> lowest face-up dismissible!
    gs.resolve_after_market(&r);
    assert_eq!(gs.players[0].dismissed.len(), 1);
    assert_eq!(gs.players[0].dismissed.as_slice()[0].card, CardId::GROUNDHOG);
}

#[test]
fn s1_faq_invariants_full_spec_section_1_3() {
    let mut r = reg();
    // Configure partial S1 values for testing mechanics
    r.set_check_fame(CardId::GOAT, CheckFameKind::IfInUpperRow(Some(3)));
    r.set_base_fame(CardId::MONKEY, 2);
    r.set_base_fame(CardId::COW, 0);

    // 1. Stack adjacency: cards in same stack are NOT adjacent; all cards in stack ARE adjacent to orthogonal neighbors.
    let mut g = PlayerGrid::new();
    place(&mut g, 0, CardId::DRAGONFLY, false); // +1 per unique adjacent
    place(&mut g, 0, CardId::BEE, false);       // same stack -> NOT adjacent to Dragonfly!
    place(&mut g, 1, CardId::SNAIL, false);     // adjacent right
    place(&mut g, 1, CardId::CAT, false);       // stacked at slot 1 -> ALSO adjacent to Dragonfly!
    place(&mut g, 4, CardId::ELEPHANT, false);  // diagonal -> NOT adjacent!
    // Dragonfly sees 2 unique adjacent cards (Snail, Cat) -> 2 fame.
    // Bee=1, Snail=2, Cat=1(verified), Elephant=7 => total = 13.
    assert_eq!(score_alone(&r, &g, 0, &DismissedPile::new()), 13);

    // 2. Ostrich & Eagle in final slot (slot 5) do NOT reveal another card.
    let mut d_ost = deck_of(&[
        CardId::BEE, CardId::BEE, CardId::BEE, CardId::BEE, CardId::BEE,
        CardId::OSTRICH, // slot 5
        CardId::SNAIL,   // stays in deck!
    ]);
    let mut g_ost = PlayerGrid::new();
    execute_player_flip(&r, &mut d_ost, &mut g_ost, &mut DismissedPile::new(), None);
    assert_eq!(d_ost.len(), 1);
    assert_eq!(g_ost.total_cards(), 6);

    // 3. Elephant as 1st card ignores its ability.
    let mut d_ele = deck_of(&[
        CardId::ELEPHANT, CardId::BEE, CardId::BEE, CardId::BEE, CardId::BEE, CardId::BEE,
    ]);
    let mut g_ele = PlayerGrid::new();
    execute_player_flip(&r, &mut d_ele, &mut g_ele, &mut DismissedPile::new(), None);
    assert!(!g_ele.has_any_face_down());

    // 4. Monkey moves above upper row; Goat in upper row still activates!
    let mut d_mon = deck_of(&[
        CardId::MONKEY, // slot 0 -> moves to -3, vacates 0!
        CardId::GOAT,   // fills slot 0 (upper row!)
        CardId::BEE, CardId::BEE, CardId::BEE, CardId::BEE, CardId::BEE,
    ]);
    let mut g_mon = PlayerGrid::new();
    execute_player_flip(&r, &mut d_mon, &mut g_mon, &mut DismissedPile::new(), None);
    assert_eq!(g_mon.stacks[bga_slot_to_idx(-3).unwrap()].get(0).unwrap().card, CardId::MONKEY);
    assert_eq!(g_mon.stacks[bga_slot_to_idx(0).unwrap()].get(0).unwrap().card, CardId::GOAT);
    // Monkey(2) + Goat(1+3=4) + 5*Bee(5) = 11.
    assert_eq!(score_alone(&r, &g_mon, 0, &DismissedPile::new()), 11);

    // 5. Camel tie: all tied players' Camels generate 4 fame (base 2 + bonus 2).
    let mut g_c0 = PlayerGrid::new();
    let mut g_c1 = PlayerGrid::new();
    place(&mut g_c0, 0, CardId::CAMEL, false);
    place(&mut g_c1, 0, CardId::CAMEL, false);
    let ctx0 = ScoreContext {
        market: &ScoreContext::EMPTY_MARKET,
        other_grids: &[&g_c1],
        own_deck_remaining: 0,
        own_dismissed: &DismissedPile::new(),
    };
    assert_eq!(score_player_grid(&r, &g_c0, &ctx0), 4);

    // 6. Bear counts all face-up stacked cards + self; Cow copies best card in adjacent stack.
    let mut g_bc = PlayerGrid::new();
    place(&mut g_bc, 0, CardId::COW, false);
    place(&mut g_bc, 1, CardId::BEAR, false); // 3 face-up cards in grid -> base 1 + 3 = 4
    place(&mut g_bc, 1, CardId::BEE, false);  // base 1
    // Cow copies Bear's 4 -> total = 4 (Cow) + 4 (Bear) + 1 (Bee) = 9.
    assert_eq!(score_alone(&r, &g_bc, 0, &DismissedPile::new()), 9);

    // 7. Donkey in upper row is NOT dismissed; Donkey in lower row IS dismissed after Market.
    let mut gs = GameState::new(&r, Season::Season1, 2, 1, 2);
    gs.players[0].grid.clear();
    place(&mut gs.players[0].grid, 0, CardId::DONKEY, false); // upper -> kept
    place(&mut gs.players[0].grid, 3, CardId::DONKEY, false); // lower -> dismissed
    gs.resolve_after_market(&r);
    assert_eq!(gs.players[0].dismissed.len(), 1);
    assert_eq!(gs.players[0].grid.stacks[bga_slot_to_idx(0).unwrap()].len(), 1);
    assert!(gs.players[0].grid.stacks[bga_slot_to_idx(3).unwrap()].is_empty());

    // 8. Alligator dismisses right-adjacent card after Market (target still scored in Check Fame).
    let mut gs_a = GameState::new(&r, Season::Season1, 2, 1, 2);
    gs_a.players[0].grid.clear();
    place(&mut gs_a.players[0].grid, 0, CardId::ALLIGATOR, false); // 6
    place(&mut gs_a.players[0].grid, 1, CardId::SNAIL, false);     // 2
    assert_eq!(score_alone(&r, &gs_a.players[0].grid, 0, &DismissedPile::new()), 8);
    gs_a.resolve_after_market(&r);
    assert!(gs_a.players[0].grid.stacks[bga_slot_to_idx(1).unwrap()].is_empty());
    assert_eq!(gs_a.players[0].dismissed.as_slice()[0].card, CardId::SNAIL);
}

#[test]
fn variable_player_counts_2p_cleanup_vs_3p_4p_8p_and_market_depletion() {
    let r = reg();
    // 2P cleanup discards leftmost and rightmost market cards.
    let mut g2 = GameState::new(&r, Season::Season2, 2, 42, 99);
    let initial_toon_len = g2.toon_deck.len();
    g2.resolve_cleanup(&r);
    assert_eq!(g2.market_discard_count, 2);
    assert_eq!(g2.toon_deck.len(), initial_toon_len - 2);

    // 3P, 4P, 8P do NOT discard leftmost/rightmost market cards during cleanup.
    for np in [3u8, 4, 8] {
        let mut gn = GameState::new(&r, Season::Season2, np, 42, 99);
        let init_len = gn.toon_deck.len();
        gn.resolve_cleanup(&r);
        assert_eq!(gn.market_discard_count, 0);
        assert_eq!(gn.toon_deck.len(), init_len);
        assert_eq!(gn.first_player, 1);
    }

    // Market depletion invariant: fewer than 5 cards slide under highest price slots in ascending rank order.
    let mut gd = GameState::new(&r, Season::Season2, 2, 1, 2);
    gd.toon_deck.clear();
    gd.market = [
        Some(CardInstance::new(CardId::ZEBRA, 1)),      // rank 21
        None,
        Some(CardInstance::new(CardId::SALAMANDER, 2)), // rank 1
        None,
        None,
        None,
        None,
    ];
    gd.refill_and_sort_market(&r);
    assert!(gd.market[0].is_none());
    assert!(gd.market[1].is_none());
    assert!(gd.market[2].is_none());
    assert_eq!(gd.market[3].unwrap().card, CardId::SALAMANDER); // price 10
    assert_eq!(gd.market[4].unwrap().card, CardId::ZEBRA);      // price 15
}

#[test]
fn undo_last_and_illegal_action_contracts() {
    let r = reg();
    let mut gs = GameState::new(&r, Season::Season2, 2, 7, 11);
    gs.phase = Phase::Market;
    gs.subphase = SubPhase::MarketAction;
    gs.active_player = 0;
    gs.players[0].spendable_fame = 10;
    gs.players[0].actions_remaining = 2;
    gs.players[0].total_actions = 2;
    gs.players[0].deck.clear();
    place(&mut gs.players[0].grid, 0, CardId::MOSQUITO, false);
    place(&mut gs.players[0].grid, 1, CardId::MOSQUITO, true);  // face-down
    place(&mut gs.players[0].grid, 2, CardId::OPOSSUM, false);  // cannotBeDismissed
    place(&mut gs.players[0].grid, 3, CardId::LADYBUG, false);
    gs.market[0] = Some(CardInstance::new(CardId::GROUNDHOG, 200));
    gs.market[4] = Some(CardInstance::new(CardId::SLOTH, 201));

    // Illegal: cannot undo before any action.
    assert_eq!(gs.apply_action(&r, Action::UndoLast), Err(IllegalActionReason::CannotUndo));
    // Illegal: insufficient fame for slot 4 (price 15 > 10).
    assert_eq!(
        gs.apply_action(&r, Action::HireMarketSlot(4)),
        Err(IllegalActionReason::InsufficientFame)
    );
    // Illegal: cannot dismiss face-down card.
    assert_eq!(
        gs.apply_action(&r, Action::DismissGridCard { slot_idx: bga_slot_to_idx(1).unwrap(), depth: 0 }),
        Err(IllegalActionReason::CardFaceDown)
    );
    // Illegal: cannot dismiss cannotBeDismissed card (Opossum).
    assert_eq!(
        gs.apply_action(&r, Action::DismissGridCard { slot_idx: bga_slot_to_idx(2).unwrap(), depth: 0 }),
        Err(IllegalActionReason::CannotBeDismissed)
    );

    // Legal hire slot 0 (price 3) -> then UndoLast restores exact state!
    let before = gs;
    gs.apply_action(&r, Action::HireMarketSlot(0)).unwrap();
    assert_eq!(gs.players[0].spendable_fame, 10 - MARKET_PRICES[0]);
    assert!(gs.market[0].is_none());
    gs.apply_action(&r, Action::UndoLast).unwrap();
    assert_eq!(gs.players[0].spendable_fame, before.players[0].spendable_fame);
    assert_eq!(gs.market[0], before.market[0]);
    assert_eq!(gs.players[0].deck.len(), before.players[0].deck.len());

    // Illegal: manual dismiss when total owned cards < 4.
    gs.players[0].grid.stacks[bga_slot_to_idx(3).unwrap()].clear(); // now only 3 cards owned
    assert_eq!(
        gs.apply_action(&r, Action::DismissGridCard { slot_idx: bga_slot_to_idx(0).unwrap(), depth: 0 }),
        Err(IllegalActionReason::DeckTooSmallToDismiss)
    );
}

#[test]
fn split_rng_determinism_and_independence() {
    let r = reg();
    let d = deck_of(&[
        CardId::LADYBUG, CardId::MOSQUITO, CardId::MOSQUITO,
        CardId::GRASSHOPPER, CardId::SPIDER, CardId::FIREFLY,
        CardId::RAT, CardId::MOLE, CardId::GOLDFISH, CardId::HEN,
    ]);
    let dis = DismissedPile::new();

    let rng_a = SplitRng::new(111, 222);
    let rng_b = SplitRng::new(999, 222); // different market seed, same flip seed!

    let mut fa = rng_a.flip_rng_for_round(1);
    let mut fb = rng_b.flip_rng_for_round(1);
    let mut da = d;
    let mut db = d;
    let s1 = simulate_single_player_flip(&r, &mut da, &dis, &mut fa);
    let s2 = simulate_single_player_flip(&r, &mut db, &dis, &mut fb);
    assert_eq!(s1, s2);
    assert!(s1 >= 0);
}

#[test]
fn s2_groundhog_after_market_and_coyote_zebra_cannot_be_returned() {
    let r = reg();
    // Groundhog in slot 0 (even stacked) and slot 5 is dismissed after Market;
    // Groundhog in slot 1 or extra row -3 is NOT dismissed.
    let mut gs = GameState::new(&r, Season::Season2, 2, 1, 2);
    gs.players[0].grid.clear();
    place(&mut gs.players[0].grid, -3, CardId::GROUNDHOG, false); // extra row -> kept!
    place(&mut gs.players[0].grid, 0, CardId::MOSQUITO, false);
    place(&mut gs.players[0].grid, 0, CardId::GROUNDHOG, false);  // stacked in slot 0 -> dismissed!
    place(&mut gs.players[0].grid, 1, CardId::GROUNDHOG, false);  // middle upper -> kept!
    place(&mut gs.players[0].grid, 5, CardId::GROUNDHOG, false);  // slot 5 -> dismissed!
    gs.resolve_after_market(&r);
    assert_eq!(gs.players[0].dismissed.len(), 2);
    assert_eq!(gs.players[0].grid.stacks[bga_slot_to_idx(-3).unwrap()].len(), 1);
    assert_eq!(gs.players[0].grid.stacks[bga_slot_to_idx(1).unwrap()].len(), 1);
    assert_eq!(gs.players[0].grid.stacks[bga_slot_to_idx(0).unwrap()].len(), 1);
    assert!(gs.players[0].grid.stacks[bga_slot_to_idx(5).unwrap()].is_empty());

    // Coyote placed after Coyote (cannotBeReturned) stacks onto it instead of returning it!
    let mut d = deck_of(&[
        CardId::COYOTE,   // slot 0 (cannotBeReturned)
        CardId::COYOTE,   // cannot return slot 0 -> stacks on slot 0!
        CardId::ZEBRA,    // lowest rank face-up is Coyote (14, cannotBeReturned) -> stacks on slot 0!
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
    ]);
    let mut g = PlayerGrid::new();
    execute_player_flip(&r, &mut d, &mut g, &mut DismissedPile::new(), None);
    assert_eq!(g.stacks[bga_slot_to_idx(0).unwrap()].len(), 3);
    assert_eq!(g.stacks[bga_slot_to_idx(0).unwrap()].get(0).unwrap().card, CardId::COYOTE);
    assert_eq!(g.stacks[bga_slot_to_idx(0).unwrap()].get(1).unwrap().card, CardId::COYOTE);
    assert_eq!(g.stacks[bga_slot_to_idx(0).unwrap()].get(2).unwrap().card, CardId::ZEBRA);

    // Zebra placed as 1st card ignores its ability.
    let mut d_z1 = deck_of(&[
        CardId::ZEBRA, CardId::MOSQUITO, CardId::MOSQUITO,
        CardId::MOSQUITO, CardId::MOSQUITO, CardId::MOSQUITO,
    ]);
    let mut g_z1 = PlayerGrid::new();
    execute_player_flip(&r, &mut d_z1, &mut g_z1, &mut DismissedPile::new(), None);
    assert_eq!(g_z1.stacks[bga_slot_to_idx(0).unwrap()].get(0).unwrap().card, CardId::ZEBRA);
}

#[test]
fn s1_skunk_eagle_butterfly_dog_horse_snake_pig_invariants() {
    let mut r = reg();
    r.set_base_fame(CardId::HORSE, 2);
    r.set_base_fame(CardId::PIG, 0);

    // Skunk: strictly lowest fame player gets 0-cost dismiss (can dismiss itself) without losing 2 Market actions.
    // Tie = no Skunk effect.
    let mut gs = GameState::new(&r, Season::Season1, 2, 1, 2);
    gs.players[0].grid.clear();
    gs.players[1].grid.clear();
    place(&mut gs.players[0].grid, 0, CardId::SKUNK, false); // 0
    place(&mut gs.players[1].grid, 0, CardId::SNAIL, false); // 2
    gs.resolve_check_fame(&r);
    assert_eq!(gs.subphase, SubPhase::SkunkDismiss { seat: 0 });
    assert!(
        !gs.legal_actions(&r, false).contains(&Action::TargetGridCard(None)),
        "SkunkDismiss is mandatory when dismissible cards exist"
    );
    assert_eq!(
        gs.apply_action(&r, Action::TargetGridCard(None)),
        Err(IllegalActionReason::MandatoryActionCannotSkip)
    );
    // Dismiss Skunk itself!
    gs.apply_action(&r, Action::TargetGridCard(Some((bga_slot_to_idx(0).unwrap(), 0)))).unwrap();
    assert_eq!(gs.subphase, SubPhase::MarketAction);
    assert_eq!(gs.players[0].actions_remaining, 2); // still has 2 Market actions!

    // Skunk tie = no effect.
    let mut gs_tie = GameState::new(&r, Season::Season1, 2, 1, 2);
    gs_tie.players[0].grid.clear();
    gs_tie.players[1].grid.clear();
    place(&mut gs_tie.players[0].grid, 0, CardId::SKUNK, false); // 0
    place(&mut gs_tie.players[1].grid, 0, CardId::CATERPILLAR, false); // 0
    gs_tie.resolve_check_fame(&r);
    assert_eq!(gs_tie.subphase, SubPhase::MarketAction);

    // Eagle in slot 0 flips next card & suppresses its on_flip; Eagle in final slot 5 does not reveal another card.
    let mut d_eag = deck_of(&[
        CardId::EAGLE,    // slot 0 -> flips next
        CardId::MONKEY,   // slot 1 -> flipped face-down, does NOT move to extra row!
        CardId::BEE, CardId::BEE, CardId::BEE,
        CardId::EAGLE,    // slot 5 -> final slot, does not reveal Snail
        CardId::SNAIL,
    ]);
    let mut g_eag = PlayerGrid::new();
    execute_player_flip(&r, &mut d_eag, &mut g_eag, &mut DismissedPile::new(), None);
    assert!(g_eag.stacks[bga_slot_to_idx(1).unwrap()].get(0).unwrap().face_down);
    assert!(g_eag.stacks[bga_slot_to_idx(-2).unwrap()].is_empty());
    assert_eq!(d_eag.len(), 1);

    // Butterfly: may ONLY dismiss a face-up Caterpillar in own grid.
    let mut gs_b = GameState::new(&r, Season::Season1, 2, 1, 2);
    gs_b.phase = Phase::Market;
    gs_b.subphase = SubPhase::MarketAction;
    gs_b.active_player = 0;
    gs_b.players[0].spendable_fame = 10;
    gs_b.players[0].actions_remaining = 2;
    place(&mut gs_b.players[0].grid, 0, CardId::CATERPILLAR, true);  // face-down -> illegal
    place(&mut gs_b.players[0].grid, 1, CardId::BEE, false);         // not Caterpillar -> illegal
    place(&mut gs_b.players[0].grid, 2, CardId::CATERPILLAR, false); // legal!
    gs_b.market[0] = Some(CardInstance::new(CardId::BUTTERFLY, 300));
    gs_b.apply_action(&r, Action::HireMarketSlot(0)).unwrap();
    assert_eq!(gs_b.subphase, SubPhase::ButterflyDismiss { seat: 0 });
    assert_eq!(
        gs_b.apply_action(&r, Action::TargetGridCard(Some((bga_slot_to_idx(0).unwrap(), 0)))),
        Err(IllegalActionReason::InvalidTarget)
    );
    assert_eq!(
        gs_b.apply_action(&r, Action::TargetGridCard(Some((bga_slot_to_idx(1).unwrap(), 0)))),
        Err(IllegalActionReason::InvalidTarget)
    );
    gs_b.apply_action(&r, Action::TargetGridCard(Some((bga_slot_to_idx(2).unwrap(), 0)))).unwrap();
    assert_eq!(gs_b.subphase, SubPhase::MarketAction);

    // Dog: +5 if Dog in market or other grid, locked at Check Fame.
    let mut gs_d = GameState::new(&r, Season::Season1, 2, 1, 2);
    gs_d.players[0].grid.clear();
    gs_d.players[1].grid.clear();
    place(&mut gs_d.players[0].grid, 0, CardId::DOG, false);
    gs_d.market[0] = Some(CardInstance::new(CardId::DOG, 301));
    gs_d.resolve_check_fame(&r);
    assert_eq!(gs_d.players[0].fame, 5);
    assert_eq!(gs_d.players[0].spendable_fame, 5);

    // Horse: 5 sequential binary decisions discard chosen market slots and refill+resort.
    let mut gs_h = GameState::new(&r, Season::Season1, 2, 1, 2);
    gs_h.phase = Phase::Market;
    gs_h.subphase = SubPhase::MarketAction;
    gs_h.active_player = 0;
    gs_h.players[0].spendable_fame = 10;
    gs_h.players[0].actions_remaining = 2;
    gs_h.market[0] = Some(CardInstance::new(CardId::HORSE, 400));
    gs_h.apply_action(&r, Action::HireMarketSlot(0)).unwrap();
    assert_eq!(gs_h.subphase, SubPhase::HorseMarketCycle { seat: 0, market_slot: 0 });
    let discards_before = gs_h.market_discard_count;
    // Discard slots 1 and 3, keep 0(empty), 2, 4.
    for d in [false, true, false, true, false] {
        gs_h.apply_action(&r, Action::HorseDiscardSlot(d)).unwrap();
    }
    assert_eq!(gs_h.subphase, SubPhase::MarketAction);
    assert_eq!(gs_h.market_discard_count, discards_before + 2);

    // Pig: when hired, place in opponent's deck or back into Toon deck.
    let mut gs_p = GameState::new(&r, Season::Season1, 3, 1, 2);
    gs_p.phase = Phase::Market;
    gs_p.subphase = SubPhase::MarketAction;
    gs_p.active_player = 0;
    gs_p.players[0].spendable_fame = 10;
    gs_p.players[0].actions_remaining = 2;
    gs_p.market[0] = Some(CardInstance::new(CardId::PIG, 401));
    let p2_deck_before = gs_p.players[2].deck.len();
    gs_p.apply_action(&r, Action::HireMarketSlot(0)).unwrap();
    assert!(matches!(gs_p.subphase, SubPhase::PigPlacement { seat: 0, .. }));
    gs_p.apply_action(&r, Action::PigPlaceInDeck(Some(2))).unwrap();
    assert_eq!(gs_p.players[2].deck.len(), p2_deck_before + 1);
    assert_eq!(gs_p.subphase, SubPhase::MarketAction);

    // Snake: dismisses top of player deck (or places right if cannotBeDismissed) and stacks top of Toon deck (Peacock grants +1 action).
    let mut pdeck = deck_of(&[CardId::SNAKE, CardId::CAT, CardId::BEE, CardId::BEE, CardId::BEE, CardId::BEE]);
    let mut tdeck = ToonDeck::new();
    tdeck.push(CardInstance::new(CardId::PEACOCK, 402));
    let mut sg = PlayerGrid::new();
    let mut sdis = DismissedPile::new();
    let out = execute_player_flip(&r, &mut pdeck, &mut sg, &mut sdis, Some(&mut tdeck));
    assert!(sdis.is_empty()); // Cat cannot be dismissed -> placed to the right (slot 1)!
    assert_eq!(sg.stacks[bga_slot_to_idx(1).unwrap()].get(0).unwrap().card, CardId::CAT);
    assert_eq!(sg.stacks[bga_slot_to_idx(0).unwrap()].len(), 2); // Snake + Peacock stacked!
    assert_eq!(out.bonus_actions_from_snake_peacock, 1);
}

#[test]
fn final_flip_solver_dedup_critics_choice_peacock_raccoon_and_joint_path() {
    use crate::solver::{enumerate_market_turn_candidates, solve_final_flip};

    let r = reg();
    // 1. Deduplication & Critic's Choice effect on identical decks.
    let mut gs = GameState::new(&r, Season::Season2, 2, 7, 11);
    gs.final_flip_triggered = true;
    gs.phase = Phase::Market;
    gs.subphase = SubPhase::MarketAction;
    gs.active_player = 0;
    gs.players[0].deck = deck_of(&[
        CardId::LADYBUG, CardId::GRASSHOPPER, CardId::SPIDER,
        CardId::GOLDFISH, CardId::MOLE, CardId::HEN,
    ]);
    gs.players[1].deck = deck_of(&[
        CardId::LADYBUG, CardId::GRASSHOPPER, CardId::SPIDER,
        CardId::GOLDFISH, CardId::MOLE, CardId::HEN,
    ]);
    gs.players[0].grid.clear();
    gs.players[1].grid.clear();
    gs.players[0].spendable_fame = 20;
    gs.players[0].actions_remaining = 2;
    gs.players[0].total_actions = 2;
    gs.market = [
        Some(CardInstance::new(CardId::SALAMANDER, 200)),
        Some(CardInstance::new(CardId::GOLDFISH, 201)),
        None,
        None,
        None,
        None,
        None,
    ];

    // Hiring slot 0 then 1 vs slot 1 then 0 should deduplicate to a single candidate!
    let (cands, explored) = enumerate_market_turn_candidates(&gs, &r, 256);
    assert!(cands.len() < explored || cands.len() == 4); // Pass, Hire0, Hire1, Hire0+Hire1
    assert_eq!(cands.len(), 4);

    // Critic's Choice (+3) strictly increases win probability for seat 0 vs identical opponent.
    gs.critics_choice = None;
    let sol_no_cc = solve_final_flip(&gs, &r, 1_000, 99);
    gs.critics_choice = Some(0);
    let sol_with_cc = solve_final_flip(&gs, &r, 1_000, 99);
    assert!(sol_with_cc.candidates[0].win_prob > sol_no_cc.candidates[0].win_prob);

    // Verify descending sort by (win_prob, expected_margin).
    for w in sol_with_cc.candidates.windows(2) {
        assert!(
            w[0].win_prob > w[1].win_prob
                || (w[0].win_prob == w[1].win_prob && w[0].expected_margin >= w[1].expected_margin)
        );
    }

    // 2. Peacock (+1 bonus action) + Raccoon (free hire from dismissed) enumeration.
    let mut gs_pr = GameState::new(&r, Season::Combined, 2, 13, 17);
    gs_pr.final_flip_triggered = true;
    gs_pr.phase = Phase::Market;
    gs_pr.subphase = SubPhase::MarketAction;
    gs_pr.active_player = 0;
    gs_pr.players[0].grid.clear();
    gs_pr.players[1].grid.clear();
    gs_pr.players[0].spendable_fame = 30;
    gs_pr.players[0].actions_remaining = 1;
    gs_pr.players[0].total_actions = 1;
    gs_pr.players[1].dismissed.push(CardInstance::new(CardId::SHARK, 300));
    gs_pr.market = [
        Some(CardInstance::new(CardId::PEACOCK, 301)),
        Some(CardInstance::new(CardId::RACCOON, 302)),
        None,
        None,
        None,
        None,
        None,
    ];
    let (pr_cands, _) = enumerate_market_turn_candidates(&gs_pr, &r, 256);
    // Must find the Peacock -> Raccoon -> RaccoonChoose(Some((1, 0))) -> Pass combo!
    let found_combo = pr_cands.iter().any(|c| {
        c.actions.contains(&Action::HireMarketSlot(0))
            && c.actions.contains(&Action::HireMarketSlot(1))
            && c.actions.contains(&Action::RaccoonChoose(Some((1, 0))))
    });
    assert!(found_combo, "Peacock + Raccoon multi-action combo not enumerated");

    // 3. Joint rollout path with cross-player Fox/Hen and Pig placement.
    let mut gs_joint = GameState::new(&r, Season::Combined, 2, 19, 23);
    gs_joint.final_flip_triggered = true;
    gs_joint.phase = Phase::Market;
    gs_joint.subphase = SubPhase::MarketAction;
    gs_joint.active_player = 0;
    gs_joint.players[0].deck = deck_of(&[
        CardId::FOX, CardId::HEN, CardId::LADYBUG, CardId::SPIDER, CardId::GOLDFISH, CardId::SHARK,
    ]);
    gs_joint.players[1].deck = deck_of(&[
        CardId::FOX, CardId::LADYBUG, CardId::SPIDER, CardId::GOLDFISH, CardId::MOLE, CardId::RAT,
    ]);
    gs_joint.players[0].grid.clear();
    gs_joint.players[1].grid.clear();
    gs_joint.players[0].spendable_fame = 10;
    gs_joint.players[0].actions_remaining = 1;
    gs_joint.players[0].total_actions = 1;
    gs_joint.market = [
        Some(CardInstance::new(CardId::PIG, 400)),
        None,
        None,
        None,
        None,
        None,
        None,
    ];
    let sol_joint = solve_final_flip(&gs_joint, &r, 500, 123);
    assert!(sol_joint.unique_candidates >= 4); // Pass + Pig->{0, 1, None}
    // Placing Pig in opponent's deck (seat 1) should beat placing Pig in own deck (seat 0).
    let wp_opp = sol_joint
        .candidates
        .iter()
        .find(|c| c.actions.contains(&Action::PigPlaceInDeck(Some(1))))
        .unwrap()
        .win_prob;
    let wp_self = sol_joint
        .candidates
        .iter()
        .find(|c| c.actions.contains(&Action::PigPlaceInDeck(Some(0))))
        .unwrap()
        .win_prob;
    assert!(wp_opp >= wp_self);
}

#[test]
fn crn_tournament_determinism_and_stats_contracts() {
    use crate::bot::{Bot, McEvBot, McEvBotConfig, RandomBot};
    use crate::eval::{elo_delta, run_crn_tournament, wilson_ci_95, CrnTournamentConfig};

    let (lo, hi) = wilson_ci_95(95, 100);
    assert!(lo > 0.88 && lo < 0.95 && hi > 0.95 && hi < 0.99);
    assert!((elo_delta(0.5, 2)).abs() < 1e-6);
    assert!((elo_delta(0.25, 4)).abs() < 1e-6);

    let r = reg();
    let cfg = CrnTournamentConfig {
        num_players: 2,
        season: Season::Season2,
        verified_only: false,
        num_seeds: 4,
        base_seed: 2026,
    };
    let bot_cfg = McEvBotConfig {
        midgame_rollouts: 16,
        final_flip_rollouts: 64,
        max_candidates: 64,
    };

    let run1 = run_crn_tournament(
        cfg,
        &r,
        || Box::new(McEvBot::with_config(bot_cfg)) as Box<dyn Bot>,
        || Box::new(RandomBot::new()) as Box<dyn Bot>,
    );
    let run2 = run_crn_tournament(
        cfg,
        &r,
        || Box::new(McEvBot::with_config(bot_cfg)) as Box<dyn Bot>,
        || Box::new(RandomBot::new()) as Box<dyn Bot>,
    );
    assert_eq!(run1, run2);
    assert_eq!(run1.total_games, 8);
}

#[test]
fn regression_4p_market_depletion_stalemate_and_stack_overflow_conservation() {
    use crate::eval::run_fuzz_suite;
    use crate::grid::MAX_STACK;

    let r = reg();

    // Regression 1: 4P structural stalemate (toon_deck=0, market_count=1 at price 15,
    // all 4 players have 3 cards (<4 manual dismiss floor) and max fame < 15) must terminate cleanly.
    let mut gs = GameState::new(&r, Season::Season2, 4, 1, 2);
    gs.toon_deck.clear();
    gs.market = [None, None, None, None, Some(CardInstance::new(CardId::SLOTH, 999)), None, None];
    for s in 0..4 {
        gs.players[s].deck = deck_of(&[CardId::MOSQUITO, CardId::MOSQUITO, CardId::LADYBUG]);
        gs.players[s].grid.clear();
        gs.players[s].dismissed.clear();
    }
    let expected_cards = gs.total_card_count();
    let mut steps = 0usize;
    loop {
        gs.advance_until_decision(&r);
        assert_eq!(gs.total_card_count(), expected_cards);
        if gs.phase == Phase::GameOver {
            break;
        }
        let legal = gs.legal_actions(&r, false);
        assert_eq!(legal, vec![Action::PassMarketTurn]);
        gs.apply_action(&r, Action::PassMarketTurn).unwrap();
        steps += 1;
        assert!(steps < 100, "Stalemate did not terminate cleanly");
    }
    assert!(gs.winner.is_some());

    // Regression 2: Stack overflow (> MAX_STACK) never drops cards.
    let mut overflow_cards = vec![CardId::LADYBUG];
    for _ in 0..(MAX_STACK + 4) {
        overflow_cards.push(CardId::RAT);
    }
    let mut d = deck_of(&overflow_cards);
    let initial_len = d.len();
    let mut g = PlayerGrid::new();
    let mut dis = DismissedPile::new();
    execute_player_flip(&r, &mut d, &mut g, &mut dis, None);
    assert_eq!(d.len() + g.total_cards() + dis.len(), initial_len);

    // Fuzz smoke suite across 2P/3P/4P (Season 2 + verified Season 1).
    let fuzz = run_fuzz_suite(&r, 300, 1337).expect("Fuzz smoke test failed");
    assert_eq!(fuzz.games_completed, 300);
    assert!(fuzz.total_steps > 5_000);
}

#[test]
fn pre_rl_audit_after_flip_runs_after_check_fame_and_skipped_in_final_flip() {
    let r = reg();

    // 1. Standard round: Mongoose dismisses Crow during Flip, with Hippopotamus + 2 cards left in deck.
    // CheckFame MUST run before AfterFlip CrowHire so Hippopotamus scores the exact pre-hire deck size.
    let mut gs = GameState::new(&r, Season::Season2, 2, 11, 22);
    gs.players[0].grid.clear();
    gs.players[0].deck = deck_of(&[CardId::MOSQUITO, CardId::MOSQUITO]); // 2 remaining cards -> Hippo = +4
    place(&mut gs.players[0].grid, 0, CardId::HIPPOPOTAMUS, false); // base 0 + 2*2 = 4
    gs.players[1].grid.clear();
    place(&mut gs.players[1].grid, 0, CardId::LADYBUG, false); // base 1
    gs.push_pending_after_flip(0, PendingAfterFlip::CrowHire);
    gs.phase = Phase::CheckFame;
    gs.subphase = SubPhase::None;

    gs.resolve_check_fame(&r);
    // Hippopotamus scored 4 (0 base + 2*2), BEFORE CrowHire could add a 3rd card (which would be 6)!
    assert_eq!(gs.players[0].fame, 4);
    assert_eq!(gs.phase, Phase::AfterFlip);
    assert_eq!(gs.active_player, 0);
    assert_eq!(
        gs.subphase,
        SubPhase::CrowHire {
            seat: 0,
            during_after_flip: true
        }
    );

    // 2. Final Flip: pending_after_flip_crows must be suppressed; no AfterFlip prompt before GameOver.
    let mut gf = GameState::new(&r, Season::Season2, 2, 33, 44);
    gf.is_final_flip = true;
    gf.phase = Phase::FinalFlip;
    gf.players[0].deck = deck_of(&[
        CardId::MONGOOSE,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::CROW,
    ]);
    gf.players[1].deck = deck_of(&[
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
    ]);
    gf.run_flip_phase(&r);
    assert_eq!(gf.phase, Phase::CheckFame);
    assert_eq!(gf.pending_after_flip_len, [0; crate::state::MAX_PLAYERS]);
    gf.advance_until_decision(&r);
    assert_eq!(gf.phase, Phase::GameOver);
}

#[test]
fn pre_rl_audit_crow_raccoon_on_hire_and_skunk_on_dismiss_chaining() {
    let mut r = reg();
    r.set_base_fame(CardId::PIG, 0);

    // 1. AfterFlip CrowHire hiring Peacock grants bonus Fame + bonus action for upcoming Market turn.
    let mut gs = GameState::new(&r, Season::Season2, 2, 10, 20);
    gs.players[0].grid.clear();
    place(&mut gs.players[0].grid, 0, CardId::LADYBUG, false);
    gs.players[1].grid.clear();
    place(&mut gs.players[1].grid, 0, CardId::LADYBUG, false);
    gs.market[0] = Some(CardInstance::new(CardId::PEACOCK, 700));
    gs.push_pending_after_flip(0, PendingAfterFlip::CrowHire);
    gs.phase = Phase::CheckFame;
    gs.resolve_check_fame(&r);
    assert_eq!(gs.phase, Phase::AfterFlip);
    gs.apply_action(&r, Action::CrowChoose(Some(0))).unwrap();
    assert_eq!(gs.phase, Phase::Market);
    assert_eq!(gs.subphase, SubPhase::MarketAction);
    assert_eq!(gs.players[0].total_actions, 3);
    assert_eq!(gs.players[0].actions_remaining, 3);

    // 2. Market RaccoonHire hiring Panther chains into PantherDismiss.
    let mut gr = GameState::new(&r, Season::Season2, 2, 12, 24);
    gr.phase = Phase::Market;
    gr.subphase = SubPhase::RaccoonHire { seat: 0 };
    gr.active_player = 0;
    gr.players[0].grid.clear();
    place(&mut gr.players[0].grid, 0, CardId::MOSQUITO, false);
    gr.players[1].dismissed.push(CardInstance::new(CardId::PANTHER, 701));
    gr.apply_action(&r, Action::RaccoonChoose(Some((1, 0)))).unwrap();
    assert_eq!(gr.subphase, SubPhase::PantherDismiss { seat: 0 });
    gr.apply_action(&r, Action::TargetGridCard(Some((bga_slot_to_idx(0).unwrap(), 0))))
        .unwrap();
    assert_eq!(gr.subphase, SubPhase::MarketAction);

    // 3. AfterFlip SkunkDismiss dismissing Pig triggers PigPlacement, then enters Market.
    let mut gk = GameState::new(&r, Season::Season1, 2, 14, 28);
    gk.players[0].grid.clear();
    gk.players[1].grid.clear();
    place(&mut gk.players[0].grid, 0, CardId::SKUNK, false); // 0
    place(&mut gk.players[0].grid, 1, CardId::PIG, false);   // 0
    place(&mut gk.players[1].grid, 0, CardId::SNAIL, false); // 2
    gk.resolve_check_fame(&r);
    assert_eq!(gk.phase, Phase::AfterFlip);
    assert_eq!(gk.subphase, SubPhase::SkunkDismiss { seat: 0 });
    gk.apply_action(&r, Action::TargetGridCard(Some((bga_slot_to_idx(1).unwrap(), 0))))
        .unwrap();
    assert!(matches!(gk.subphase, SubPhase::PigPlacement { seat: 0, .. }));
    gk.apply_action(&r, Action::PigPlaceInDeck(Some(1))).unwrap();
    assert_eq!(gk.phase, Phase::Market);
    assert_eq!(gk.subphase, SubPhase::MarketAction);
    assert!((0..gk.players[1].deck.len()).any(|i| gk.players[1].deck.get(i).unwrap().card == CardId::PIG));
}

#[test]
fn pre_rl_audit_solver_bfs_preserves_pass_and_slot4_under_tight_cap() {
    let mut r = reg();
    r.set_base_fame(CardId::HORSE, 2);
    let mut gs = GameState::new(&r, Season::Season1, 2, 5, 6);
    gs.phase = Phase::Market;
    gs.subphase = SubPhase::MarketAction;
    gs.active_player = 0;
    gs.players[0].spendable_fame = 20;
    gs.players[0].actions_remaining = 2;
    gs.players[0].total_actions = 2;
    gs.players[0].grid.clear();
    place(&mut gs.players[0].grid, 0, CardId::BEE, false);
    gs.market[0] = Some(CardInstance::new(CardId::HORSE, 800));
    gs.market[1] = Some(CardInstance::new(CardId::BEE, 801));
    gs.market[2] = Some(CardInstance::new(CardId::SNAIL, 802));
    gs.market[3] = Some(CardInstance::new(CardId::DOG, 803));
    gs.market[4] = Some(CardInstance::new(CardId::EAGLE, 804));

    let (cands, _) = crate::solver::enumerate_market_turn_candidates(&gs, &r, 16);
    assert!(
        cands.iter().any(|c| c.actions == vec![Action::PassMarketTurn]),
        "BFS must not drop PassMarketTurn under tight cap"
    );
    assert!(
        cands
            .iter()
            .any(|c| c.actions == vec![Action::HireMarketSlot(4), Action::PassMarketTurn]),
        "BFS must not drop HireMarketSlot(4) inside slot 0 Horse subtree"
    );
}

#[test]
fn pre_rl_audit_solver_shuffles_toon_deck_no_hidden_order_leak() {
    let r = reg();
    let deck = deck_of(&[
        CardId::MONGOOSE,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
    ]);
    let dismissed = DismissedPile::new();
    let market = [None; crate::state::MAX_MARKET_SLOTS];

    let mut toon_a = ToonDeck::new();
    let mut toon_b = ToonDeck::new();
    for i in 0..5u16 {
        toon_a.push(CardInstance::new(CardId::MOSQUITO, 900 + i));
        toon_b.push(CardInstance::new(CardId::SHARK, 910 + i));
    }
    for i in 0..5u16 {
        toon_a.push(CardInstance::new(CardId::SHARK, 920 + i));
        toon_b.push(CardInstance::new(CardId::MOSQUITO, 930 + i));
    }

    let stats_a = crate::solver::evaluate_deck_flip_ev(&r, &deck, &dismissed, &market, Some(&toon_a), 2000, 42);
    let stats_b = crate::solver::evaluate_deck_flip_ev(&r, &deck, &dismissed, &market, Some(&toon_b), 2000, 42);
    assert!(
        (stats_a.mean_fame - stats_b.mean_fame).abs() < 0.5,
        "ToonDeck order leaked into EV: a={} b={}",
        stats_a.mean_fame,
        stats_b.mean_fame
    );
}

#[test]
fn pre_rl_audit_coyote_returns_face_down_cannot_be_returned_card() {
    let r = reg();
    // Eagle at slot 0 flips Zebra face-down at slot 1; Coyote at slot 2 returns face-down Zebra
    // because Zebra's cannot_be_returned tag is inactive while face-down.
    let mut d = deck_of(&[
        CardId::EAGLE,
        CardId::ZEBRA,
        CardId::COYOTE,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
    ]);
    let mut g = PlayerGrid::new();
    execute_player_flip(&r, &mut d, &mut g, &mut DismissedPile::new(), None);
    let slot1 = &g.stacks[bga_slot_to_idx(1).unwrap()];
    assert_eq!(slot1.len(), 1);
    assert_eq!(slot1.get(0).unwrap().card, CardId::COYOTE);
    assert!((0..d.len()).any(|i| d.get(i).unwrap().card == CardId::ZEBRA));
}

#[test]
fn pre_rl_audit_pass2_mc_ev_bot_no_hidden_toon_deck_order_leak() {
    use crate::bot::{Bot, McEvBot, McEvBotConfig};
    use crate::rng::Xoshiro256PlusPlus;
    let mut r = reg();
    r.set_base_fame(CardId::HORSE, 2);
    let mut base = GameState::new(&r, Season::Season1, 2, 101, 202);
    base.phase = Phase::Market;
    base.subphase = SubPhase::MarketAction;
    base.active_player = 0;
    base.players[0].spendable_fame = 10;
    base.players[0].actions_remaining = 2;
    base.players[0].total_actions = 2;
    base.players[0].grid.clear();
    place(&mut base.players[0].grid, 0, CardId::BEE, false);
    base.market[0] = Some(CardInstance::new(CardId::HORSE, 950));
    base.market[1] = Some(CardInstance::new(CardId::BEE, 951));
    base.market[2] = Some(CardInstance::new(CardId::SNAIL, 952));
    base.market[3] = Some(CardInstance::new(CardId::DOG, 953));
    base.market[4] = Some(CardInstance::new(CardId::EAGLE, 954));

    let mut s_a = base;
    let mut s_b = base;
    s_a.toon_deck.clear();
    s_b.toon_deck.clear();
    for i in 0..5u16 {
        s_a.toon_deck.push(CardInstance::new(CardId::CATERPILLAR, 960 + i));
        s_b.toon_deck.push(CardInstance::new(CardId::ELEPHANT, 970 + i));
    }
    for i in 0..5u16 {
        s_a.toon_deck.push(CardInstance::new(CardId::ELEPHANT, 970 + i));
        s_b.toon_deck.push(CardInstance::new(CardId::CATERPILLAR, 960 + i));
    }

    let mut bot_a = McEvBot::with_config(McEvBotConfig {
        midgame_rollouts: 32,
        final_flip_rollouts: 64,
        max_candidates: 64,
    });
    let mut bot_b = bot_a.clone();
    let mut rng_a = Xoshiro256PlusPlus::seed_from_u64(777);
    let mut rng_b = Xoshiro256PlusPlus::seed_from_u64(777);

    let act_a = bot_a.choose_action(&s_a, &r, &mut rng_a);
    let act_b = bot_b.choose_action(&s_b, &r, &mut rng_b);
    assert_eq!(
        act_a, act_b,
        "McEvBot must be invariant to hidden toon_deck permutation"
    );
}

#[test]
fn pre_rl_audit_pass2_crn_mirror_match_exact_zero_variance() {
    use crate::bot::RandomBot;
    use crate::eval::{run_crn_tournament, CrnTournamentConfig};
    let r = reg();
    for num_players in [2u8, 3u8, 4u8] {
        let num_seeds = 25u64;
        let res = run_crn_tournament(
            CrnTournamentConfig {
                num_players,
                season: Season::Season2,
                verified_only: false,
                num_seeds,
                base_seed: 98765,
            },
            &r,
            || Box::new(RandomBot::new()),
            || Box::new(RandomBot::new()),
        );
        assert_eq!(
            res.hero_wins, num_seeds,
            "{num_players}P CRN mirror match must give hero exactly 1 win per seed"
        );
        assert!(
            res.elo_delta.abs() < 1e-9,
            "{num_players}P CRN mirror match Elo delta must be 0.0, got {}",
            res.elo_delta
        );
    }
}

#[test]
fn pre_rl_audit_pass2_rabbit_stack_overflow_preserves_card_and_same_slot_noop() {
    use crate::grid::MAX_STACK;
    let r = reg();
    // Fill slot 0 with a Rabbit + (MAX_STACK - 1) Rats, then flip another Rabbit into slot 1.
    // Rabbit must NOT be dropped when target_slot is already at MAX_STACK.
    let mut cards = vec![CardId::RABBIT];
    for _ in 0..(MAX_STACK - 1) {
        cards.push(CardId::RAT);
    }
    cards.push(CardId::RABBIT);
    let mut d = deck_of(&cards);
    let initial_len = d.len();
    let mut g = PlayerGrid::new();
    let mut dis = DismissedPile::new();
    execute_player_flip(&r, &mut d, &mut g, &mut dis, None);
    assert_eq!(
        d.len() + g.total_cards() + dis.len(),
        initial_len,
        "Rabbit must conserve card count when target stack is full"
    );
    assert_eq!(g.stacks[bga_slot_to_idx(0).unwrap()].len(), MAX_STACK);
    assert_eq!(g.stacks[bga_slot_to_idx(1).unwrap()].len(), 1);
    assert_eq!(
        g.stacks[bga_slot_to_idx(1).unwrap()].get(0).unwrap().card,
        CardId::RABBIT
    );
}

#[test]
fn pre_rl_audit_pass2_alligator_skips_face_down_card() {
    let r = reg();
    let mut gs = GameState::new(&r, Season::Season1, 2, 55, 66);
    gs.players[0].grid.clear();
    gs.players[1].grid.clear();
    // Slot 0: Alligator (face-up). Slot 1: face-down Caterpillar on top of face-up Bee? No, first test
    // sole face-down Caterpillar -> must NOT be dismissed.
    place(&mut gs.players[0].grid, 0, CardId::ALLIGATOR, false);
    place(&mut gs.players[0].grid, 1, CardId::CATERPILLAR, true);
    gs.resolve_after_market(&r);
    assert_eq!(
        gs.players[0].grid.stacks[bga_slot_to_idx(1).unwrap()].len(),
        1,
        "Alligator must not dismiss a face-down card"
    );
    assert_eq!(gs.players[0].dismissed.len(), 0);

    // If slot 1 has a face-up Bee under a face-down Caterpillar, Alligator dismisses the face-up Bee.
    let mut gs2 = GameState::new(&r, Season::Season1, 2, 55, 66);
    gs2.players[0].grid.clear();
    gs2.players[1].grid.clear();
    place(&mut gs2.players[0].grid, 0, CardId::ALLIGATOR, false);
    place(&mut gs2.players[0].grid, 1, CardId::BEE, false);
    place(&mut gs2.players[0].grid, 1, CardId::CATERPILLAR, true);
    gs2.resolve_after_market(&r);
    let slot1 = &gs2.players[0].grid.stacks[bga_slot_to_idx(1).unwrap()];
    assert_eq!(slot1.len(), 1);
    assert_eq!(slot1.get(0).unwrap().card, CardId::CATERPILLAR);
    assert!(slot1.get(0).unwrap().face_down);
    assert_eq!(gs2.players[0].dismissed.len(), 1);
    assert_eq!(gs2.players[0].dismissed.as_slice()[0].card, CardId::BEE);
}

#[test]
fn pre_rl_audit_pass3_hidden_deck_order_invariance_bot_and_solver() {
    use crate::bot::{Bot, McEvBot, McEvBotConfig};
    use crate::rng::{SplitRng, Xoshiro256PlusPlus};
    use crate::solver::solve_final_flip;

    let r = reg();
    let mut base = GameState::new(&r, Season::Combined, 2, 12345, 67890);
    base.phase = Phase::Market;
    base.subphase = SubPhase::MarketAction;
    base.active_player = 0;
    base.players[0].spendable_fame = 15;
    base.players[0].actions_remaining = 2;
    base.players[0].total_actions = 2;
    base.players[0].grid.clear();
    base.players[1].grid.clear();
    place(&mut base.players[0].grid, 0, CardId::CROW, false);
    place(&mut base.players[0].grid, 1, CardId::MONGOOSE, false);
    place(&mut base.players[0].grid, 2, CardId::FOX, false);
    place(&mut base.players[1].grid, 0, CardId::SNAKE, false);
    place(&mut base.players[1].grid, 1, CardId::HEN, false);

    base.players[0].deck = deck_of(&[
        CardId::MOSQUITO,
        CardId::GRASSHOPPER,
        CardId::SPIDER,
        CardId::FIREFLY,
        CardId::GOLDFISH,
        CardId::MONGOOSE,
    ]);
    base.players[1].deck = deck_of(&[
        CardId::LADYBUG,
        CardId::MOSQUITO,
        CardId::RAT,
        CardId::HEN,
        CardId::SNAKE,
        CardId::CAPYBARA,
    ]);
    base.market = [
        Some(CardInstance::new(CardId::RAT, 900)),
        Some(CardInstance::new(CardId::HORSE, 901)),
        Some(CardInstance::new(CardId::PANTHER, 902)),
        Some(CardInstance::new(CardId::GORILLA, 903)),
        Some(CardInstance::new(CardId::SLOTH, 904)),
        None,
        None,
    ];

    // Build a permuted clone: reverse/shuffle toon_deck, permute both players' decks
    // AND rotate ring-buffer head, plus perturb live SplitRng.
    let mut perm = base;
    let mut shuf_rng = Xoshiro256PlusPlus::seed_from_u64(0xDEAD_BEEF_1337);
    perm.toon_deck.shuffle(&mut shuf_rng);
    // Rotate head on player 0 and player 1 decks before shuffling.
    for seat in 0..2 {
        for _ in 0..3 {
            if let Some(c) = perm.players[seat].deck.pop_top() {
                perm.players[seat].deck.push_bottom(c);
            }
        }
        perm.players[seat].deck.shuffle(&mut shuf_rng);
    }
    perm.rng = SplitRng::new(999_999, 888_888);

    // 1. Midgame McEvBot::choose_action invariance
    let cfg = McEvBotConfig {
        midgame_rollouts: 32,
        final_flip_rollouts: 128,
        max_candidates: 64,
    };
    let mut bot_a = McEvBot::with_config(cfg);
    let mut bot_b = McEvBot::with_config(cfg);
    let mut rng_a = Xoshiro256PlusPlus::seed_from_u64(4242);
    let mut rng_b = Xoshiro256PlusPlus::seed_from_u64(4242);
    let act_a = bot_a.choose_action(&base, &r, &mut rng_a);
    let act_b = bot_b.choose_action(&perm, &r, &mut rng_b);
    assert_eq!(
        act_a, act_b,
        "Midgame McEvBot must be invariant to hidden toon_deck + players[s].deck permutations"
    );

    // 2. Direct solve_final_flip invariance (including Horse/Crow refills + Mongoose/Snake rollouts)
    let mut base_ff = base;
    let mut perm_ff = perm;
    base_ff.final_flip_triggered = true;
    perm_ff.final_flip_triggered = true;

    let sol_a = solve_final_flip(&base_ff, &r, 128, 7777);
    let sol_b = solve_final_flip(&perm_ff, &r, 128, 7777);
    assert!(!sol_a.candidates.is_empty());
    assert_eq!(sol_a.candidates.len(), sol_b.candidates.len());
    for (ca, cb) in sol_a.candidates.iter().zip(sol_b.candidates.iter()) {
        assert_eq!(ca.actions, cb.actions);
        assert_eq!(ca.win_prob.to_bits(), cb.win_prob.to_bits());
        assert_eq!(ca.expected_fame.to_bits(), cb.expected_fame.to_bits());
        assert_eq!(ca.expected_margin.to_bits(), cb.expected_margin.to_bits());
    }

    // 3. Final-flip McEvBot::choose_action invariance
    let mut bot_fa = McEvBot::with_config(cfg);
    let mut bot_fb = McEvBot::with_config(cfg);
    let mut rng_fa = Xoshiro256PlusPlus::seed_from_u64(8888);
    let mut rng_fb = Xoshiro256PlusPlus::seed_from_u64(8888);
    assert_eq!(
        bot_fa.choose_action(&base_ff, &r, &mut rng_fa),
        bot_fb.choose_action(&perm_ff, &r, &mut rng_fb),
        "Final-flip McEvBot must be invariant to hidden toon_deck + players[s].deck permutations"
    );
}

#[test]
fn pre_rl_audit_pass3_flip_toggles_face_down_card_back_face_up() {
    let r = reg();

    // Case 1: Swordfish flips Snail face-down, then Starfish flips Snail back face-up & stacks on it.
    let mut d = deck_of(&[
        CardId::SWORDFISH, // slot 0: flips next (Snail) face-down
        CardId::SNAIL,     // slot 1: enters face-down
        CardId::STARFISH,  // flips prev (Snail) back face-up and stacks on slot 1
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
    ]);
    let mut g = PlayerGrid::new();
    let mut dis = DismissedPile::new();
    execute_player_flip(&r, &mut d, &mut g, &mut dis, None);
    let slot1 = &g.stacks[bga_slot_to_idx(1).unwrap()];
    assert_eq!(slot1.len(), 2);
    assert_eq!(slot1.get(0).unwrap().card, CardId::SNAIL);
    assert!(
        !slot1.get(0).unwrap().face_down,
        "Starfish flipping a face-down Snail must turn it face-up again (FlipToons.pdf p.14)"
    );
    assert_eq!(slot1.get(1).unwrap().card, CardId::STARFISH);
    // Fame: Swordfish(8) + Snail(2) + Starfish(4) + 4*Mosquito(0) = 14
    let ctx = ScoreContext {
        market: &ScoreContext::EMPTY_MARKET,
        other_grids: &[],
        own_deck_remaining: d.len(),
        own_dismissed: &dis,
    };
    assert_eq!(score_player_grid(&r, &g, &ctx), 14);

    // Case 2: Eagle flips Bee face-down, then Elephant flips Bee back face-up.
    let mut d2 = deck_of(&[
        CardId::EAGLE,    // slot 0 (base 4), flips next
        CardId::BEE,      // slot 1 (base 1), enters face-down
        CardId::ELEPHANT, // slot 2 (base 7), flips prev (Bee) back face-up
        CardId::CATERPILLAR,
        CardId::CATERPILLAR,
        CardId::CATERPILLAR,
    ]);
    let mut g2 = PlayerGrid::new();
    let mut dis2 = DismissedPile::new();
    execute_player_flip(&r, &mut d2, &mut g2, &mut dis2, None);
    let bee = g2.stacks[bga_slot_to_idx(1).unwrap()].get(0).unwrap();
    assert_eq!(bee.card, CardId::BEE);
    assert!(
        !bee.face_down,
        "Elephant flipping a face-down Bee must turn it face-up again"
    );
    let ctx2 = ScoreContext {
        market: &ScoreContext::EMPTY_MARKET,
        other_grids: &[],
        own_deck_remaining: d2.len(),
        own_dismissed: &dis2,
    };
    assert_eq!(score_player_grid(&r, &g2, &ctx2), 4 + 1 + 7);
}

#[test]
fn pre_rl_audit_pass3_boundary_empty_zones_deck_floor_peacock_and_undo() {
    use crate::deck::{DISMISSED_CAP, PLAYER_DECK_CAP};
    let r = reg();

    // 1. Empty toon_deck on Mongoose & Snake: no panic, card count conserved.
    let mut empty_toon = ToonDeck::new();
    let mut d_m = deck_of(&[CardId::MONGOOSE, CardId::MOSQUITO, CardId::LADYBUG]);
    let mut g_m = PlayerGrid::new();
    let mut dis_m = DismissedPile::new();
    execute_player_flip(&r, &mut d_m, &mut g_m, &mut dis_m, Some(&mut empty_toon));
    assert_eq!(d_m.len() + g_m.total_cards() + dis_m.len(), 3);
    assert_eq!(dis_m.len(), 1); // bottom card dismissed, no toon drawn

    let mut d_s = deck_of(&[CardId::SNAKE, CardId::BEE, CardId::SNAIL]);
    let mut g_s = PlayerGrid::new();
    let mut dis_s = DismissedPile::new();
    execute_player_flip(&r, &mut d_s, &mut g_s, &mut dis_s, Some(&mut empty_toon));
    assert_eq!(d_s.len() + g_s.total_cards() + dis_s.len(), 3);
    assert_eq!(dis_s.len(), 1);

    // 2. Capacity guard: Mongoose with full DISMISSED_CAP / PLAYER_DECK_CAP preserves cards.
    let mut full_dis = DismissedPile::new();
    for i in 0..DISMISSED_CAP {
        full_dis.push(CardInstance::new(CardId::MOSQUITO, (i + 1) as u16));
    }
    let mut full_deck = DeckBuf::new();
    full_deck.push_bottom(CardInstance::new(CardId::MONGOOSE, 500));
    for i in 1..PLAYER_DECK_CAP {
        full_deck.push_bottom(CardInstance::new(CardId::MOSQUITO, (500 + i) as u16));
    }
    let mut toon1 = ToonDeck::new();
    toon1.push(CardInstance::new(CardId::SLOTH, 999));
    let mut g_cap = PlayerGrid::new();
    let before_total = full_deck.len() + full_dis.len() + toon1.len();
    execute_player_flip(&r, &mut full_deck, &mut g_cap, &mut full_dis, Some(&mut toon1));
    assert_eq!(
        full_deck.len() + g_cap.total_cards() + full_dis.len() + toon1.len(),
        before_total
    );

    // 3. Empty dismissed piles on Raccoon & empty market on Crow return to MarketAction cleanly.
    let mut gs = GameState::new(&r, Season::Season2, 2, 11, 22);
    gs.phase = Phase::Market;
    gs.subphase = SubPhase::MarketAction;
    gs.active_player = 0;
    gs.players[0].spendable_fame = 20;
    gs.players[0].actions_remaining = 2;
    gs.players[0].total_actions = 2;
    gs.players[0].dismissed.clear();
    gs.players[1].dismissed.clear();
    gs.market = [Some(CardInstance::new(CardId::RACCOON, 700)), None, None, None, None, None, None];
    gs.toon_deck.clear();
    gs.players[0].grid.clear();
    place(&mut gs.players[0].grid, 0, CardId::CROW, false);
    gs.players[0].deck = deck_of(&[CardId::MOSQUITO, CardId::MOSQUITO, CardId::MOSQUITO]);
    gs.apply_action(&r, Action::HireMarketSlot(0)).unwrap();
    assert_eq!(gs.subphase, SubPhase::MarketAction);
    assert!(gs.undo_stack.is_empty(), "Raccoon hire is an irreversible checkpoint");

    // Market is now empty; dismissing Crow must stay in MarketAction (not enter CrowHire).
    gs.apply_action(
        &r,
        Action::DismissGridCard {
            slot_idx: bga_slot_to_idx(0).unwrap(),
            depth: 0,
        },
    )
    .unwrap();
    assert_eq!(gs.subphase, SubPhase::MarketAction);
    assert!(gs.undo_stack.is_empty(), "Crow dismiss is an irreversible checkpoint");

    // 4. <4 deck floor: player now has 4 owned cards (3 mosquitoes + raccoon), add 1 grid card -> 5,
    // dismiss down to 4 -> legal, dismiss down to 3 -> legal, at 3 -> illegal.
    let mut gs_floor = GameState::new(&r, Season::Season2, 2, 33, 44);
    gs_floor.phase = Phase::Market;
    gs_floor.subphase = SubPhase::MarketAction;
    gs_floor.active_player = 0;
    gs_floor.players[0].spendable_fame = 20;
    gs_floor.players[0].actions_remaining = 3;
    gs_floor.players[0].total_actions = 3;
    gs_floor.players[0].deck.clear();
    gs_floor.players[0].grid.clear();
    place(&mut gs_floor.players[0].grid, 0, CardId::MOSQUITO, false);
    place(&mut gs_floor.players[0].grid, 1, CardId::MOSQUITO, false);
    place(&mut gs_floor.players[0].grid, 2, CardId::MOSQUITO, false);
    place(&mut gs_floor.players[0].grid, 3, CardId::MOSQUITO, false);
    // 4 owned cards -> manual dismiss legal (drops to 3)
    assert!(gs_floor
        .apply_action(
            &r,
            Action::DismissGridCard {
                slot_idx: bga_slot_to_idx(0).unwrap(),
                depth: 0,
            },
        )
        .is_ok());
    assert_eq!(gs_floor.players[0].total_owned_cards(), 3);
    // 3 owned cards -> manual dismiss illegal
    assert_eq!(
        gs_floor.is_action_legal(
            &r,
            Action::DismissGridCard {
                slot_idx: bga_slot_to_idx(1).unwrap(),
                depth: 0,
            },
        ),
        Err(IllegalActionReason::DeckTooSmallToDismiss)
    );

    // 5. Peacock hired on action 2/2 grants bonus action (actions_remaining 1 -> 0 -> 1).
    let mut gs_p = GameState::new(&r, Season::Combined, 2, 77, 88);
    gs_p.phase = Phase::Market;
    gs_p.subphase = SubPhase::MarketAction;
    gs_p.active_player = 0;
    gs_p.players[0].spendable_fame = 20;
    gs_p.players[0].actions_remaining = 1;
    gs_p.players[0].actions_performed = 1;
    gs_p.players[0].total_actions = 2;
    gs_p.market[0] = Some(CardInstance::new(CardId::PEACOCK, 801));
    gs_p.market[1] = Some(CardInstance::new(CardId::RAT, 802));
    gs_p.apply_action(&r, Action::HireMarketSlot(0)).unwrap();
    assert_eq!(gs_p.subphase, SubPhase::MarketAction);
    assert_eq!(gs_p.players[0].actions_remaining, 1);
    assert_eq!(gs_p.players[0].total_actions, 3);
    assert!(gs_p.undo_stack.is_empty(), "Peacock hire clears undo stack");
    gs_p.apply_action(&r, Action::HireMarketSlot(1)).unwrap();
    assert_eq!(gs_p.players[0].actions_remaining, 0);

    // 6. UndoStack supports 5 consecutive normal hires (capacity 8).
    let mut gs_u = GameState::new(&r, Season::Season2, 2, 101, 202);
    gs_u.phase = Phase::Market;
    gs_u.subphase = SubPhase::MarketAction;
    gs_u.active_player = 0;
    gs_u.players[0].spendable_fame = 100;
    gs_u.players[0].actions_remaining = 5;
    gs_u.players[0].total_actions = 5;
    gs_u.market = [
        Some(CardInstance::new(CardId::RAT, 910)),
        Some(CardInstance::new(CardId::HEN, 911)),
        Some(CardInstance::new(CardId::FOX, 912)),
        Some(CardInstance::new(CardId::SHARK, 913)),
        Some(CardInstance::new(CardId::SLOTH, 914)),
        None,
        None,
    ];
    for slot in 0..5 {
        gs_u.apply_action(&r, Action::HireMarketSlot(slot)).unwrap();
    }
    assert_eq!(gs_u.market_count(), 0);
    for _ in 0..5 {
        gs_u.apply_action(&r, Action::UndoLast).unwrap();
    }
    assert_eq!(gs_u.market_count(), 5);
    assert_eq!(gs_u.players[0].spendable_fame, 100);
    assert_eq!(gs_u.players[0].actions_remaining, 5);
    assert_eq!(gs_u.is_action_legal(&r, Action::UndoLast), Err(IllegalActionReason::CannotUndo));
}

#[test]
fn pre_rl_audit_pass3_smart_agent_stress_fuzz_216_games() {
    use crate::bot::{Bot, McEvBot, McEvBotConfig};
    use crate::rng::{splitmix64, Xoshiro256PlusPlus};

    let r = reg();
    let configs: [(u8, Season, bool); 9] = [
        (2, Season::Season2, false),
        (3, Season::Season2, false),
        (4, Season::Season2, false),
        (2, Season::Season1, true),
        (3, Season::Season1, true),
        (4, Season::Season1, true),
        (2, Season::Combined, false),
        (3, Season::Combined, false),
        (4, Season::Combined, false),
    ];
    let bot_cfg = McEvBotConfig {
        midgame_rollouts: 4,
        final_flip_rollouts: 16,
        max_candidates: 32,
    };

    let games_per_config = 24usize;
    let total_games = configs.len() * games_per_config; // 216 games
    let mut high_fame_games = 0usize;
    let mut total_steps = 0usize;

    for (ci, &(num_players, season, verified_only)) in configs.iter().enumerate() {
        for gi in 0..games_per_config {
            let seed = splitmix64(0xCAFE_BABE_0000 ^ ((ci as u64) << 16) ^ (gi as u64));
            let mseed = splitmix64(seed ^ 0x1111_2222_3333_4444);
            let fseed = splitmix64(seed ^ 0x5555_6666_7777_8888);
            let mut state = GameState::new_with_options(
                &r,
                season,
                num_players,
                mseed,
                fseed,
                verified_only,
            );
            let expected_cards = state.total_card_count();
            let mut bots: Vec<McEvBot> = (0..num_players)
                .map(|_| McEvBot::with_config(bot_cfg))
                .collect();
            let mut rngs: Vec<Xoshiro256PlusPlus> = (0..num_players)
                .map(|s| Xoshiro256PlusPlus::seed_from_u64(splitmix64(seed ^ ((s as u64) << 8))))
                .collect();

            let mut actions = 0u32;
            loop {
                state.advance_until_decision(&r);
                assert_eq!(
                    state.total_card_count(),
                    expected_cards,
                    "Card conservation violated in smart-fuzz cfg={ci} game={gi} ({num_players}P {season:?})"
                );
                if state.phase == Phase::GameOver {
                    assert!(state.winner.is_some());
                    if state.final_flip_triggered {
                        high_fame_games += 1;
                    }
                    break;
                }
                assert!(
                    state.round <= 200 && actions <= 5_000,
                    "Infinite loop guard in smart-fuzz cfg={ci} game={gi}"
                );
                let legal = state.legal_actions(&r, false);
                assert!(!legal.is_empty());
                for &a in &legal {
                    assert!(
                        state.is_action_legal(&r, a).is_ok(),
                        "legal_actions/is_action_legal mismatch on {a:?}"
                    );
                }
                let seat = state.active_player as usize;
                let chosen = bots[seat].choose_action(&state, &r, &mut rngs[seat]);
                assert!(
                    legal.contains(&chosen),
                    "McEvBot chose action {chosen:?} not in legal_actions"
                );
                state.apply_action(&r, chosen).unwrap();
                assert_eq!(
                    state.total_card_count(),
                    expected_cards,
                    "Card conservation violated after {chosen:?} in smart-fuzz cfg={ci} game={gi}"
                );
                actions += 1;
                total_steps += 1;
            }
        }
    }

    assert_eq!(total_games, 216);
    assert!(total_steps > 2_000);
    assert!(
        high_fame_games > 0,
        "Smart-agent stress fuzz must reach >=30 Fame endgame triggers"
    );
}

#[test]
fn s1_all_60_cards_verified_and_deck_counts() {
    use crate::state::{GameConfig, StarterMode};

    let r = reg();
    assert_eq!(r.all_cards().len(), NUM_CARDS);
    let mut s1_non_starter = 0u16;
    let mut s2_non_starter = 0u16;
    for def in r.all_cards() {
        assert!(def.verified, "Card {} should be verified", def.name);
        if !def.is_starter {
            let cnt = def.card_count.expect("non-starter card_count must be Some") as u16;
            if def.season == 1 {
                s1_non_starter += cnt;
            } else {
                s2_non_starter += cnt;
            }
        }
    }
    assert_eq!(s1_non_starter, 53);
    assert_eq!(s2_non_starter, 53);
    assert_eq!(r.get(CardId::VULTURE).base_fame, Some(6));

    // Verify deck sizes with include_pig = false (default) vs true
    for &(season, include_pig, expected_toon_pool) in &[
        (Season::Season1, false, 52usize),
        (Season::Season1, true, 53usize),
        (Season::Season2, false, 53usize),
        (Season::Combined, false, 105usize),
        (Season::Combined, true, 106usize),
    ] {
        let cfg = GameConfig {
            season,
            num_players: 2,
            starter_mode: StarterMode::Default,
            include_pig,
            verified_only: false,
        };
        let gs = GameState::new_with_config(&r, cfg, 11, 22);
        let market_filled = gs.active_market().iter().filter(|m| m.is_some()).count();
        assert_eq!(gs.toon_deck.len() + market_filled, expected_toon_pool);
        assert_eq!(gs.total_card_count(), expected_toon_pool + 2 * 6);
    }
}

#[test]
fn s1_scoring_pig_deer_cow_lion_bull_cat_goat_peacock() {
    let r = reg();

    // PIG: -1 fame
    let mut g_pig = PlayerGrid::new();
    place(&mut g_pig, 0, CardId::PIG, false);
    assert_eq!(score_alone(&r, &g_pig, 0, &DismissedPile::new()), -1);

    // DEER: 3 base, +5 (= 8) if all face-up cards in grid are unique
    let mut g_deer = PlayerGrid::new();
    place(&mut g_deer, 0, CardId::DEER, false);
    place(&mut g_deer, 1, CardId::MOSQUITO, false); // unique face-up -> 8 + 0 = 8
    assert_eq!(score_alone(&r, &g_deer, 0, &DismissedPile::new()), 8);
    place(&mut g_deer, 2, CardId::MOSQUITO, false); // duplicate face-up -> 3 + 0 + 0 = 3
    assert_eq!(score_alone(&r, &g_deer, 0, &DismissedPile::new()), 3);

    // COW: copies highest adjacent face-up card's final fame; 0 if no face-up adjacent
    let mut g_cow = PlayerGrid::new();
    place(&mut g_cow, 0, CardId::COW, false);
    assert_eq!(score_alone(&r, &g_cow, 0, &DismissedPile::new()), 0);
    place(&mut g_cow, 1, CardId::PEACOCK, false); // base 5, adjacent right
    place(&mut g_cow, 3, CardId::PIG, false); // base -1, adjacent below
    // Cow copies Peacock (5) -> 5 + 5 - 1 = 9
    assert_eq!(score_alone(&r, &g_cow, 0, &DismissedPile::new()), 9);

    // LION: 3 base, +4 (= 7) if all adjacent cards have rank <= 16
    let mut g_lion = PlayerGrid::new();
    place(&mut g_lion, 0, CardId::LION, false);
    place(&mut g_lion, 1, CardId::MOSQUITO, false); // rank 0 <= 16
    assert_eq!(score_alone(&r, &g_lion, 0, &DismissedPile::new()), 7);
    place(&mut g_lion, 3, CardId::PEACOCK, false); // rank 19 > 16 (base 5) -> Lion drops to 3
    assert_eq!(score_alone(&r, &g_lion, 0, &DismissedPile::new()), 3 + 5);

    // BULL: cannot be flipped; 3 base, +7 (= 10) if any face-down card in grid
    assert!(r.get(CardId::BULL).cannot_be_flipped());
    let mut g_bull = PlayerGrid::new();
    place(&mut g_bull, 1, CardId::BULL, false);
    place(&mut g_bull, 0, CardId::MOSQUITO, false);
    assert_eq!(score_alone(&r, &g_bull, 0, &DismissedPile::new()), 3);
    place(&mut g_bull, 5, CardId::MOSQUITO, true); // face-down anywhere in grid
    assert_eq!(score_alone(&r, &g_bull, 0, &DismissedPile::new()), 10);

    // CAT: base 1 + 1 per starter card in own dismissed pile
    let mut g_cat = PlayerGrid::new();
    place(&mut g_cat, 0, CardId::CAT, false);
    let mut dis = DismissedPile::new();
    dis.push(CardInstance::new(CardId::CATERPILLAR, 1)); // starter
    dis.push(CardInstance::new(CardId::PEACOCK, 2)); // non-starter
    dis.push(CardInstance::new(CardId::SNAIL, 3)); // starter
    assert_eq!(score_alone(&r, &g_cat, 0, &dis), 1 + 2);

    // GOAT: base 1, +3 (= 4) if in upper main row (0..=2); 1 in lower row (3..=5) or extra row
    let mut g_goat_up = PlayerGrid::new();
    place(&mut g_goat_up, 1, CardId::GOAT, false);
    assert_eq!(score_alone(&r, &g_goat_up, 0, &DismissedPile::new()), 4);
    let mut g_goat_extra = PlayerGrid::new();
    place(&mut g_goat_extra, -2, CardId::GOAT, false); // extra row above Monkey does NOT trigger
    assert_eq!(score_alone(&r, &g_goat_extra, 0, &DismissedPile::new()), 1);

    // PEACOCK: base 5, and hiring Peacock from Market grants +2 spendable_fame and +1 action
    let mut gs = GameState::new(&r, Season::Season1, 2, 10, 20);
    gs.phase = Phase::Market;
    gs.subphase = SubPhase::MarketAction;
    gs.active_player = 0;
    gs.market[0] = Some(CardInstance::new(CardId::PEACOCK, 900)); // costs 3
    gs.players[0].spendable_fame = 3;
    gs.players[0].actions_remaining = 1;
    gs.apply_action(&r, Action::HireMarketSlot(0)).unwrap();
    // Paid 3, gained +2 spendable => 2; spent 1 action, gained +1 action => 1 remaining
    assert_eq!(gs.players[0].spendable_fame, 2);
    assert_eq!(gs.players[0].actions_remaining, 1);
}

#[test]
fn s1_snake_recursive_on_flip_and_after_flip_queue_order() {
    let r = reg();

    // 1. Snake dismisses Crow (top of deck) and stacks Horse (top of Toon deck):
    //    Horse's on_hire (HorseMarketCycle) must queue BEFORE Crow's on_dismiss (CrowHire).
    let mut deck = deck_of(&[
        CardId::SNAKE,
        CardId::CROW,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
    ]);
    let mut toon_deck = ToonDeck::new();
    toon_deck.push(CardInstance::new(CardId::HORSE, 500));
    let mut grid = PlayerGrid::new();
    let mut dismissed = DismissedPile::new();
    let outcome = execute_player_flip(&r, &mut deck, &mut grid, &mut dismissed, Some(&mut toon_deck));
    assert_eq!(outcome.deferred_after_flip_count, 2);
    assert_eq!(
        outcome.deferred_after_flip[0],
        Some(PendingAfterFlip::HorseMarketCycle)
    );
    assert_eq!(
        outcome.deferred_after_flip[1],
        Some(PendingAfterFlip::CrowHire)
    );
    assert_eq!(dismissed.len(), 1);
    assert_eq!(dismissed.as_slice()[0].card, CardId::CROW);

    // 2. Snake stacks Peacock: +2 spendable fame and +1 action in FlipOutcome (not in Check Fame)
    let mut deck2 = deck_of(&[
        CardId::SNAKE,
        CardId::MOSQUITO, // dismissed
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
    ]);
    let mut td2 = ToonDeck::new();
    td2.push(CardInstance::new(CardId::PEACOCK, 501));
    let mut g2 = PlayerGrid::new();
    let mut d2 = DismissedPile::new();
    let out2 = execute_player_flip(&r, &mut deck2, &mut g2, &mut d2, Some(&mut td2));
    assert_eq!(out2.bonus_fame_from_snake_peacock, 2);
    assert_eq!(out2.bonus_actions_from_snake_peacock, 1);

    // 3. Snake stacks Rabbit at slot 1 (after a Mosquito at slot 0): Rabbit stays stacked on Snake
    let mut deck3 = deck_of(&[
        CardId::MOSQUITO, // slot 0
        CardId::SNAKE,    // slot 1
        CardId::MOSQUITO, // dismissed by Snake
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
    ]);
    let mut td3 = ToonDeck::new();
    td3.push(CardInstance::new(CardId::RABBIT, 502));
    let mut g3 = PlayerGrid::new();
    let mut d3 = DismissedPile::new();
    execute_player_flip(&r, &mut deck3, &mut g3, &mut d3, Some(&mut td3));
    let slot1 = bga_slot_to_idx(1).unwrap();
    assert_eq!(g3.stacks[slot1].len(), 2);
    assert_eq!(g3.stacks[slot1].get(0).unwrap().card, CardId::SNAKE);
    assert_eq!(g3.stacks[slot1].get(1).unwrap().card, CardId::RABBIT);

    // 4. Snake stacks Elephant: Elephant flips Snake (previous card) face-down
    let mut deck4 = deck_of(&[
        CardId::SNAKE,
        CardId::MOSQUITO, // dismissed
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
    ]);
    let mut td4 = ToonDeck::new();
    td4.push(CardInstance::new(CardId::ELEPHANT, 503));
    let mut g4 = PlayerGrid::new();
    let mut d4 = DismissedPile::new();
    execute_player_flip(&r, &mut deck4, &mut g4, &mut d4, Some(&mut td4));
    let slot0 = bga_slot_to_idx(0).unwrap();
    assert!(g4.stacks[slot0].get(0).unwrap().face_down);
    assert_eq!(g4.stacks[slot0].get(1).unwrap().card, CardId::ELEPHANT);

    // 5. Snake dismisses Pig: Pig is NOT pushed to dismissed pile; PigPlacement is queued
    let mut deck5 = deck_of(&[
        CardId::SNAKE,
        CardId::PIG, // dismissed -> PigPlacement
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
        CardId::MOSQUITO,
    ]);
    let mut td5 = ToonDeck::new();
    td5.push(CardInstance::new(CardId::MOSQUITO, 504));
    let mut g5 = PlayerGrid::new();
    let mut d5 = DismissedPile::new();
    let out5 = execute_player_flip(&r, &mut deck5, &mut g5, &mut d5, Some(&mut td5));
    assert_eq!(d5.len(), 0, "Dismissed Pig must not enter dismissed pile");
    assert_eq!(out5.deferred_after_flip_count, 1);
    assert!(matches!(
        out5.deferred_after_flip[0],
        Some(PendingAfterFlip::PigPlacement(ci)) if ci.card == CardId::PIG
    ));
}

#[test]
fn s1_alligator_and_vulture_after_market_interactive_and_on_dismiss() {
    let r = reg();

    // 1. Alligator at slot 0 with right neighbor slot 1 containing a stack of [CROW, MOSQUITO]
    //    must enter SubPhase::AlligatorDismiss; choosing CROW triggers CrowHire, then advances to Cleanup.
    let mut gs = GameState::new(&r, Season::Combined, 2, 100, 200);
    gs.players[0].grid.clear();
    gs.players[1].grid.clear();
    gs.players[0].deck.clear();
    gs.players[1].deck.clear();
    place(&mut gs.players[0].grid, 0, CardId::ALLIGATOR, false);
    place(&mut gs.players[0].grid, 1, CardId::CROW, false);
    place(&mut gs.players[0].grid, 1, CardId::MOSQUITO, false);
    gs.phase = Phase::AfterMarket;
    gs.subphase = SubPhase::None;
    gs.after_market_scanned = false;

    gs.advance_until_decision(&r);
    assert_eq!(gs.phase, Phase::AfterMarket);
    let slot1 = bga_slot_to_idx(1).unwrap();
    assert_eq!(
        gs.subphase,
        SubPhase::AlligatorDismiss {
            seat: 0,
            target_slot: slot1 as u8
        }
    );
    let legal = gs.legal_actions(&r, false);
    assert_eq!(legal.len(), 2);
    // Choose depth 0 (CROW) -> triggers CrowHire
    gs.apply_action(&r, Action::TargetGridCard(Some((slot1, 0)))).unwrap();
    assert_eq!(
        gs.subphase,
        SubPhase::CrowHire {
            seat: 0,
            during_after_flip: false
        }
    );
    // Skip CrowHire -> completes AfterMarket and moves to Cleanup (then next round Flip/Market)
    gs.apply_action(&r, Action::CrowChoose(None)).unwrap();
    assert_ne!(gs.phase, Phase::AfterMarket);

    // 2. Vulture dismissing Pig triggers PigPlacement without adding Pig to dismissed pile
    let mut gs2 = GameState::new(&r, Season::Combined, 2, 101, 201);
    gs2.players[0].grid.clear();
    gs2.players[1].grid.clear();
    place(&mut gs2.players[0].grid, 0, CardId::VULTURE, false);
    place(&mut gs2.players[0].grid, 1, CardId::PIG, false);
    gs2.players[0].dismissed.clear();
    let expected_cards = gs2.total_card_count();
    gs2.phase = Phase::AfterMarket;
    gs2.subphase = SubPhase::None;
    gs2.after_market_scanned = false;

    gs2.advance_until_decision(&r);
    assert_eq!(gs2.phase, Phase::AfterMarket);
    assert!(matches!(
        gs2.subphase,
        SubPhase::PigPlacement { seat: 0, card } if card.card == CardId::PIG
    ));
    assert_eq!(gs2.players[0].dismissed.len(), 0);
    assert_eq!(gs2.total_card_count(), expected_cards);
    // Place Pig into P1's deck
    gs2.apply_action(&r, Action::PigPlaceInDeck(Some(1))).unwrap();
    assert_eq!(gs2.total_card_count(), expected_cards);
    assert_ne!(gs2.phase, Phase::AfterMarket);
}

#[test]
fn combined_mode_7_slot_market_2p_cleanup_random_starters_and_horse() {
    use crate::state::{
        GameConfig, StarterMode, COMBINED_MARKET_SLOTS, MARKET_PRICES_5, MARKET_PRICES_7,
        SINGLE_SEASON_MARKET_SLOTS,
    };

    let r = reg();

    // 1. Dynamic market slot count & prices
    let gs_s2 = GameState::new(&r, Season::Season2, 2, 1, 2);
    assert_eq!(gs_s2.market_slot_count(), SINGLE_SEASON_MARKET_SLOTS);
    for (s, &p) in MARKET_PRICES_5.iter().enumerate() {
        assert_eq!(gs_s2.market_price(s), p);
    }

    let gs_comb = GameState::new(&r, Season::Combined, 2, 1, 2);
    assert_eq!(gs_comb.market_slot_count(), COMBINED_MARKET_SLOTS);
    for (s, &p) in MARKET_PRICES_7.iter().enumerate() {
        assert_eq!(gs_comb.market_price(s), p);
    }

    // 2. 2P Combined cleanup discards leftmost and rightmost occupied slots
    let mut gs_clean = GameState::new(&r, Season::Combined, 2, 50, 60);
    // Make slot 0 empty so leftmost occupied is slot 1, and rightmost occupied is slot 6
    let removed0 = gs_clean.market[0].take().unwrap();
    let keep_mid = gs_clean.market[3].unwrap();
    gs_clean.toon_deck.push(removed0); // keep card conservation
    let before_discard = gs_clean.market_discard_count;
    gs_clean.phase = Phase::Cleanup;
    gs_clean.subphase = SubPhase::None;
    gs_clean.resolve_cleanup(&r);
    // Leftmost (slot 1) and rightmost (slot 6) discarded => +2 market_discard_count, then refilled
    assert_eq!(gs_clean.market_discard_count, before_discard + 2);
    assert!(gs_clean.active_market().iter().all(|m| m.is_some()));
    // Middle card (slot 3) should still be present in the market (shifted left into slot 2)
    assert!(gs_clean.active_market().iter().any(|m| *m == Some(keep_mid)));

    // 3. StarterMode::RandomPerPlayer deals each player pure S1 or pure S2 starter deck
    let s1_starters = r.starter_deck(Season::Season1);
    let s2_starters = r.starter_deck(Season::Season2);
    let mut saw_s1 = false;
    let mut saw_s2 = false;
    for seed in 0..32u64 {
        let cfg = GameConfig {
            season: Season::Combined,
            num_players: 4,
            starter_mode: StarterMode::RandomPerPlayer,
            include_pig: false,
            verified_only: false,
        };
        let gs = GameState::new_with_config(&r, cfg, seed, seed + 100);
        for p in 0..4 {
            let cards: Vec<CardId> = (0..gs.players[p].deck.len()).map(|i| gs.players[p].deck.get(i).unwrap().card).collect();
            let is_s1 = cards == s1_starters;
            let is_s2 = cards == s2_starters;
            assert!(is_s1 ^ is_s2, "Player {p} deck must be pure S1 or pure S2");
            saw_s1 |= is_s1;
            saw_s2 |= is_s2;
        }
    }
    assert!(saw_s1 && saw_s2, "RandomPerPlayer should produce both S1 and S2 decks");

    // 4. HorseMarketCycle in Combined mode cycles across all 7 market slots (0..=6)
    let mut gs_horse = GameState::new(&r, Season::Combined, 2, 77, 88);
    gs_horse.phase = Phase::Market;
    gs_horse.subphase = SubPhase::HorseMarketCycle {
        seat: 0,
        market_slot: 0,
    };
    gs_horse.active_player = 0;
    gs_horse.horse_discard_mask = 0;
    for slot in 0..COMBINED_MARKET_SLOTS {
        assert_eq!(
            gs_horse.subphase,
            SubPhase::HorseMarketCycle {
                seat: 0,
                market_slot: slot as u8
            }
        );
        gs_horse.apply_action(&r, Action::HorseDiscardSlot(false)).unwrap();
    }
    assert_eq!(gs_horse.subphase, SubPhase::MarketAction);
}
