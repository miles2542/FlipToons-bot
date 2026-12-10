use crate::card::{CardId, CardRegistry, Season};
use crate::deck::CardInstance;
use crate::grid::GridCard;
use crate::nn::{PolicyValueNet, WEIGHT_HEADER_BYTES};
use crate::rl::{
    decode_canonical_action, encode_canonical_action, encode_observation,
    evaluate_terminal_win_probs, fill_action_mask, final_flips_are_independent, local_card_idx,
    resolve_grid_target, RlState, RlSubphase, ACT_GRID_TARGET_START, ACT_HORSE_DISCARD,
    ACT_HORSE_KEEP, ACT_MARKET_START, ACT_PASS, ACT_PIG_START, ACT_PIG_TOON_DECK,
    ACT_RACCOON_CARD_START, ACT_RACCOON_PILE_START, F_GLOBAL, F_SEAT, NUM_ACTIONS,
};
use crate::rng::Xoshiro256PlusPlus;
use crate::state::{Action, GameState, Phase, SubPhase, MAX_PLAYERS};

#[test]
fn rl_action_codec_round_trip_and_ladybug_min_cost_resolution() {
    let reg = CardRegistry::new();
    let mut state = GameState::new(&reg, Season::Season2, 2, 42, 99);
    state.advance_until_decision(&reg);

    // Verify UndoLast is excluded from canonical codec.
    assert_eq!(encode_canonical_action(&state, Action::UndoLast), None);

    // Construct a MarketAction state with two Mosquitoes:
    // - slot 6 (upper-left) adjacent to Ladybug at slot 7 -> dismiss cost = 3
    // - slot 11 (lower-right) NOT adjacent to Ladybug -> dismiss cost = 5
    state.phase = Phase::Market;
    state.subphase = SubPhase::MarketAction;
    state.active_player = 0;
    let p = &mut state.players[0];
    p.grid.clear();
    p.grid.stacks[6].push(GridCard::new(CardId::MOSQUITO, 101));
    p.grid.stacks[7].push(GridCard::new(CardId::LADYBUG, 102));
    p.grid.stacks[11].push(GridCard::new(CardId::MOSQUITO, 103));
    p.deck.clear();
    p.deck.push_bottom(CardInstance::new(CardId::SPIDER, 104));
    p.deck.push_bottom(CardInstance::new(CardId::FIREFLY, 105));
    p.spendable_fame = 10;
    p.actions_remaining = 2;

    // Verify dismiss_cost is 3 for slot 6 and 5 for slot 11.
    assert_eq!(p.grid.dismiss_cost(&reg, 6, 0), Some(3));
    assert_eq!(p.grid.dismiss_cost(&reg, 11, 0), Some(5));

    // Even if we put the expensive copy at slot 6 and cheap copy at slot 11:
    p.grid.clear();
    p.grid.stacks[6].push(GridCard::new(CardId::MOSQUITO, 201)); // cost 5
    p.grid.stacks[10].push(GridCard::new(CardId::LADYBUG, 202));
    p.grid.stacks[11].push(GridCard::new(CardId::MOSQUITO, 203)); // adjacent to slot 10 -> cost 3
    assert_eq!(p.grid.dismiss_cost(&reg, 6, 0), Some(5));
    assert_eq!(p.grid.dismiss_cost(&reg, 11, 0), Some(3));

    let mosq_local = local_card_idx(Season::Season2, CardId::MOSQUITO);
    let act_id = ACT_GRID_TARGET_START + mosq_local;
    let resolved = resolve_grid_target(&state, &reg, mosq_local).unwrap();
    assert_eq!(resolved, (11, 0), "must resolve to Ladybug-discounted min-cost copy");

    let decoded = decode_canonical_action(&state, &reg, None, act_id).unwrap();
    assert_eq!(
        decoded,
        Action::DismissGridCard {
            slot_idx: 11,
            depth: 0
        }
    );
    assert_eq!(encode_canonical_action(&state, decoded), Some(act_id));

    // Verify action mask marks it legal even when spendable_fame == 3 (can only afford discounted copy).
    state.players[0].spendable_fame = 3;
    let mut mask = [false; NUM_ACTIONS];
    fill_action_mask(&state, &reg, &mut mask);
    assert!(mask[act_id]);
    assert!(mask[ACT_PASS]);

    // Verify Donkey non-auto-dismissed copy (upper row) is preferred over lower-row auto-dismissed copy.
    let mut s1 = GameState::new(&reg, Season::Season1, 2, 7, 11);
    s1.phase = Phase::Market;
    s1.subphase = SubPhase::MarketAction;
    s1.active_player = 0;
    s1.players[0].grid.clear();
    s1.players[0].grid.stacks[9].push(GridCard::new(CardId::DONKEY, 301)); // lower row -> auto-dismisses
    s1.players[0].grid.stacks[6].push(GridCard::new(CardId::DONKEY, 302)); // upper row -> does NOT auto-dismiss
    s1.players[0].spendable_fame = 10;
    s1.players[0].actions_remaining = 2;
    let donkey_local = local_card_idx(Season::Season1, CardId::DONKEY);
    assert_eq!(resolve_grid_target(&s1, &reg, donkey_local), Some((6, 0)));

    // Verify Raccoon 1-pile auto-skip vs 2-pile Step 1 -> Step 2.
    let mut r_state = GameState::new(&reg, Season::Season2, 3, 12, 34);
    r_state.phase = Phase::Market;
    r_state.active_player = 1;
    r_state.subphase = SubPhase::RaccoonHire { seat: 1 };
    r_state.players[2]
        .dismissed
        .push(CardInstance::new(CardId::CROW, 401));
    let mut r_mask = [false; NUM_ACTIONS];
    fill_action_mask(&r_state, &reg, &mut r_mask);
    // Only 1 valid pile -> auto-skips Step 1 directly to Step 2 (35..65).
    let crow_local = local_card_idx(Season::Season2, CardId::CROW);
    assert!(r_mask[ACT_RACCOON_CARD_START + crow_local]);
    assert!(r_mask[ACT_PASS]);
    for rel in 0..3 {
        assert!(!r_mask[ACT_RACCOON_PILE_START + rel]);
    }

    // Add a dismissed card to seat 0 -> now 2 valid piles -> Step 1 (74..82).
    r_state.players[0]
        .dismissed
        .push(CardInstance::new(CardId::PANTHER, 402));
    let mut rl = RlState::new(r_state);
    rl.fill_action_mask(&reg, &mut r_mask);
    // Active is seat 1: seat 2 is rel_seat 1, seat 0 is rel_seat 2.
    assert!(!r_mask[ACT_RACCOON_PILE_START + 0]);
    assert!(r_mask[ACT_RACCOON_PILE_START + 1]);
    assert!(r_mask[ACT_RACCOON_PILE_START + 2]);
    assert_eq!(rl.rl_subphase(), RlSubphase::RaccoonPile);

    // Selecting rel_seat 2 (seat 0) transitions to RaccoonCard with Panther legal.
    let meta = rl
        .step_until_decision_or_terminal(&reg, ACT_RACCOON_PILE_START + 2)
        .unwrap();
    assert!(meta.same_turn_next);
    assert!(!meta.hidden_reveal_occurred);
    assert_eq!(rl.rl_subphase(), RlSubphase::RaccoonCard);
    rl.fill_action_mask(&reg, &mut r_mask);
    let panther_local = local_card_idx(Season::Season2, CardId::PANTHER);
    assert!(r_mask[ACT_RACCOON_CARD_START + panther_local]);

    // Verify Pig & Horse & Market round-trip encoding.
    let mut p_state = GameState::new(&reg, Season::Season1, 4, 55, 66);
    p_state.active_player = 2;
    p_state.subphase = SubPhase::PigPlacement {
        seat: 2,
        card: CardInstance::new(CardId::PIG, 501),
    };
    for rel in 0..4 {
        let abs = ((2 + rel) % 4) as u8;
        let act = Action::PigPlaceInDeck(Some(abs));
        let cid = encode_canonical_action(&p_state, act).unwrap();
        assert_eq!(cid, ACT_PIG_START + rel);
        assert_eq!(decode_canonical_action(&p_state, &reg, None, cid).unwrap(), act);
    }
    assert_eq!(
        encode_canonical_action(&p_state, Action::PigPlaceInDeck(None)),
        Some(ACT_PIG_TOON_DECK)
    );
    assert_eq!(
        decode_canonical_action(&p_state, &reg, None, ACT_PIG_TOON_DECK).unwrap(),
        Action::PigPlaceInDeck(None)
    );

    p_state.subphase = SubPhase::HorseMarketCycle {
        seat: 2,
        market_slot: 0,
    };
    assert_eq!(
        encode_canonical_action(&p_state, Action::HorseDiscardSlot(false)),
        Some(ACT_HORSE_KEEP)
    );
    assert_eq!(
        encode_canonical_action(&p_state, Action::HorseDiscardSlot(true)),
        Some(ACT_HORSE_DISCARD)
    );
    assert_eq!(
        encode_canonical_action(&p_state, Action::HireMarketSlot(3)),
        Some(ACT_MARKET_START + 3)
    );
}

#[test]
fn rl_observation_zero_leakage_hidden_order_invariance() {
    let reg = CardRegistry::new();
    let mut base = GameState::new(&reg, Season::Season2, 4, 1234, 5678);
    base.advance_until_decision(&reg);

    // Ensure players have multi-card undrawn decks so permuting them is non-trivial.
    for s in 0..4 {
        base.players[s]
            .deck
            .push_bottom(CardInstance::new(CardId::GOLDFISH, 900 + s as u16 * 10));
        base.players[s]
            .deck
            .push_bottom(CardInstance::new(CardId::CROW, 901 + s as u16 * 10));
        base.players[s]
            .deck
            .push_bottom(CardInstance::new(CardId::PANTHER, 902 + s as u16 * 10));
    }

    let mut xs_base = [[0.0f32; F_SEAT]; MAX_PLAYERS];
    let mut xg_base = [0.0f32; F_GLOBAL];
    let mut sm_base = [false; MAX_PLAYERS];
    let mut mask_base = [false; NUM_ACTIONS];
    encode_observation(&base, &reg, &mut xs_base, &mut xg_base, &mut sm_base);
    fill_action_mask(&base, &reg, &mut mask_base);

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xDEADBEEF);
    for _ in 0..16 {
        let mut perm = base;
        perm.toon_deck.shuffle(&mut rng);
        for s in 0..4 {
            // Rotate ring-buffer head and shuffle hidden deck order.
            if let Some(c) = perm.players[s].deck.pop_top() {
                perm.players[s].deck.push_bottom(c);
            }
            perm.players[s].deck.shuffle(&mut rng);
        }
        let mut xs_perm = [[0.0f32; F_SEAT]; MAX_PLAYERS];
        let mut xg_perm = [0.0f32; F_GLOBAL];
        let mut sm_perm = [false; MAX_PLAYERS];
        let mut mask_perm = [false; NUM_ACTIONS];
        encode_observation(&perm, &reg, &mut xs_perm, &mut xg_perm, &mut sm_perm);
        fill_action_mask(&perm, &reg, &mut mask_perm);

        assert_eq!(sm_base, sm_perm);
        assert_eq!(mask_base, mask_perm);
        for k in 0..MAX_PLAYERS {
            for f in 0..F_SEAT {
                assert_eq!(
                    xs_base[k][f].to_bits(),
                    xs_perm[k][f].to_bits(),
                    "x_seat[{k}][{f}] leaked hidden order"
                );
            }
        }
        for f in 0..F_GLOBAL {
            assert_eq!(
                xg_base[f].to_bits(),
                xg_perm[f].to_bits(),
                "x_global[{f}] leaked hidden order"
            );
        }
    }
}

#[test]
fn rl_rao_blackwell_1d_pmf_dp_matches_joint_mc_across_2p_3p_4p() {
    let reg = CardRegistry::new();

    // Verify coupling predicate detects all 5 coupling cards.
    let probe = GameState::new(&reg, Season::Season2, 2, 1, 2);
    assert!(final_flips_are_independent(&probe));
    for &cc in &[
        CardId::MONGOOSE,
        CardId::SNAKE,
        CardId::DOG,
        CardId::CAMEL,
        CardId::FOX,
    ] {
        let mut p2 = probe;
        p2.players[1].deck.push_bottom(CardInstance::new(cc, 999));
        assert!(
            !final_flips_are_independent(&p2),
            "card {:?} must couple Final Flips",
            cc
        );
    }

    // Compare 1D PMF + O(2^N) tie-subset DP against large-N joint MC rollouts across 2P, 3P, 4P
    // with Critic's Choice active and non-trivial tie probability.
    for &(n_players, cc_holder) in &[(2u8, Some(0u8)), (3u8, Some(1u8)), (4u8, Some(2u8))] {
        let mut state = GameState::new(&reg, Season::Season2, n_players, 700 + n_players as u64, 800);
        // Build clean, independent decks (no Mongoose/Fox) with varied cards + tie potential.
        let extra_cards = [
            CardId::GOLDFISH,
            CardId::CLOWNFISH,
            CardId::HEN,
            CardId::SWORDFISH,
            CardId::GORILLA,
            CardId::SLOTH,
            CardId::CAPYBARA,
            CardId::MOLE,
        ];
        let mut inst = 500u16;
        for s in 0..n_players as usize {
            for j in 0..3 {
                let c = extra_cards[(s * 2 + j) % extra_cards.len()];
                state.players[s].deck.push_bottom(CardInstance::new(c, inst));
                inst += 1;
            }
            state.players[s].in_tiebreaker = true;
        }
        state.is_final_flip = true;
        state.phase = Phase::FinalFlip;
        state.critics_choice = cc_holder;
        assert!(final_flips_are_independent(&state));

        // 1D PMF + O(2^N) DP with M = 2048 flips per seat.
        let (p_dp, _) = evaluate_terminal_win_probs(&state, &reg, 2048, 0x1234_5678);
        let sum_dp: f32 = p_dp[..n_players as usize].iter().sum();
        assert!((sum_dp - 1.0).abs() < 1e-5, "DP sum={sum_dp} for {n_players}P");

        // Reference ground-truth via 8192 direct GameState FinalFlip joint rollouts.
        let n_mc = 8192usize;
        let mut wins = [0usize; MAX_PLAYERS];
        for r in 0..n_mc {
            let mut sim = state;
            sim.rng = crate::rng::SplitRng::new(10_000 + r as u64, 20_000 + r as u64);
            sim.advance_until_decision(&reg);
            assert_eq!(sim.phase, Phase::GameOver);
            let w = sim.winner.unwrap() as usize;
            wins[w] += 1;
        }

        for s in 0..n_players as usize {
            let p_mc = (wins[s] as f32) / (n_mc as f32);
            let diff = (p_dp[s] - p_mc).abs();
            // 4-sigma tolerance for M=2048 & N_mc=8192 is ~0.035.
            assert!(
                diff < 0.035,
                "{n_players}P seat {s}: DP={:.4} vs MC={:.4} (diff={:.4})",
                p_dp[s],
                p_mc,
                diff
            );
        }
    }
}

#[test]
fn nn_f16_bin_round_trip_finite_zero_sum_and_param_count() {
    let net = PolicyValueNet::new_deterministic(2026);
    let params = net.param_count();
    // ~290k-330k target range (326,090 with lossless 5x37 market slot features).
    assert!(
        (250_000..=350_000).contains(&params),
        "unexpected param count: {params}"
    );

    let bytes = net.to_f16_bytes();
    assert_eq!(bytes.len(), WEIGHT_HEADER_BYTES + params * 2);

    let loaded = PolicyValueNet::from_f16_bytes(&bytes).expect("f16 bin load must succeed");
    assert_eq!(loaded.param_count(), params);

    // Re-serializing unpacked f16 weights must be bit-for-bit identical.
    let bytes2 = loaded.to_f16_bytes();
    assert_eq!(bytes, bytes2, "f16 round-trip must be idempotent");

    let reg = CardRegistry::new();
    let mut game = GameState::new(&reg, Season::Season2, 4, 42, 43);
    game.advance_until_decision(&reg);

    let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
    let mut xg = [0.0f32; F_GLOBAL];
    let mut sm = [false; MAX_PLAYERS];
    encode_observation(&game, &reg, &mut xs, &mut xg, &mut sm);

    // Test every RlSubphase: all outputs finite, sum(V_vec) == 1.0, masked seats == 0.0.
    for sub_u8 in 0..10u8 {
        let sub = RlSubphase::from_u8(sub_u8).unwrap();
        let mut logits = [0.0f32; NUM_ACTIONS];
        let mut v_vec = [0.0f32; MAX_PLAYERS];
        loaded.forward_one(&xs, &xg, &sm, sub, &mut logits, &mut v_vec);

        for &l in &logits {
            assert!(l.is_finite(), "non-finite logit in subphase {sub:?}");
        }
        for &v in &v_vec {
            assert!(v.is_finite() && v >= 0.0, "invalid V_vec entry {v}");
        }
        let v_sum: f32 = v_vec.iter().sum();
        assert!(
            (v_sum - 1.0).abs() < 1e-6,
            "V_vec must sum to 1.0, got {v_sum}"
        );
        for k in 4..MAX_PLAYERS {
            assert_eq!(v_vec[k], 0.0, "padded seat {k} must have V_vec == 0");
        }
    }

    // Verify batched forward matches single-sample forward bit-for-bit.
    let b = 4usize;
    let mut b_xs = Vec::with_capacity(b * MAX_PLAYERS * F_SEAT);
    let mut b_xg = Vec::with_capacity(b * F_GLOBAL);
    let mut b_sm = Vec::with_capacity(b * MAX_PLAYERS);
    let subs = [
        RlSubphase::MarketAction,
        RlSubphase::CrowHire,
        RlSubphase::PigPlacement,
        RlSubphase::RaccoonPile,
    ];
    for _ in 0..b {
        for k in 0..MAX_PLAYERS {
            b_xs.extend_from_slice(&xs[k]);
        }
        b_xg.extend_from_slice(&xg);
        b_sm.extend_from_slice(&sm);
    }
    let mut b_logits = vec![0.0f32; b * NUM_ACTIONS];
    let mut b_v = vec![0.0f32; b * MAX_PLAYERS];
    loaded.forward_batch(&b_xs, &b_xg, &b_sm, &subs, b, &mut b_logits, &mut b_v);

    for i in 0..b {
        let mut l1 = [0.0f32; NUM_ACTIONS];
        let mut v1 = [0.0f32; MAX_PLAYERS];
        loaded.forward_one(&xs, &xg, &sm, subs[i], &mut l1, &mut v1);
        assert_eq!(&b_logits[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS], &l1);
        assert_eq!(&b_v[i * MAX_PLAYERS..(i + 1) * MAX_PLAYERS], &v1);
    }
}

#[test]
fn rl_chained_raccoon_resets_selected_pile() {
    let reg = CardRegistry::new();
    let mut game = GameState::new(&reg, Season::Season1, 2, 11, 12);
    game.advance_until_decision(&reg);
    // Both seats have dismissed cards; seat 0 has a Raccoon plus another card, seat 1 has a Cat.
    game.players[0].dismissed.push(CardInstance::new(CardId::RACCOON, 901));
    game.players[0].dismissed.push(CardInstance::new(CardId::BEE, 902));
    game.players[1].dismissed.push(CardInstance::new(CardId::CAT, 903));
    game.phase = Phase::Market;
    game.active_player = 0;
    game.subphase = SubPhase::RaccoonHire { seat: 0 };

    let mut rl = RlState::new(game);
    assert_eq!(rl.rl_subphase(), RlSubphase::RaccoonPile);

    // Step 1: pick seat 0's pile (rel_seat = 0).
    let meta1 = rl
        .step_until_decision_or_terminal(&reg, ACT_RACCOON_PILE_START)
        .expect("selecting seat 0 pile must succeed");
    assert!(!meta1.done);
    assert!(meta1.same_turn_next);
    assert_eq!(rl.rl_subphase(), RlSubphase::RaccoonCard);

    // Step 2: hire the Raccoon from seat 0's pile -> chains into a second RaccoonHire.
    let raccoon_act = ACT_RACCOON_CARD_START + local_card_idx(Season::Season1, CardId::RACCOON);
    let meta2 = rl
        .step_until_decision_or_terminal(&reg, raccoon_act)
        .expect("hiring chained Raccoon must succeed");
    assert!(!meta2.done);
    assert!(meta2.same_turn_next);

    // Must reset raccoon_selected_pile so the player can choose between seat 0 and seat 1 piles again.
    assert_eq!(rl.raccoon_selected_pile, None);
    assert_eq!(rl.rl_subphase(), RlSubphase::RaccoonPile);
    let mut mask = [false; NUM_ACTIONS];
    rl.fill_action_mask(&reg, &mut mask);
    assert!(mask[ACT_RACCOON_PILE_START], "seat 0 pile must be selectable");
    assert!(mask[ACT_RACCOON_PILE_START + 1], "seat 1 pile must be selectable");
}

#[test]
fn rl_observation_edge_states_finite_0_unseen_0_dismissed_1_card_8p() {
    let reg = CardRegistry::new();
    let net = PolicyValueNet::new_deterministic(77);

    // 8P edge state: 0 unseen toon cards, 0 dismissed cards, 1-card deck for seat 0, 0-card deck for seat 1.
    let mut game = GameState::new(&reg, Season::Season2, 8, 55, 56);
    game.advance_until_decision(&reg);
    game.toon_deck.clear();
    for s in 0..8 {
        game.players[s].dismissed = crate::deck::DismissedPile::new();
    }
    game.players[0].grid.clear();
    game.players[0].deck = crate::deck::DeckBuf::new();
    game.players[0].deck.push_bottom(CardInstance::new(CardId::GOLDFISH, 950));
    game.players[1].grid.clear();
    game.players[1].deck = crate::deck::DeckBuf::new();

    let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
    let mut xg = [0.0f32; F_GLOBAL];
    let mut sm = [false; MAX_PLAYERS];
    encode_observation(&game, &reg, &mut xs, &mut xg, &mut sm);

    assert_eq!(sm, [true; MAX_PLAYERS]);
    for row in &xs {
        for &v in row {
            assert!(v.is_finite(), "non-finite x_seat value {v}");
        }
    }
    for &v in &xg {
        assert!(v.is_finite(), "non-finite x_global value {v}");
    }

    let mut logits = [0.0f32; NUM_ACTIONS];
    let mut v_vec = [0.0f32; MAX_PLAYERS];
    net.forward_one(&xs, &xg, &sm, RlSubphase::MarketAction, &mut logits, &mut v_vec);
    assert!(logits.iter().all(|v| v.is_finite()));
    assert!(v_vec.iter().all(|v| v.is_finite() && *v >= 0.0));
    assert!((v_vec.iter().sum::<f32>() - 1.0).abs() < 1e-5);
}

#[test]
fn rl_afterstate_capture_canonical_order_moments_and_margin() {
    use crate::rl::{
        compute_after_flip_moments, compute_final_fame_margin, encode_afterstate_observation,
        AFTER_FLIP_K, AFTER_FLIP_MOMENTS_DIM,
    };

    let reg = CardRegistry::new();
    let mut rl = RlState::new(GameState::new(&reg, Season::Season2, 3, 303, 404));
    rl.advance_to_decision_or_terminal(&reg);

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(505);
    let mut regular_after_count = 0usize;
    let mut terminal_after_seen = false;
    let mut non_after_count = 0usize;

    for _step in 0..400 {
        let mut mask = [false; NUM_ACTIONS];
        rl.fill_action_mask(&reg, &mut mask);
        let legal: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &ok)| ok.then_some(i))
            .collect();
        assert!(!legal.is_empty());
        let act = legal[(rng.next_u64() as usize) % legal.len()];

        let (meta, after_opt) = rl
            .step_with_afterstate(&reg, act)
            .expect("legal action must succeed");

        if let Some(s_after) = after_opt {
            assert!(
                matches!(s_after.phase, Phase::Flip | Phase::FinalFlip),
                "afterstate phase must be Flip or FinalFlip, got {:?}",
                s_after.phase
            );
            for s in 0..3 {
                assert_eq!(
                    s_after.players[s].grid.total_cards(),
                    0,
                    "afterstate grids must be empty after cleanup"
                );
            }

            let mut xs = [[0.0f32; F_SEAT]; MAX_PLAYERS];
            let mut xg = [0.0f32; F_GLOBAL];
            let mut sm = [false; MAX_PLAYERS];
            encode_afterstate_observation(&s_after, &reg, &mut xs, &mut xg, &mut sm);
            assert_eq!(sm, [true, true, true, false, false, false, false, false]);
            // Canonical seat order: row[0] is hero indicator for perspective_seat=0,
            // and row[2] marks first_player at its canonical seat index.
            assert_eq!(xs[0][0], 1.0);
            assert_eq!(xs[1][0], 0.0);
            assert_eq!(xs[2][0], 0.0);
            for s in 0..3 {
                let expected_fp = if s_after.first_player as usize == s { 1.0 } else { 0.0 };
                assert_eq!(xs[s][2], expected_fp);
            }
            assert!(xs.iter().flatten().all(|v| v.is_finite()));
            assert!(xg.iter().all(|v| v.is_finite()));

            let m1 = compute_after_flip_moments(&s_after, &reg, AFTER_FLIP_K, 777);
            let m2 = compute_after_flip_moments(&s_after, &reg, AFTER_FLIP_K, 777);
            assert_eq!(m1, m2, "after_flip_moments must be deterministic");
            for s in 0..3 {
                let [mean_n, std_n, p30, cond_n] = m1[s];
                assert!(mean_n.is_finite() && std_n.is_finite() && p30.is_finite() && cond_n.is_finite());
                assert!(std_n >= 0.0);
                assert!((0.0..=1.0).contains(&p30));
                if p30 == 0.0 {
                    assert_eq!(cond_n, 0.0, "cond_mean_ge_30 must be 0 when p_ge_30 == 0");
                } else {
                    assert!(cond_n >= 1.0 - 1e-6, "cond_mean_ge_30/30 must be >= 1.0 when p_ge_30 > 0");
                }
            }
            for s in 3..MAX_PLAYERS {
                assert_eq!(m1[s], [0.0; AFTER_FLIP_MOMENTS_DIM]);
            }

            if meta.done {
                assert_eq!(s_after.phase, Phase::FinalFlip);
                terminal_after_seen = true;
            } else {
                assert!(meta.flip_occurred);
                regular_after_count += 1;
            }
        } else {
            assert!(!meta.done && !meta.flip_occurred);
            non_after_count += 1;
        }

        if meta.done {
            let (_p_vec, mean_fame) = evaluate_terminal_win_probs(&rl.game, &reg, 32, 888);
            let margin = compute_final_fame_margin(3, &mean_fame);
            for s in 0..3 {
                assert!((-20.0..=20.0).contains(&margin[s]));
                let max_opp = (0..3)
                    .filter(|&j| j != s)
                    .map(|j| mean_fame[j])
                    .fold(f32::NEG_INFINITY, f32::max);
                let expected = (mean_fame[s] - max_opp).clamp(-20.0, 20.0);
                assert!((margin[s] - expected).abs() < 1e-6);
            }
            for s in 3..MAX_PLAYERS {
                assert_eq!(margin[s], 0.0);
            }
            break;
        }
    }

    assert!(regular_after_count >= 1, "must observe at least one regular round afterstate");
    assert!(non_after_count >= 1, "must observe mid-market steps without afterstate");
    assert!(terminal_after_seen, "must observe terminal FinalFlip afterstate on done");
}
