use std::collections::HashMap;
use std::fs;
use std::path::Path;

use fliptoons_core::card::{CardId, CardRegistry, Season};
use fliptoons_core::deck::CardInstance;
use fliptoons_core::flip::{score_player_grid, ScoreContext};
use fliptoons_core::grid::{bga_slot_to_idx, GridCard, PlayerGrid};
use fliptoons_core::state::{
    Action, GameState, Phase, SubPhase, CRITICS_CHOICE_BONUS, MARKET_SLOTS, MAX_PLAYERS,
};
use serde_json::Value;

#[derive(Debug, Default)]
pub struct ParityReport {
    pub file: String,
    pub fame_checked_total: usize,
    pub fame_checked_matched: usize,
    pub spendable_fame_total: usize,
    pub spendable_fame_matched: usize,
    pub critics_choice_total: usize,
    pub critics_choice_matched: usize,
    pub final_flip_total: usize,
    pub final_flip_matched: usize,
    pub market_sort_total: usize,
    pub market_sort_matched: usize,
    pub legal_actions_total: usize,
    pub legal_actions_matched: usize,
    pub undo_actions_total: usize,
    pub undo_actions_matched: usize,
    pub mismatches: Vec<String>,
}

impl ParityReport {
    pub fn is_perfect(&self) -> bool {
        self.mismatches.is_empty()
            && self.fame_checked_total > 0
            && self.spendable_fame_total > 0
            && self.market_sort_total > 0
            && self.legal_actions_total > 0
            && self.fame_checked_matched == self.fame_checked_total
            && self.spendable_fame_matched == self.spendable_fame_total
            && self.critics_choice_matched == self.critics_choice_total
            && self.final_flip_matched == self.final_flip_total
            && self.market_sort_matched == self.market_sort_total
            && self.legal_actions_matched == self.legal_actions_total
            && self.undo_actions_matched == self.undo_actions_total
    }
}

fn parse_display_slot(location: &str) -> Option<i8> {
    // Format: "display-<playerId>-<slot>" where negative slots produce "--<abs>" (e.g. "display-93457206--1").
    let rest = location.strip_prefix("display-")?;
    let dash_pos = rest.find('-')?;
    let slot_str = &rest[(dash_pos + 1)..];
    slot_str.parse::<i8>().ok()
}

fn val_u64(v: &Value) -> Option<u64> {
    v.as_u64()
        .or_else(|| v.as_i64().and_then(|x| u64::try_from(x).ok()))
        .or_else(|| v.as_str().and_then(|s| s.parse::<u64>().ok()))
}

fn val_i16(v: &Value) -> Option<i16> {
    v.as_i64()
        .and_then(|x| i16::try_from(x).ok())
        .or_else(|| v.as_str().and_then(|s| s.parse::<i16>().ok()))
}

fn val_usize(v: &Value) -> Option<usize> {
    val_u64(v).map(|x| x as usize)
}

fn resolve_card_id(card_val: &Value, id_cache: &mut HashMap<u16, CardId>) -> Option<(u16, CardId)> {
    let inst_id = val_u64(card_val.get("id")?)? as u16;
    if let Some(ta) = card_val.get("typeArg").and_then(val_u64) {
        if let Some(cid) = CardId::from_type_arg(ta as u16) {
            id_cache.insert(inst_id, cid);
            return Some((inst_id, cid));
        }
    }
    if let Some(&cid) = id_cache.get(&inst_id) {
        return Some((inst_id, cid));
    }
    if let Some(name) = card_val.get("name").and_then(|v| v.as_str()) {
        if let Some(cid) = CardId::from_name(name) {
            id_cache.insert(inst_id, cid);
            return Some((inst_id, cid));
        }
    }
    None
}

fn parse_bool(v: Option<&Value>) -> bool {
    match v {
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_i64().unwrap_or(0) != 0,
        Some(Value::String(s)) => s == "1" || s.eq_ignore_ascii_case("true"),
        _ => false,
    }
}

pub fn replay_fixture(path: &Path) -> Result<ParityReport, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let root: Value = serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;

    let mut report = ParityReport {
        file: path.display().to_string(),
        ..Default::default()
    };

    let registry = CardRegistry::default();
    let mut id_cache: HashMap<u16, CardId> = HashMap::new();

    // Seed cache from cardCatalog if present.
    if let Some(catalog) = root.get("cardCatalog").and_then(|v| v.as_object()) {
        for (_k, v) in catalog {
            let _ = resolve_card_id(v, &mut id_cache);
        }
    }

    let snap = root
        .get("initialGamedatasSnapshots")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
        .ok_or("missing initialGamedatasSnapshots[0]")?;
    let gd = snap.get("gamedatas").unwrap_or(snap);

    let season = if parse_bool(gd.get("isCombiningGames")) {
        Season::Combined
    } else if gd.get("baseGame").and_then(|v| v.as_str()) == Some("fliptoons2") {
        Season::Season2
    } else {
        Season::Season1
    };

    let player_order: Vec<u64> = gd
        .get("playerorder")
        .and_then(|v| v.as_array())
        .ok_or("missing playerorder")?
        .iter()
        .filter_map(val_u64)
        .collect();
    let num_players = player_order.len() as u8;
    let mut pid_to_seat: HashMap<u64, usize> = HashMap::new();
    for (seat, &pid) in player_order.iter().enumerate() {
        pid_to_seat.insert(pid, seat);
    }

    let mut state = GameState::new(&registry, season, num_players, 1, 2);
    state.market = [None; MARKET_SLOTS];
    for p in 0..num_players as usize {
        state.players[p].grid.clear();
        state.players[p].deck.clear();
        state.players[p].dismissed.clear();
    }

    // Track exact deck counts per player (unrevealed cards in deck) since BGA hides deck order.
    let mut deck_counts: [usize; MAX_PLAYERS] = [0; MAX_PLAYERS];

    // Load initial market.
    if let Some(display) = gd.get("display").and_then(|v| v.as_array()) {
        for c in display {
            if let Some((inst_id, cid)) = resolve_card_id(c, &mut id_cache) {
                let slot = c.get("locationArg").and_then(val_usize).unwrap_or(0);
                if slot < MARKET_SLOTS {
                    state.market[slot] = Some(CardInstance::new(cid, inst_id));
                }
            }
        }
    }

    // Load initial player grids, dismissed piles, deck counts, and flags.
    if let Some(players_obj) = gd.get("players").and_then(|v| v.as_object()) {
        for (pid_str, pval) in players_obj {
            let pid = pid_str.parse::<u64>().map_err(|_| format!("bad pid {pid_str}"))?;
            let seat = *pid_to_seat.get(&pid).ok_or("pid not in playerorder")?;
            if parse_bool(pval.get("firstPlayer")) {
                state.first_player = seat as u8;
            }
            if parse_bool(pval.get("criticsChoice")) {
                state.critics_choice = Some(seat as u8);
            }
            deck_counts[seat] = pval.get("deck").and_then(val_usize).unwrap_or(0);
            sync_deck_len(&mut state, seat, deck_counts[seat]);

            if let Some(disp) = pval.get("display").and_then(|v| v.as_array()) {
                let mut cards_to_place: Vec<(usize, usize, GridCard)> = Vec::new();
                for c in disp {
                    if let Some((inst_id, cid)) = resolve_card_id(c, &mut id_cache) {
                        let loc = c.get("location").and_then(|v| v.as_str()).unwrap_or("");
                        if let Some(bga_slot) = parse_display_slot(loc) {
                            if let Some(slot_idx) = bga_slot_to_idx(bga_slot) {
                                let depth = c.get("locationArg").and_then(val_usize).unwrap_or(1);
                                let mut gc = GridCard::new(cid, inst_id);
                                gc.face_down = parse_bool(c.get("flipped"));
                                cards_to_place.push((slot_idx, depth, gc));
                            }
                        }
                    }
                }
                cards_to_place.sort_by_key(|&(s, d, _)| (s, d));
                for (s, _, gc) in cards_to_place {
                    state.players[seat].grid.stacks[s].push(gc);
                }
            }
            if let Some(dism) = pval.get("dismiss").and_then(|v| v.as_array()) {
                for c in dism {
                    if let Some((inst_id, cid)) = resolve_card_id(c, &mut id_cache) {
                        state.players[seat].dismissed.push(CardInstance::new(cid, inst_id));
                    }
                }
            }
        }
    }

    // If capture started mid-round in playerPerformAction, compute Round 1 Check Fame & Firefly
    // so our state matches BGA's initial Market phase seamlessly!
    if gd
        .get("gamestate")
        .and_then(|g| g.get("name"))
        .and_then(|n| n.as_str())
        == Some("playerPerformAction")
    {
        state.resolve_check_fame(&registry);
        if let Some(active_pid) = gd
            .get("gamestate")
            .and_then(|g| g.get("active_player"))
            .and_then(val_u64)
        {
            if let Some(&seat) = pid_to_seat.get(&active_pid) {
                state.active_player = seat as u8;
                state.phase = Phase::Market;
                state.subphase = SubPhase::MarketAction;
                if let Some(gs_args) = gd.get("gamestate").and_then(|g| g.get("args")) {
                    if let Some(rem_fame) = gs_args.get("iconFame").and_then(val_i16) {
                        let perf = gs_args.get("performedActions").and_then(val_usize).unwrap_or(0) as u8;
                        let tot = gs_args.get("totalActions").and_then(val_usize).unwrap_or(2) as u8;
                        // Verify initial spendable fame matches our Round 1 Check Fame + Firefly when performedActions == 0.
                        if perf <= 1 {
                            report.spendable_fame_total += 1;
                            if state.players[seat].spendable_fame == rem_fame {
                                report.spendable_fame_matched += 1;
                            } else {
                                report.mismatches.push(format!(
                                    "initial gamedatas spendable fame mismatch seat={seat}: ours={} bga={}",
                                    state.players[seat].spendable_fame, rem_fame
                                ));
                            }
                        }
                        state.players[seat].spendable_fame = rem_fame;
                        state.players[seat].actions_performed = perf;
                        state.players[seat].total_actions = tot;
                        state.players[seat].actions_remaining = tot.saturating_sub(perf.saturating_sub(1));
                    }
                }
            }
        }
    }

    let events = root
        .get("events")
        .and_then(|v| v.as_array())
        .ok_or("missing events array")?;

    let mut round_fame_count: usize = 0;
    let mut predicted_final_flip = false;
    let mut final_flip_triggered_this_round = false;
    let mut final_flip_activated_seen = false;
    let mut predicted_critics_choice: Option<u8> = state.critics_choice;
    let mut in_after_flip = false;
    let mut market_turn_seat: Option<usize> = if state.phase == Phase::Market {
        Some(state.active_player as usize)
    } else {
        None
    };

    for ev in events {
        let seq = ev.get("seq").and_then(val_u64).unwrap_or(0);
        let kind = ev.get("kind").and_then(|v| v.as_str()).unwrap_or("");

        match kind {
            "state" => {
                let sname = ev.get("stateName").and_then(|v| v.as_str()).unwrap_or("");
                let s_obj = ev.get("state");
                let s_args = s_obj.and_then(|s| s.get("args"));

                match sname {
                    "flipStart" => {
                        in_after_flip = false;
                        round_fame_count = 0;
                        final_flip_triggered_this_round = false;
                        final_flip_activated_seen = false;
                        market_turn_seat = None;
                        state.pending_after_flip_crows = [0; MAX_PLAYERS];
                        if state.final_flip_triggered {
                            state.is_final_flip = true;
                        }
                    }
                    "afterFlipStart" => {
                        in_after_flip = true;
                    }
                    "checkFame" => {
                        in_after_flip = false;
                    }
                    "marketStart" => {
                        in_after_flip = false;
                        market_turn_seat = None;
                        if state.phase != Phase::Market || state.subphase != SubPhase::MarketAction {
                            report.mismatches.push(format!(
                                "seq={seq} marketStart expected Phase::Market/MarketAction, got {:?}/{:?}",
                                state.phase, state.subphase
                            ));
                        }
                        state.undo_stack.clear();
                    }
                    "playerPerformAction" => {
                        if let Some(active_pid) = s_obj
                            .and_then(|s| s.get("active_player"))
                            .and_then(val_u64)
                        {
                            if let Some(&seat) = pid_to_seat.get(&active_pid) {
                                state.active_player = seat as u8;
                                let act_type = s_args
                                    .and_then(|a| a.get("action"))
                                    .and_then(|a| a.get("type"))
                                    .and_then(|t| t.as_str())
                                    .unwrap_or("");
                                match act_type {
                                    "MarketAction" => {
                                        if state.phase != Phase::Market
                                            || state.subphase != SubPhase::MarketAction
                                        {
                                            report.mismatches.push(format!(
                                                "seq={seq} MarketAction subphase mismatch seat={seat}: got {:?}/{:?}",
                                                state.phase, state.subphase
                                            ));
                                        }
                                        let perf = s_args
                                            .and_then(|a| a.get("performedActions"))
                                            .and_then(val_usize)
                                            .unwrap_or(0)
                                            as u8;
                                        let tot = s_args
                                            .and_then(|a| a.get("totalActions"))
                                            .and_then(val_usize)
                                            .unwrap_or(2)
                                            as u8;
                                        let expected_rem =
                                            tot.saturating_sub(perf.saturating_sub(1));
                                        if market_turn_seat != Some(seat) {
                                            market_turn_seat = Some(seat);
                                            state.players[seat].total_actions = tot;
                                            state.players[seat].actions_performed =
                                                perf.saturating_sub(1);
                                            state.players[seat].actions_remaining = expected_rem;
                                            state.undo_stack.clear();
                                        } else if state.players[seat].actions_remaining
                                            != expected_rem
                                        {
                                            report.mismatches.push(format!(
                                                "seq={seq} actions_remaining mismatch seat={seat}: ours={} bga={expected_rem}",
                                                state.players[seat].actions_remaining
                                            ));
                                        }
                                        if let Some(bga_fame) =
                                            s_args.and_then(|a| a.get("iconFame")).and_then(val_i16)
                                        {
                                            report.spendable_fame_total += 1;
                                            let ours = state.players[seat].spendable_fame;
                                            if ours == bga_fame {
                                                report.spendable_fame_matched += 1;
                                            } else {
                                                report.mismatches.push(format!(
                                                    "seq={seq} spendable iconFame mismatch seat={seat}: ours={ours} bga={bga_fame}"
                                                ));
                                            }
                                        }
                                    }
                                    "CrowAction" => {
                                        let expected = SubPhase::CrowHire {
                                            seat: seat as u8,
                                            during_after_flip: in_after_flip,
                                        };
                                        if state.subphase != expected {
                                            report.mismatches.push(format!(
                                                "seq={seq} CrowAction subphase mismatch seat={seat}: ours={:?} expected={expected:?}",
                                                state.subphase
                                            ));
                                        }
                                    }
                                    "DismissAction" => {
                                        let expected = SubPhase::PantherDismiss { seat: seat as u8 };
                                        if state.subphase != expected {
                                            report.mismatches.push(format!(
                                                "seq={seq} DismissAction subphase mismatch seat={seat}: ours={:?} expected={expected:?}",
                                                state.subphase
                                            ));
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    "playerPerformActionConfirm" => {
                        // Player's market actions are complete pending confirm/undo.
                    }
                    "cleanup" => {
                        if final_flip_triggered_this_round && !final_flip_activated_seen {
                            report.mismatches.push(format!(
                                "seq={seq} engine predicted finalFlipActivated this round but BGA did not emit it"
                            ));
                        }
                        market_turn_seat = None;
                        state.undo_stack.clear();
                    }
                    _ => {}
                }
            }
            "notif" => {
                let name = ev.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let args = ev.get("args");

                match name {
                    "cardRevealed" => {
                        if let Some(a) = args.and_then(|v| v.as_object()) {
                            let pid = a.get("playerId").and_then(val_u64).unwrap_or(0);
                            if let Some(&seat) = pid_to_seat.get(&pid) {
                                if let Some(card_v) = a.get("toonCard").or_else(|| a.get("toonCard1")) {
                                    if let Some((inst_id, cid)) = resolve_card_id(card_v, &mut id_cache) {
                                        let loc = card_v.get("location").and_then(|v| v.as_str()).unwrap_or("");
                                        if let Some(bga_slot) = parse_display_slot(loc) {
                                            if let Some(slot_idx) = bga_slot_to_idx(bga_slot) {
                                                let mut gc = GridCard::new(cid, inst_id);
                                                gc.face_down = parse_bool(card_v.get("flipped"));
                                                state.players[seat].grid.stacks[slot_idx].push(gc);
                                                deck_counts[seat] = deck_counts[seat].saturating_sub(1);
                                                sync_deck_len(&mut state, seat, deck_counts[seat]);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    "cardStacked" => {
                        if let Some(a) = args.and_then(|v| v.as_object()) {
                            let pid = a.get("playerId").and_then(val_u64).unwrap_or(0);
                            if let Some(&seat) = pid_to_seat.get(&pid) {
                                if let Some(card_v) = a.get("toonCard").or_else(|| a.get("toonCard1")) {
                                    if let Some((inst_id, cid)) = resolve_card_id(card_v, &mut id_cache) {
                                        let loc = card_v.get("location").and_then(|v| v.as_str()).unwrap_or("");
                                        if let Some(bga_slot) = parse_display_slot(loc) {
                                            if let Some(target_slot) = bga_slot_to_idx(bga_slot) {
                                                let existing = state.players[seat]
                                                    .grid
                                                    .remove_by_instance_id(inst_id);
                                                let gc = existing
                                                    .map(|(_, _, c)| c)
                                                    .unwrap_or_else(|| GridCard::new(cid, inst_id));
                                                state.players[seat].grid.stacks[target_slot].push(gc);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    "cardFlipped" => {
                        if let Some(a) = args.and_then(|v| v.as_object()) {
                            let pid = a.get("playerId").and_then(val_u64).unwrap_or(0);
                            if let Some(&seat) = pid_to_seat.get(&pid) {
                                if let Some(card_v) = a.get("toonCard1").or_else(|| a.get("toonCard")) {
                                    if let Some((inst_id, _)) = resolve_card_id(card_v, &mut id_cache) {
                                        if let Some((s_idx, d_idx)) =
                                            state.players[seat].grid.find_by_instance_id(inst_id)
                                        {
                                            if let Some(gc) =
                                                state.players[seat].grid.stacks[s_idx].get_mut(d_idx)
                                            {
                                                gc.face_down = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    "cardReturned" => {
                        if let Some(a) = args.and_then(|v| v.as_object()) {
                            let pid = a.get("playerId").and_then(val_u64).unwrap_or(0);
                            if let Some(&seat) = pid_to_seat.get(&pid) {
                                if let Some(card_v) = a.get("toonCard1").or_else(|| a.get("toonCard")) {
                                    if let Some((inst_id, _)) = resolve_card_id(card_v, &mut id_cache) {
                                        let _ = state.players[seat].grid.remove_by_instance_id(inst_id);
                                        deck_counts[seat] += 1;
                                        sync_deck_len(&mut state, seat, deck_counts[seat]);
                                    }
                                }
                            }
                        }
                    }
                    "toonCardMoved" => {
                        if let Some(a) = args.and_then(|v| v.as_object()) {
                            let pid = a.get("playerId").and_then(val_u64).unwrap_or(0);
                            if let Some(&seat) = pid_to_seat.get(&pid) {
                                if let Some(card_v) = a.get("toonCard") {
                                    let _ = resolve_card_id(card_v, &mut id_cache);
                                }
                                deck_counts[seat] += 1;
                                sync_deck_len(&mut state, seat, deck_counts[seat]);
                            }
                        }
                    }
                    "fameChecked" => {
                        if let Some(a) = args.and_then(|v| v.as_object()) {
                            let pid = a.get("playerId").and_then(val_u64).unwrap_or(0);
                            let bga_fame = a.get("fame").and_then(val_i16).unwrap_or(0);
                            if let Some(&seat) = pid_to_seat.get(&pid) {
                                let mut others_buf: [&PlayerGrid; MAX_PLAYERS] =
                                    [&state.players[0].grid; MAX_PLAYERS];
                                let mut other_len = 0usize;
                                for o in 0..num_players as usize {
                                    if o != seat {
                                        others_buf[other_len] = &state.players[o].grid;
                                        other_len += 1;
                                    }
                                }
                                let ctx = ScoreContext {
                                    market: &state.market,
                                    other_grids: &others_buf[..other_len],
                                    own_deck_remaining: deck_counts[seat],
                                    own_dismissed: &state.players[seat].dismissed,
                                };
                                let mut ours =
                                    score_player_grid(&registry, &state.players[seat].grid, &ctx);
                                if state.is_final_flip && state.critics_choice == Some(seat as u8) {
                                    ours += CRITICS_CHOICE_BONUS;
                                }

                                report.fame_checked_total += 1;
                                if ours == bga_fame {
                                    report.fame_checked_matched += 1;
                                } else {
                                    report.mismatches.push(format!(
                                        "seq={seq} fameChecked mismatch seat={seat} (pid={pid}, finalFlip={}): ours={ours} bga={bga_fame} deck_rem={}",
                                        state.is_final_flip, deck_counts[seat]
                                    ));
                                }

                                round_fame_count += 1;

                                // Once all players have been checked this round, invoke the engine's
                                // real `resolve_check_fame` (Final Flip, Critic's Choice, Firefly +2, AfterFlip).
                                if round_fame_count == num_players as usize && !state.is_final_flip {
                                    let prev_ff = state.final_flip_triggered;
                                    for s in 0..num_players as usize {
                                        state.players[s].spendable_fame = 0;
                                    }
                                    state.resolve_check_fame(&registry);
                                    if !prev_ff && state.final_flip_triggered {
                                        predicted_final_flip = true;
                                        final_flip_triggered_this_round = true;
                                        predicted_critics_choice = state.critics_choice;
                                    }
                                }
                            }
                        }
                    }
                    "finalFlipActivated" => {
                        final_flip_activated_seen = true;
                        report.final_flip_total += 1;
                        if predicted_final_flip {
                            report.final_flip_matched += 1;
                        } else {
                            report.mismatches.push(format!(
                                "seq={seq} finalFlipActivated fired but engine did not predict >=30 Fame"
                            ));
                        }
                    }
                    "criticsChoiceChanged" => {
                        if let Some(a) = args.and_then(|v| v.as_object()) {
                            let bga_seat = a
                                .get("playerId")
                                .and_then(val_u64)
                                .and_then(|pid| pid_to_seat.get(&pid).copied())
                                .map(|s| s as u8);
                            report.critics_choice_total += 1;
                            if predicted_critics_choice == bga_seat {
                                report.critics_choice_matched += 1;
                            } else {
                                report.mismatches.push(format!(
                                    "seq={seq} criticsChoiceChanged mismatch: ours={predicted_critics_choice:?} bga={bga_seat:?}"
                                ));
                            }
                            state.critics_choice = bga_seat;
                        }
                    }
                    "toonCardHired" => {
                        if let Some(a) = args.and_then(|v| v.as_object()) {
                            let pid = a.get("playerId").and_then(val_u64).unwrap_or(0);
                            let is_undo = parse_bool(a.get("isUndo"));
                            let source = a.get("source").and_then(|v| v.as_str()).unwrap_or("");
                            if let (Some(&seat), Some(card_v)) =
                                (pid_to_seat.get(&pid), a.get("toonCard"))
                            {
                                let Some((inst_id, cid)) = resolve_card_id(card_v, &mut id_cache) else {
                                    report.mismatches.push(format!("seq={seq} toonCardHired unresolved card"));
                                    continue;
                                };
                                {
                                    state.active_player = seat as u8;
                                    if is_undo {
                                        report.undo_actions_total += 1;
                                        match state.apply_action(&registry, Action::UndoLast) {
                                            Ok(()) => {
                                                let expected_slot = card_v
                                                    .get("locationArg")
                                                    .and_then(val_usize)
                                                    .unwrap_or(99);
                                                if state.market.get(expected_slot).and_then(|x| *x)
                                                    == Some(CardInstance::new(cid, inst_id))
                                                {
                                                    report.undo_actions_matched += 1;
                                                } else {
                                                    report.mismatches.push(format!(
                                                        "seq={seq} undo hire slot mismatch expected={expected_slot}"
                                                    ));
                                                }
                                                deck_counts[seat] =
                                                    deck_counts[seat].saturating_sub(1);
                                                sync_deck_len(&mut state, seat, deck_counts[seat]);
                                            }
                                            Err(e) => {
                                                report.mismatches.push(format!(
                                                    "seq={seq} undo hire illegal: {e:?}"
                                                ));
                                            }
                                        }
                                    } else {
                                        let slot = state
                                            .market
                                            .iter()
                                            .position(|m| {
                                                m.map(|c| c.instance_id == inst_id).unwrap_or(false)
                                            });
                                        if source == "CROW" {
                                            report.legal_actions_total += 1;
                                            if let Some(s) = slot {
                                                match state.is_action_legal(
                                                    &registry,
                                                    Action::CrowChoose(Some(s)),
                                                ) {
                                                    Ok(()) => {
                                                        report.legal_actions_matched += 1;
                                                        state.market[s] = None;
                                                        deck_counts[seat] += 1;
                                                        sync_deck_len(
                                                            &mut state,
                                                            seat,
                                                            deck_counts[seat],
                                                        );
                                                        if let SubPhase::CrowHire {
                                                            during_after_flip: true,
                                                            ..
                                                        } = state.subphase
                                                        {
                                                            state.pending_after_flip_crows[seat] =
                                                                state.pending_after_flip_crows[seat]
                                                                    .saturating_sub(1);
                                                            state.phase = Phase::Market;
                                                            state.subphase = SubPhase::MarketAction;
                                                        } else {
                                                            state.subphase = SubPhase::MarketAction;
                                                        }
                                                    }
                                                    Err(e) => {
                                                        report.mismatches.push(format!(
                                                            "seq={seq} crow hire illegal: {e:?}"
                                                        ));
                                                    }
                                                }
                                            } else {
                                                report.mismatches.push(format!(
                                                    "seq={seq} crow hire card {inst_id} not in market"
                                                ));
                                            }
                                        } else {
                                            // Standard MarketAction hire
                                            report.legal_actions_total += 1;
                                            if let Some(s) = slot {
                                                match state.apply_action(
                                                    &registry,
                                                    Action::HireMarketSlot(s),
                                                ) {
                                                    Ok(()) => {
                                                        report.legal_actions_matched += 1;
                                                        deck_counts[seat] += 1;
                                                        sync_deck_len(
                                                            &mut state,
                                                            seat,
                                                            deck_counts[seat],
                                                        );
                                                    }
                                                    Err(e) => {
                                                        report.mismatches.push(format!(
                                                            "seq={seq} market hire slot={s} illegal: {e:?} (fame={} rem={})",
                                                            state.players[seat].spendable_fame,
                                                            state.players[seat].actions_remaining
                                                        ));
                                                    }
                                                }
                                            } else {
                                                report.mismatches.push(format!(
                                                    "seq={seq} market hire card {inst_id} ({}) not in market",
                                                    registry.get(cid).name
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    "toonCardDismissed" => {
                        if let Some(a) = args.and_then(|v| v.as_object()) {
                            let pid = a.get("playerId").and_then(val_u64).unwrap_or(0);
                            let is_undo = parse_bool(a.get("isUndo"));
                            let source = a.get("source").and_then(|v| v.as_str()).unwrap_or("");
                            if let (Some(&seat), Some(card_v)) =
                                (pid_to_seat.get(&pid), a.get("toonCard"))
                            {
                                let Some((inst_id, cid)) = resolve_card_id(card_v, &mut id_cache) else {
                                    report.mismatches.push(format!("seq={seq} toonCardDismissed unresolved card"));
                                    continue;
                                };
                                {
                                    state.active_player = seat as u8;
                                    if is_undo {
                                        report.undo_actions_total += 1;
                                        match state.apply_action(&registry, Action::UndoLast) {
                                            Ok(()) => {
                                                report.undo_actions_matched += 1;
                                            }
                                            Err(e) => {
                                                report.mismatches.push(format!(
                                                    "seq={seq} undo dismiss illegal: {e:?}"
                                                ));
                                            }
                                        }
                                    } else if source == "MONGOOSE" {
                                        deck_counts[seat] = deck_counts[seat].saturating_sub(1);
                                        sync_deck_len(&mut state, seat, deck_counts[seat]);
                                        state.players[seat]
                                            .dismissed
                                            .push(CardInstance::new(cid, inst_id));
                                        if cid == CardId::CROW && !state.is_final_flip {
                                            state.pending_after_flip_crows[seat] += 1;
                                        }
                                    } else if source == "PANTHER" {
                                        report.legal_actions_total += 1;
                                        if let Some((s_idx, d_idx)) =
                                            state.players[seat].grid.find_by_instance_id(inst_id)
                                        {
                                            match state.apply_action(
                                                &registry,
                                                Action::TargetGridCard(Some((s_idx, d_idx))),
                                            ) {
                                                Ok(()) => report.legal_actions_matched += 1,
                                                Err(e) => report.mismatches.push(format!(
                                                    "seq={seq} panther dismiss illegal: {e:?}"
                                                )),
                                            }
                                        } else {
                                            report.mismatches.push(format!(
                                                "seq={seq} panther dismiss card {inst_id} not in grid"
                                            ));
                                        }
                                    } else if source == "MARKET ACTION" {
                                        report.legal_actions_total += 1;
                                        if let Some((s_idx, d_idx)) =
                                            state.players[seat].grid.find_by_instance_id(inst_id)
                                        {
                                            match state.apply_action(
                                                &registry,
                                                Action::DismissGridCard {
                                                    slot_idx: s_idx,
                                                    depth: d_idx,
                                                },
                                            ) {
                                                Ok(()) => report.legal_actions_matched += 1,
                                                Err(e) => report.mismatches.push(format!(
                                                    "seq={seq} market dismiss illegal: {e:?} (fame={} rem={})",
                                                    state.players[seat].spendable_fame,
                                                    state.players[seat].actions_remaining
                                                )),
                                            }
                                        } else {
                                            report.mismatches.push(format!(
                                                "seq={seq} market dismiss card {inst_id} not in grid"
                                            ));
                                        }
                                    } else {
                                        // Other automatic dismiss (e.g. Groundhog, Vulture, Donkey, Alligator)
                                        if let Some((_, _, gc)) =
                                            state.players[seat].grid.remove_by_instance_id(inst_id)
                                        {
                                            state.players[seat].dismissed.push(gc.to_instance());
                                        }
                                    }
                                }
                            }
                        }
                    }
                    "marketCardsDiscarded" => {
                        if let Some(cards) = args
                            .and_then(|v| v.get("cardsDiscarded"))
                            .and_then(|v| v.as_array())
                        {
                            for c in cards {
                                if let Some((inst_id, _)) = resolve_card_id(c, &mut id_cache) {
                                    for slot in &mut state.market {
                                        if slot.map(|x| x.instance_id == inst_id).unwrap_or(false) {
                                            *slot = None;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    "marketRefilled" => {
                        if let Some(cards) = args
                            .and_then(|v| v.get("newCards"))
                            .and_then(|v| v.as_array())
                        {
                            for c in cards {
                                if let Some((inst_id, cid)) = resolve_card_id(c, &mut id_cache) {
                                    let slot = c.get("locationArg").and_then(val_usize).unwrap_or(0);
                                    if slot < MARKET_SLOTS {
                                        state.market[slot] = Some(CardInstance::new(cid, inst_id));
                                    }
                                }
                            }
                        }
                    }
                    "marketRearranged" => {
                        if let Some(cards) = args
                            .and_then(|v| v.get("updatedCards"))
                            .and_then(|v| v.as_array())
                        {
                            // Sort our market using engine logic and verify rank order matches BGA!
                            state.sort_existing_market(&registry);
                            let mut bga_slots: [Option<(u16, CardId)>; MARKET_SLOTS] =
                                [None; MARKET_SLOTS];
                            for c in cards {
                                if let Some((inst_id, cid)) = resolve_card_id(c, &mut id_cache) {
                                    let slot = c.get("locationArg").and_then(val_usize).unwrap_or(0);
                                    if slot < MARKET_SLOTS {
                                        bga_slots[slot] = Some((inst_id, cid));
                                    }
                                }
                            }
                            let our_ranks: Vec<Option<u8>> = state
                                .market
                                .iter()
                                .map(|m| m.map(|c| registry.get(c.card).rank))
                                .collect();
                            let bga_ranks: Vec<Option<u8>> = bga_slots
                                .iter()
                                .map(|m| m.map(|(_, cid)| registry.get(cid).rank))
                                .collect();
                            report.market_sort_total += 1;
                            if our_ranks == bga_ranks {
                                report.market_sort_matched += 1;
                            } else {
                                report.mismatches.push(format!(
                                    "seq={seq} marketRearranged rank mismatch: ours={our_ranks:?} bga={bga_ranks:?}"
                                ));
                            }
                            // Sync exact instance IDs for duplicate-rank tie slots so subsequent hires match by ID.
                            for s in 0..MARKET_SLOTS {
                                state.market[s] =
                                    bga_slots[s].map(|(id, cid)| CardInstance::new(cid, id));
                            }
                        }
                    }
                    "cardsCollected" => {
                        if let Some(a) = args.and_then(|v| v.as_object()) {
                            let pid = a.get("playerId").and_then(val_u64).unwrap_or(0);
                            if let Some(&seat) = pid_to_seat.get(&pid) {
                                let collected = state.players[seat].grid.total_cards();
                                state.players[seat].grid.clear();
                                deck_counts[seat] += collected;
                                sync_deck_len(&mut state, seat, deck_counts[seat]);
                            }
                        }
                    }
                    "fameReset" => {
                        if let Some(a) = args.and_then(|v| v.as_object()) {
                            let pid = a.get("playerId").and_then(val_u64).unwrap_or(0);
                            if let Some(&seat) = pid_to_seat.get(&pid) {
                                state.players[seat].fame = 0;
                                state.players[seat].spendable_fame = 0;
                            }
                        }
                    }
                    "firstPlayerChanged" => {
                        if let Some(a) = args.and_then(|v| v.as_object()) {
                            let pid = a.get("playerId").and_then(val_u64).unwrap_or(0);
                            if let Some(&seat) = pid_to_seat.get(&pid) {
                                state.first_player = seat as u8;
                            }
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    Ok(report)
}

/// Keeps `state.players[seat].deck.len()` synced with BGA's exact unrevealed deck count
/// (for Capybara, Hippopotamus, and `< 4` manual dismiss checks).
fn sync_deck_len(state: &mut GameState, seat: usize, target_len: usize) {
    let deck = &mut state.players[seat].deck;
    while deck.len() > target_len {
        let _ = deck.pop_bottom();
    }
    while deck.len() < target_len {
        deck.push_bottom(CardInstance::new(CardId::MOSQUITO, 0));
    }
}
