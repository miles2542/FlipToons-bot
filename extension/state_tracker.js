(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  } else {
    root.FlipToonsStateTracker = api.FlipToonsStateTracker;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const S1_STARTERS = [1, 1, 2, 3, 4, 5];
  const S2_STARTERS = [101, 102, 102, 103, 104, 105];

  const S2_TOON_COUNTS = {
    106: 3, 107: 3, 108: 4, 109: 5, 110: 2,
    111: 3, 112: 2, 113: 2, 114: 2, 115: 2,
    116: 2, 117: 2, 118: 2, 119: 2, 120: 2,
    121: 2, 122: 2, 123: 2, 124: 2, 125: 1,
    126: 2, 127: 1, 128: 1, 129: 1, 130: 1,
  };

  const S1_TOON_COUNTS = {
    6: 3, 7: 2, 8: 3, 9: 2, 10: 4,
    11: 2, 12: 2, 13: 2, 14: 4, 15: 2,
    16: 2, 17: 2, 18: 2, 19: 2, 20: 2,
    21: 2, 22: 2, 23: 2, 24: 2, 25: 2,
    26: 1, 27: 2, 28: 2, 29: 1, 30: 1,
  };

  const NAME_TO_TYPE_ARG = {
    CATERPILLAR: 1, SKUNK: 2, DRAGONFLY: 3, BEE: 4, SNAIL: 5,
    OSTRICH: 6, EAGLE: 7, DONKEY: 8, BUTTERFLY: 9, DOG: 10,
    GOAT: 11, SHEEP: 12, CAMEL: 13, RABBIT: 14, HORSE: 15,
    SNAKE: 16, ELEPHANT: 17, ROOSTER: 18, CAT: 19, ALLIGATOR: 20,
    LION: 21, MONKEY: 22, PIG: 23, PEACOCK: 24, TURKEY: 25,
    BULL: 26, TIGER: 27, DEER: 28, BEAR: 29, COW: 30,
    LADYBUG: 101, MOSQUITO: 102, GRASSHOPPER: 103, SPIDER: 104, FIREFLY: 105,
    SALAMANDER: 106, GROUNDHOG: 107, RAT: 108, GOLDFISH: 109, MOLE: 110,
    HEN: 111, STARFISH: 112, RACCOON: 113, PANTHER: 114, OPOSSUM: 115,
    MONGOOSE: 116, CAPYBARA: 117, CROW: 118, COYOTE: 119, CLOWNFISH: 120,
    FOX: 121, CRAB: 122, SWORDFISH: 123, GORILLA: 124, VULTURE: 125,
    ZEBRA: 126, SHARK: 127, RHINOCEROS: 128, HIPPOPOTAMUS: 129, SLOTH: 130,
  };

  function parseBool(v) {
    if (typeof v === "boolean") return v;
    if (typeof v === "number") return v !== 0;
    if (typeof v === "string") return v === "1" || v.toLowerCase() === "true";
    return false;
  }

  function numOrNull(v) {
    if (v === null || v === undefined || v === "") return null;
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  }

  function starterSeasonOfTypeArg(ta) {
    if (ta >= 1 && ta <= 5) return "s1";
    if (ta >= 101 && ta <= 105) return "s2";
    return null;
  }

  function starterListForSeason(season) {
    return season === "s1" ? S1_STARTERS : S2_STARTERS;
  }

  // Parses "display-<playerId>-<slot>" where negative extra rows produce "--<abs>".
  function parseDisplaySlot(location) {
    if (typeof location !== "string" || !location.startsWith("display-")) return null;
    const rest = location.slice("display-".length);
    const dash = rest.indexOf("-");
    if (dash < 0) return null;
    const slot = Number(rest.slice(dash + 1));
    return Number.isInteger(slot) && slot >= -6 && slot <= 5 ? slot : null;
  }

  function mapStateToPhaseSubphase(stateName, stateObj, inAfterFlip) {
    // Real BGA tables dispatch all player decisions under playerPerformAction / playerTurn
    // with the concrete subphase encoded in stateObj.args.action.{type,source,actionArgs}.
    if (stateName === "playerPerformAction" || stateName === "playerTurn") {
      const act = stateObj && stateObj.args && stateObj.args.action;
      if (act && typeof act === "object") {
        const atype = String(act.type || "");
        const src = String(act.source || (stateObj.args && stateObj.args.source) || "").toUpperCase();
        if (atype === "CrowAction" || src === "CROW") {
          return { phase: inAfterFlip ? "after_flip" : "market", subphase: "crow_hire" };
        }
        if (atype === "DismissAction") {
          const cards = act.actionArgs && Array.isArray(act.actionArgs.toonCards) ? act.actionArgs.toonCards : [];
          const allowedDismissIds = cards
            .map((c) => numOrNull(c && c.id))
            .filter((id) => id !== null);
          if (src === "SKUNK") return { phase: "after_flip", subphase: "skunk_dismiss", allowedDismissIds };
          if (src === "BUTTERFLY") return { phase: "market", subphase: "butterfly_dismiss", allowedDismissIds };
          if (src === "ALLIGATOR") {
            let alligatorTargetSlot = null;
            if (cards.length > 0) {
              const bgaSlot = parseDisplaySlot(cards[0].location);
              if (bgaSlot !== null) alligatorTargetSlot = bgaSlot + 6;
            }
            return { phase: "after_market", subphase: "alligator_dismiss", alligatorTargetSlot, allowedDismissIds };
          }
          if (src === "PANTHER") {
            return { phase: inAfterFlip ? "after_flip" : "market", subphase: "panther_dismiss", allowedDismissIds };
          }
          // Forced AfterMarket dismissals (GROUNDHOG, DONKEY, VULTURE) are not free Panther dismisses.
          return null;
        }
        if (atype === "RaccoonAction" || src === "RACCOON") {
          return { phase: "market", subphase: "raccoon_hire" };
        }
        if (atype === "HorseAction" || src === "HORSE") {
          return { phase: "market", subphase: "horse_market_cycle" };
        }
        if (atype === "PigAction" || src === "PIG") {
          return { phase: "market", subphase: "pig_placement" };
        }
      }
      return { phase: "market", subphase: "market_action" };
    }
    switch (stateName) {
      case "playerCrowHire":
        return { phase: "market", subphase: "crow_hire" };
      case "playerAfterFlipCrowHire":
        return { phase: "after_flip", subphase: "crow_hire" };
      case "playerPantherDismiss":
        return { phase: "market", subphase: "panther_dismiss" };
      case "playerRaccoonHire":
        return { phase: "market", subphase: "raccoon_hire" };
      case "playerButterflyDismiss":
        return { phase: "market", subphase: "butterfly_dismiss" };
      case "playerSkunkDismiss":
        return { phase: "after_flip", subphase: "skunk_dismiss" };
      case "playerHorseMarketCycle":
        return { phase: "market", subphase: "horse_market_cycle" };
      case "playerPigPlacement":
        return { phase: "market", subphase: "pig_placement" };
      case "playerAlligatorDismiss":
        return { phase: "after_market", subphase: "alligator_dismiss" };
      default:
        return null;
    }
  }

  const FORCED_DISMISS_SOURCES = new Set(["VULTURE", "GROUNDHOG", "DONKEY"]);

  function extractForcedPrompt(stateName, stateObj, pidToSeat) {
    if (!stateObj || typeof stateObj !== "object") return null;
    const activePid =
      stateObj.active_player !== undefined && stateObj.active_player !== null
        ? String(stateObj.active_player)
        : null;
    const activeSeat = activePid && pidToSeat && pidToSeat.has(activePid) ? pidToSeat.get(activePid) : null;
    const sargs = (stateObj.args && typeof stateObj.args === "object") ? stateObj.args : {};

    // Case 1: Single or tied forced After-Market DismissAction (VULTURE, GROUNDHOG, DONKEY).
    const act = sargs.action && typeof sargs.action === "object" ? sargs.action : null;
    if (act && String(act.type || "") === "DismissAction") {
      const src = String(act.source || sargs.source || "").toUpperCase();
      if (FORCED_DISMISS_SOURCES.has(src)) {
        const cards =
          act.actionArgs && Array.isArray(act.actionArgs.toonCards) ? act.actionArgs.toonCards : [];
        const targets = cards
          .filter((c) => c && typeof c === "object")
          .map((c) => ({
            cardId: numOrNull(c.id),
            typeArg: numOrNull(c.type_arg !== undefined ? c.type_arg : c.typeArg),
            bgaSlot: parseDisplaySlot(c.location),
          }));
        return {
          kind: targets.length === 1 ? "forced_dismiss" : "forced_dismiss_choice",
          source: src,
          activeSeat,
          targets,
        };
      }
    }

    // Case 2: Multi-trigger action-order chooser ("You must choose an Action to resolve").
    const desc = String(stateObj.descriptionmyturn || stateObj.description || "");
    const rawActions = Array.isArray(sargs.actions)
      ? sargs.actions
      : Array.isArray(sargs.possibleActions)
      ? sargs.possibleActions
      : null;
    const isChooserState =
      /choose.*action|select.*action/i.test(String(stateName || "")) ||
      /choose an action/i.test(desc) ||
      (rawActions !== null && rawActions.length >= 2);
    if (isChooserState) {
      const options = rawActions
        ? rawActions
            .map((a) => String((a && (a.source || a.type)) || "").toUpperCase())
            .filter((s) => s.length > 0)
        : [];
      return {
        kind: "choose_trigger",
        source: null,
        activeSeat,
        options,
      };
    }
    return null;
  }

  class FlipToonsStateTracker {
    constructor() {
      this.reset();
    }

    marketSlotCount() {
      return this.season === "combined" ? 7 : 5;
    }

    emptyMarket() {
      return new Array(this.marketSlotCount()).fill(null);
    }

    reset() {
      this.season = "s2";
      this.round = 1;
      this.playerOrder = [];
      this.pidToSeat = new Map();
      this.playerNames = [];
      this.firstPlayer = 0;
      this.activePlayer = 0;
      this.criticsChoice = null;
      this.finalFlipTriggered = false;
      this.phase = "market";
      this.subphase = "market_action";
      this.market = this.emptyMarket();
      this.marketDiscard = [];
      this.players = [];
      // BGA cardStacked / cardReturned compress card payloads; cache full metadata by card instance id.
      this.cardMetaById = new Map();
      this.lastStateName = null;
      this.marketTurnSeat = null;
      this.inAfterFlip = false;
      this.alligatorTargetSlot = null;
      this.allowedDismissIds = null;
      this.lastForcedPrompt = null;
      this.seed = 42;
    }

    rememberCard(c) {
      if (!c || typeof c !== "object") return null;
      const id = numOrNull(c.id);
      let ta = numOrNull(c.typeArg);
      if (ta === null && id !== null && this.cardMetaById.has(id)) {
        ta = this.cardMetaById.get(id).type_arg;
      }
      if (ta === null && typeof c.name === "string") {
        const key = c.name.trim().toUpperCase();
        if (NAME_TO_TYPE_ARG[key] !== undefined) {
          ta = NAME_TO_TYPE_ARG[key];
        }
      }
      if (ta !== null && id !== null) {
        this.cardMetaById.set(id, {
          id,
          type_arg: ta,
          name: c.name || (this.cardMetaById.get(id) && this.cardMetaById.get(id).name) || null,
        });
      }
      if (ta === null) return null;
      return { id, type_arg: ta };
    }

    initFromGamedatas(gd, cardCatalog) {
      this.reset();
      if (!gd || typeof gd !== "object") return;

      if (cardCatalog && typeof cardCatalog === "object") {
        for (const k of Object.keys(cardCatalog)) {
          this.rememberCard(cardCatalog[k]);
        }
      }

      if (parseBool(gd.isCombiningGames)) {
        this.season = "combined";
      } else if (gd.baseGame === "fliptoons2") {
        this.season = "s2";
      } else {
        this.season = "s1";
      }
      this.market = this.emptyMarket();

      const gdPlayers = gd.players && typeof gd.players === "object" ? gd.players : {};
      const playerEntries = Object.entries(gdPlayers);
      const hasPlayerNo =
        playerEntries.length > 0 &&
        playerEntries.every(([, p]) => p && numOrNull(p.playerNo) !== null);
      // BGA's gamedatas.playerorder is rotated per viewer; playerNo defines canonical clockwise order.
      const order = hasPlayerNo
        ? playerEntries
            .sort((a, b) => numOrNull(a[1].playerNo) - numOrNull(b[1].playerNo))
            .map(([pid]) => String(pid))
        : Array.isArray(gd.playerorder)
        ? gd.playerorder.map((x) => String(x))
        : Object.keys(gdPlayers);
      this.playerOrder = order;
      this.pidToSeat.clear();
      this.playerNames = [];
      this.players = [];

      const defaultCombinedStarter = gd.baseGame === "fliptoons" ? "s1" : "s2";
      for (let seat = 0; seat < order.length; seat++) {
        const pid = order[seat];
        this.pidToSeat.set(pid, seat);
        const pdata = (gd.players && gd.players[pid]) || {};
        this.playerNames.push(pdata.name || `P${seat + 1}`);
        if (parseBool(pdata.firstPlayer)) this.firstPlayer = seat;
        if (parseBool(pdata.criticsChoice)) this.criticsChoice = seat;

        // In Combined mode on BGA, each player independently receives either S1 or S2 starters.
        let starterSeason = this.season === "s1" ? "s1" : this.season === "s2" ? "s2" : defaultCombinedStarter;
        let starterConfirmed = this.season !== "combined";
        if (this.season === "combined") {
          const seenCards = []
            .concat(Array.isArray(pdata.display) ? pdata.display : [])
            .concat(Array.isArray(pdata.dismiss) ? pdata.dismiss : []);
          for (const c of seenCards) {
            const ref = this.rememberCard(c);
            const det = ref ? starterSeasonOfTypeArg(ref.type_arg) : null;
            if (det) {
              starterSeason = det;
              starterConfirmed = true;
              break;
            }
          }
        }
        const starters = starterListForSeason(starterSeason);
        const ownedCounts = new Map();
        for (const ta of starters) {
          ownedCounts.set(ta, (ownedCounts.get(ta) || 0) + 1);
        }

        const pObj = {
          pid,
          starterSeason,
          starterConfirmed,
          fame: numOrNull(pdata.scoreAux) || 0,
          spendable_fame: numOrNull(pdata.scoreAux) || 0,
          actions_remaining: 2,
          total_actions: 2,
          acted_this_market: false,
          deckCount: numOrNull(pdata.deck) || 0,
          ownedCounts,
          grid: [],
          dismissed: [],
        };

        if (Array.isArray(pdata.display)) {
          for (const c of pdata.display) {
            const ref = this.rememberCard(c);
            const slot = parseDisplaySlot(c.location);
            if (ref && slot !== null) {
              pObj.grid.push({
                bga_slot: slot,
                depth: numOrNull(c.locationArg) || 1,
                type_arg: ref.type_arg,
                id: ref.id,
                face_down: parseBool(c.flipped),
              });
            }
          }
        }
        if (Array.isArray(pdata.dismiss)) {
          const starterSet = new Set(starters);
          for (const c of pdata.dismiss) {
            const ref = this.rememberCard(c);
            if (ref) {
              pObj.dismissed.push({ type_arg: ref.type_arg, id: ref.id });
              // Subtract dismissed starters on mid-game join so they aren't ghost-counted in deck.
              if (starterSet.has(ref.type_arg)) {
                const cur = pObj.ownedCounts.get(ref.type_arg) || 0;
                if (cur > 1) pObj.ownedCounts.set(ref.type_arg, cur - 1);
                else pObj.ownedCounts.delete(ref.type_arg);
              }
            }
          }
        }
        this.reconcileOwnedWithVisible(pObj);
        this.players.push(pObj);
      }

      const mSlots = this.marketSlotCount();
      if (Array.isArray(gd.display)) {
        for (const c of gd.display) {
          const ref = this.rememberCard(c);
          const slot = numOrNull(c.locationArg);
          if (ref && slot !== null && slot >= 0 && slot < mSlots) {
            this.market[slot] = { type_arg: ref.type_arg, id: ref.id };
          }
        }
      }
      if (Array.isArray(gd.discard)) {
        for (const c of gd.discard) {
          const ref = this.rememberCard(c);
          if (ref) this.marketDiscard.push(ref.type_arg);
        }
      }
      if (parseBool(gd.finalFlip)) {
        this.finalFlipTriggered = true;
      }

      const gdRound = numOrNull(gd.round) ?? numOrNull(gd.roundNumber);
      if (gdRound !== null && gdRound >= 1) {
        this.round = gdRound;
      } else if (this.players.length > 0) {
        // Estimate round on mid-game page refresh from minimum completed player activity
        // (stays 1 on Round 1 even if an earlier seat already acted).
        let minActivity = Infinity;
        for (const p of this.players) {
          const starterSet = new Set(starterListForSeason(p.starterSeason));
          let nonStarterOwned = 0;
          for (const [ta, cnt] of p.ownedCounts.entries()) {
            if (!starterSet.has(ta)) nonStarterOwned += cnt;
          }
          const activity = nonStarterOwned + (p.dismissed ? p.dismissed.length : 0);
          if (activity < minActivity) minActivity = activity;
        }
        if (Number.isFinite(minActivity) && minActivity > 0) {
          this.round = Math.min(10, 1 + Math.ceil(minActivity / 2));
        }
      }

      if (gd.gamestate) {
        const isDec = this.applyStateEvent(gd.gamestate.name, gd.gamestate, null);
        // On mid-Market page refresh, players strictly clockwise between firstPlayer and activePlayer already acted.
        if (isDec && this.phase === "market" && this.players.length > 0 && this.activePlayer !== this.firstPlayer) {
          const n = this.players.length;
          let s = this.firstPlayer;
          while (s !== this.activePlayer) {
            this.players[s].acted_this_market = true;
            s = (s + 1) % n;
          }
        }
      }
    }

    maybeConfirmStarterSeason(p, typeArg) {
      if (!p || this.season !== "combined" || p.starterConfirmed) return;
      const detected = starterSeasonOfTypeArg(typeArg);
      if (!detected) return;
      if (detected !== p.starterSeason) {
        for (const ta of starterListForSeason(p.starterSeason)) {
          const cur = p.ownedCounts.get(ta) || 0;
          if (cur > 1) p.ownedCounts.set(ta, cur - 1);
          else p.ownedCounts.delete(ta);
        }
        for (const ta of starterListForSeason(detected)) {
          p.ownedCounts.set(ta, (p.ownedCounts.get(ta) || 0) + 1);
        }
        p.starterSeason = detected;
      }
      p.starterConfirmed = true;
    }

    reconcileOwnedWithVisible(p) {
      // Ensure ownedCounts >= visible grid counts (e.g. mid-game join).
      const vis = new Map();
      for (const gc of p.grid) {
        this.maybeConfirmStarterSeason(p, gc.type_arg);
        vis.set(gc.type_arg, (vis.get(gc.type_arg) || 0) + 1);
      }
      for (const [ta, cnt] of vis.entries()) {
        if ((p.ownedCounts.get(ta) || 0) < cnt) {
          p.ownedCounts.set(ta, cnt);
        }
      }
    }

    incOwned(seat, typeArg, delta) {
      const p = this.players[seat];
      if (!p || typeArg === null) return;
      const next = Math.max(0, (p.ownedCounts.get(typeArg) || 0) + delta);
      if (next === 0) p.ownedCounts.delete(typeArg);
      else p.ownedCounts.set(typeArg, next);
    }

    applyNotif(name, args) {
      if (!args || typeof args !== "object") args = {};
      switch (name) {
        case "finalFlipActivated":
          this.finalFlipTriggered = true;
          break;
        case "firstPlayerChanged": {
          const pid = args.playerId !== undefined ? String(args.playerId) : null;
          if (pid && this.pidToSeat.has(pid)) {
            this.firstPlayer = this.pidToSeat.get(pid);
          }
          break;
        }
        case "criticsChoiceChanged": {
          const pid = args.playerId !== undefined && args.playerId !== null ? String(args.playerId) : null;
          this.criticsChoice = pid && this.pidToSeat.has(pid) ? this.pidToSeat.get(pid) : null;
          break;
        }
        case "fameChecked": {
          this.inAfterFlip = true;
          const pid = args.playerId !== undefined ? String(args.playerId) : null;
          if (pid && this.pidToSeat.has(pid)) {
            const seat = this.pidToSeat.get(pid);
            const fame = numOrNull(args.fame);
            if (fame !== null) {
              this.players[seat].fame = fame;
              this.players[seat].spendable_fame = fame;
            }
          }
          break;
        }
        case "fameReset": {
          for (const p of this.players) {
            p.fame = 0;
            p.spendable_fame = 0;
            p.acted_this_market = false;
            p.actions_remaining = 2;
            p.total_actions = 2;
          }
          this.marketTurnSeat = null;
          break;
        }
        case "cardRevealed": {
          const pid = args.playerId !== undefined ? String(args.playerId) : null;
          const card = args.toonCard1 || args.toonCard || args.card;
          if (pid && this.pidToSeat.has(pid) && card) {
            const seat = this.pidToSeat.get(pid);
            const ref = this.rememberCard(card);
            const slot = parseDisplaySlot(card.location);
            if (ref && slot !== null) {
              const p = this.players[seat];
              p.grid = p.grid.filter((g) => g.id !== ref.id);
              p.grid.push({
                bga_slot: slot,
                depth: numOrNull(card.locationArg) || 1,
                type_arg: ref.type_arg,
                id: ref.id,
                face_down: parseBool(card.flipped),
              });
              if (numOrNull(args.deckSize) !== null) p.deckCount = numOrNull(args.deckSize);
              this.reconcileOwnedWithVisible(p);
            }
          }
          break;
        }
        case "cardStacked": {
          const pid = args.playerId !== undefined ? String(args.playerId) : null;
          const card = args.toonCard1 || args.toonCard || args.card;
          if (pid && this.pidToSeat.has(pid) && card) {
            const seat = this.pidToSeat.get(pid);
            const ref = this.rememberCard(card);
            const slot = parseDisplaySlot(card.location);
            if (ref && slot !== null) {
              const p = this.players[seat];
              const existing = p.grid.find((g) => g.id === ref.id);
              const faceDown = existing ? existing.face_down : parseBool(card.flipped);
              p.grid = p.grid.filter((g) => g.id !== ref.id);
              p.grid.push({
                bga_slot: slot,
                depth: numOrNull(card.locationArg) || 1,
                type_arg: ref.type_arg,
                id: ref.id,
                face_down: faceDown,
              });
            }
          }
          break;
        }
        case "cardFlipped": {
          const pid = args.playerId !== undefined ? String(args.playerId) : null;
          const card = args.toonCard1 || args.toonCard || args.card;
          if (pid && this.pidToSeat.has(pid) && card) {
            const seat = this.pidToSeat.get(pid);
            const ref = this.rememberCard(card);
            if (ref) {
              const gc = this.players[seat].grid.find((g) => g.id === ref.id);
              if (gc) gc.face_down = true;
            }
          }
          break;
        }
        case "cardReturned": {
          const pid = args.playerId !== undefined ? String(args.playerId) : null;
          const card = args.toonCard1 || args.toonCard || args.card;
          if (pid && this.pidToSeat.has(pid) && card) {
            const seat = this.pidToSeat.get(pid);
            const ref = this.rememberCard(card);
            if (ref) {
              this.players[seat].grid = this.players[seat].grid.filter((g) => g.id !== ref.id);
              if (numOrNull(args.deckSize) !== null) {
                this.players[seat].deckCount = numOrNull(args.deckSize);
              }
            }
          }
          break;
        }
        case "toonCardMoved": {
          const pid = args.playerId !== undefined ? String(args.playerId) : null;
          const card = args.toonCard || args.card;
          if (pid && this.pidToSeat.has(pid) && card) {
            const seat = this.pidToSeat.get(pid);
            const ref = this.rememberCard(card);
            if (ref) {
              this.incOwned(seat, ref.type_arg, 1);
              if (numOrNull(args.deckSize) !== null) {
                this.players[seat].deckCount = numOrNull(args.deckSize);
              }
            }
          }
          break;
        }
        case "toonCardHired": {
          const pid = args.playerId !== undefined ? String(args.playerId) : null;
          const card = args.toonCard || args.card;
          const isUndo = parseBool(args.isUndo);
          if (pid && this.pidToSeat.has(pid) && card) {
            const seat = this.pidToSeat.get(pid);
            const ref = this.rememberCard(card);
            if (ref) {
              if (isUndo) {
                this.incOwned(seat, ref.type_arg, -1);
                const slot = numOrNull(card.locationArg);
                if (card.location === "display" && slot !== null && slot >= 0 && slot < this.marketSlotCount()) {
                  this.market[slot] = { type_arg: ref.type_arg, id: ref.id };
                }
              } else {
                this.incOwned(seat, ref.type_arg, 1);
                for (let s = 0; s < this.market.length; s++) {
                  if (this.market[s] && this.market[s].id === ref.id) {
                    this.market[s] = null;
                  }
                }
                // If hired from a dismissed pile (Raccoon), remove from that dismissed pile.
                for (const p of this.players) {
                  const idx = p.dismissed.findIndex((d) => d.id === ref.id);
                  if (idx >= 0) {
                    p.dismissed.splice(idx, 1);
                    break;
                  }
                }
              }
              if (String(args.source || "").toUpperCase() === "MARKET ACTION") {
                const cost = numOrNull(args.iconFame);
                if (isUndo) {
                  if (cost !== null) this.players[seat].spendable_fame += cost;
                  this.players[seat].actions_remaining = Math.min(
                    this.players[seat].total_actions || 2,
                    this.players[seat].actions_remaining + 1
                  );
                } else {
                  if (cost !== null) {
                    this.players[seat].spendable_fame = Math.max(0, this.players[seat].spendable_fame - cost);
                  }
                  this.players[seat].actions_remaining = Math.max(0, this.players[seat].actions_remaining - 1);
                }
              }
              if (numOrNull(args.deckSize) !== null) {
                this.players[seat].deckCount = numOrNull(args.deckSize);
              }
            }
          }
          break;
        }
        case "toonCardDismissed": {
          const pid = args.playerId !== undefined ? String(args.playerId) : null;
          const card = args.toonCard || args.card;
          const isUndo = parseBool(args.isUndo);
          if (pid && this.pidToSeat.has(pid) && card) {
            const seat = this.pidToSeat.get(pid);
            const ref = this.rememberCard(card);
            if (ref) {
              const p = this.players[seat];
              if (isUndo) {
                const idx = p.dismissed.findIndex((d) => d.id === ref.id);
                if (idx >= 0) p.dismissed.splice(idx, 1);
                this.incOwned(seat, ref.type_arg, 1);
                const slot = parseDisplaySlot(card.location);
                if (slot !== null) {
                  p.grid.push({
                    bga_slot: slot,
                    depth: numOrNull(card.locationArg) || 1,
                    type_arg: ref.type_arg,
                    id: ref.id,
                    face_down: parseBool(card.flipped),
                  });
                }
              } else {
                this.maybeConfirmStarterSeason(p, ref.type_arg);
                p.grid = p.grid.filter((g) => g.id !== ref.id);
                p.dismissed.push({ type_arg: ref.type_arg, id: ref.id });
                this.incOwned(seat, ref.type_arg, -1);
              }
              if (String(args.source || "").toUpperCase() === "MARKET ACTION") {
                const cost = numOrNull(args.iconFame);
                if (isUndo) {
                  if (cost !== null) p.spendable_fame += cost;
                  p.actions_remaining = Math.min(p.total_actions || 2, p.actions_remaining + 1);
                } else {
                  if (cost !== null) p.spendable_fame = Math.max(0, p.spendable_fame - cost);
                  p.actions_remaining = Math.max(0, p.actions_remaining - 1);
                }
              }
            }
          }
          break;
        }
        case "marketCardsDiscarded": {
          const cards = Array.isArray(args.toonCards) ? args.toonCards : [];
          for (const c of cards) {
            const ref = this.rememberCard(c);
            if (ref) {
              this.marketDiscard.push(ref.type_arg);
              for (let s = 0; s < this.market.length; s++) {
                if (this.market[s] && this.market[s].id === ref.id) {
                  this.market[s] = null;
                }
              }
            }
          }
          break;
        }
        case "marketRefilled":
        case "marketRearranged": {
          const cards = Array.isArray(args.toonCards)
            ? args.toonCards
            : args.toonCard
            ? [args.toonCard]
            : [];
          const mSlots = this.marketSlotCount();
          if (name === "marketRearranged") {
            this.market = this.emptyMarket();
          }
          for (const c of cards) {
            const ref = this.rememberCard(c);
            const slot = numOrNull(c.locationArg);
            if (ref && slot !== null && slot >= 0 && slot < mSlots) {
              this.market[slot] = { type_arg: ref.type_arg, id: ref.id };
            }
          }
          break;
        }
        case "marketDeckShuffled": {
          this.marketDiscard = [];
          break;
        }
        case "cardsCollected": {
          for (const p of this.players) {
            p.grid = [];
          }
          break;
        }
        case "pigAddedToDeck": {
          const pid = args.playerId !== undefined && args.playerId !== null ? String(args.playerId) : null;
          if (pid && this.pidToSeat.has(pid)) {
            this.incOwned(this.pidToSeat.get(pid), 23, 1);
          }
          break;
        }
        default:
          break;
      }
    }

    applyLogEntry(log, args) {
      // Firefly +2 triggers at marketStart via gameLog without a second fameChecked.
      if (args && args.iconToonCard1 === "FIREFLY" && args.playerId !== undefined) {
        const pid = String(args.playerId);
        if (this.pidToSeat.has(pid)) {
          const seat = this.pidToSeat.get(pid);
          const bonus = numOrNull(args.iconFame2) || 2;
          this.players[seat].spendable_fame += bonus;
        }
      }
    }

    syncFromBoardSnapshot(board) {
      if (!board || typeof board !== "object") return;
      if (parseBool(board.finalFlip)) {
        this.finalFlipTriggered = true;
      }
      if (board.market && Array.isArray(board.market.display)) {
        const mSlots = this.marketSlotCount();
        const nextMarket = this.emptyMarket();
        for (const c of board.market.display) {
          const ref = this.rememberCard(c);
          const slot = numOrNull(c.locationArg);
          if (ref && slot !== null && slot >= 0 && slot < mSlots) {
            nextMarket[slot] = { type_arg: ref.type_arg, id: ref.id };
          }
        }
        this.market = nextMarket;
      }
      if (board.players && typeof board.players === "object") {
        for (const pid of Object.keys(board.players)) {
          if (!this.pidToSeat.has(pid)) continue;
          const seat = this.pidToSeat.get(pid);
          const bp = board.players[pid];
          const p = this.players[seat];
          if (Array.isArray(bp.display)) {
            const nextGrid = [];
            for (const c of bp.display) {
              const ref = this.rememberCard(c);
              const slot = parseDisplaySlot(c.location);
              if (ref && slot !== null) {
                nextGrid.push({
                  bga_slot: slot,
                  depth: numOrNull(c.locationArg) || 1,
                  type_arg: ref.type_arg,
                  id: ref.id,
                  face_down: parseBool(c.flipped),
                });
              }
            }
            p.grid = nextGrid;
            this.reconcileOwnedWithVisible(p);
          }
          if (Array.isArray(bp.dismiss)) {
            const nextDismiss = [];
            for (const c of bp.dismiss) {
              const ref = this.rememberCard(c);
              if (ref) nextDismiss.push({ type_arg: ref.type_arg, id: ref.id });
            }
            p.dismissed = nextDismiss;
          }
          if (numOrNull(bp.deckCount) !== null) {
            p.deckCount = numOrNull(bp.deckCount);
          }
        }
      }
    }

    applyStateEvent(stateName, stateObj, board) {
      this.lastStateName = stateName;
      if (stateName === "roundStart") {
        this.round += 1;
        this.marketTurnSeat = null;
        this.inAfterFlip = false;
        for (const p of this.players) {
          p.acted_this_market = false;
        }
      } else if (stateName === "flip" || stateName === "afterFlipStart") {
        this.inAfterFlip = true;
      } else if (stateName === "marketStart") {
        this.inAfterFlip = false;
      } else if (stateName === "gameEnd") {
        this.finalFlipTriggered = false;
        this.inAfterFlip = false;
      }

      if (board) {
        this.syncFromBoardSnapshot(board);
      }

      const mapped = mapStateToPhaseSubphase(stateName, stateObj, this.inAfterFlip);
      if (!mapped) {
        this.lastForcedPrompt = extractForcedPrompt(stateName, stateObj, this.pidToSeat);
        return false;
      }
      this.lastForcedPrompt = null;

      if (mapped.phase === "market" && mapped.subphase === "market_action") {
        this.inAfterFlip = false;
      }
      this.phase = mapped.phase;
      this.subphase = mapped.subphase;
      this.alligatorTargetSlot =
        mapped.alligatorTargetSlot !== undefined ? mapped.alligatorTargetSlot : null;
      this.allowedDismissIds =
        Array.isArray(mapped.allowedDismissIds) && mapped.allowedDismissIds.length > 0
          ? new Set(mapped.allowedDismissIds)
          : null;

      const activePid = stateObj && stateObj.active_player !== undefined && stateObj.active_player !== null
        ? String(stateObj.active_player)
        : board && board.activePlayer
        ? String(board.activePlayer)
        : null;
      if (activePid && this.pidToSeat.has(activePid)) {
        const seat = this.pidToSeat.get(activePid);
        if (this.marketTurnSeat !== null && this.marketTurnSeat !== seat && this.phase === "market") {
          this.players[this.marketTurnSeat].acted_this_market = true;
        }
        this.activePlayer = seat;
        if (this.phase === "market") {
          this.marketTurnSeat = seat;
          this.players[seat].acted_this_market = false;
        }

        const sargs = (stateObj && stateObj.args) || {};
        const remFame = numOrNull(sargs.iconFame);
        if (remFame !== null) {
          this.players[seat].spendable_fame = remFame;
        }
        // BGA performedActions is 1-based (1 => 0 actions spent so far).
        const perf = numOrNull(sargs.performedActions);
        const tot = numOrNull(sargs.totalActions);
        if (tot !== null) this.players[seat].total_actions = tot;
        if (perf !== null) {
          const totalAct = this.players[seat].total_actions || 2;
          this.players[seat].actions_remaining = Math.max(0, totalAct - Math.max(0, perf - 1));
        }
      }
      return true;
    }

    buildUnseenToonDeck() {
      const base = new Map();
      if (this.season === "s1" || this.season === "combined") {
        for (const [k, v] of Object.entries(S1_TOON_COUNTS)) base.set(Number(k), v);
      }
      if (this.season === "s2" || this.season === "combined") {
        for (const [k, v] of Object.entries(S2_TOON_COUNTS)) base.set(Number(k), v);
      }
      const dec = (ta) => {
        if (!base.has(ta)) return;
        const c = base.get(ta);
        if (c > 1) base.set(ta, c - 1);
        else base.delete(ta);
      };
      for (const m of this.market) {
        if (m) dec(m.type_arg);
      }
      for (const ta of this.marketDiscard) dec(ta);
      for (const p of this.players) {
        for (const [ta, cnt] of p.ownedCounts.entries()) {
          for (let i = 0; i < cnt; i++) dec(ta);
        }
        for (const d of p.dismissed) dec(d.type_arg);
      }
      const out = [];
      for (const [ta, cnt] of base.entries()) {
        for (let i = 0; i < cnt; i++) out.push(ta);
      }
      return out;
    }

    buildUndrawnDeck(p) {
      const rem = new Map(p.ownedCounts);
      for (const gc of p.grid) {
        const cur = rem.get(gc.type_arg) || 0;
        if (cur > 1) rem.set(gc.type_arg, cur - 1);
        else rem.delete(gc.type_arg);
      }
      const out = [];
      for (const [ta, cnt] of rem.entries()) {
        for (let i = 0; i < cnt; i++) out.push(ta);
      }
      return out;
    }

    isDecisionState(stateName, stateObj) {
      return mapStateToPhaseSubphase(stateName, stateObj, this.inAfterFlip) !== null;
    }

    toAdvisorStateInput() {
      const out = {
        season: this.season,
        round: this.round,
        phase: this.phase,
        subphase: this.subphase,
        active_player: this.activePlayer,
        first_player: this.firstPlayer,
        critics_choice: this.criticsChoice,
        final_flip_triggered: this.finalFlipTriggered,
        market: this.market.map((m) => (m ? { type_arg: m.type_arg, id: m.id } : null)),
        toon_deck: this.buildUnseenToonDeck(),
        players: this.players.map((p, seat) => {
          const restrictDismiss =
            seat === this.activePlayer &&
            this.allowedDismissIds !== null &&
            (this.subphase === "panther_dismiss" ||
              this.subphase === "skunk_dismiss" ||
              this.subphase === "butterfly_dismiss" ||
              this.subphase === "alligator_dismiss");
          return {
            fame: p.fame,
            spendable_fame: p.spendable_fame,
            actions_remaining: p.actions_remaining,
            total_actions: p.total_actions,
            acted_this_market: p.acted_this_market,
            deck: this.buildUndrawnDeck(p),
            dismissed: p.dismissed.map((d) => ({ type_arg: d.type_arg, id: d.id })),
            grid: p.grid.map((g) => ({
              bga_slot: g.bga_slot,
              depth: g.depth,
              type_arg: g.type_arg,
              id: g.id,
              face_down:
                g.face_down ||
                (restrictDismiss &&
                  g.id !== null &&
                  g.id !== undefined &&
                  !this.allowedDismissIds.has(g.id)),
            })),
          };
        }),
        seed: this.seed,
      };
      if (this.alligatorTargetSlot !== null) {
        out.alligator_target_slot = this.alligatorTargetSlot;
      }
      return out;
    }
  }

  return { FlipToonsStateTracker, parseDisplaySlot };
});
