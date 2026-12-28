(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  }
  if (root && typeof root === "object") {
    root.FlipToonsAdvisorController = api;
  }
  if (typeof window !== "undefined" && window && typeof window === "object") {
    window.FlipToonsAdvisorController = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : typeof window !== "undefined" ? window : this, function () {
  "use strict";

  const SETTINGS_STORAGE_KEY = "ft_advisor_settings_v1";
  const RECENT_GAMES_STORAGE_KEY = "ft_advisor_recent_games_v1";
  const MARKET_PRICES_5 = Object.freeze([3, 4, 7, 10, 15]);
  const MARKET_PRICES_7 = Object.freeze([3, 3, 4, 7, 10, 15, 15]);
  const MARKET_PRICES = MARKET_PRICES_5;
  const SUPPORTED_SEASONS = new Set(["s1", "s2", "combined"]);
  const MAX_DEBUG_ENTRIES = 80;
  const VALID_OPPONENT_MODES = new Set(["outlook", "best", "autofold"]);
  const VALID_RECENT_GAME_LIMITS = new Set([3, 5, 10]);
  const DEEP_SEARCH_ANYTIME_BUDGET_MS = 120000;
  const TRIGGERED_SUBSTEP_KINDS = new Set([
    "crow_hire",
    "target_dismiss",
    "raccoon_hire",
    "pig_place",
  ]);
  const CLOCK_PRESSURE_THRESHOLD_SEC = 10;
  const MATERIALITY_WIN_PP = 2.0;
  const MATERIALITY_SETTLED_WIN_PP = 0.5;
  const MATERIALITY_FLIP_EV = 2.0;
  const MATERIALITY_SETTLED_FLIP_EV = 0.5;
  const SATURATED_WIN_LOW = 0.05;
  const SATURATED_WIN_HIGH = 0.95;

  const DEFAULT_SETTINGS = Object.freeze({
    opponentTurns: "outlook",
    boardHighlights: true,
    deepSearch: true,
    deepBudgetMs: DEEP_SEARCH_ANYTIME_BUDGET_MS,
    followSeat: null,
    recentGamesLimit: 3,
  });

  const UNSUPPORTED_MESSAGE =
    "Multiplayer (2P–4P+) only — Solo mode is not supported";

  const TYPE_ARG_TO_NAME = Object.freeze({
    1: "Caterpillar", 2: "Skunk", 3: "Dragonfly", 4: "Bee", 5: "Snail",
    6: "Ostrich", 7: "Eagle", 8: "Donkey", 9: "Butterfly", 10: "Dog",
    11: "Goat", 12: "Sheep", 13: "Camel", 14: "Rabbit", 15: "Horse",
    16: "Snake", 17: "Elephant", 18: "Rooster", 19: "Cat", 20: "Alligator",
    21: "Lion", 22: "Monkey", 23: "Pig", 24: "Peacock", 25: "Turkey",
    26: "Bull", 27: "Tiger", 28: "Deer", 29: "Bear", 30: "Cow",
    101: "Ladybug", 102: "Mosquito", 103: "Grasshopper", 104: "Spider", 105: "Firefly",
    106: "Salamander", 107: "Groundhog", 108: "Rat", 109: "Goldfish", 110: "Mole",
    111: "Hen", 112: "Starfish", 113: "Raccoon", 114: "Panther", 115: "Opossum",
    116: "Mongoose", 117: "Capybara", 118: "Crow", 119: "Coyote", 120: "Clownfish",
    121: "Fox", 122: "Crab", 123: "Swordfish", 124: "Gorilla", 125: "Vulture",
    126: "Zebra", 127: "Shark", 128: "Rhinoceros", 129: "Hippopotamus", 130: "Sloth",
  });

  const GRID_SLOT_NAMES = Object.freeze({
    0: "top-left",
    1: "top-mid",
    2: "top-right",
    3: "bottom-left",
    4: "bottom-mid",
    5: "bottom-right",
    "-1": "extra-right",
    "-2": "extra-mid",
    "-3": "extra-left",
    "-4": "extra-row-2 right",
    "-5": "extra-row-2 mid",
    "-6": "extra-row-2 left",
  });

  function ordinal(n) {
    if (n === 1) return "1st";
    if (n === 2) return "2nd";
    if (n === 3) return "3rd";
    return `${n}th`;
  }

  function cardNameFor(typeArg, explicitName) {
    if (typeof explicitName === "string" && explicitName.trim().length > 0) {
      return explicitName.trim();
    }
    if (typeArg !== null && typeArg !== undefined && TYPE_ARG_TO_NAME[typeArg]) {
      return TYPE_ARG_TO_NAME[typeArg];
    }
    return "Card";
  }

  function gridPositionLabel(bgaSlot) {
    if (bgaSlot === null || bgaSlot === undefined) return "grid";
    const key = String(bgaSlot);
    return GRID_SLOT_NAMES[key] || "grid";
  }

  function getPlayerName(seat, playerNames) {
    if (
      seat !== null &&
      seat !== undefined &&
      Array.isArray(playerNames) &&
      typeof playerNames[seat] === "string" &&
      playerNames[seat].trim().length > 0
    ) {
      return playerNames[seat].trim();
    }
    if (seat !== null && seat !== undefined && Number.isInteger(seat)) {
      return `Player ${seat + 1}`;
    }
    return "Opponent";
  }

  function createDefaultStorage() {
    try {
      if (typeof localStorage !== "undefined" && localStorage) {
        return {
          getItem: (k) => {
            try {
              return localStorage.getItem(k);
            } catch (_) {
              return null;
            }
          },
          setItem: (k, v) => {
            try {
              localStorage.setItem(k, v);
            } catch (_) {}
          },
        };
      }
    } catch (_) {}
    const mem = new Map();
    return {
      getItem: (k) => (mem.has(k) ? mem.get(k) : null),
      setItem: (k, v) => {
        mem.set(k, String(v));
      },
    };
  }

  function sanitizeSettings(raw) {
    const out = Object.assign({}, DEFAULT_SETTINGS);
    if (!raw || typeof raw !== "object") return out;
    if (VALID_OPPONENT_MODES.has(raw.opponentTurns)) {
      out.opponentTurns = raw.opponentTurns;
    }
    if (typeof raw.boardHighlights === "boolean") {
      out.boardHighlights = raw.boardHighlights;
    }
    if (typeof raw.deepSearch === "boolean") {
      out.deepSearch = raw.deepSearch;
    } else if (raw.deepBudgetMs !== undefined && raw.deepBudgetMs !== null) {
      const budget = Number(raw.deepBudgetMs);
      if (Number.isFinite(budget)) {
        out.deepSearch = budget > 0;
      }
    }
    out.deepBudgetMs = out.deepSearch ? DEEP_SEARCH_ANYTIME_BUDGET_MS : 0;
    if (raw.followSeat === null || raw.followSeat === undefined) {
      out.followSeat = null;
    } else if (Number.isInteger(Number(raw.followSeat)) && Number(raw.followSeat) >= 0) {
      out.followSeat = Number(raw.followSeat);
    }
    if (raw.recentGamesLimit !== undefined && raw.recentGamesLimit !== null) {
      const lim = Number(raw.recentGamesLimit);
      if (VALID_RECENT_GAME_LIMITS.has(lim)) {
        out.recentGamesLimit = lim;
      }
    }
    return out;
  }

  function marketPricesForState(state) {
    return state && state.season === "combined" ? MARKET_PRICES_7 : MARKET_PRICES_5;
  }

  function isUnsupportedState(state) {
    if (!state || typeof state !== "object") return false;
    if (state.season && !SUPPORTED_SEASONS.has(state.season)) return true;
    if (!Array.isArray(state.players) || state.players.length < 2) return true;
    return false;
  }

  function actionsEqual(a, b) {
    if (a === b) return true;
    if (!a || !b) return false;
    if (a.kind !== b.kind) return false;
    switch (a.kind) {
      case "hire":
      case "crow_hire":
        return a.slot === b.slot;
      case "dismiss":
      case "target_dismiss":
        return a.bga_slot === b.bga_slot && (a.depth ?? null) === (b.depth ?? null);
      case "raccoon_hire":
        return a.target_seat === b.target_seat && a.type_arg === b.type_arg;
      case "horse_cycle":
        return Boolean(a.discard) === Boolean(b.discard);
      case "pig_place":
        return (a.target_seat ?? null) === (b.target_seat ?? null);
      case "pass":
      case "skip":
      case "undo":
        return true;
      default:
        return a.label === b.label;
    }
  }

  function sequencesEqual(seqA, seqB) {
    const a = Array.isArray(seqA) ? seqA : [];
    const b = Array.isArray(seqB) ? seqB : [];
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (!actionsEqual(a[i], b[i])) return false;
    }
    return true;
  }

  function targetsCollide(a, b) {
    if (!a || !b) return false;
    if (actionsEqual(a, b)) return true;
    if (
      (a.kind === "hire" || a.kind === "crow_hire") &&
      (b.kind === "hire" || b.kind === "crow_hire")
    ) {
      return a.slot !== undefined && a.slot !== null && a.slot === b.slot;
    }
    if (
      (a.kind === "dismiss" || a.kind === "target_dismiss") &&
      (b.kind === "dismiss" || b.kind === "target_dismiss")
    ) {
      return (
        a.bga_slot !== undefined &&
        a.bga_slot !== null &&
        a.bga_slot === b.bga_slot &&
        (a.depth ?? null) === (b.depth ?? null)
      );
    }
    return false;
  }

  function isMultiSelectAction(action) {
    if (!action || typeof action !== "object") return false;
    if (action.kind === "horse_cycle") return true;
    if (action.multi_select === true) return true;
    if (Array.isArray(action.slots) && action.slots.length > 1) return true;
    return false;
  }

  function evaluateMateriality(planA, planB, refPlanA, opts) {
    const options = opts || {};
    const winThresholdPp = Number.isFinite(options.winThresholdPp)
      ? Number(options.winThresholdPp)
      : MATERIALITY_WIN_PP;
    const evThreshold = Number.isFinite(options.evThreshold)
      ? Number(options.evThreshold)
      : MATERIALITY_FLIP_EV;
    const exactPmf = Boolean(options.exactPmf);
    const baseline = refPlanA || planA;
    if (!baseline || !planB) {
      return {
        isMaterial: false,
        deltaWinPp: 0,
        deltaFlipEv: 0,
        isSaturated: false,
        metric: "win_prob",
      };
    }
    const baseWin = Number(baseline.win_prob);
    const nextWin = Number(planB.win_prob);
    const hasValidWin = Number.isFinite(baseWin) && Number.isFinite(nextWin);
    const deltaWinPp = hasValidWin ? (nextWin - baseWin) * 100 : 0;

    const baseEv =
      baseline.flip_ev && Number.isFinite(baseline.flip_ev.mean_fame)
        ? Number(baseline.flip_ev.mean_fame)
        : null;
    const nextEv =
      planB.flip_ev && Number.isFinite(planB.flip_ev.mean_fame)
        ? Number(planB.flip_ev.mean_fame)
        : null;
    const deltaFlipEv = baseEv !== null && nextEv !== null ? nextEv - baseEv : 0;

    const isSaturated =
      !hasValidWin || baseWin < SATURATED_WIN_LOW || baseWin > SATURATED_WIN_HIGH;

    const winPass = hasValidWin && (exactPmf ? deltaWinPp > 0 : deltaWinPp >= winThresholdPp);
    const evPass = isSaturated && (exactPmf ? deltaFlipEv > 0 : deltaFlipEv >= evThreshold);

    return {
      isMaterial: winPass || evPass,
      deltaWinPp,
      deltaFlipEv,
      isSaturated,
      metric: winPass ? "win_prob" : evPass ? "flip_ev" : "win_prob",
    };
  }

  function titleCaseSource(src) {
    if (!src || typeof src !== "string") return "";
    const lower = src.trim().toLowerCase();
    return lower ? lower.charAt(0).toUpperCase() + lower.slice(1) : "";
  }

  function buildForcedPlan(forcedPrompt, state) {
    if (!forcedPrompt || typeof forcedPrompt !== "object") return null;
    const players = state && Array.isArray(state.players) ? state.players : [];
    const seat = Number.isInteger(forcedPrompt.activeSeat)
      ? forcedPrompt.activeSeat
      : state && Number.isInteger(state.active_player)
      ? state.active_player
      : 0;
    const grid = players[seat] && Array.isArray(players[seat].grid) ? players[seat].grid : [];

    if (forcedPrompt.kind === "forced_dismiss" && Array.isArray(forcedPrompt.targets) && forcedPrompt.targets.length === 1) {
      const t = forcedPrompt.targets[0];
      const gridMatch =
        (t.cardId !== null && t.cardId !== undefined
          ? grid.find((g) => g && g.id === t.cardId)
          : null) || (t.bgaSlot !== null && t.bgaSlot !== undefined ? findGridCard(grid, t.bgaSlot, null, t.typeArg ?? null) : null);
      const typeArg = t.typeArg ?? (gridMatch ? gridMatch.type_arg : null);
      const cardName = cardNameFor(typeArg, null);
      const srcLabel = titleCaseSource(forcedPrompt.source);
      const action = {
        kind: "target_dismiss",
        verb: "Dismiss",
        cardName,
        cardId: t.cardId ?? (gridMatch ? gridMatch.id : null),
        bgaSlot: t.bgaSlot ?? (gridMatch ? gridMatch.bga_slot : null),
        depth: gridMatch ? gridMatch.depth : null,
        cost: null,
        costLabel: null,
        isFree: true,
        isSubstep: false,
        isForced: true,
        label: `Dismiss ${cardName}`,
        subline: srcLabel ? `Forced · ${srcLabel}` : "Forced After-Market dismiss",
        stepIndex: 1,
        stepNumber: 1,
      };
      return {
        raw: null,
        actions: [action],
        summary: action.label,
        winProb: null,
        deltaWinPp: null,
        score: null,
        logPrior: null,
        rollouts: 0,
        truncatedAtReveal: false,
        flipEv: null,
        canHighlight: action.cardId !== null || action.bgaSlot !== null,
      };
    }

    if (forcedPrompt.kind === "forced_dismiss_choice" && Array.isArray(forcedPrompt.targets) && forcedPrompt.targets.length > 1) {
      const srcLabel = titleCaseSource(forcedPrompt.source) || "After-Market";
      const names = forcedPrompt.targets.map((t) => cardNameFor(t.typeArg, null));
      const uniqueNames = Array.from(new Set(names));
      const action = {
        kind: "forced_prompt",
        verb: "Dismiss",
        cardName: null,
        cardId: null,
        bgaSlot: null,
        depth: null,
        cost: null,
        costLabel: null,
        isFree: true,
        isSubstep: false,
        isForced: true,
        label: `${srcLabel} tie — pick 1 to dismiss`,
        subline: uniqueNames.join(" or "),
        stepIndex: 1,
        stepNumber: 1,
      };
      return {
        raw: null,
        actions: [action],
        summary: action.label,
        winProb: null,
        deltaWinPp: null,
        score: null,
        logPrior: null,
        rollouts: 0,
        truncatedAtReveal: false,
        flipEv: null,
        canHighlight: false,
      };
    }

    if (forcedPrompt.kind === "choose_trigger") {
      const rawOpts = Array.isArray(forcedPrompt.options)
        ? forcedPrompt.options.map((s) => String(s || "").toUpperCase()).filter(Boolean)
        : [];
      const hasVulture = rawOpts.includes("VULTURE");
      const hasOtherTrigger = rawOpts.some((s) => s !== "VULTURE");
      const optsText = rawOpts.map(titleCaseSource).filter(Boolean).join(" · ");
      const label =
        hasVulture && hasOtherTrigger
          ? "Click Vulture first in top bar"
          : rawOpts.length >= 3
          ? "Click any in top bar"
          : "Click either in top bar";
      const subline =
        hasVulture && hasOtherTrigger
          ? rawOpts.length >= 3
            ? "All resolve · Vulture first avoids extra dismiss"
            : "Both resolve · Vulture first avoids extra dismiss"
          : optsText
          ? `All resolve (${optsText})`
          : "All triggers will resolve";
      const action = {
        kind: "forced_prompt",
        verb: "Choose",
        cardName: null,
        cardId: null,
        bgaSlot: null,
        depth: null,
        cost: null,
        costLabel: null,
        isFree: true,
        isSubstep: false,
        isForced: true,
        label,
        subline,
        stepIndex: 1,
        stepNumber: 1,
      };
      return {
        raw: null,
        actions: [action],
        summary: action.label,
        winProb: null,
        deltaWinPp: null,
        score: null,
        logPrior: null,
        rollouts: 0,
        truncatedAtReveal: false,
        flipEv: null,
        canHighlight: false,
      };
    }

    return null;
  }

  function extractTableIdFromUrl(url) {
    if (!url || typeof url !== "string") return null;
    const m = url.match(/[?&]table=(\d+)/i);
    return m ? m[1] : null;
  }

  function formatSeasonShort(season) {
    if (season === "combined") return "S1+S2";
    if (season === "s1") return "S1";
    if (season === "s2") return "S2";
    return season ? String(season).toUpperCase() : "?";
  }

  function formatLocalClock(isoStr) {
    try {
      const d = isoStr ? new Date(isoStr) : new Date();
      if (Number.isNaN(d.getTime())) return "";
      const hh = String(d.getHours()).padStart(2, "0");
      const mm = String(d.getMinutes()).padStart(2, "0");
      return `${hh}:${mm}`;
    } catch (_) {
      return "";
    }
  }

  function formatRecentGameLabel(meta) {
    if (!meta || typeof meta !== "object") return "Saved game";
    const sTag = formatSeasonShort(meta.season);
    const pCount = Number.isInteger(meta.playerCount) && meta.playerCount > 0 ? `${meta.playerCount}P` : "";
    const opps = Array.isArray(meta.opponents) && meta.opponents.length > 0
      ? `vs ${meta.opponents.join(", ")}`
      : "";
    const rTag = Number.isInteger(meta.round) && meta.round > 0 ? `R${meta.round}` : "";
    const tTag = formatLocalClock(meta.savedAt);
    const idTag = meta.tableId ? `#${meta.tableId.slice(-4)}` : "";
    return [sTag, [pCount, opps].filter(Boolean).join(" "), rTag, tTag, idTag]
      .filter((x) => x && x.length > 0)
      .join(" · ");
  }

  function findGridCard(grid, bgaSlot, depth, expectedTypeArg) {
    if (!Array.isArray(grid)) return null;
    const stack = grid
      .filter((g) => g && g.bga_slot === bgaSlot)
      .sort((a, b) => (a.depth || 1) - (b.depth || 1));
    if (stack.length === 0) return null;
    const hasExpected = expectedTypeArg !== null && expectedTypeArg !== undefined;
    const matchesExpected = (g) => !hasExpected || g.type_arg === expectedTypeArg;

    // Engine depth is 1-based positional index in the depth-sorted stack (not raw BGA locationArg).
    if (typeof depth === "number" && depth >= 1 && depth <= stack.length) {
      const byPos = stack[depth - 1];
      if (byPos && matchesExpected(byPos)) return byPos;
    }
    if (depth !== null && depth !== undefined) {
      const exact = stack.find((g) => g.depth === depth && matchesExpected(g));
      if (exact) return exact;
    }
    if (hasExpected) {
      const matching = stack.filter((g) => g.type_arg === expectedTypeArg);
      if (matching.length === 1) return matching[0];
      if (matching.length > 1) {
        if (typeof depth === "number" && depth >= 1) {
          const targetIdx = depth - 1;
          let best = matching[0];
          let bestDist = Math.abs(stack.indexOf(best) - targetIdx);
          for (let i = 1; i < matching.length; i++) {
            const dist = Math.abs(stack.indexOf(matching[i]) - targetIdx);
            if (dist < bestDist) {
              best = matching[i];
              bestDist = dist;
            }
          }
          return best;
        }
        return matching[matching.length - 1];
      }
      return null;
    }
    return stack[stack.length - 1];
  }

  function formatAction(action, state, playerNames, opts) {
    const options = opts || {};
    const index = Number(options.index || 0);
    const usedMarketSlots = options.usedMarketSlots || null;
    const activeSeat =
      state && Number.isInteger(state.active_player) ? state.active_player : 0;
    const market = state && Array.isArray(state.market) ? state.market : [];
    const players = state && Array.isArray(state.players) ? state.players : [];
    const activePlayer = players[activeSeat] || null;
    const grid = activePlayer && Array.isArray(activePlayer.grid) ? activePlayer.grid : [];

    const isSubstep =
      index > 0 &&
      (TRIGGERED_SUBSTEP_KINDS.has(action.kind) || action.kind === "skip");

    const base = {
      kind: action.kind,
      raw: action,
      label: "",
      verb: "",
      targetLabel: null,
      disambiguator: null,
      cost: null,
      costLabel: null,
      isFree: false,
      cardId: null,
      cardName: null,
      slot: action.slot !== undefined ? action.slot : null,
      bgaSlot: action.bga_slot !== undefined ? action.bga_slot : null,
      depth: action.depth !== undefined ? action.depth : null,
      targetSeat: action.target_seat !== undefined ? action.target_seat : null,
      discard: action.discard !== undefined ? action.discard : null,
      isSubstep,
      isMultiSelect: isMultiSelectAction(action),
    };

    if (action.kind === "hire" || action.kind === "crow_hire") {
      const slot = action.slot;
      const mCard = slot !== null && slot !== undefined ? market[slot] : null;
      const typeArg = action.type_arg ?? (mCard ? mCard.type_arg : null);
      const name = cardNameFor(typeArg, action.card_name);
      base.cardName = name;

      // Only attach cardId if this market slot hasn't already been consumed earlier in the sequence
      // and matches type_arg (when known).
      const alreadyUsed = usedMarketSlots && usedMarketSlots.has(slot);
      if (
        !alreadyUsed &&
        mCard &&
        mCard.id !== undefined &&
        mCard.id !== null &&
        (typeArg === null || mCard.type_arg === typeArg)
      ) {
        base.cardId = mCard.id;
      }

      if (action.kind === "crow_hire") {
        base.cost = 0;
        base.isFree = true;
        base.costLabel = "Free";
        base.verb = "Crow Hire";
      } else {
        const prices = marketPricesForState(state);
        const standardPrice =
          slot !== null && slot !== undefined && slot >= 0 && slot < prices.length
            ? prices[slot]
            : null;
        const cost =
          action.cost !== undefined && action.cost !== null
            ? Number(action.cost)
            : standardPrice;
        base.cost = cost;
        base.isFree = cost === 0;
        base.costLabel = cost === 0 ? "Free" : cost !== null ? `${cost} Fame` : null;
        base.verb = "Hire";
      }

      // Disambiguate duplicate cards in Market by relative horizontal position (never raw slot index).
      const dupSlots = [];
      for (let i = 0; i < market.length; i++) {
        const mc = market[i];
        if (!mc) continue;
        const mcName = cardNameFor(mc.type_arg, null);
        if ((typeArg !== null && mc.type_arg === typeArg) || mcName === name) {
          dupSlots.push(i);
        }
      }

      let disambig = null;
      if (dupSlots.length > 1 && slot !== null && slot !== undefined) {
        const pos = dupSlots.indexOf(slot);
        if (pos >= 0) {
          if (dupSlots.length === 2) {
            disambig = pos === 0 ? "left" : "right";
          } else if (pos === 0) {
            disambig = "left";
          } else if (pos === dupSlots.length - 1) {
            disambig = "right";
          } else {
            disambig = ordinal(pos + 1);
          }
        }
      }
      base.disambiguator = disambig;
      base.targetLabel = disambig ? `${name} (${disambig})` : name;
      base.label = `${base.verb} ${base.targetLabel}`;
      return base;
    }

    if (action.kind === "dismiss" || action.kind === "target_dismiss") {
      const bgaSlot = action.bga_slot;
      const depth = action.depth;
      const targetCard = findGridCard(grid, bgaSlot, depth, action.type_arg);
      const isFaceDown = Boolean(targetCard && targetCard.face_down);
      const typeArg = action.type_arg ?? (targetCard ? targetCard.type_arg : null);
      const name = isFaceDown ? "face-down" : cardNameFor(typeArg, action.card_name);
      base.cardName = name;
      base.verb = "Dismiss";
      base.cost = null;
      base.costLabel = null;

      if (targetCard && targetCard.id !== undefined && targetCard.id !== null) {
        base.cardId = targetCard.id;
      }

      const posLabel = gridPositionLabel(bgaSlot);
      const stack = grid
        .filter((g) => g && g.bga_slot === bgaSlot)
        .sort((a, b) => (a.depth || 1) - (b.depth || 1));

      let stackQualifier = null;
      if (stack.length > 1 && targetCard) {
        const targetIdx = stack.indexOf(targetCard);
        if (targetIdx === stack.length - 1) {
          stackQualifier = "top";
        } else if (targetIdx === 0 && stack.length >= 3) {
          stackQualifier = "bottom";
        } else if (targetIdx >= 0) {
          const above = stack[targetIdx + 1];
          const aboveName = above && above.face_down
            ? "face-down"
            : cardNameFor(above ? above.type_arg : null, null);
          stackQualifier = `under ${aboveName}`;
        }
      }

      if (isFaceDown) {
        base.disambiguator = stackQualifier ? `${posLabel} · ${stackQualifier}` : posLabel;
        base.targetLabel = `face-down · ${base.disambiguator}`;
        base.label = `Dismiss ${base.targetLabel}`;
        return base;
      }

      // Check for duplicate visible cards in hero's grid.
      const dupCount = grid.filter((g) => {
        if (!g || g.face_down) return false;
        if (typeArg !== null && g.type_arg === typeArg) return true;
        return cardNameFor(g.type_arg, null) === name;
      }).length;

      if (dupCount > 1) {
        base.disambiguator = stackQualifier ? `${posLabel} · ${stackQualifier}` : posLabel;
      } else if (stackQualifier && stackQualifier.startsWith("under ")) {
        base.disambiguator = stackQualifier;
      }

      base.targetLabel = base.disambiguator ? `${name} (${base.disambiguator})` : name;
      base.label = `Dismiss ${base.targetLabel}`;
      return base;
    }

    if (action.kind === "raccoon_hire") {
      const ownerSeat = action.target_seat;
      const isOwnDismissed =
        ownerSeat !== null && ownerSeat !== undefined && ownerSeat === activeSeat;
      const ownerName = getPlayerName(ownerSeat, playerNames);
      const ownerPlayer =
        ownerSeat !== null && ownerSeat !== undefined ? players[ownerSeat] : null;
      const dismissed =
        ownerPlayer && Array.isArray(ownerPlayer.dismissed) ? ownerPlayer.dismissed : [];
      const matchCard = dismissed.find((c) => c && c.type_arg === action.type_arg) || null;
      const name = cardNameFor(action.type_arg, action.card_name);

      base.cardName = name;
      base.cardId = matchCard && matchCard.id !== undefined ? matchCard.id : null;
      base.cost = 0;
      base.isFree = true;
      base.costLabel = "Free";
      base.verb = "Hire";
      base.disambiguator = isOwnDismissed ? "yours" : ownerName;
      base.targetLabel = `${name} (${base.disambiguator})`;
      base.label = `Hire ${name}`;
      base.subline = isOwnDismissed
        ? "Raccoon · from your dismissed"
        : `Raccoon · from ${ownerName}'s dismissed`;
      return base;
    }

    if (action.kind === "pig_place") {
      base.verb = "Place Pig";
      if (action.target_seat !== null && action.target_seat !== undefined) {
        const ownerName = getPlayerName(action.target_seat, playerNames);
        base.targetLabel = `${ownerName}'s Deck`;
        base.label = `Place Pig → ${ownerName}'s Deck`;
      } else {
        base.targetLabel = "Toon Deck";
        base.label = "Place Pig → Toon Deck";
      }
      return base;
    }

    if (action.kind === "horse_cycle") {
      base.verb = "Horse";
      base.targetLabel = action.discard ? "Discard Slot" : "Keep Slot";
      base.label = action.discard ? "Horse: Discard Market Slot" : "Horse: Keep Market Slot";
      return base;
    }

    if (action.kind === "pass") {
      base.verb = "Pass";
      base.label = "Pass Turn";
      return base;
    }

    if (action.kind === "skip") {
      base.verb = "Skip";
      const rawLabel = typeof action.label === "string" ? action.label : "";
      if (/crow/i.test(rawLabel)) base.label = "Skip Crow Hire";
      else if (/raccoon/i.test(rawLabel)) base.label = "Skip Raccoon";
      else if (/dismiss/i.test(rawLabel)) base.label = "Skip Dismiss";
      else base.label = "Skip";
      return base;
    }

    if (action.kind === "undo") {
      base.verb = "Undo";
      base.label = "Undo";
      return base;
    }

    base.verb = action.kind || "Action";
    base.label = action.card_name ? `${base.verb} ${action.card_name}` : base.verb;
    return base;
  }

  function formatCandidateActions(candidate, state, playerNames) {
    if (!candidate || !Array.isArray(candidate.actions)) return [];
    const usedMarketSlots = new Set();
    const out = [];
    let parentStep = 0;
    const acts = candidate.actions;
    const inHorseSubphase = Boolean(state && state.subphase === "horse_market_cycle");

    for (let index = 0; index < acts.length; index++) {
      const act = acts[index];
      if (!act) continue;

      if (act.kind === "horse_cycle") {
        // Group contiguous per-slot Horse binary decisions into BGA's multi-select workflow:
        // individual market cards to discard + one final Confirm action on the top bar.
        let end = index;
        while (end < acts.length && acts[end] && acts[end].kind === "horse_cycle") {
          end += 1;
        }
        const run = acts.slice(index, end);
        const startSlot =
          inHorseSubphase && state && Number.isInteger(state.horse_slot) ? state.horse_slot : 0;
        const market = state && Array.isArray(state.market) ? state.market : [];

        if (inHorseSubphase) {
          let discardCount = 0;
          for (let k = 0; k < run.length; k++) {
            const hAct = run[k];
            const slotIdx = startSlot + k;
            const mCard = !usedMarketSlots.has(slotIdx) ? market[slotIdx] || null : null;
            if (mCard && hAct.discard === true) {
              discardCount += 1;
              parentStep += 1;
              const name = cardNameFor(mCard.type_arg);
              out.push({
                kind: "horse_discard",
                verb: "Discard",
                cardName: name,
                cardId: mCard.id !== undefined ? mCard.id : null,
                typeArg: mCard.type_arg !== undefined ? mCard.type_arg : null,
                slot: slotIdx,
                bgaSlot: null,
                depth: null,
                cost: null,
                targetSeat: null,
                targetLabel: null,
                isSubstep: false,
                label: `Discard ${name}`,
                raw: hAct,
                stepIndex: out.length + 1,
                stepNumber: parentStep,
              });
            }
          }
          parentStep += 1;
          const lastAct = run[run.length - 1];
          out.push({
            kind: "horse_cycle",
            verb: "Horse",
            cardName: null,
            cardId: null,
            typeArg: null,
            slot: null,
            bgaSlot: null,
            depth: null,
            cost: null,
            targetSeat: null,
            targetLabel: discardCount > 0 ? "Confirm Discard" : "Keep All",
            isSubstep: false,
            label: discardCount > 0 ? "Confirm Discard" : "Keep All (Confirm)",
            raw: lastAct,
            stepIndex: out.length + 1,
            stepNumber: parentStep,
          });
        } else {
          const previewDiscards = [];
          for (let k = 0; k < run.length; k++) {
            const hAct = run[k];
            const slotIdx = startSlot + k;
            const mCard = !usedMarketSlots.has(slotIdx) ? market[slotIdx] || null : null;
            if (mCard && hAct.discard === true) {
              previewDiscards.push(cardNameFor(mCard.type_arg));
            }
          }
          const lastAct = run[run.length - 1];
          out.push({
            kind: "horse_cycle",
            verb: "Horse",
            cardName: null,
            cardId: null,
            typeArg: null,
            slot: null,
            bgaSlot: null,
            depth: null,
            cost: null,
            targetSeat: null,
            targetLabel: previewDiscards.length > 0 ? previewDiscards.join(", ") : "Keep market",
            isSubstep: out.length > 0,
            label:
              previewDiscards.length > 0
                ? `Horse: Discard ${previewDiscards.join(", ")}`
                : "Horse: Keep market",
            raw: lastAct,
            stepIndex: out.length + 1,
            stepNumber: out.length > 0 ? parentStep : (parentStep += 1),
          });
        }

        index = end - 1;
        continue;
      }

      const formatted = formatAction(act, state, playerNames, {
        index: out.length,
        usedMarketSlots,
      });
      if (!formatted.isSubstep) {
        parentStep += 1;
      }
      formatted.stepIndex = out.length + 1;
      formatted.stepNumber = parentStep;
      if ((act.kind === "hire" || act.kind === "crow_hire") && act.slot !== null && act.slot !== undefined) {
        usedMarketSlots.add(act.slot);
      }
      out.push(formatted);
    }
    return out;
  }

  function formatCandidate(candidate, state, playerNames, baseWinProb) {
    if (!candidate) return null;
    const actions = formatCandidateActions(candidate, state, playerNames);
    const deltaWinPp =
      Number.isFinite(baseWinProb) && Number.isFinite(candidate.win_prob)
        ? Number(((candidate.win_prob - baseWinProb) * 100).toFixed(1))
        : null;
    return {
      raw: candidate,
      actions,
      summary: actions
        .map((a) =>
          a.kind === "raccoon_hire" && a.disambiguator
            ? `${a.label} (${a.disambiguator})`
            : a.label
        )
        .join(" → "),
      winProb: candidate.win_prob,
      deltaWinPp,
      score: candidate.score,
      logPrior: candidate.log_prior,
      rollouts: candidate.rollouts,
      truncatedAtReveal: Boolean(candidate.truncated_at_reveal),
      flipEv: candidate.flip_ev || null,
    };
  }

  // Compares a state transition (prevState -> newState) on the same Hero turn
  // against a candidate's Step 1 action.
  function didTransitionMatchStep1(prevState, newState, step1, executedAction) {
    if (!step1) return false;
    if (executedAction && typeof executedAction === "object") {
      return actionsEqual(step1, executedAction);
    }
    if (!prevState || !newState) return false;

    const seat = prevState.active_player;
    const prevP = prevState.players && prevState.players[seat];
    const newP = newState.players && newState.players[seat];
    if (!prevP || !newP) return false;

    if (step1.kind === "hire" || step1.kind === "crow_hire") {
      const slot = step1.slot;
      if (slot === undefined || slot === null) return false;
      const prevM = prevState.market && prevState.market[slot];
      if (!prevM) return false;
      const newM = newState.market && newState.market[slot];

      if (prevM.id !== undefined && prevM.id !== null) {
        const stillInMarket = (newState.market || []).some((m) => m && m.id === prevM.id);
        if (stillInMarket) return false;
        const actionSpentOrTriggered =
          newP.actions_remaining < prevP.actions_remaining ||
          newState.subphase !== prevState.subphase;
        return actionSpentOrTriggered;
      }

      // Fallback when synthetic states omit card IDs.
      const slotChanged = !newM || newM.type_arg !== prevM.type_arg;
      const actionSpentOrTriggered =
        newP.actions_remaining < prevP.actions_remaining ||
        newState.subphase !== prevState.subphase;
      return slotChanged && actionSpentOrTriggered;
    }

    if (step1.kind === "dismiss" || step1.kind === "target_dismiss") {
      const prevCard = findGridCard(prevP.grid, step1.bga_slot, step1.depth, step1.type_arg);
      if (!prevCard) return false;
      if (prevCard.id !== undefined && prevCard.id !== null) {
        const goneFromGrid = !(newP.grid || []).some((g) => g && g.id === prevCard.id);
        const inDismissed = (newP.dismissed || []).some((d) => d && d.id === prevCard.id);
        return goneFromGrid && (inDismissed || newP.dismissed.length > prevP.dismissed.length || newP.actions_remaining < prevP.actions_remaining || newState.subphase !== prevState.subphase);
      }
      const stillAtPos = (newP.grid || []).some(
        (g) => g && g.bga_slot === step1.bga_slot && g.depth === step1.depth && g.type_arg === prevCard.type_arg
      );
      return !stillAtPos && (newP.dismissed.length > prevP.dismissed.length || newP.actions_remaining < prevP.actions_remaining);
    }

    if (step1.kind === "raccoon_hire") {
      if (prevState.subphase !== "raccoon_hire") return false;
      const owner = step1.target_seat;
      const prevOwner = prevState.players && prevState.players[owner];
      const newOwner = newState.players && newState.players[owner];
      if (!prevOwner || !newOwner) return false;
      const prevCnt = (prevOwner.dismissed || []).filter((c) => c.type_arg === step1.type_arg).length;
      const newCnt = (newOwner.dismissed || []).filter((c) => c.type_arg === step1.type_arg).length;
      return newCnt < prevCnt;
    }

    if (step1.kind === "pig_place") {
      if (prevState.subphase !== "pig_placement") return false;
      if (newState.subphase === "pig_placement") return false;
      if (step1.target_seat !== null && step1.target_seat !== undefined) {
        const prevT = prevState.players[step1.target_seat];
        const newT = newState.players[step1.target_seat];
        return Boolean(prevT && newT && newT.deck.length > prevT.deck.length);
      }
      return (newState.toon_deck || []).length > (prevState.toon_deck || []).length;
    }

    if (step1.kind === "skip") {
      return prevState.subphase !== "market_action" && newState.subphase !== prevState.subphase;
    }

    return false;
  }

  function inferPlayedMoveLabel(prevState, newState, playerNames, executedAction) {
    if (executedAction && typeof executedAction === "object") {
      return formatAction(executedAction, prevState, playerNames, { index: 0 }).label;
    }
    if (!prevState || !newState) return "Custom move";
    const seat = prevState.active_player;
    const prevP = prevState.players && prevState.players[seat];
    const newP = newState.players && newState.players[seat];
    if (!prevP || !newP) return "Custom move";

    // Check if a market card was hired.
    const prevMarket = prevState.market || [];
    const newMarket = newState.market || [];
    for (let i = 0; i < prevMarket.length; i++) {
      const pm = prevMarket[i];
      if (!pm) continue;
      const stillPresent =
        pm.id !== undefined && pm.id !== null
          ? newMarket.some((nm) => nm && nm.id === pm.id)
          : Boolean(newMarket[i] && newMarket[i].type_arg === pm.type_arg);
      if (!stillPresent) {
        const kind = prevState.subphase === "crow_hire" ? "crow_hire" : "hire";
        return formatAction(
          { kind, slot: i, type_arg: pm.type_arg },
          prevState,
          playerNames,
          { index: 0 }
        ).label;
      }
    }

    // Check if a grid card was dismissed.
    const prevGrid = prevP.grid || [];
    const newGrid = newP.grid || [];
    for (const pg of prevGrid) {
      if (!pg) continue;
      const stillInGrid =
        pg.id !== undefined && pg.id !== null
          ? newGrid.some((ng) => ng && ng.id === pg.id)
          : newGrid.some(
              (ng) => ng && ng.bga_slot === pg.bga_slot && ng.depth === pg.depth && ng.type_arg === pg.type_arg
            );
      if (!stillInGrid) {
        return formatAction(
          { kind: "dismiss", bga_slot: pg.bga_slot, depth: pg.depth, type_arg: pg.type_arg },
          prevState,
          playerNames,
          { index: 0 }
        ).label;
      }
    }

    if (prevState.subphase !== "market_action" && newState.subphase !== prevState.subphase) {
      return "Skip";
    }

    return "Custom move";
  }

  const TRIGGER_HIRE_TYPE_ARGS = new Set([15, 23, 113, 114, 118]);

  function commutativeKeyForActions(actions) {
    if (!Array.isArray(actions) || actions.length < 2) return null;
    const keys = [];
    let sawPass = false;
    for (let i = 0; i < actions.length; i++) {
      const a = actions[i];
      if (!a) return null;
      if (a.kind === "pass") {
        if (i !== actions.length - 1) return null;
        sawPass = true;
        continue;
      }
      if (a.kind === "hire") {
        if (TRIGGER_HIRE_TYPE_ARGS.has(a.type_arg)) return null;
        keys.push(`h:${a.slot}:${a.type_arg ?? ""}`);
      } else if (a.kind === "dismiss") {
        keys.push(`d:${a.bga_slot}:${a.depth ?? ""}`);
      } else {
        return null;
      }
    }
    if (keys.length < 2) return null;
    keys.sort();
    return keys.join("|") + (sawPass ? "|pass" : "");
  }

  function candidatesEquivalent(candA, candB) {
    if (!candA || !candB) return false;
    if (sequencesEqual(candA.actions, candB.actions)) return true;
    const kA = commutativeKeyForActions(candA.actions);
    if (!kA) return false;
    const kB = commutativeKeyForActions(candB.actions);
    return kB !== null && kA === kB;
  }

  function dedupeCandidates(candidates, excludeCandidate) {
    const out = [];
    for (const c of candidates) {
      if (!c) continue;
      if (excludeCandidate && candidatesEquivalent(c, excludeCandidate)) continue;
      if (out.some((existing) => candidatesEquivalent(existing, c))) continue;
      out.push(c);
      if (out.length >= 4) break;
    }
    return out;
  }

  function createController(options) {
    const opts = options || {};
    const storage = opts.storage || createDefaultStorage();
    const onChange = typeof opts.onChange === "function" ? opts.onChange : null;
    const onRequestSearch =
      typeof opts.onRequestSearch === "function" ? opts.onRequestSearch : null;
    const onCancelSearch =
      typeof opts.onCancelSearch === "function" ? opts.onCancelSearch : null;

    let settings = Object.assign({}, DEFAULT_SETTINGS);
    try {
      const saved = storage.getItem(SETTINGS_STORAGE_KEY);
      if (saved) {
        settings = sanitizeSettings(JSON.parse(saved));
      }
    } catch (_) {}

    let status = "cold_start";
    let unsupportedReason = null;
    let errorMessage = null;
    let engineInfo = null;
    let reqCounter = 0;
    let activeReqId = 0;

    let currentState = null;
    let stateName = null;
    let mySeat = null;
    let playerNames = [];
    let playerColors = [];
    let clockSec = null;

    let planA = null; // raw SearchCandidateOut
    let alternatives = []; // raw SearchCandidateOut[]
    let pendingAlternatives = null;
    let alternativesOpen = false;
    let hoveredAltIndex = null; // number | "staged" | null
    let pinnedAltIndex = null; // number | null

    let stagedUpgrade = null; // { candidate, deltaWinPp, deltaFlipEv, metric, isMultiSelect, suppressBoardBadge, collidesWithPlanAStep2, expandedStrip, label }
    let forcedPrompt = null; // { kind, source, activeSeat, targets?, options? } | null
    let deepState = "idle"; // "idle" | "searching" | "settled" | "upgrade_ready"
    let deepProgress = 0;
    let deepDone = true;
    const debugRing = [];

    function pushDebugEntry(entry) {
      if (debugRing.length >= MAX_DEBUG_ENTRIES) {
        debugRing.shift();
      }
      debugRing.push(entry);
    }

    function compactStateForDebug(st) {
      if (!st || typeof st !== "object") return null;
      return {
        season: st.season,
        round: st.round,
        phase: st.phase,
        subphase: st.subphase,
        active_player: st.active_player,
        first_player: st.first_player,
        critics_choice: st.critics_choice,
        final_flip_triggered: Boolean(st.final_flip_triggered),
        market: Array.isArray(st.market)
          ? st.market.map((m) => (m ? m.type_arg : null))
          : [],
        toon_deck_len: Array.isArray(st.toon_deck) ? st.toon_deck.length : 0,
        players: Array.isArray(st.players)
          ? st.players.map((pl) => ({
              fame: pl.fame,
              spendable_fame: pl.spendable_fame,
              actions_remaining: pl.actions_remaining,
              deck_len: Array.isArray(pl.deck) ? pl.deck.length : 0,
              grid_len: Array.isArray(pl.grid) ? pl.grid.length : 0,
              dismissed_len: Array.isArray(pl.dismissed) ? pl.dismissed.length : 0,
            }))
          : [],
      };
    }

    function compactCandidatesForDebug(cands) {
      if (!Array.isArray(cands)) return [];
      return cands.slice(0, 3).map((c) => ({
        summary: c && c.summary ? c.summary : "",
        win_prob: c && Number.isFinite(c.win_prob) ? Number(c.win_prob.toFixed(4)) : null,
        score: c && Number.isFinite(c.score) ? Number(c.score.toFixed(4)) : null,
        rollouts: c && c.rollouts ? c.rollouts : 0,
        actions: Array.isArray(c && c.actions)
          ? c.actions.map((a) => ({ kind: a.kind, slot: a.slot, bga_slot: a.bga_slot, type_arg: a.type_arg, cost: a.cost, discard: a.discard }))
          : [],
      }));
    }

    let completedSteps = []; // FormattedAction[]
    let playedMove = null; // { label, deltaWinPp, pendingDelta } | null
    let priorWinProb = null;
    let winProbDimmed = false;
    let lastTransition = null;
    let optimisticFromCache = false;

    let searchMeta = {
      mode: null,
      totalRollouts: 0,
      nnEvals: 0,
      elapsedMs: 0,
      stoppedEarly: false,
      numOpponentsYetToAct: 0,
      isFinalMarketTurn: false,
      vVec: null,
      currentFlipEv: null,
    };

    function persistSettings() {
      try {
        storage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(settings));
      } catch (_) {}
    }

    function getEffectiveHeroSeat(state) {
      if (mySeat !== null && mySeat !== undefined) return mySeat;
      const numPlayers =
        state && Array.isArray(state.players) ? state.players.length : 0;
      if (
        settings.followSeat !== null &&
        settings.followSeat >= 0 &&
        (numPlayers === 0 || settings.followSeat < numPlayers)
      ) {
        return settings.followSeat;
      }
      return 0;
    }

    function computeIsHeroTurn(state) {
      if (!state) return false;
      const active = state.active_player;
      if (mySeat !== null && mySeat !== undefined) {
        return active === mySeat;
      }
      if (settings.followSeat !== null) {
        return active === settings.followSeat;
      }
      return false;
    }

    function isClockGuardActive() {
      return clockSec !== null && Number.isFinite(clockSec) && clockSec < CLOCK_PRESSURE_THRESHOLD_SEC;
    }

    function computeEffectiveDeepBudgetMs(isHeroTurn) {
      if (!isHeroTurn) return 0;
      if (isClockGuardActive()) return 0;
      return settings.deepSearch ? DEEP_SEARCH_ANYTIME_BUDGET_MS : 0;
    }

    function buildStagedUpgrade(planB, mat) {
      const formattedActions = formatCandidateActions(planB, currentState, playerNames);
      const step1A = planA && planA.actions ? planA.actions[0] : null;
      const step2A = planA && planA.actions ? planA.actions[1] : null;
      const step1B = planB && planB.actions ? planB.actions[0] : null;
      const isMultiSelect = isMultiSelectAction(step1B);
      const collidesWithPlanAStep2 = targetsCollide(step1B, step2A);
      const suppressBoardBadge =
        isMultiSelect || collidesWithPlanAStep2 || !settings.boardHighlights;
      const deltaStr =
        mat.metric === "win_prob"
          ? `+${mat.deltaWinPp.toFixed(1)}%`
          : `+${mat.deltaFlipEv.toFixed(1)} Fame`;
      const step1Label =
        formattedActions.length > 0 ? formattedActions[0].label : planB.summary || "Alternative";
      return {
        candidate: planB,
        formattedActions,
        deltaWinPp: Number(mat.deltaWinPp.toFixed(1)),
        deltaFlipEv: Number(mat.deltaFlipEv.toFixed(1)),
        metric: mat.metric,
        isMultiSelect,
        collidesWithPlanAStep2,
        suppressBoardBadge,
        expandedStrip: !settings.boardHighlights,
        label: `${step1Label} (${deltaStr})`,
        step1MatchesPlanA: actionsEqual(step1A, step1B),
      };
    }

    function emitChange() {
      if (onChange) {
        onChange(getViewModel());
      }
    }

    function cancelActiveSearchInternal() {
      if (activeReqId > 0) {
        const cancelledId = activeReqId;
        activeReqId = 0;
        if (onCancelSearch) {
          onCancelSearch({ reqId: cancelledId });
        }
        return cancelledId;
      }
      return 0;
    }

    function getViewModel() {
      const heroSeat = getEffectiveHeroSeat(currentState);
      const isHeroTurn = computeIsHeroTurn(currentState);
      const clockGuard = isClockGuardActive();
      const effectiveDeepBudgetMs = computeEffectiveDeepBudgetMs(isHeroTurn);

      const formattedPlanA = formatCandidate(planA, currentState, playerNames, null);
      const forcedPlan = status === "forced_action" ? buildForcedPlan(forcedPrompt, currentState) : null;
      const baseWin = formattedPlanA ? formattedPlanA.winProb : null;
      const formattedAlts = forcedPlan
        ? []
        : alternatives.map((c) => formatCandidate(c, currentState, playerNames, baseWin));

      let displayedPlan = forcedPlan || formattedPlanA;
      if (!forcedPlan && hoveredAltIndex === "staged" && stagedUpgrade) {
        displayedPlan = formatCandidate(stagedUpgrade.candidate, currentState, playerNames, baseWin);
      } else if (
        !forcedPlan &&
        typeof hoveredAltIndex === "number" &&
        hoveredAltIndex >= 0 &&
        hoveredAltIndex < formattedAlts.length
      ) {
        displayedPlan = formattedAlts[hoveredAltIndex];
      } else if (
        !forcedPlan &&
        typeof pinnedAltIndex === "number" &&
        pinnedAltIndex >= 0 &&
        pinnedAltIndex < formattedAlts.length
      ) {
        displayedPlan = formattedAlts[pinnedAltIndex];
      }

      const heroWinFromV =
        searchMeta.vVec && heroSeat !== null && searchMeta.vVec[heroSeat] !== undefined
          ? searchMeta.vVec[heroSeat]
          : null;
      const activeWinProb = winProbDimmed
        ? priorWinProb
        : forcedPlan
        ? heroWinFromV
        : isHeroTurn && displayedPlan
        ? displayedPlan.winProb
        : heroWinFromV;

      const highlightsActive = forcedPlan
        ? Boolean(settings.boardHighlights && forcedPlan.canHighlight && forcedPlan.actions.length > 0)
        : isHeroTurn &&
          settings.boardHighlights &&
          (status === "active" || status === "calculating") &&
          displayedPlan !== null &&
          displayedPlan.actions.length > 0;

      const showOrStep =
        highlightsActive &&
        stagedUpgrade !== null &&
        !stagedUpgrade.suppressBoardBadge &&
        hoveredAltIndex === null &&
        pinnedAltIndex === null &&
        stagedUpgrade.formattedActions.length > 0;

      const heroP =
        currentState && Array.isArray(currentState.players) && heroSeat !== null
          ? currentState.players[heroSeat] || null
          : null;

      return {
        status,
        unsupportedReason,
        errorMessage,
        engineInfo,
        reqId: activeReqId,
        stateName,
        season: currentState ? currentState.season || null : null,
        round: currentState ? currentState.round : null,
        phase: currentState ? currentState.phase : null,
        subphase: currentState ? currentState.subphase : null,
        heroSpendableFame:
          heroP && Number.isFinite(heroP.spendable_fame) ? heroP.spendable_fame : null,
        heroDeckTotal: heroP
          ? (Array.isArray(heroP.deck) ? heroP.deck.length : 0) +
            (Array.isArray(heroP.grid) ? heroP.grid.length : 0)
          : null,
        heroActionsRemaining:
          heroP && Number.isFinite(heroP.actions_remaining) ? heroP.actions_remaining : null,
        isFinalMarketTurn: Boolean(searchMeta.isFinalMarketTurn),
        finalFlipTriggered: Boolean(currentState && currentState.final_flip_triggered),
        criticsChoiceSeat:
          currentState && currentState.critics_choice !== undefined
            ? currentState.critics_choice
            : null,
        heroSeat,
        mySeat,
        isSpectator: mySeat === null || mySeat === undefined,
        activeSeat: currentState ? currentState.active_player : null,
        isHeroTurn,
        playerNames: playerNames.slice(),
        playerColors: playerColors.slice(),
        clockSec,
        clockGuardActive: clockGuard,
        effectiveDeepBudgetMs,

        outlook: {
          winProb: activeWinProb,
          winProbDimmed,
          vVec: searchMeta.vVec ? searchMeta.vVec.slice() : null,
          currentFlipEv: searchMeta.currentFlipEv,
          projectedFlipEv: displayedPlan ? displayedPlan.flipEv : null,
        },

        planA: formattedPlanA,
        displayedPlan,
        completedSteps: completedSteps.slice(),
        playedMove: playedMove ? Object.assign({}, playedMove) : null,
        lastTransition,
        optimisticFromCache,
        alternatives: formattedAlts,
        alternativesOpen,
        hoveredAltIndex,
        pinnedAltIndex,

        deepState,
        deepProgress,
        deepDone,
        stagedUpgrade: stagedUpgrade ? Object.assign({}, stagedUpgrade) : null,
        searchMeta: {
          mode: searchMeta.mode,
          totalRollouts: searchMeta.totalRollouts,
          nnEvals: searchMeta.nnEvals,
          elapsedMs: searchMeta.elapsedMs,
          stoppedEarly: searchMeta.stoppedEarly,
          numOpponentsYetToAct: searchMeta.numOpponentsYetToAct,
        },

        board: {
          highlightsActive,
          steps: highlightsActive ? displayedPlan.actions : [],
          orStep: showOrStep ? stagedUpgrade.formattedActions[0] : null,
        },

        settings: Object.assign({}, settings),
        opponentDisplayMode: settings.opponentTurns,
      };
    }

    function onWorkerReady(info) {
      engineInfo = info || { ok: true };
      if (status === "cold_start") {
        status = "waiting";
      }
      emitChange();
      return getViewModel();
    }

    function onDecisionState(payload) {
      const p = payload || {};
      const nextState = p.state || null;
      stateName = p.stateName || stateName;
      if (p.mySeat !== undefined) mySeat = p.mySeat;
      else if (p.heroSeat !== undefined) mySeat = p.heroSeat;
      if (Array.isArray(p.playerNames)) playerNames = p.playerNames.slice();
      if (Array.isArray(p.playerColors)) playerColors = p.playerColors.slice();
      if (p.clockSec !== undefined) {
        clockSec = p.clockSec === null ? null : Number(p.clockSec);
      }

      if (isUnsupportedState(nextState)) {
        cancelActiveSearchInternal();
        currentState = nextState;
        status = "unsupported";
        unsupportedReason = UNSUPPORTED_MESSAGE;
        errorMessage = null;
        planA = null;
        alternatives = [];
        pendingAlternatives = null;
        stagedUpgrade = null;
        completedSteps = [];
        playedMove = null;
        winProbDimmed = false;
        deepState = "idle";
        deepProgress = 0;
        deepDone = true;
        emitChange();
        return { action: "cancel", reqId: 0, deepBudgetMs: 0, state: nextState };
      }

      unsupportedReason = null;
      errorMessage = null;
      forcedPrompt = null;

      pushDebugEntry({
        ts: Date.now(),
        event: "decision",
        stateName,
        heroSeat: getEffectiveHeroSeat(nextState),
        clockSec,
        state: compactStateForDebug(nextState),
      });

      const prevState = currentState;
      const prevPlanA = planA;
      const prevStaged = stagedUpgrade;
      const isHeroTurn = computeIsHeroTurn(nextState);

      const sameHeroTurn =
        Boolean(prevState) &&
        isHeroTurn &&
        prevState.active_player === nextState.active_player &&
        prevState.round === nextState.round &&
        prevState.phase === nextState.phase;

      const prevHeroP =
        prevState && prevState.players ? prevState.players[prevState.active_player] : null;
      const nextHeroP =
        nextState && nextState.players ? nextState.players[nextState.active_player] : null;
      const isUndo =
        Boolean(p.isUndo) ||
        Boolean(
          sameHeroTurn &&
            prevHeroP &&
            nextHeroP &&
            nextHeroP.actions_remaining > prevHeroP.actions_remaining
        );

      hoveredAltIndex = null;
      pinnedAltIndex = null;
      pendingAlternatives = null;

      if (!sameHeroTurn || isUndo) {
        completedSteps = [];
        playedMove = null;
        winProbDimmed = false;
        priorWinProb = null;
        optimisticFromCache = false;
        planA = null;
        alternatives = [];
        stagedUpgrade = null;
        lastTransition = isUndo ? "undo" : prevState ? "new_turn" : "init";
      } else {
        // Same hero turn: detect Path A, Path C, or Path B.
        const step1A = prevPlanA && prevPlanA.actions ? prevPlanA.actions[0] : null;
        const step1B =
          prevStaged && prevStaged.candidate && prevStaged.candidate.actions
            ? prevStaged.candidate.actions[0]
            : null;

        const matchedPlanA = didTransitionMatchStep1(
          prevState,
          nextState,
          step1A,
          p.executedAction
        );
        const matchedPlanB =
          !matchedPlanA &&
          prevStaged !== null &&
          didTransitionMatchStep1(prevState, nextState, step1B, p.executedAction);

        if (matchedPlanA) {
          // Path A: Followed Plan A Step 1.
          const formattedStep1 = formatAction(step1A, prevState, playerNames, { index: 0 });
          formattedStep1.completed = true;
          completedSteps = completedSteps.concat([formattedStep1]);
          stagedUpgrade = null;
          playedMove = null;
          winProbDimmed = false;
          lastTransition = "path_a";

          if (prevPlanA.actions.length >= 2 && !prevPlanA.truncated_at_reveal) {
            planA = Object.assign({}, prevPlanA, {
              actions: prevPlanA.actions.slice(1),
            });
            optimisticFromCache = true;
          } else {
            planA = null;
            optimisticFromCache = false;
          }
          alternatives = [];
        } else if (matchedPlanB) {
          // Path C: Clicked Staged Plan B Step 1 directly (zero Path B reset).
          const formattedStep1B = formatAction(step1B, prevState, playerNames, { index: 0 });
          formattedStep1B.completed = true;
          completedSteps = completedSteps.concat([formattedStep1B]);
          const candB = prevStaged.candidate;
          stagedUpgrade = null;
          playedMove = null;
          winProbDimmed = false;
          lastTransition = "path_c";

          if (candB.actions.length >= 2 && !candB.truncated_at_reveal) {
            planA = Object.assign({}, candB, {
              actions: candB.actions.slice(1),
            });
            optimisticFromCache = true;
          } else {
            planA = null;
            optimisticFromCache = false;
          }
          alternatives = [];
        } else {
          // Verify an action actually occurred before entering Path B; page reload/resync
          // replays identical state with zero actions taken and must not show "Played: Custom move".
          const marketChanged = (() => {
            const pm = (prevState && prevState.market) || [];
            const nm = (nextState && nextState.market) || [];
            if (pm.length !== nm.length) return true;
            for (let i = 0; i < pm.length; i++) {
              const a = pm[i];
              const b = nm[i];
              if (Boolean(a) !== Boolean(b)) return true;
              if (a && b && (a.type_arg !== b.type_arg || a.id !== b.id)) return true;
            }
            return false;
          })();
          const stateAdvanced =
            Boolean(p.executedAction) ||
            prevState.subphase !== nextState.subphase ||
            (prevHeroP &&
              nextHeroP &&
              (nextHeroP.actions_remaining !== prevHeroP.actions_remaining ||
                (nextHeroP.dismissed || []).length !== (prevHeroP.dismissed || []).length ||
                (nextHeroP.grid || []).length !== (prevHeroP.grid || []).length ||
                (nextHeroP.deck || []).length !== (prevHeroP.deck || []).length)) ||
            marketChanged;

          if (!stateAdvanced) {
            playedMove = null;
            winProbDimmed = false;
            priorWinProb = null;
            stagedUpgrade = null;
            optimisticFromCache = false;
            lastTransition = "resync";
          } else {
            // Path B: Played Own Move.
            const heroSeat = getEffectiveHeroSeat(prevState);
            const prevWin =
              prevPlanA && Number.isFinite(prevPlanA.win_prob)
                ? prevPlanA.win_prob
                : searchMeta.vVec && Number.isFinite(searchMeta.vVec[heroSeat])
                ? searchMeta.vVec[heroSeat]
                : null;

            const label = inferPlayedMoveLabel(
              prevState,
              nextState,
              playerNames,
              p.executedAction
            );
            completedSteps = [];
            playedMove = {
              label,
              deltaWinPp: null,
              pendingDelta: prevWin !== null,
            };
            priorWinProb = prevWin;
            winProbDimmed = prevWin !== null;
            planA = null;
            alternatives = [];
            stagedUpgrade = null;
            optimisticFromCache = false;
            lastTransition = "path_b";
          }
        }
      }

      currentState = nextState;

      // Cancel previous search if any.
      cancelActiveSearchInternal();

      // Decide whether to run search.
      if (!isHeroTurn && settings.opponentTurns === "autofold") {
        status = "opponent_turn";
        deepState = "idle";
        deepProgress = 0;
        deepDone = true;
        emitChange();
        return { action: "noop", reqId: 0, deepBudgetMs: 0, state: nextState };
      }

      reqCounter += 1;
      activeReqId = reqCounter;
      const effectiveDeepBudgetMs = computeEffectiveDeepBudgetMs(isHeroTurn);
      status = isHeroTurn ? (planA ? "active" : "calculating") : "opponent_turn";
      deepState = "searching";
      deepProgress = 0;
      deepDone = false;

      if (onRequestSearch) {
        onRequestSearch({
          reqId: activeReqId,
          state: nextState,
          deepBudgetMs: effectiveDeepBudgetMs,
          deepSearch: effectiveDeepBudgetMs > 0,
          preset: effectiveDeepBudgetMs > 0 ? "regime-r4-hybrid-deep" : undefined,
        });
      }
      emitChange();

      return {
        action: "search",
        reqId: activeReqId,
        deepBudgetMs: effectiveDeepBudgetMs,
        state: nextState,
      };
    }

    function onNonDecisionState(payload) {
      const p = payload || {};
      if (p.stateName !== undefined) stateName = p.stateName;
      if (p.state) {
        if (isUnsupportedState(p.state)) {
          cancelActiveSearchInternal();
          currentState = p.state;
          status = "unsupported";
          unsupportedReason = UNSUPPORTED_MESSAGE;
          planA = null;
          alternatives = [];
          stagedUpgrade = null;
          emitChange();
          return { action: "cancel" };
        }
        currentState = p.state;
      }
      if (p.mySeat !== undefined) mySeat = p.mySeat;
      if (Array.isArray(p.playerNames)) playerNames = p.playerNames.slice();
      if (Array.isArray(p.playerColors)) playerColors = p.playerColors.slice();
      if (p.clockSec !== undefined) {
        clockSec = p.clockSec === null ? null : Number(p.clockSec);
      }

      cancelActiveSearchInternal();
      stagedUpgrade = null;
      hoveredAltIndex = null;
      pinnedAltIndex = null;
      optimisticFromCache = false;
      deepState = "idle";
      deepProgress = 0;
      deepDone = true;

      if (stateName === "gameEnd" || stateName === "beforeGameEnd") {
        forcedPrompt = null;
        status = "game_end";
        planA = null;
        alternatives = [];
        completedSteps = [];
        playedMove = null;
        winProbDimmed = false;
      } else if (status !== "unsupported") {
        const nextForced = p.forcedPrompt && typeof p.forcedPrompt === "object" ? p.forcedPrompt : null;
        const heroSeat = getEffectiveHeroSeat(currentState);
        const forcedIsHero =
          nextForced !== null &&
          (nextForced.activeSeat === null ||
            nextForced.activeSeat === undefined ||
            nextForced.activeSeat === heroSeat);
        if (forcedIsHero) {
          forcedPrompt = nextForced;
          status = "forced_action";
          planA = null;
          alternatives = [];
          completedSteps = [];
          playedMove = null;
          winProbDimmed = false;
        } else {
          forcedPrompt = null;
          status = "waiting";
        }
      }

      emitChange();
      return { action: "cancel" };
    }

    function onSearchSnapshot(reqId, msg) {
      if (reqId !== activeReqId || !msg) {
        return getViewModel();
      }
      const phase = msg.phase === "deep" ? "deep" : "fast";
      const progress = Number.isFinite(msg.progress)
        ? Math.max(0, Math.min(1, Number(msg.progress)))
        : msg.done
        ? 1
        : deepProgress;
      const done = Boolean(msg.done);

      const data = msg.data;
      if (!data || typeof data !== "object") {
        // Progress-only deep tick (no new candidates): advance progress without wiping planA.
        deepProgress = progress;
        deepDone = done;
        if (Number.isFinite(msg.elapsedMs) && msg.elapsedMs > 0) {
          searchMeta = Object.assign({}, searchMeta, {
            elapsedMs: Number(msg.elapsedMs),
          });
        }
        if (done && deepState === "searching") {
          deepState = "settled";
        }
        emitChange();
        return getViewModel();
      }

      searchMeta = {
        mode: data.mode || searchMeta.mode,
        totalRollouts: Number(data.total_rollouts || 0),
        nnEvals: Number(data.nn_evals || 0),
        elapsedMs: Number(data.elapsed_ms || 0),
        stoppedEarly: Boolean(data.stopped_early),
        numOpponentsYetToAct: Number(data.num_opponents_yet_to_act || 0),
        isFinalMarketTurn: Boolean(data.is_final_market_turn),
        vVec: Array.isArray(data.v_vec) ? data.v_vec.slice() : searchMeta.vVec,
        currentFlipEv: data.current_flip_ev || searchMeta.currentFlipEv,
      };

      const candidates = Array.isArray(data.candidates) ? data.candidates : [];
      const isHeroTurn = computeIsHeroTurn(currentState);
      const clockGuard = isClockGuardActive();
      const effectiveDeepBudgetMs = computeEffectiveDeepBudgetMs(isHeroTurn);

      deepProgress = progress;
      deepDone = done;

      if (phase === "fast" || !planA || optimisticFromCache) {
        // Lock Plan A from Fast Search (also resolves optimistic Path A / C verification).
        planA = candidates[0] || null;
        optimisticFromCache = false;
        stagedUpgrade = null;

        const nextAlts = dedupeCandidates(candidates.slice(1), planA);
        if (alternativesOpen) {
          pendingAlternatives = nextAlts;
        } else {
          alternatives = nextAlts;
        }

        // Resolve Path B Win % delta when Fast Search returns.
        if (playedMove && playedMove.pendingDelta) {
          const heroSeat = getEffectiveHeroSeat(currentState);
          const newWin =
            planA && Number.isFinite(planA.win_prob)
              ? planA.win_prob
              : searchMeta.vVec && Number.isFinite(searchMeta.vVec[heroSeat])
              ? searchMeta.vVec[heroSeat]
              : null;
          if (newWin !== null && priorWinProb !== null) {
            const deltaPp = (newWin - priorWinProb) * 100;
            playedMove = {
              label: playedMove.label,
              deltaWinPp: Math.abs(deltaPp) >= MATERIALITY_WIN_PP ? Number(deltaPp.toFixed(1)) : null,
              pendingDelta: false,
            };
          } else {
            playedMove = {
              label: playedMove.label,
              deltaWinPp: null,
              pendingDelta: false,
            };
          }
          winProbDimmed = false;
        }

        status = isHeroTurn ? "active" : "opponent_turn";
        deepState = done || effectiveDeepBudgetMs === 0 ? "settled" : "searching";
        if (done || effectiveDeepBudgetMs === 0) {
          pushDebugEntry({
            ts: Date.now(),
            event: "search_settled",
            reqId,
            phase,
            mode: searchMeta.mode,
            elapsedMs: Math.round(searchMeta.elapsedMs),
            totalRollouts: searchMeta.totalRollouts,
            nnEvals: searchMeta.nnEvals,
            vVec: searchMeta.vVec,
            candidates: compactCandidatesForDebug(candidates),
          });
        }
        emitChange();
        return getViewModel();
      }

      // Deep Search update against locked Plan A.
      if (clockGuard || !isHeroTurn) {
        stagedUpgrade = null;
        if (done) deepState = "settled";
        emitChange();
        return getViewModel();
      }

      const planB = candidates[0] || null;
      if (!planB) {
        if (done) deepState = "settled";
        emitChange();
        return getViewModel();
      }

      const refPlanA = candidates.find((c) => sequencesEqual(c.actions, planA.actions)) || null;
      const exactMatch = sequencesEqual(planA.actions, planB.actions);
      const step1A = planA.actions && planA.actions[0];
      const step1B = planB.actions && planB.actions[0];
      const sameStep1 = actionsEqual(step1A, step1B);

      if (exactMatch) {
        // Row 1: Exact match -> silent metrics update, settled.
        planA = planB;
        stagedUpgrade = null;
        const nextAlts = dedupeCandidates(candidates.slice(1), planA);
        if (alternativesOpen) pendingAlternatives = nextAlts;
        else alternatives = nextAlts;
        deepState = done ? "settled" : "searching";
      } else if (sameStep1) {
        // Row 2: Same Step 1, different Step 2+ -> keep Step 1 untouched, update Step 2+ in place.
        planA = Object.assign({}, planB, {
          actions: [step1A].concat(planB.actions.slice(1)),
        });
        stagedUpgrade = null;
        const nextAlts = dedupeCandidates(candidates.slice(1), planA);
        if (alternativesOpen) pendingAlternatives = nextAlts;
        else alternatives = nextAlts;
        deepState = done ? "settled" : "searching";
      } else {
        const isExactPmf = searchMeta.mode === "final_market_exact_pmf";
        const mat = evaluateMateriality(planA, planB, refPlanA, {
          winThresholdPp: done ? MATERIALITY_SETTLED_WIN_PP : MATERIALITY_WIN_PP,
          evThreshold: done ? MATERIALITY_SETTLED_FLIP_EV : MATERIALITY_FLIP_EV,
          exactPmf: done && isExactPmf,
        });
        if (refPlanA) {
          // Silently refresh locked Plan A's deep metrics without changing its sequence.
          planA = Object.assign({}, planA, {
            win_prob: refPlanA.win_prob,
            score: refPlanA.score,
            rollouts: refPlanA.rollouts,
            flip_ev: refPlanA.flip_ev || planA.flip_ev,
          });
        }

        if (!mat.isMaterial) {
          // Row 3: Different Step 1, < 2.0 pp -> Plan A locked & settled, Plan B in alternatives #2.
          stagedUpgrade = null;
          const nextAlts = dedupeCandidates([planB].concat(candidates.slice(1)), planA);
          if (alternativesOpen) pendingAlternatives = nextAlts;
          else alternatives = nextAlts;
          deepState = done ? "settled" : "searching";
        } else {
          // Deep search found a materially better line (>= 2.0 pp or saturated EV >= 2.0):
          // auto-promote Plan B cleanly in place and keep previous Plan A in alternatives.
          const prevLockedPlanA = planA;
          planA = planB;
          stagedUpgrade = null;
          const nextAlts = dedupeCandidates(
            [prevLockedPlanA].concat(candidates.slice(1)),
            planA
          );
          if (alternativesOpen) pendingAlternatives = nextAlts;
          else alternatives = nextAlts;
          deepState = done ? "settled" : "searching";
        }
      }

      if (done) {
        pushDebugEntry({
          ts: Date.now(),
          event: "search_settled",
          reqId,
          phase,
          mode: searchMeta.mode,
          elapsedMs: Math.round(searchMeta.elapsedMs),
          totalRollouts: searchMeta.totalRollouts,
          nnEvals: searchMeta.nnEvals,
          vVec: searchMeta.vVec,
          candidates: compactCandidatesForDebug(candidates),
        });
      }
      emitChange();
      return getViewModel();
    }

    function onSearchError(reqId, error) {
      if (reqId && activeReqId && reqId !== activeReqId) {
        return getViewModel();
      }
      const msg = error && error.message ? error.message : String(error || "Unknown search error");
      pushDebugEntry({
        ts: Date.now(),
        event: "search_error",
        reqId,
        message: msg,
      });
      if (/unknown card|unsupported|season/i.test(msg)) {
        cancelActiveSearchInternal();
        status = "unsupported";
        unsupportedReason = UNSUPPORTED_MESSAGE;
        errorMessage = null;
        planA = null;
        alternatives = [];
        stagedUpgrade = null;
        deepState = "idle";
        deepDone = true;
      } else {
        status = "error";
        errorMessage = msg;
        deepState = "idle";
        deepDone = true;
      }
      emitChange();
      return getViewModel();
    }

    function acceptStagedUpgrade() {
      if (!stagedUpgrade) return getViewModel();
      const prevPlanA = planA;
      planA = stagedUpgrade.candidate;
      stagedUpgrade = null;
      hoveredAltIndex = null;
      pinnedAltIndex = null;
      const pool = prevPlanA
        ? [prevPlanA].concat(pendingAlternatives || alternatives)
        : pendingAlternatives || alternatives;
      alternatives = dedupeCandidates(pool, planA);
      pendingAlternatives = null;
      deepState = deepDone ? "settled" : "searching";
      emitChange();
      return getViewModel();
    }

    function dismissStagedUpgrade() {
      if (!stagedUpgrade) return getViewModel();
      const dismissedCand = stagedUpgrade.candidate;
      stagedUpgrade = null;
      if (hoveredAltIndex === "staged") hoveredAltIndex = null;
      const pool = [dismissedCand].concat(pendingAlternatives || alternatives);
      alternatives = dedupeCandidates(pool, planA);
      pendingAlternatives = null;
      deepState = deepDone ? "settled" : "searching";
      emitChange();
      return getViewModel();
    }

    function setHoveredAlt(index) {
      if (index === null || index === undefined) {
        hoveredAltIndex = null;
      } else if (index === "staged") {
        hoveredAltIndex = stagedUpgrade ? "staged" : null;
      } else if (Number.isInteger(index) && index >= 0 && index < alternatives.length) {
        hoveredAltIndex = index;
      } else {
        hoveredAltIndex = null;
      }
      emitChange();
      return getViewModel();
    }

    function setPinnedAlt(index) {
      if (index === null || index === undefined) {
        pinnedAltIndex = null;
      } else if (Number.isInteger(index) && index >= 0 && index < alternatives.length) {
        pinnedAltIndex = index;
      } else {
        pinnedAltIndex = null;
      }
      emitChange();
      return getViewModel();
    }

    function promoteAlternative(index) {
      if (!Number.isInteger(index) || index < 0 || index >= alternatives.length) {
        return getViewModel();
      }
      const chosen = alternatives[index];
      const prevPlanA = planA;
      planA = chosen;
      stagedUpgrade = null;
      hoveredAltIndex = null;
      pinnedAltIndex = null;
      const pool = prevPlanA
        ? [prevPlanA].concat(alternatives.filter((_, i) => i !== index))
        : alternatives.filter((_, i) => i !== index);
      alternatives = dedupeCandidates(pool, planA);
      pendingAlternatives = null;
      emitChange();
      return getViewModel();
    }

    function setAlternativesOpen(isOpen) {
      alternativesOpen = Boolean(isOpen);
      if (!alternativesOpen && pendingAlternatives !== null) {
        alternatives = pendingAlternatives;
        pendingAlternatives = null;
      }
      emitChange();
      return getViewModel();
    }

    function updateSettings(partial) {
      const prevDeepSearch = settings.deepSearch;
      const merged = Object.assign({}, settings, partial || {});
      if (partial && typeof partial.deepSearch !== "boolean" && partial.deepBudgetMs !== undefined) {
        delete merged.deepSearch;
      }
      settings = sanitizeSettings(merged);
      persistSettings();
      if (partial && partial.recentGamesLimit !== undefined) {
        trimRecentGames(settings.recentGamesLimit);
      }
      if (stagedUpgrade) {
        stagedUpgrade = Object.assign({}, stagedUpgrade, {
          expandedStrip: !settings.boardHighlights,
          suppressBoardBadge:
            stagedUpgrade.isMultiSelect ||
            stagedUpgrade.collidesWithPlanAStep2 ||
            !settings.boardHighlights,
        });
      }
      if (
        settings.deepSearch !== prevDeepSearch &&
        currentState &&
        computeIsHeroTurn(currentState) &&
        (status === "active" || status === "calculating")
      ) {
        if (!settings.deepSearch) {
          cancelActiveSearchInternal();
          deepDone = true;
          deepProgress = 1;
          deepState = planA ? "settled" : "idle";
        } else if (!isClockGuardActive()) {
          cancelActiveSearchInternal();
          reqCounter += 1;
          activeReqId = reqCounter;
          deepState = "searching";
          deepProgress = 0;
          deepDone = false;
          if (onRequestSearch) {
            onRequestSearch({
              reqId: activeReqId,
              state: currentState,
              deepBudgetMs: DEEP_SEARCH_ANYTIME_BUDGET_MS,
              deepSearch: true,
              preset: "regime-r4-hybrid-deep",
            });
          }
        }
      }
      emitChange();
      return Object.assign({}, settings);
    }

    function getSettings() {
      return Object.assign({}, settings);
    }

    function getDebugEntryCount() {
      return debugRing.length;
    }

    function loadRecentGames() {
      try {
        const raw = storage.getItem(RECENT_GAMES_STORAGE_KEY);
        if (!raw) return [];
        const parsed = JSON.parse(raw);
        return Array.isArray(parsed) ? parsed : [];
      } catch (_) {
        return [];
      }
    }

    function writeRecentGames(list) {
      const items = Array.isArray(list) ? list.slice() : [];
      for (let attempt = 0; attempt < 3; attempt++) {
        try {
          storage.setItem(RECENT_GAMES_STORAGE_KEY, JSON.stringify(items));
          return;
        } catch (_) {
          if (items.length <= 1) return;
          items.pop();
        }
      }
    }

    function trimRecentGames(limit) {
      const maxKeep = VALID_RECENT_GAME_LIMITS.has(limit) ? limit : 3;
      const list = loadRecentGames();
      if (list.length > maxKeep) {
        writeRecentGames(list.slice(0, maxKeep));
      }
    }

    function getDebugSnapshot(extra) {
      return Object.assign(
        {
          version: "0.3.5",
          exportedAt: new Date().toISOString(),
          engineInfo,
          settings: Object.assign({}, settings),
          playerNames: playerNames.slice(),
          mySeat,
          currentState: currentState || null,
          entries: debugRing.slice(),
        },
        extra && typeof extra === "object" ? extra : null
      );
    }

    function saveRecentGame(extra) {
      if (!currentState && debugRing.length === 0) return null;
      const snapshot = getDebugSnapshot(extra);
      const tableUrl = snapshot.tableUrl || null;
      const tableId = extractTableIdFromUrl(tableUrl) || (tableUrl ? String(tableUrl) : "unknown");
      const heroSeat = getEffectiveHeroSeat(currentState);
      const names = Array.isArray(playerNames) ? playerNames : [];
      const playerCount =
        currentState && Array.isArray(currentState.players) && currentState.players.length > 0
          ? currentState.players.length
          : names.length;
      const opponents = [];
      for (let i = 0; i < names.length; i++) {
        if (i === heroSeat) continue;
        if (names[i]) opponents.push(names[i]);
      }
      const record = {
        tableId,
        tableUrl,
        savedAt: snapshot.exportedAt,
        season: currentState ? currentState.season || null : null,
        playerCount,
        opponents,
        round: currentState && Number.isInteger(currentState.round) ? currentState.round : null,
        label: "",
        snapshot,
      };
      record.label = formatRecentGameLabel(record);
      const list = loadRecentGames().filter((g) => g && g.tableId !== tableId);
      list.unshift(record);
      const maxKeep = VALID_RECENT_GAME_LIMITS.has(settings.recentGamesLimit)
        ? settings.recentGamesLimit
        : 3;
      writeRecentGames(list.slice(0, maxKeep));
      return record;
    }

    function getRecentGames() {
      const maxKeep = VALID_RECENT_GAME_LIMITS.has(settings.recentGamesLimit)
        ? settings.recentGamesLimit
        : 3;
      return loadRecentGames().slice(0, maxKeep);
    }

    return {
      onWorkerReady,
      onDecisionState,
      onNonDecisionState,
      onSearchSnapshot,
      onSearchError,
      acceptStagedUpgrade,
      dismissStagedUpgrade,
      setHoveredAlt,
      setPinnedAlt,
      promoteAlternative,
      setAlternativesOpen,
      updateSettings,
      getSettings,
      getDebugEntryCount,
      getDebugSnapshot,
      saveRecentGame,
      getRecentGames,
      getViewModel,
    };
  }

  return {
    SETTINGS_STORAGE_KEY,
    MARKET_PRICES,
    DEFAULT_SETTINGS,
    TYPE_ARG_TO_NAME,
    createController,
    formatAction,
    formatCandidateActions,
    actionsEqual,
    sequencesEqual,
    targetsCollide,
    evaluateMateriality,
    isUnsupportedState,
  };
});
