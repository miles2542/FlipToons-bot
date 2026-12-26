(function () {
  "use strict";

  if (window.__ftAdvisorPageHookLoaded) return;
  window.__ftAdvisorPageHookLoaded = true;

  // Read-only BGA page-world observer. Never calls BGA action endpoints or synthetic clicks.
  const MSG_SOURCE = "fliptoons-advisor-page";
  const BRIDGE_SOURCE = "fliptoons-advisor-bridge";
  let tracker = null;
  let attachedGame = null;
  let finalFlipActive = false;
  let pendingEmit = null;
  let emitScheduled = false;

  function compactCard(c) {
    if (!c || typeof c !== "object") return null;
    return {
      id: c.id ?? null,
      type: c.type ?? null,
      typeArg: c.typeArg ?? null,
      name: c.name ?? null,
      location: c.location ?? null,
      locationArg: c.locationArg ?? null,
      flipped: Boolean(c.flipped),
    };
  }

  function extractPlayerColors(g) {
    const gdPlayers = g.gamedatas?.players || {};
    return tracker.playerOrder.map((pid) => {
      const raw = gdPlayers[pid]?.color;
      if (typeof raw === "string") {
        const cleaned = raw.trim().replace(/^#/, "");
        if (/^[0-9a-fA-F]{6}$/.test(cleaned)) return cleaned;
        if (/^[0-9a-fA-F]{3}$/.test(cleaned)) {
          return (
            cleaned[0] +
            cleaned[0] +
            cleaned[1] +
            cleaned[1] +
            cleaned[2] +
            cleaned[2]
          );
        }
      }
      return "818181";
    });
  }

  function getSeatContext(g) {
    const rawPid =
      g.player_id !== undefined && g.player_id !== null ? String(g.player_id) : null;
    const isSpectator =
      Boolean(g.isSpectator) || !rawPid || !tracker.pidToSeat.has(rawPid);
    const heroPid = !isSpectator ? rawPid : null;
    const mySeat = !isSpectator ? tracker.pidToSeat.get(rawPid) : null;
    return {
      mySeat,
      heroPid,
      isSpectator,
      playerNames: tracker.playerNames.slice(),
      playerColors: extractPlayerColors(g),
      playerIds: tracker.playerOrder.slice(),
    };
  }

  function readClockSec(pid) {
    if (pid === null || pid === undefined || pid === "") return null;
    const el = document.getElementById(`timeToThink_${pid}`);
    if (!el) return null;
    const text = (el.textContent || "").trim();
    if (!text) return null;
    const parts = text.split(":");
    if (parts.length === 2) {
      const mStr = parts[0].trim();
      const sStr = parts[1].trim();
      if (!/^\d+$/.test(mStr) || !/^\d+$/.test(sStr)) return null;
      const m = Number(mStr);
      const s = Number(sStr);
      if (!Number.isFinite(m) || !Number.isFinite(s) || s >= 60) return null;
      return m * 60 + s;
    }
    if (parts.length === 3) {
      const hStr = parts[0].trim();
      const mStr = parts[1].trim();
      const sStr = parts[2].trim();
      if (!/^\d+$/.test(hStr) || !/^\d+$/.test(mStr) || !/^\d+$/.test(sStr)) return null;
      const h = Number(hStr);
      const m = Number(mStr);
      const s = Number(sStr);
      if (!Number.isFinite(h) || !Number.isFinite(m) || !Number.isFinite(s) || m >= 60 || s >= 60) {
        return null;
      }
      return h * 3600 + m * 60 + s;
    }
    return null;
  }

  function readBoardSnapshot(g) {
    const market = {
      display: g.market?.display?.getCards ? g.market.display.getCards().map(compactCard) : [],
      discard: g.market?.discard?.getCards ? g.market.discard.getCards().map(compactCard) : [],
    };
    const players = {};
    const gdPlayers = g.gamedatas?.players || {};
    for (const pid of Object.keys(gdPlayers)) {
      players[pid] = {
        deckCount: g.playerArea?.deck?.[pid]?.getCardNumber
          ? Number(g.playerArea.deck[pid].getCardNumber())
          : Number(gdPlayers[pid]?.deck ?? 0),
        display: g.playerArea?.display?.[pid]?.getCards
          ? g.playerArea.display[pid].getCards().map(compactCard)
          : [],
        dismiss: g.playerArea?.dismiss?.[pid]?.getCards
          ? g.playerArea.dismiss[pid].getCards().map(compactCard)
          : [],
      };
    }
    const rawActive = g.gamedatas?.gamestate?.active_player;
    return {
      activePlayer: rawActive !== undefined && rawActive !== null ? String(rawActive) : null,
      finalFlip: finalFlipActive || Boolean(document.querySelector("#jj-final-turn-notice p")),
      market,
      players,
    };
  }

  function emitReady(g) {
    if (!tracker) return;
    const ctx = getSeatContext(g);
    window.postMessage(
      {
        source: MSG_SOURCE,
        type: "fliptoons_ready",
        mySeat: ctx.mySeat,
        heroPid: ctx.heroPid,
        isSpectator: ctx.isSpectator,
        playerNames: ctx.playerNames,
        playerColors: ctx.playerColors,
        playerIds: ctx.playerIds,
        season: tracker.season,
      },
      window.location.origin
    );
  }

  function emitDecisionState(g, stateName) {
    if (!tracker) return;
    const state = tracker.toAdvisorStateInput();
    const ctx = getSeatContext(g);
    const activePid =
      Number.isInteger(state.active_player) && ctx.playerIds[state.active_player]
        ? ctx.playerIds[state.active_player]
        : null;
    const clockSec = readClockSec(ctx.heroPid || activePid);
    window.postMessage(
      {
        source: MSG_SOURCE,
        type: "decision_state",
        stateName,
        mySeat: ctx.mySeat,
        heroPid: ctx.heroPid,
        isSpectator: ctx.isSpectator,
        playerNames: ctx.playerNames,
        playerColors: ctx.playerColors,
        playerIds: ctx.playerIds,
        clockSec,
        state,
      },
      window.location.origin
    );
  }

  function emitNonDecisionState(g, stateName) {
    if (!tracker) return;
    const ctx = getSeatContext(g);
    window.postMessage(
      {
        source: MSG_SOURCE,
        type: "non_decision_state",
        stateName,
        activeSeat: tracker.activePlayer,
        mySeat: ctx.mySeat,
        isSpectator: ctx.isSpectator,
        round: tracker.round,
        finalFlipTriggered: Boolean(tracker.finalFlipTriggered),
        playerNames: ctx.playerNames,
        playerColors: ctx.playerColors,
        playerIds: ctx.playerIds,
        forcedPrompt: tracker.lastForcedPrompt || null,
      },
      window.location.origin
    );
  }

  function scheduleStateEmit(g, stateName, isDecision) {
    pendingEmit = { g, stateName, isDecision };
    if (emitScheduled) return;
    emitScheduled = true;
    Promise.resolve().then(() => {
      emitScheduled = false;
      const item = pendingEmit;
      pendingEmit = null;
      if (!item || !tracker) return;
      try {
        if (item.isDecision) {
          emitDecisionState(item.g, item.stateName);
        } else {
          emitNonDecisionState(item.g, item.stateName);
        }
      } catch (_) {}
    });
  }

  function attach(g) {
    if (g.__ftAdvisorAttached || !window.FlipToonsStateTracker) return;
    g.__ftAdvisorAttached = true;
    attachedGame = g;
    try {
      console.info("[FlipToons Advisor] page_hook attached", {
        game_name: g.game_name,
        hasMarket: Boolean(g.market),
        hasPlayerArea: Boolean(g.playerArea),
        url: window.location.href,
      });
    } catch (_) {}

    tracker = new window.FlipToonsStateTracker();
    finalFlipActive = Boolean(
      document.querySelector("#jj-final-turn-notice p") || g.gamedatas?.finalFlip
    );
    tracker.initFromGamedatas(g.gamedatas, null);
    tracker.syncFromBoardSnapshot(readBoardSnapshot(g));

    emitReady(g);

    const nm = g.notificationManager;
    if (nm) {
      const proto = Object.getPrototypeOf(nm);
      const keys = new Set([
        ...Object.getOwnPropertyNames(nm),
        ...(proto ? Object.getOwnPropertyNames(proto) : []),
      ]);
      for (const k of keys) {
        if (!k.startsWith("notif_") || typeof nm[k] !== "function") continue;
        const orig = nm[k];
        const notifName = k.slice(6);
        nm[k] = function (...args) {
          try {
            if (notifName === "finalFlipActivated") finalFlipActive = true;
            tracker.applyNotif(notifName, args[0]);
          } catch (_) {}
          return orig.apply(this, args);
        };
      }
    }

    if (typeof g.format_string_recursive === "function") {
      const origFormat = g.format_string_recursive;
      g.format_string_recursive = function (log, args) {
        try {
          if (typeof log === "string" && log.length > 0 && (!args || !args.processed)) {
            tracker.applyLogEntry(log, args);
          }
        } catch (_) {}
        return origFormat.apply(this, arguments);
      };
    }

    if (typeof g.onEnteringState === "function") {
      const origEnter = g.onEnteringState;
      g.onEnteringState = function (stateName, stateObj) {
        const res = origEnter.apply(this, arguments);
        try {
          if (stateName === "gameEnd") finalFlipActive = false;
          const isDecision = tracker.applyStateEvent(stateName, stateObj, readBoardSnapshot(g));
          scheduleStateEmit(g, stateName, isDecision);
        } catch (_) {}
        return res;
      };
    }

    // If joined mid-turn, emit the initial settled state immediately.
    const initState = g.gamedatas?.gamestate?.name;
    if (initState) {
      if (tracker.isDecisionState(initState, g.gamedatas.gamestate)) {
        emitDecisionState(g, initState);
      } else {
        emitNonDecisionState(g, initState);
      }
    }
  }

  function emitCurrentSnapshot(g) {
    if (!g || !tracker) return;
    emitReady(g);
    const curState = g.gamedatas?.gamestate?.name;
    if (curState) {
      if (tracker.isDecisionState(curState, g.gamedatas.gamestate)) {
        emitDecisionState(g, curState);
      } else {
        emitNonDecisionState(g, curState);
      }
    }
  }

  let lastDebugBlobUrl = null;
  window.addEventListener("message", (ev) => {
    if (ev.origin !== window.location.origin) return;
    const msg = ev.data;
    if (!msg || msg.source !== BRIDGE_SOURCE) return;
    if (msg.type === "fliptoons_ping") {
      if (attachedGame && tracker) {
        emitCurrentSnapshot(attachedGame);
      }
      return;
    }
    if (msg.type === "create_debug_blob") {
      try {
        const text = typeof msg.payload === "string" ? msg.payload : "{}";
        const blob = new Blob([text], { type: "application/json;charset=utf-8" });
        const blobUrl = URL.createObjectURL(blob);
        const prev = lastDebugBlobUrl;
        lastDebugBlobUrl = blobUrl;
        if (prev && prev !== blobUrl) {
          setTimeout(() => {
            try {
              URL.revokeObjectURL(prev);
            } catch (_) {}
          }, 15000);
        }
        window.postMessage(
          {
            source: MSG_SOURCE,
            type: "debug_blob_ready",
            reqId: msg.reqId,
            blobUrl,
          },
          window.location.origin
        );
      } catch (_) {}
    }
  });

  function boot() {
    const start = Date.now();
    let timer = null;
    function poll() {
      const g = window.gameui;
      const gname = g && typeof g.game_name === "string" ? g.game_name.toLowerCase() : "";
      if (g && gname && !gname.startsWith("fliptoons")) {
        // Different BGA game on /table — stop immediately with zero overhead.
        return;
      }
      if (g && gname.startsWith("fliptoons") && g.gamedatas) {
        attach(g);
        return;
      }
      const elapsed = Date.now() - start;
      const nextDelay = elapsed < 30000 ? 300 : 1500;
      timer = setTimeout(poll, nextDelay);
    }
    poll();
    window.addEventListener("pagehide", () => {
      if (timer !== null) clearTimeout(timer);
    });
  }

  boot();
})();
