(function () {
  "use strict";

  // Read-only BGA page-world observer. Never calls BGA action endpoints or synthetic clicks.
  const MSG_SOURCE = "fliptoons-advisor-page";
  let tracker = null;
  let finalFlipActive = false;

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

  function emitAdvisorState(g, stateName) {
    if (!tracker) return;
    const state = tracker.toAdvisorStateInput();
    const myPid = g.player_id !== undefined && g.player_id !== null ? String(g.player_id) : null;
    const mySeat =
      !g.isSpectator && myPid && tracker.pidToSeat.has(myPid) ? tracker.pidToSeat.get(myPid) : null;
    window.postMessage(
      {
        source: MSG_SOURCE,
        type: "decision_state",
        stateName,
        mySeat,
        playerNames: tracker.playerNames,
        state,
      },
      window.location.origin
    );
  }

  function attach(g) {
    if (g.__ftAdvisorAttached || !window.FlipToonsStateTracker) return;
    g.__ftAdvisorAttached = true;

    tracker = new window.FlipToonsStateTracker();
    finalFlipActive = Boolean(document.querySelector("#jj-final-turn-notice p") || g.gamedatas?.finalFlip);
    tracker.initFromGamedatas(g.gamedatas, null);
    tracker.syncFromBoardSnapshot(readBoardSnapshot(g));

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
          if (isDecision) {
            emitAdvisorState(g, stateName);
          }
        } catch (_) {}
        return res;
      };
    }

    // If joined mid-turn during a decision state, emit immediately (initFromGamedatas already applied it).
    const initState = g.gamedatas?.gamestate?.name;
    if (initState && tracker.isDecisionState(initState, g.gamedatas.gamestate)) {
      emitAdvisorState(g, initState);
    }
  }

  function boot() {
    const start = Date.now();
    const timer = setInterval(() => {
      const g = window.gameui;
      if (g && g.game_name === "fliptoons" && g.gamedatas && g.market && g.playerArea) {
        clearInterval(timer);
        attach(g);
        return;
      }
      if (Date.now() - start > 30000) {
        clearInterval(timer);
      }
    }, 300);
  }

  boot();
})();
