(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  }
  if (typeof window !== "undefined" && typeof document !== "undefined" && !api.__skipAutoInit) {
    api.bootstrap();
  }
})(typeof globalThis !== "undefined" ? globalThis : typeof window !== "undefined" ? window : this, function () {
  "use strict";

  const MSG_SOURCE = "fliptoons-advisor-page";
  const SLOW_SEARCH_MS = 700;

  function formatSignedPp(val) {
    if (typeof val !== "number" || !Number.isFinite(val)) return "";
    const sign = val > 0 ? "+" : "";
    return `${sign}${val.toFixed(1)}%`;
  }

  function formatPlanBDelta(staged) {
    if (!staged) return "";
    if (staged.metric === "win_prob") {
      return `+${Number(staged.deltaWinPp || 0).toFixed(1)}%`;
    }
    return `+${Number(staged.deltaFlipEv || 0).toFixed(1)} Fame`;
  }

  function getSeatName(seat, playerNames) {
    if (
      typeof seat === "number" &&
      Array.isArray(playerNames) &&
      typeof playerNames[seat] === "string" &&
      playerNames[seat].trim().length > 0
    ) {
      return playerNames[seat].trim();
    }
    if (typeof seat === "number" && Number.isInteger(seat)) {
      return `Player ${seat + 1}`;
    }
    return "Opponent";
  }

  function actionZoneFor(kind) {
    switch (kind) {
      case "hire":
      case "crow_hire":
      case "horse_discard":
        return "market";
      case "dismiss":
      case "target_dismiss":
        return "grid";
      case "raccoon_hire":
        return "modal";
      case "pig_place":
        return "deck";
      case "pass":
      case "skip":
      case "confirm":
      case "horse_cycle":
        return "action_bar";
      default:
        return "board";
    }
  }

  function toBoardTarget(act, activePid, playerIds, stepNum) {
    if (!act) return null;
    const zone = actionZoneFor(act.kind);
    const ids = Array.isArray(playerIds) ? playerIds : [];
    let playerId = null;
    if (act.kind === "dismiss" || act.kind === "target_dismiss") {
      playerId = activePid ?? null;
    } else if (act.kind === "pig_place" || act.kind === "raccoon_hire") {
      if (act.targetSeat !== null && act.targetSeat !== undefined && ids[act.targetSeat] != null) {
        playerId = ids[act.targetSeat];
      }
    }

    const slot =
      act.kind === "dismiss" || act.kind === "target_dismiss"
        ? act.bgaSlot !== undefined
          ? act.bgaSlot
          : null
        : act.slot !== undefined
        ? act.slot
        : null;

    return {
      stepNum,
      kind: act.kind,
      zone,
      cardId: act.cardId !== undefined && act.cardId !== null ? act.cardId : null,
      slot,
      depth: act.depth !== undefined ? act.depth : null,
      playerId,
    };
  }

  function toPanelViewModel(vm, offscreenState, opts) {
    const view = vm || {};
    const options = opts || {};
    const slowSearchElapsed = Boolean(options.slowSearchElapsed);
    const offscreenDir =
      offscreenState && (offscreenState.direction === "above" || offscreenState.direction === "below")
        ? offscreenState.direction
        : null;

    const rawStatus = view.status || "cold_start";
    let lifecycle = rawStatus;
    if (rawStatus === "calculating" && !slowSearchElapsed) {
      lifecycle = "waiting";
    } else if (rawStatus === "error") {
      lifecycle = "waiting";
    }

    const playerNames = Array.isArray(view.playerNames) ? view.playerNames : [];
    const playerColors = Array.isArray(view.playerColors) ? view.playerColors : [];
    const heroSeat = typeof view.heroSeat === "number" ? view.heroSeat : 0;
    const activeSeat = typeof view.activeSeat === "number" ? view.activeSeat : null;
    const isEndgame = Boolean(view.isFinalMarketTurn || view.finalFlipTriggered);

    let statusText = "FLIPTOONS";
    let statusKind = "opp";
    if (rawStatus === "cold_start") {
      statusText = "LOADING…";
      statusKind = "opp";
    } else if (rawStatus === "unsupported") {
      statusText = "UNSUPPORTED";
      statusKind = "opp";
    } else if (rawStatus === "game_end") {
      statusText = "GAME OVER";
      statusKind = "opp";
    } else if (rawStatus === "error") {
      statusText = "ADVISOR ERROR";
      statusKind = "opp";
    } else if (rawStatus === "forced_action") {
      const heroLabel = view.isSpectator
        ? `${getSeatName(heroSeat, playerNames).toUpperCase()}'S TURN`
        : "YOUR TURN";
      statusText = isEndgame ? `FINAL · ${heroLabel}` : heroLabel;
      statusKind = isEndgame ? "final" : "hero";
    } else if (view.isHeroTurn && (rawStatus === "active" || rawStatus === "calculating")) {
      const heroLabel = view.isSpectator
        ? `${getSeatName(heroSeat, playerNames).toUpperCase()}'S TURN`
        : "YOUR TURN";
      statusText = isEndgame ? `FINAL · ${heroLabel}` : heroLabel;
      statusKind = isEndgame ? "final" : "hero";
    } else if (rawStatus === "opponent_turn") {
      const oppLabel =
        activeSeat !== null
          ? `${getSeatName(activeSeat, playerNames).toUpperCase()}'S TURN`
          : "OPPONENT TURN";
      statusText = isEndgame ? `FINAL · ${oppLabel}` : oppLabel;
      statusKind = isEndgame ? "final" : "opp";
    } else {
      if (view.stateName === "flip" || view.stateName === "afterFlipStart") {
        statusText = isEndgame ? "FINAL FLIP…" : "FLIPPING…";
      } else if (typeof view.round === "number") {
        statusText = isEndgame ? `FINAL · ROUND ${view.round}` : `ROUND ${view.round}`;
      }
      statusKind = isEndgame ? "final" : "opp";
    }

    const outlook = view.outlook || {};
    const flipEvObj = outlook.projectedFlipEv || outlook.currentFlipEv || null;
    const flipEv =
      flipEvObj && Number.isFinite(flipEvObj.mean_fame) ? Number(flipEvObj.mean_fame) : null;
    const currentFlipEvMean =
      outlook.currentFlipEv && Number.isFinite(outlook.currentFlipEv.mean_fame)
        ? Number(outlook.currentFlipEv.mean_fame)
        : null;
    const flipEvDelta =
      flipEv !== null && currentFlipEvMean !== null ? flipEv - currentFlipEvMean : null;
    const hit30Prob =
      flipEvObj && Number.isFinite(flipEvObj.p_ge_30) ? Number(flipEvObj.p_ge_30) : null;

    const opponents = [];
    const seatCount = Math.max(
      playerNames.length,
      playerColors.length,
      Array.isArray(outlook.vVec) ? outlook.vVec.length : 0
    );
    for (let s = 0; s < seatCount; s++) {
      if (s === heroSeat) continue;
      opponents.push({
        seatIndex: s,
        name: getSeatName(s, playerNames),
        color: playerColors[s] || "818181",
        winProb:
          Array.isArray(outlook.vVec) && Number.isFinite(outlook.vVec[s])
            ? Number(outlook.vVec[s])
            : null,
        criticsChoice: view.criticsChoiceSeat === s,
      });
    }

    const steps = [];
    const completed = Array.isArray(view.completedSteps) ? view.completedSteps : [];
    for (const c of completed) {
      if (!c) continue;
      steps.push({
        completed: true,
        kind: c.kind,
        label: c.label || "",
        cost: c.cost !== undefined ? c.cost : null,
      });
    }

    const rawActions =
      view.displayedPlan && Array.isArray(view.displayedPlan.actions)
        ? view.displayedPlan.actions
        : [];
    let nextStepNum = 1;
    for (let i = 0; i < rawActions.length; i++) {
      const act = rawActions[i];
      if (!act) continue;
      if (act.isSubstep && steps.length > 0 && !steps[steps.length - 1].completed) {
        const parent = steps[steps.length - 1];
        if (!Array.isArray(parent.substeps)) parent.substeps = [];
        parent.substeps.push(act.label || "");
        continue;
      }
      const stepNum = nextStepNum++;
      steps.push({
        stepNum,
        completed: false,
        kind: act.kind,
        label: act.label || "",
        subline: act.subline || null,
        cost: act.cost !== undefined ? act.cost : null,
        offscreen: stepNum === 1 ? offscreenDir : null,
      });
    }

    const rawAlts = Array.isArray(view.alternatives) ? view.alternatives : [];
    const alternatives = rawAlts.map((alt, idx) => {
      const altEv =
        alt && alt.flipEv && Number.isFinite(alt.flipEv.mean_fame)
          ? Number(alt.flipEv.mean_fame)
          : null;
      return {
        rank: idx + 2,
        summary: alt && alt.summary ? alt.summary : "",
        delta: alt && typeof alt.deltaWinPp === "number" ? alt.deltaWinPp : null,
        deltaText:
          alt && typeof alt.deltaWinPp === "number" ? formatSignedPp(alt.deltaWinPp) : "",
        flipEv: altEv,
      };
    });

    let planB = null;
    if (view.stagedUpgrade) {
      const firstAct =
        Array.isArray(view.stagedUpgrade.formattedActions) &&
        view.stagedUpgrade.formattedActions.length > 0
          ? view.stagedUpgrade.formattedActions[0]
          : null;
      planB = {
        kind: firstAct ? firstAct.kind : "hire",
        deltaText: formatPlanBDelta(view.stagedUpgrade),
        headline: view.stagedUpgrade.label || (firstAct ? firstAct.label : ""),
      };
    }

    let offPlanNote = null;
    if (view.playedMove) {
      offPlanNote = {
        label: view.playedMove.label || "",
        deltaText:
          typeof view.playedMove.deltaWinPp === "number"
            ? ` (${formatSignedPp(view.playedMove.deltaWinPp)})`
            : "",
      };
    }

    const ctrlSettings = view.settings || {};
    const seats = [];
    for (let s = 0; s < seatCount; s++) {
      seats.push({ seatIndex: s, name: getSeatName(s, playerNames) });
    }

    let emptyMessage = "Waiting for market turn…";
    if (rawStatus === "error") {
      emptyMessage = view.errorMessage || "Advisor error";
    } else if (rawStatus === "calculating" && !slowSearchElapsed) {
      emptyMessage = "Analyzing…";
    }

    const turnKey = [
      view.round ?? 0,
      view.phase ?? "",
      view.subphase ?? "",
      activeSeat ?? "",
      completed.length,
      view.playedMove ? view.playedMove.label : "",
    ].join(":");

    const seasonTag =
      view.season === "combined"
        ? "S1+S2"
        : view.season === "s1"
        ? "S1"
        : view.season === "s2"
        ? "S2"
        : null;
    const meta = view.searchMeta || {};
    const telemetryParts = [];
    if (seasonTag) telemetryParts.push(seasonTag);
    if (typeof view.round === "number") telemetryParts.push(`R${view.round}`);
    if (typeof view.heroSpendableFame === "number") telemetryParts.push(`${view.heroSpendableFame}F`);
    if (typeof view.heroDeckTotal === "number") telemetryParts.push(`${view.heroDeckTotal} cards`);
    if (meta.totalRollouts > 0) {
      const modeShort =
        meta.mode === "final_market_exact_pmf"
          ? `${meta.totalRollouts.toLocaleString()} exact`
          : `${meta.totalRollouts} sims`;
      const msStr =
        meta.elapsedMs >= 1000
          ? ` · ${(meta.elapsedMs / 1000).toFixed(1)}s`
          : meta.elapsedMs > 0
          ? ` · ${Math.round(meta.elapsedMs)}ms`
          : "";
      telemetryParts.push(`${modeShort}${msStr}`);
    } else if (meta.mode) {
      telemetryParts.push("NN");
    }
    const telemetryText = telemetryParts.join(" · ");

    return {
      lifecycle,
      statusText,
      statusKind,
      isEndgame,
      isFinalFlip: Boolean(view.finalFlipTriggered),
      isOpponentTurn: rawStatus === "opponent_turn" || (!view.isHeroTurn && rawStatus === "active"),
      heroWinProb: typeof outlook.winProb === "number" ? outlook.winProb : null,
      settled: view.deepState === "settled",
      deepState: view.deepState || "idle",
      clockGuardActive: Boolean(view.clockGuardActive),
      searchElapsedMs: Number(meta.elapsedMs || 0),
      searchMode: meta.mode || null,
      flipEv,
      currentFlipEvMean,
      flipEvDelta,
      hit30Prob,
      telemetryText,
      heroHasCriticsChoice:
        view.criticsChoiceSeat !== null && view.criticsChoiceSeat === heroSeat,
      opponents,
      offPlanNote,
      steps,
      truncatedAtReveal: Boolean(view.displayedPlan && view.displayedPlan.truncatedAtReveal),
      searchProgress: view.deepDone ? 0 : Number(view.deepProgress || 0),
      turnKey,
      alternatives,
      pinnedAltIndex:
        typeof view.pinnedAltIndex === "number" ? view.pinnedAltIndex + 2 : null,
      planB,
      settings: {
        opponentTurns: ctrlSettings.opponentTurns || "outlook",
        boardHighlights: ctrlSettings.boardHighlights !== false,
        deepSearch: ctrlSettings.deepSearch !== false,
        deepSearchMs:
          typeof ctrlSettings.deepBudgetMs === "number" ? ctrlSettings.deepBudgetMs : 120000,
      },
      isSpectating: Boolean(view.isSpectator),
      seats,
      followedSeat: heroSeat,
      unsupportedReason: view.unsupportedReason || null,
      emptyMessage,
    };
  }

  function toBoardModel(vm, playerIds) {
    const view = vm || {};
    const ids = Array.isArray(playerIds) ? playerIds : [];
    const enabled = Boolean(view.board && view.board.highlightsActive);
    if (!enabled) {
      return {
        enabled: false,
        modalMode: null,
        steps: [],
        planB: null,
        previewAltIndex: null,
        previewSteps: [],
      };
    }

    const activeSeat = typeof view.activeSeat === "number" ? view.activeSeat : view.heroSeat;
    const activePid =
      typeof activeSeat === "number" && ids[activeSeat] !== undefined ? ids[activeSeat] : null;

    const planAActions =
      view.planA && Array.isArray(view.planA.actions)
        ? view.planA.actions
        : Array.isArray(view.board.steps)
        ? view.board.steps
        : [];

    const steps = [];
    const maxBoardSteps = view.subphase === "horse_market_cycle" ? 6 : 3;
    let stepNum = 1;
    for (let i = 0; i < planAActions.length; i++) {
      const act = planAActions[i];
      if (!act) continue;
      if (act.isSubstep && act.kind === "horse_cycle") continue;
      if (stepNum > maxBoardSteps) break;
      steps.push(toBoardTarget(act, activePid, ids, stepNum));
      stepNum += 1;
    }

    let previewAltIndex = null;
    let previewSteps = [];
    const altIdx =
      typeof view.hoveredAltIndex === "number"
        ? view.hoveredAltIndex
        : typeof view.pinnedAltIndex === "number"
        ? view.pinnedAltIndex
        : null;
    if (
      altIdx !== null &&
      Array.isArray(view.alternatives) &&
      view.alternatives[altIdx] &&
      Array.isArray(view.alternatives[altIdx].actions)
    ) {
      previewAltIndex = altIdx + 2;
      const altActions = view.alternatives[altIdx].actions;
      for (let i = 0; i < altActions.length && i < 3; i++) {
        const target = toBoardTarget(altActions[i], activePid, ids, i + 1);
        if (target) {
          target.altRank = previewAltIndex;
          previewSteps.push(target);
        }
      }
    }

    let planB = null;
    if (view.board.orStep && view.stagedUpgrade && previewAltIndex === null) {
      const target = toBoardTarget(view.board.orStep, activePid, ids, 1);
      if (target) {
        target.deltaText = formatPlanBDelta(view.stagedUpgrade);
        planB = target;
      }
    }

    return {
      enabled: true,
      modalMode: view.subphase === "raccoon_hire" ? "raccoon_hire" : null,
      steps,
      planB,
      previewAltIndex,
      previewSteps,
    };
  }

  function bootstrap() {
    const runtimeApi =
      typeof browser !== "undefined" && browser.runtime
        ? browser.runtime
        : typeof chrome !== "undefined" && chrome.runtime
        ? chrome.runtime
        : null;
    if (!runtimeApi) return;

    let workerCtx = null;
    let controller = null;
    let panel = null;
    let boardOverlay = null;
    let mounted = false;

    let currentPlayerIds = [];
    let offscreenState = { direction: null, step: null };
    let pendingSearchReqId = 0;
    let slowSearchElapsed = false;
    let slowSearchTimer = null;

    function clearSlowSearchTimer() {
      if (slowSearchTimer !== null) {
        clearTimeout(slowSearchTimer);
        slowSearchTimer = null;
      }
      pendingSearchReqId = 0;
      slowSearchElapsed = false;
    }

    function armSlowSearchTimer(reqId) {
      clearSlowSearchTimer();
      pendingSearchReqId = reqId;
      slowSearchElapsed = false;
      slowSearchTimer = setTimeout(() => {
        slowSearchTimer = null;
        if (pendingSearchReqId === reqId && controller) {
          slowSearchElapsed = true;
          renderAll(controller.getViewModel());
        }
      }, SLOW_SEARCH_MS);
    }

    let lastBoardModelKey = null;

    function renderAll(vm) {
      if (!mounted || !panel || !boardOverlay) return;
      panel.render(toPanelViewModel(vm, offscreenState, { slowSearchElapsed }));
      const nextBoard = toBoardModel(vm, currentPlayerIds);
      const nextBoardKey = JSON.stringify(nextBoard);
      if (nextBoardKey !== lastBoardModelKey) {
        lastBoardModelKey = nextBoardKey;
        boardOverlay.update(nextBoard);
      }
    }

    function postWorkerCancel(reqId) {
      if (!workerCtx || !workerCtx.worker) return;
      const msg = reqId ? { type: "cancel", reqId } : { type: "cancel" };
      workerCtx.worker.postMessage(msg);
    }

    function createAdvisorWorker() {
      const workerUrl = runtimeApi.getURL("worker.js");
      const glueUrl = runtimeApi.getURL("wasm/fliptoons_wasm.js");
      const wasmUrl = runtimeApi.getURL("wasm/fliptoons_wasm_bg.wasm");
      let blobUrl = null;
      let w = null;
      try {
        const bootstrapSrc = `importScripts(${JSON.stringify(workerUrl)});`;
        const blob = new Blob([bootstrapSrc], { type: "application/javascript" });
        blobUrl = URL.createObjectURL(blob);
        w = new Worker(blobUrl);
      } catch (_) {
        if (blobUrl) {
          try { URL.revokeObjectURL(blobUrl); } catch (_e) {}
          blobUrl = null;
        }
        w = new Worker(workerUrl);
      }
      const releaseBlob = () => {
        if (blobUrl) {
          try { URL.revokeObjectURL(blobUrl); } catch (_) {}
          blobUrl = null;
        }
      };
      setTimeout(releaseBlob, 10000);

      w.onmessage = (ev) => {
        releaseBlob();
        const msg = ev.data || {};
        if (!controller) return;
        if (msg.type === "ready") {
          controller.onWorkerReady(msg.info);
        } else if (msg.type === "snapshot") {
          if (msg.reqId === pendingSearchReqId) {
            clearSlowSearchTimer();
          }
          controller.onSearchSnapshot(msg.reqId, msg);
        } else if (msg.type === "error") {
          if (!msg.reqId || msg.reqId === pendingSearchReqId) {
            clearSlowSearchTimer();
          }
          controller.onSearchError(msg.reqId, msg.error);
        }
      };

      w.onerror = (err) => {
        releaseBlob();
        clearSlowSearchTimer();
        if (controller) {
          controller.onSearchError(0, err && err.message ? err.message : "Worker error");
        }
      };

      w.postMessage({ type: "init", glueUrl, wasmUrl });
      return { worker: w, glueUrl, wasmUrl };
    }

    function ensureMounted() {
      if (mounted) return;
      const ControllerApi =
        (typeof globalThis !== "undefined" && globalThis.FlipToonsAdvisorController) ||
        window.FlipToonsAdvisorController;
      const PanelApi =
        (typeof globalThis !== "undefined" && globalThis.FlipToonsAdvisorPanel) ||
        window.FlipToonsAdvisorPanel;
      const OverlayApi =
        (typeof globalThis !== "undefined" && globalThis.FlipToonsBoardOverlay) ||
        window.FlipToonsBoardOverlay;
      if (!ControllerApi || !PanelApi || !OverlayApi) {
        try {
          console.warn("[FlipToons Advisor] missing module", {
            controller: Boolean(ControllerApi),
            panel: Boolean(PanelApi),
            overlay: Boolean(OverlayApi),
          });
        } catch (_) {}
        return;
      }
      mounted = true;

      boardOverlay = OverlayApi.createBoardOverlay({
        onOffscreenChange(info) {
          const nextDir = info && info.direction ? info.direction : null;
          if (nextDir === offscreenState.direction) return;
          offscreenState = { direction: nextDir, step: info ? info.step : null };
          if (controller && panel) {
            panel.render(
              toPanelViewModel(controller.getViewModel(), offscreenState, {
                slowSearchElapsed,
              })
            );
          }
        },
      });

      let extVersion = "0.3.5";
      try {
        if (runtimeApi && typeof runtimeApi.getManifest === "function") {
          const mf = runtimeApi.getManifest();
          if (mf && mf.version) extVersion = String(mf.version);
        }
      } catch (_) {}

      function buildDebugExtra() {
        return {
          version: extVersion,
          tableUrl:
            typeof window !== "undefined" && window.location ? window.location.href : null,
        };
      }

      let blobReqSeq = 0;
      const pendingBlobReqs = new Map();
      window.addEventListener("message", (ev) => {
        if (ev.origin !== window.location.origin) return;
        const m = ev.data;
        if (!m || m.source !== MSG_SOURCE || m.type !== "debug_blob_ready") return;
        const resolver = pendingBlobReqs.get(m.reqId);
        if (resolver) {
          pendingBlobReqs.delete(m.reqId);
          resolver(typeof m.blobUrl === "string" ? m.blobUrl : null);
        }
      });

      function requestDebugBlobUrl(payload) {
        return new Promise((resolve) => {
          const reqId = ++blobReqSeq;
          const timer = setTimeout(() => {
            if (pendingBlobReqs.has(reqId)) {
              pendingBlobReqs.delete(reqId);
              resolve(null);
            }
          }, 300);
          pendingBlobReqs.set(reqId, (url) => {
            clearTimeout(timer);
            resolve(url);
          });
          try {
            window.postMessage(
              {
                source: "fliptoons-advisor-bridge",
                type: "create_debug_blob",
                reqId,
                payload,
              },
              window.location.origin
            );
          } catch (_) {
            clearTimeout(timer);
            pendingBlobReqs.delete(reqId);
            resolve(null);
          }
        });
      }

      function getSavedGamesList() {
        if (!controller || typeof controller.getRecentGames !== "function") return [];
        return controller.getRecentGames().map((g) => ({
          tableId: g.tableId,
          label: g.label || g.tableId,
          season: g.season,
          playerCount: g.playerCount,
          round: g.round,
          savedAt: g.savedAt,
        }));
      }

      function getDebugPayloadFor(tableId) {
        if (!controller) return "{}";
        if (tableId && tableId !== "__current__" && typeof controller.getRecentGames === "function") {
          const match = controller.getRecentGames().find((g) => g && g.tableId === tableId);
          if (match && match.snapshot) {
            return JSON.stringify(match.snapshot, null, 2);
          }
        }
        if (typeof controller.getDebugSnapshot !== "function") return "{}";
        return JSON.stringify(controller.getDebugSnapshot(buildDebugExtra()), null, 2);
      }

      function getDebugFilenameFor(tableId) {
        let meta = null;
        if (tableId && tableId !== "__current__" && controller && typeof controller.getRecentGames === "function") {
          meta = controller.getRecentGames().find((g) => g && g.tableId === tableId) || null;
        }
        const stamp = (meta && meta.savedAt ? meta.savedAt : new Date().toISOString())
          .replace(/[:.]/g, "-")
          .slice(0, 19);
        if (meta) {
          const sTag =
            meta.season === "combined" ? "S1S2" : meta.season ? String(meta.season).toUpperCase() : "FT";
          const pTag = meta.playerCount ? `${meta.playerCount}P` : "";
          const rTag = meta.round ? `R${meta.round}` : "";
          const tTag = meta.tableId && /^\d+$/.test(meta.tableId) ? meta.tableId : "";
          const parts = ["fliptoons-debug", sTag, pTag, rTag, tTag, stamp].filter(Boolean);
          return `${parts.join("-")}.json`;
        }
        return `fliptoons-debug-${stamp}.json`;
      }

      function persistCurrentGame() {
        if (controller && typeof controller.saveRecentGame === "function") {
          try {
            controller.saveRecentGame(buildDebugExtra());
          } catch (_) {}
        }
      }

      panel = PanelApi.createAdvisorPanel({
        onHoverAlt(rank) {
          if (!controller) return;
          controller.setHoveredAlt(typeof rank === "number" ? rank - 2 : null);
        },
        onPinAlt(rank) {
          if (!controller) return;
          controller.setPinnedAlt(typeof rank === "number" ? rank - 2 : null);
        },
        onAcceptPlanB() {
          if (!controller) return;
          controller.acceptStagedUpgrade();
        },
        onDismissPlanB() {
          if (!controller) return;
          controller.dismissStagedUpgrade();
        },
        onSettingChange(key, value) {
          if (!controller) return;
          const mappedKey =
            key === "deepSearchMs"
              ? "deepBudgetMs"
              : key === "followedSeat"
              ? "followSeat"
              : key;
          controller.updateSettings({ [mappedKey]: value });
        },
        onFollowSeat(seatIndex) {
          if (!controller) return;
          controller.updateSettings({ followSeat: seatIndex });
        },
        getRecentGames() {
          persistCurrentGame();
          return getSavedGamesList();
        },
        getDebugJson(tableId) {
          return getDebugPayloadFor(tableId);
        },
        getDebugFilename(tableId) {
          return getDebugFilenameFor(tableId);
        },
        onSaveDebugJson(tableId) {
          const payload = getDebugPayloadFor(tableId);
          const filename = getDebugFilenameFor(tableId);
          if (!runtimeApi || typeof runtimeApi.sendMessage !== "function") {
            return Promise.resolve({ ok: false, error: "runtime messaging unavailable" });
          }
          try {
            const ret = runtimeApi.sendMessage({
              type: "download_debug_json",
              filename,
              payload,
            });
            if (ret && typeof ret.then === "function") {
              return ret;
            }
            return new Promise((resolve) => {
              runtimeApi.sendMessage(
                { type: "download_debug_json", filename, payload },
                (resp) => resolve(resp || { ok: false })
              );
            });
          } catch (err) {
            return Promise.resolve({
              ok: false,
              error: err && err.message ? err.message : "Download failed",
            });
          }
        },
        requestDebugBlobUrl(payload) {
          return requestDebugBlobUrl(payload);
        },
      });

      controller = ControllerApi.createController({
        onChange(vm) {
          renderAll(vm);
          if (vm && (vm.deepDone || vm.status === "game_end")) {
            persistCurrentGame();
          }
        },
        onRequestSearch({ reqId, state, deepBudgetMs, deepSearch, preset }) {
          if (!workerCtx) {
            workerCtx = createAdvisorWorker();
          }
          armSlowSearchTimer(reqId);
          workerCtx.worker.postMessage({
            type: "advise",
            reqId,
            glueUrl: workerCtx.glueUrl,
            wasmUrl: workerCtx.wasmUrl,
            state,
            deepBudgetMs,
            deepSearch,
            preset,
          });
        },
        onCancelSearch({ reqId }) {
          clearSlowSearchTimer();
          postWorkerCancel(reqId);
        },
      });

      workerCtx = createAdvisorWorker();
      renderAll(controller.getViewModel());
      try {
        console.info("[FlipToons Advisor] panel mounted", { url: window.location.href });
      } catch (_) {}
    }

    function injectPageScript(relPath) {
      return new Promise((resolve, reject) => {
        const s = document.createElement("script");
        s.src = runtimeApi.getURL(relPath);
        s.onload = () => {
          s.remove();
          resolve();
        };
        s.onerror = (e) => {
          s.remove();
          reject(e);
        };
        (document.head || document.documentElement).appendChild(s);
      });
    }

    window.addEventListener("message", (ev) => {
      if (ev.origin !== window.location.origin) return;
      const msg = ev.data;
      if (!msg || msg.source !== MSG_SOURCE) return;

      if (
        msg.type !== "fliptoons_ready" &&
        msg.type !== "decision_state" &&
        msg.type !== "non_decision_state"
      ) {
        return;
      }

      if (Array.isArray(msg.playerIds)) {
        currentPlayerIds = msg.playerIds.slice();
      }

      ensureMounted();
      if (!controller) return;

      if (msg.type === "fliptoons_ready") {
        const supportedSeasons = new Set(["s1", "s2", "combined"]);
        const isUnsupportedSeason =
          (msg.season && !supportedSeasons.has(msg.season)) ||
          (Array.isArray(msg.playerIds) && msg.playerIds.length > 0 && msg.playerIds.length < 2);
        if (isUnsupportedSeason) {
          controller.onNonDecisionState({
            stateName: "init",
            mySeat: msg.mySeat,
            playerNames: msg.playerNames,
            playerColors: msg.playerColors,
            state: {
              season: msg.season || "unknown",
              players: (msg.playerIds || []).map(() => ({})),
            },
          });
        }
        return;
      }

      if (msg.type === "decision_state") {
        controller.onDecisionState({
          stateName: msg.stateName,
          mySeat: msg.mySeat,
          playerNames: msg.playerNames,
          playerColors: msg.playerColors,
          clockSec: msg.clockSec,
          state: msg.state,
        });
        return;
      }

      if (msg.type === "non_decision_state") {
        clearSlowSearchTimer();
        postWorkerCancel(null);
        controller.onNonDecisionState({
          stateName: msg.stateName,
          mySeat: msg.mySeat,
          playerNames: msg.playerNames,
          playerColors: msg.playerColors,
          forcedPrompt: msg.forcedPrompt || null,
        });
      }
    });

    window.addEventListener("pagehide", () => {
      if (controller && typeof controller.saveRecentGame === "function") {
        try {
          let v = "0.3.5";
          if (runtimeApi && typeof runtimeApi.getManifest === "function") {
            const mf = runtimeApi.getManifest();
            if (mf && mf.version) v = String(mf.version);
          }
          controller.saveRecentGame({
            version: v,
            tableUrl: typeof window !== "undefined" && window.location ? window.location.href : null,
          });
        } catch (_) {}
      }
      clearSlowSearchTimer();
      if (workerCtx && workerCtx.worker) {
        workerCtx.worker.terminate();
      }
      workerCtx = null;
      if (boardOverlay) {
        boardOverlay.destroy();
        boardOverlay = null;
      }
      if (panel) {
        panel.destroy();
        panel = null;
      }
      controller = null;
      mounted = false;
    });

    // Ping MAIN-world page_hook (registered via manifest world:"MAIN"); fall back to script tag if needed.
    function pingPageHook() {
      try {
        window.postMessage(
          { source: "fliptoons-advisor-bridge", type: "fliptoons_ping" },
          window.location.origin
        );
      } catch (_) {}
    }
    try {
      console.info("[FlipToons Advisor] bridge loaded", { url: window.location.href });
    } catch (_) {}
    pingPageHook();
    setTimeout(() => {
      if (!mounted) {
        pingPageHook();
        // Fallback injection only if MAIN-world content_script did not load (e.g. older browser).
        injectPageScript("state_tracker.js")
          .then(() => injectPageScript("page_hook.js"))
          .then(() => pingPageHook())
          .catch((err) => {
            try {
              console.warn("[FlipToons Advisor] fallback page script injection failed", err);
            } catch (_) {}
          });
      }
    }, 600);
  }

  return {
    toPanelViewModel,
    toBoardModel,
    toBoardTarget,
    bootstrap,
  };
});
