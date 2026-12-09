// ==UserScript==
// @name         BGA FlipToons Lossless Capture
// @namespace    https://github.com/miles2542/fliptoons-bot
// @version      0.2.0
// @description  Read-only lossless logger for Board Game Arena FlipToons (gameplay, spectator, replay, tutorial)
// @author       miles2542
// @match        https://boardgamearena.com/*/fliptoons*
// @match        https://*.boardgamearena.com/*/fliptoons*
// @match        https://boardgamearena.com/tutorial/tutorial/frame.html?*game=fliptoons*
// @match        https://*.boardgamearena.com/tutorial/tutorial/frame.html?*game=fliptoons*
// @run-at       document-idle
// @grant        unsafeWindow
// @grant        GM_getValue
// @grant        GM_setValue
// @grant        GM_deleteValue
// @grant        GM_listValues
// @grant        GM_addStyle
// @grant        GM_download
// @grant        GM_registerMenuCommand
// @grant        GM_log
// ==/UserScript==

/* ==UserConfig==
capture:
  autoDownloadOnEnd:
    title: Auto-download JSON on game end
    type: checkbox
    default: false
  maxStoredTables:
    title: Max tables kept in ScriptCat storage
    type: number
    default: 40
    min: 5
    max: 200
  showHud:
    title: Show floating capture pill
    type: checkbox
    default: true
==/UserConfig== */

(function () {
  "use strict";

  const INDEX_KEY = "ft_capture_index_v1";
  const TABLE_PREFIX = "ft_capture_table_v1_";
  const SCHEMA_VERSION = 1;
  const CLONE_MAX_DEPTH = 12;

  const pageWin = unsafeWindow;
  let activeRecord = null;
  let saveTimer = null;
  let dirty = false;
  let hudEl = null;
  let finalFlipActive = false;
  // BGA notif_cardStacked overwrites stock cards with compressed objects lacking type/typeArg/rank/cardCount.
  const cardMetaById = new Map();

  function cfgAutoDownload() {
    return Boolean(GM_getValue("capture.autoDownloadOnEnd", false));
  }

  function cfgMaxTables() {
    const n = Number(GM_getValue("capture.maxStoredTables", 40));
    return Number.isFinite(n) && n >= 5 ? n : 40;
  }

  function cfgShowHud() {
    return Boolean(GM_getValue("capture.showHud", true));
  }

  function safeClone(value, maxDepth = CLONE_MAX_DEPTH) {
    const seen = new WeakSet();
    function walk(v, depth) {
      if (v === null || v === undefined) return v;
      const t = typeof v;
      if (t === "string" || t === "number" || t === "boolean") return v;
      if (t !== "object") return undefined;
      if (depth > maxDepth) return "[MaxDepth]";
      if (v instanceof Node || (pageWin.Node && v instanceof pageWin.Node)) {
        return `[Node:${v.nodeName}#${v.id || ""}]`;
      }
      if (seen.has(v)) return "[Circular]";
      seen.add(v);
      if (Array.isArray(v)) {
        return v.map((item) => walk(item, depth + 1));
      }
      const out = {};
      for (const k of Object.keys(v)) {
        try {
          const next = v[k];
          if (typeof next === "function") continue;
          const cloned = walk(next, depth + 1);
          if (cloned !== undefined) out[k] = cloned;
        } catch (err) {
          out[k] = `[Err:${err?.message || "unreadable"}]`;
        }
      }
      return out;
    }
    return walk(value, 0);
  }

  function rememberCardMeta(c) {
    if (!c || typeof c !== "object" || c.id === undefined || c.id === null) return;
    if (c.typeArg === undefined || c.typeArg === null) return;
    cardMetaById.set(String(c.id), {
      type: c.type ?? null,
      typeArg: c.typeArg,
      name: c.name ?? null,
      rank: c.rank ?? null,
      cardCount: c.cardCount ?? null,
    });
  }

  function compactCard(c) {
    if (!c || typeof c !== "object") return null;
    rememberCardMeta(c);
    const cached = c.id !== undefined && c.id !== null ? cardMetaById.get(String(c.id)) : null;
    return {
      id: c.id ?? null,
      type: c.type ?? cached?.type ?? null,
      typeArg: c.typeArg ?? cached?.typeArg ?? null,
      name: c.name ?? cached?.name ?? null,
      rank: c.rank ?? cached?.rank ?? null,
      cardCount: c.cardCount ?? cached?.cardCount ?? null,
      location: c.location ?? null,
      locationArg: c.locationArg ?? null,
      flipped: Boolean(c.flipped),
    };
  }

  function registerCatalogCard(record, c) {
    if (!record || !c || typeof c !== "object") return;
    rememberCardMeta(c);
    const key = c.typeArg !== undefined && c.typeArg !== null ? String(c.typeArg) : null;
    if (!key || record.cardCatalog[key]) return;
    record.cardCatalog[key] = safeClone(
      {
        type: c.type ?? null,
        typeArg: c.typeArg,
        name: c.name ?? null,
        rank: c.rank ?? null,
        cardCount: c.cardCount ?? null,
        cardColor: c.cardColor ?? null,
        specialAbility: c.specialAbility ?? null,
        ability: c.ability ?? null,
        fullDescription: c.fullDescription ?? null,
      },
      CLONE_MAX_DEPTH
    );
  }

  function scanCardsForCatalog(record, obj, depth = 0) {
    if (!obj || typeof obj !== "object" || depth > 7) return;
    if (Array.isArray(obj)) {
      for (const item of obj) scanCardsForCatalog(record, item, depth + 1);
      return;
    }
    if ("typeArg" in obj && "rank" in obj && "name" in obj) {
      registerCatalogCard(record, obj);
      return;
    }
    for (const k of Object.keys(obj)) {
      const val = obj[k];
      if (val && typeof val === "object") {
        scanCardsForCatalog(record, val, depth + 1);
      }
    }
  }

  function detectMode(g) {
    if (location.pathname.includes("/tutorial/")) return "tutorial";
    if (pageWin.g_archive_mode || typeof pageWin.g_replayFrom !== "undefined") return "replay";
    if (g.isSpectator) return "spectator";
    return "play";
  }

  function readMarketPrices() {
    const nodes = document.querySelectorAll("#fl-market-area-display-value-indicators .fl-icon[data-type='coin']");
    return Array.from(nodes)
      .map((el) => Number(el.textContent.trim()))
      .filter((n) => Number.isFinite(n));
  }

  function readLiveMoveNbr(g) {
    if (g.last_move_id !== undefined && g.last_move_id !== null) {
      const n = Number(g.last_move_id);
      if (Number.isFinite(n)) return n;
    }
    const domText = document.querySelector("#move_nbr")?.textContent?.trim();
    if (domText) {
      const n = Number(domText);
      if (Number.isFinite(n)) return n;
    }
    const initNbr = g.gamedatas?.notifications?.move_nbr;
    return initNbr !== undefined && initNbr !== null ? Number(initNbr) : null;
  }

  function readBoardSnapshot(g) {
    const market = {
      prices: readMarketPrices(),
      deckCount: g.market?.deck?.getCardNumber ? Number(g.market.deck.getCardNumber()) : null,
      display: g.market?.display?.getCards ? g.market.display.getCards().map(compactCard) : [],
      discard: g.market?.discard?.getCards ? g.market.discard.getCards().map(compactCard) : [],
    };

    const players = {};
    const gdPlayers = g.gamedatas?.players || {};
    for (const pid of Object.keys(gdPlayers)) {
      const fameCtrl = g.playerArea?.fameCounters?.[pid]?.[0];
      const miscCards = g.playerArea?.miscCards?.[pid]?.getCards
        ? g.playerArea.miscCards[pid].getCards().map((c) => c.type)
        : [];
      players[pid] = {
        name: gdPlayers[pid]?.name ?? null,
        playerNo: Number(gdPlayers[pid]?.playerNo ?? 0),
        score: g.scoreCtrl?.[pid]?.getValue ? Number(g.scoreCtrl[pid].getValue()) : Number(gdPlayers[pid]?.score ?? 0),
        fame: fameCtrl?.getValue ? Number(fameCtrl.getValue()) : Number(gdPlayers[pid]?.scoreAux ?? 0),
        deckCount: g.playerArea?.deck?.[pid]?.getCardNumber
          ? Number(g.playerArea.deck[pid].getCardNumber())
          : Number(gdPlayers[pid]?.deck ?? 0),
        display: g.playerArea?.display?.[pid]?.getCards
          ? g.playerArea.display[pid].getCards().map(compactCard)
          : [],
        dismiss: g.playerArea?.dismiss?.[pid]?.getCards
          ? g.playerArea.dismiss[pid].getCards().map(compactCard)
          : [],
        miscCards,
      };
    }

    const rawActive = g.gamedatas?.gamestate?.active_player;
    const rawRemaining = g.gamedatas?.gamestate?.args?.iconFame;
    return {
      moveNbr: readLiveMoveNbr(g),
      stateId: g.gamedatas?.gamestate?.id ?? null,
      stateName: g.gamedatas?.gamestate?.name ?? null,
      activePlayer: rawActive !== undefined && rawActive !== null ? String(rawActive) : null,
      activeRemainingFame: rawRemaining !== undefined && rawRemaining !== null ? Number(rawRemaining) : null,
      finalFlip: finalFlipActive || Boolean(document.querySelector("#jj-final-turn-notice p")),
      market,
      players,
    };
  }

  function createOrLoadRecord(g) {
    const tableId = String(g.table_id || `unknown_${Date.now()}`);
    const key = TABLE_PREFIX + tableId;
    const existing = GM_getValue(key, null);

    if (existing && existing.schemaVersion === SCHEMA_VERSION && String(existing.meta?.tableId) === tableId) {
      scanCardsForCatalog(existing, g.gamedatas);
      existing.sessions.push({
        resumedAt: new Date().toISOString(),
        url: location.href,
        mode: detectMode(g),
        playerId: g.player_id ?? null,
        isSpectator: Boolean(g.isSpectator),
      });
      existing.initialGamedatasSnapshots.push({
        capturedAt: new Date().toISOString(),
        gamedatas: safeClone(g.gamedatas, CLONE_MAX_DEPTH),
        board: readBoardSnapshot(g),
      });
      return existing;
    }

    const record = {
      schemaVersion: SCHEMA_VERSION,
      meta: {
        tableId,
        gameName: g.game_name || "fliptoons",
        gameVersion: g.game_version || null,
        mode: detectMode(g),
        playerId: g.player_id ?? null,
        isSpectator: Boolean(g.isSpectator),
        playerCount: Object.keys(g.gamedatas?.players || {}).length,
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        finished: false,
      },
      sessions: [
        {
          startedAt: new Date().toISOString(),
          url: location.href,
          mode: detectMode(g),
          playerId: g.player_id ?? null,
          isSpectator: Boolean(g.isSpectator),
        },
      ],
      initialGamedatasSnapshots: [],
      cardCatalog: {},
      events: [],
    };
    scanCardsForCatalog(record, g.gamedatas);
    record.initialGamedatasSnapshots.push({
      capturedAt: new Date().toISOString(),
      gamedatas: safeClone(g.gamedatas, CLONE_MAX_DEPTH),
      board: readBoardSnapshot(g),
    });
    return record;
  }

  async function persistRecord(record) {
    if (!record) return;
    record.meta.updatedAt = new Date().toISOString();
    const tableId = String(record.meta.tableId);
    const key = TABLE_PREFIX + tableId;
    await GM.setValue(key, record);

    let index = GM_getValue(INDEX_KEY, []);
    if (!Array.isArray(index)) index = [];
    const entry = {
      tableId,
      mode: record.meta.mode,
      playerCount: record.meta.playerCount,
      events: record.events.length,
      finished: Boolean(record.meta.finished),
      createdAt: record.meta.createdAt,
      updatedAt: record.meta.updatedAt,
    };
    const pos = index.findIndex((x) => String(x.tableId) === tableId);
    if (pos >= 0) index[pos] = entry;
    else index.unshift(entry);
    index.sort((a, b) => (b.updatedAt || "").localeCompare(a.updatedAt || ""));

    const limit = cfgMaxTables();
    while (index.length > limit) {
      const removed = index.pop();
      if (removed?.tableId) {
        await GM.deleteValue(TABLE_PREFIX + removed.tableId);
      }
    }
    await GM.setValue(INDEX_KEY, index);
    dirty = false;
    updateHud();
  }

  function scheduleSave() {
    dirty = true;
    updateHud();
    if (saveTimer) return;
    saveTimer = setTimeout(() => {
      saveTimer = null;
      if (dirty && activeRecord) {
        persistRecord(activeRecord).catch((err) => GM_log(`Save failed: ${err?.message || err}`, "error"));
      }
    }, 1500);
  }

  function pushEvent(kind, payload) {
    if (!activeRecord) return;
    const seq = activeRecord.events.length + 1;
    activeRecord.events.push({
      seq,
      ts: new Date().toISOString(),
      kind,
      ...payload,
    });
    scanCardsForCatalog(activeRecord, payload);
    scheduleSave();
  }

  function downloadJson(filename, dataObj) {
    const json = JSON.stringify(dataObj, null, 2);
    const blob = new Blob([json], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    try {
      GM_download({
        url,
        name: filename,
        saveAs: false,
        onload: () => setTimeout(() => URL.revokeObjectURL(url), 5000),
        onerror: () => {
          const a = document.createElement("a");
          a.href = url;
          a.download = filename;
          document.body.appendChild(a);
          a.click();
          a.remove();
          setTimeout(() => URL.revokeObjectURL(url), 5000);
        },
      });
    } catch (_) {
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
    }
  }

  function exportCurrentTable() {
    if (!activeRecord) return;
    const mode = activeRecord.meta.mode;
    const tid = activeRecord.meta.tableId;
    downloadJson(`fliptoons_${mode}_table_${tid}.json`, activeRecord);
  }

  function exportAllTables() {
    const index = GM_getValue(INDEX_KEY, []);
    const tables = [];
    for (const item of Array.isArray(index) ? index : []) {
      const rec = GM_getValue(TABLE_PREFIX + item.tableId, null);
      if (rec) tables.push(rec);
    }
    const stamp = new Date().toISOString().replace(/[:.]/g, "-");
    downloadJson(`fliptoons_corpus_${tables.length}games_${stamp}.json`, {
      exportedAt: new Date().toISOString(),
      schemaVersion: SCHEMA_VERSION,
      tableCount: tables.length,
      tables,
    });
  }

  async function clearAllStored() {
    const keys = await GM.listValues();
    for (const k of keys) {
      if (k === INDEX_KEY || k.startsWith(TABLE_PREFIX)) {
        await GM.deleteValue(k);
      }
    }
    updateHud();
    GM_log("Cleared all stored FlipToons captures", "info");
  }

  function hookGameUi(g) {
    if (g.__ftCaptureHooked) return;
    g.__ftCaptureHooked = true;

    const nm = g.notificationManager;
    if (nm) {
      const proto = Object.getPrototypeOf(nm);
      const keys = new Set([...Object.getOwnPropertyNames(nm), ...(proto ? Object.getOwnPropertyNames(proto) : [])]);
      for (const k of keys) {
        if (!k.startsWith("notif_") || typeof nm[k] !== "function") continue;
        const orig = nm[k];
        const notifName = k.slice(6);
        nm[k] = function (...args) {
          try {
            if (notifName === "finalFlipActivated") finalFlipActive = true;
            pushEvent("notif", {
              name: notifName,
              args: safeClone(args[0], CLONE_MAX_DEPTH),
            });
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
            pushEvent("log_entry", {
              log,
              args: safeClone(args, CLONE_MAX_DEPTH),
            });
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
          const isEnd = stateName === "gameEnd";
          if (isEnd) {
            finalFlipActive = false;
            if (activeRecord) activeRecord.meta.finished = true;
          }
          pushEvent("state", {
            stateName,
            state: safeClone(stateObj, CLONE_MAX_DEPTH),
            board: readBoardSnapshot(g),
          });
          if (isEnd && activeRecord) {
            persistRecord(activeRecord).then(() => {
              if (cfgAutoDownload()) exportCurrentTable();
            });
          }
        } catch (_) {}
        return res;
      };
    }

    if (typeof g.bgaPerformAction === "function") {
      const origAction = g.bgaPerformAction;
      g.bgaPerformAction = function (actionName, args, opts) {
        try {
          pushEvent("player_action", {
            actionName,
            args: safeClone(args, CLONE_MAX_DEPTH),
            board: readBoardSnapshot(g),
          });
        } catch (_) {}
        return origAction.apply(this, arguments);
      };
    }

    window.addEventListener("pagehide", () => {
      if (dirty && activeRecord) {
        GM_setValue(TABLE_PREFIX + activeRecord.meta.tableId, activeRecord);
      }
    });
  }

  function updateHud() {
    if (!hudEl) return;
    const index = GM_getValue(INDEX_KEY, []);
    const storedCount = Array.isArray(index) ? index.length : 0;
    const evCount = activeRecord ? activeRecord.events.length : 0;
    const mode = activeRecord ? activeRecord.meta.mode : "wait";
    const statusEl = hudEl.querySelector(".ft-cap-status");
    if (statusEl) {
      statusEl.textContent = `FT [${mode}] ${evCount} ev · ${storedCount} saved`;
    }
  }

  function mountHud() {
    if (!cfgShowHud() || hudEl) return;
    GM_addStyle(`
      #ft-cap-hud {
        position: fixed;
        right: 12px;
        bottom: 12px;
        z-index: 99999;
        display: flex;
        align-items: center;
        gap: 6px;
        padding: 6px 10px;
        border-radius: 999px;
        background: rgba(20, 24, 31, 0.9);
        color: #f3f4f6;
        font: 12px/1.2 system-ui, -apple-system, sans-serif;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.35);
      }
      #ft-cap-hud button {
        border: 0;
        border-radius: 999px;
        padding: 3px 8px;
        cursor: pointer;
        font: 600 11px/1.2 system-ui, sans-serif;
        background: #3b82f6;
        color: #fff;
      }
      #ft-cap-hud button.ft-sec {
        background: #374151;
      }
      #ft-cap-hud button:hover {
        filter: brightness(1.12);
      }
    `);

    hudEl = document.createElement("div");
    hudEl.id = "ft-cap-hud";
    hudEl.innerHTML = `
      <span class="ft-cap-status">FT init...</span>
      <button type="button" data-act="one">Export</button>
      <button type="button" class="ft-sec" data-act="all">All</button>
    `;
    hudEl.querySelector('[data-act="one"]').addEventListener("click", exportCurrentTable);
    hudEl.querySelector('[data-act="all"]').addEventListener("click", exportAllTables);
    document.body.appendChild(hudEl);
    updateHud();
  }

  function registerMenus() {
    GM_registerMenuCommand("Export current FlipToons table (JSON)", exportCurrentTable);
    GM_registerMenuCommand("Export all stored FlipToons tables (JSON)", exportAllTables);
    GM_registerMenuCommand("Clear all stored FlipToons captures", () => {
      if (confirm("Delete all locally stored FlipToons captures?")) {
        clearAllStored();
      }
    });
  }

  function boot() {
    const start = Date.now();
    const timer = setInterval(() => {
      const g = pageWin.gameui;
      if (g && g.game_name === "fliptoons" && g.gamedatas && g.market && g.playerArea) {
        clearInterval(timer);
        finalFlipActive = Boolean(document.querySelector("#jj-final-turn-notice p") || g.gamedatas?.finalFlip);
        activeRecord = createOrLoadRecord(g);
        hookGameUi(g);
        registerMenus();
        mountHud();
        scheduleSave();
        GM_log(`FlipToons capture attached (table=${activeRecord.meta.tableId}, mode=${activeRecord.meta.mode})`, "info");
        return;
      }
      if (Date.now() - start > 30000) {
        clearInterval(timer);
      }
    }, 300);
  }

  boot();
})();
