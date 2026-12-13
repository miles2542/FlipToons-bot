// ==UserScript==
// @name         BGA FlipToons Lossless Capture
// @namespace    https://github.com/miles2542/fliptoons-bot
// @version      0.4.1
// @description  Read-only lossless logger & 1-click replay dumper for Board Game Arena FlipToons (gameplay, spectator, replay, tutorial, table metadata)
// @author       miles2542
// @match        https://boardgamearena.com/*/fliptoons*
// @match        https://*.boardgamearena.com/*/fliptoons*
// @match        https://boardgamearena.com/archive/replay/*
// @match        https://*.boardgamearena.com/archive/replay/*
// @match        https://boardgamearena.com/archive/archive/frame.html*
// @match        https://*.boardgamearena.com/archive/archive/frame.html*
// @match        https://boardgamearena.com/tablereplay*
// @match        https://*.boardgamearena.com/tablereplay*
// @match        https://boardgamearena.com/table?table=*
// @match        https://*.boardgamearena.com/table?table=*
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

  const SCRIPT_VERSION = "0.4.1";
  const INDEX_KEY = "ft_capture_index_v1";
  const LEGACY_TABLE_PREFIX = "ft_capture_table_v1_";
  const META_PREFIX = "ft_capture_meta_v2_";
  const CHUNK_PREFIX = "ft_capture_chunk_v2_";
  const TABLE_META_PREFIX = "ft_table_meta_v1_";
  const SCHEMA_VERSION = 2;
  const STORAGE_VERSION = 2;
  const CHUNK_SIZE = 100;
  const CLONE_MAX_DEPTH = 12;
  const SAVE_DEBOUNCE_MS = 3000;
  const SAVE_MAX_WAIT_MS = 15000;
  const HUD_THROTTLE_MS = 250;

  // Static per-typeArg text fields already preserved in cardCatalog[typeArg].
  const STATIC_CARD_TEXT_KEYS = new Set([
    "fullDescription",
    "ability",
    "specialAbility",
    "abilityBlocks",
  ]);

  const pageWin = unsafeWindow;
  let activeGameUi = null;
  let activeRecord = null;
  let metaDirty = false;
  let dirtyEventFrom = 0;
  let lastSavedChunkCount = 0;
  let saveTimer = null;
  let maxWaitTimer = null;
  let idleHandle = null;
  let isPersisting = false;
  let pendingPersist = false;
  let hudEl = null;
  let hudStatusEl = null;
  let hudTimer = null;
  let cachedStoredCount = 0;
  let cachedMarketPrices = null;
  let cachedMoveNbrEl = null;
  let finalFlipActive = false;
  let formatDepth = 0;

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

  function chunkKey(tableId, idx) {
    return `${CHUNK_PREFIX}${tableId}_${idx}`;
  }

  function tableMetaKey(tableId) {
    return `${TABLE_META_PREFIX}${tableId}`;
  }

  function loadTableMeta(tableId) {
    if (!tableId) return null;
    const val = GM_getValue(tableMetaKey(String(tableId)), null);
    return val && typeof val === "object" ? val : null;
  }

  function isDomNodeLike(v) {
    return typeof v.nodeType === "number" && typeof v.nodeName === "string";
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
      CLONE_MAX_DEPTH,
      null,
      false
    );
    metaDirty = true;
  }

  // Single-pass clone + fused card catalog extraction + static text dedup for already-cataloged cards.
  function safeClone(value, maxDepth = CLONE_MAX_DEPTH, catalogRecord = null, dedupCatalogCards = false) {
    if (value === null || value === undefined) return value;
    const vt = typeof value;
    if (vt === "string" || vt === "number" || vt === "boolean") return value;
    if (vt !== "object") return undefined;

    const seen = new WeakSet();
    function walk(v, depth) {
      if (v === null || v === undefined) return v;
      const t = typeof v;
      if (t === "string" || t === "number" || t === "boolean") return v;
      if (t !== "object") return undefined;
      if (depth > maxDepth) return "[MaxDepth]";
      if (isDomNodeLike(v)) {
        return `[Node:${v.nodeName}#${v.id || ""}]`;
      }
      if (seen.has(v)) return "[Circular]";
      seen.add(v);

      if (Array.isArray(v)) {
        const arr = new Array(v.length);
        for (let i = 0; i < v.length; i++) {
          arr[i] = walk(v[i], depth + 1);
        }
        return arr;
      }

      let isCatalogedCard = false;
      if (catalogRecord && "typeArg" in v && "rank" in v && "name" in v) {
        registerCatalogCard(catalogRecord, v);
        if (dedupCatalogCards && v.typeArg !== undefined && v.typeArg !== null) {
          isCatalogedCard = Boolean(catalogRecord.cardCatalog[String(v.typeArg)]);
        }
      }

      const out = {};
      const keys = Object.keys(v);
      for (let i = 0; i < keys.length; i++) {
        const k = keys[i];
        if (isCatalogedCard && STATIC_CARD_TEXT_KEYS.has(k)) continue;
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

  // Locale-agnostic mode detection matching fliptoons.js isReadOnly + archive DOM/URL signals.
  function detectMode(g) {
    if (location.pathname.includes("/tutorial/")) return "tutorial";
    if (
      Boolean(pageWin.g_archive_mode) ||
      typeof pageWin.g_replayFrom !== "undefined" ||
      location.pathname.includes("/archive/replay/") ||
      location.pathname.includes("/archive/archive/frame.html") ||
      Boolean(document.querySelector("#archive_restart"))
    ) {
      return "replay";
    }
    if (g.isSpectator) return "spectator";
    return "play";
  }

  function readMarketPrices(g) {
    if (cachedMarketPrices && cachedMarketPrices.length > 0) {
      return cachedMarketPrices.slice();
    }
    const nodes = document.querySelectorAll("#fl-market-area-display-value-indicators .fl-icon[data-type='coin']");
    const prices = [];
    for (let i = 0; i < nodes.length; i++) {
      const n = Number(nodes[i].textContent.trim());
      if (Number.isFinite(n)) prices.push(n);
    }
    if (prices.length > 0) {
      cachedMarketPrices = prices;
      return prices.slice();
    }
    return g?.gamedatas?.isCombiningGames ? [3, 3, 4, 7, 10, 15, 15] : [3, 4, 7, 10, 15];
  }

  function readLiveMoveNbr(g) {
    if (g.last_move_id !== undefined && g.last_move_id !== null) {
      const n = Number(g.last_move_id);
      if (Number.isFinite(n)) return n;
    }
    if (!cachedMoveNbrEl || !cachedMoveNbrEl.isConnected) {
      cachedMoveNbrEl = document.querySelector("#move_nbr");
    }
    const domText = cachedMoveNbrEl?.textContent?.trim();
    if (domText) {
      const n = Number(domText);
      if (Number.isFinite(n)) return n;
    }
    const initNbr = g.gamedatas?.notifications?.move_nbr;
    return initNbr !== undefined && initNbr !== null ? Number(initNbr) : null;
  }

  function readBoardSnapshot(g) {
    const market = {
      prices: readMarketPrices(g),
      deckCount: g.market?.deck?.getCardNumber ? Number(g.market.deck.getCardNumber()) : null,
      display: g.market?.display?.getCards ? g.market.display.getCards().map(compactCard) : [],
      discard: g.market?.discard?.getCards ? g.market.discard.getCards().map(compactCard) : [],
    };

    const players = {};
    const gdPlayers = g.gamedatas?.players || {};
    const pids = Object.keys(gdPlayers);
    for (let i = 0; i < pids.length; i++) {
      const pid = pids[i];
      const pInfo = gdPlayers[pid];
      const fameCtrl = g.playerArea?.fameCounters?.[pid]?.[0];
      const miscCards = g.playerArea?.miscCards?.[pid]?.getCards
        ? g.playerArea.miscCards[pid].getCards().map((c) => c.type)
        : [];
      players[pid] = {
        name: pInfo?.name ?? null,
        playerNo: Number(pInfo?.playerNo ?? 0),
        score: g.scoreCtrl?.[pid]?.getValue ? Number(g.scoreCtrl[pid].getValue()) : Number(pInfo?.score ?? 0),
        fame: fameCtrl?.getValue ? Number(fameCtrl.getValue()) : Number(pInfo?.scoreAux ?? 0),
        deckCount: g.playerArea?.deck?.[pid]?.getCardNumber
          ? Number(g.playerArea.deck[pid].getCardNumber())
          : Number(pInfo?.deck ?? 0),
        display: g.playerArea?.display?.[pid]?.getCards
          ? g.playerArea.display[pid].getCards().map(compactCard)
          : [],
        dismiss: g.playerArea?.dismiss?.[pid]?.getCards
          ? g.playerArea.dismiss[pid].getCards().map(compactCard)
          : [],
        miscCards,
      };
    }

    if (!finalFlipActive && document.querySelector("#jj-final-turn-notice p")) {
      finalFlipActive = true;
    }
    const rawActive = g.gamedatas?.gamestate?.active_player;
    const rawRemaining = g.gamedatas?.gamestate?.args?.iconFame;
    return {
      moveNbr: readLiveMoveNbr(g),
      stateId: g.gamedatas?.gamestate?.id ?? null,
      stateName: g.gamedatas?.gamestate?.name ?? null,
      activePlayer: rawActive !== undefined && rawActive !== null ? String(rawActive) : null,
      activeRemainingFame: rawRemaining !== undefined && rawRemaining !== null ? Number(rawRemaining) : null,
      finalFlip: finalFlipActive,
      market,
      players,
    };
  }

  function loadStoredTable(tableId) {
    const metaRec = GM_getValue(META_PREFIX + tableId, null);
    if (metaRec && String(metaRec.meta?.tableId) === String(tableId)) {
      const events = [];
      const count = Number(metaRec.chunkCount || 0);
      for (let i = 0; i < count; i++) {
        const chunk = GM_getValue(chunkKey(tableId, i), null);
        if (Array.isArray(chunk)) {
          for (let j = 0; j < chunk.length; j++) events.push(chunk[j]);
        }
      }
      return {
        schemaVersion: metaRec.schemaVersion || SCHEMA_VERSION,
        meta: metaRec.meta,
        tableMeta: metaRec.tableMeta || loadTableMeta(tableId),
        sessions: Array.isArray(metaRec.sessions) ? metaRec.sessions : [],
        initialGamedatasSnapshots: Array.isArray(metaRec.initialGamedatasSnapshots)
          ? metaRec.initialGamedatasSnapshots
          : [],
        cardCatalog: metaRec.cardCatalog || {},
        events,
      };
    }

    const legacy = GM_getValue(LEGACY_TABLE_PREFIX + tableId, null);
    if (legacy && String(legacy.meta?.tableId) === String(tableId)) {
      return {
        ...legacy,
        tableMeta: legacy.tableMeta || loadTableMeta(tableId),
      };
    }
    return null;
  }

  async function deleteStoredTable(tableId) {
    const metaRec = GM_getValue(META_PREFIX + tableId, null);
    if (metaRec) {
      const count = Number(metaRec.chunkCount || 0);
      for (let i = 0; i < count; i++) {
        await GM.deleteValue(chunkKey(tableId, i));
      }
      await GM.deleteValue(META_PREFIX + tableId);
    }
    await GM.deleteValue(LEGACY_TABLE_PREFIX + tableId);
  }

  function createOrLoadRecord(g) {
    const tableId = String(g.table_id || `unknown_${Date.now()}`);
    const existing = loadStoredTable(tableId);
    const sidecarMeta = loadTableMeta(tableId);

    if (existing) {
      const clonedGd = safeClone(g.gamedatas, CLONE_MAX_DEPTH, existing, false);
      if (sidecarMeta) existing.tableMeta = sidecarMeta;
      existing.meta.isCombiningGames = Boolean(g.gamedatas?.isCombiningGames);
      existing.sessions.push({
        resumedAt: new Date().toISOString(),
        url: location.href,
        mode: detectMode(g),
        playerId: g.player_id ?? null,
        isSpectator: Boolean(g.isSpectator),
      });
      existing.initialGamedatasSnapshots.push({
        capturedAt: new Date().toISOString(),
        gamedatas: clonedGd,
        board: readBoardSnapshot(g),
      });
      const hadV2 = Boolean(GM_getValue(META_PREFIX + tableId, null));
      dirtyEventFrom = hadV2 ? existing.events.length : 0;
      lastSavedChunkCount = hadV2 ? Math.ceil(existing.events.length / CHUNK_SIZE) : 0;
      metaDirty = true;
      return existing;
    }

    const record = {
      schemaVersion: SCHEMA_VERSION,
      meta: {
        tableId,
        gameName: g.game_name || "fliptoons",
        gameVersion: g.game_version || null,
        scriptVersion: SCRIPT_VERSION,
        mode: detectMode(g),
        isCombiningGames: Boolean(g.gamedatas?.isCombiningGames),
        playerId: g.player_id ?? null,
        isSpectator: Boolean(g.isSpectator),
        playerCount: Object.keys(g.gamedatas?.players || {}).length,
        createdAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
        finished: false,
      },
      tableMeta: sidecarMeta,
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
    const clonedGd = safeClone(g.gamedatas, CLONE_MAX_DEPTH, record, false);
    record.initialGamedatasSnapshots.push({
      capturedAt: new Date().toISOString(),
      gamedatas: clonedGd,
      board: readBoardSnapshot(g),
    });
    dirtyEventFrom = 0;
    lastSavedChunkCount = 0;
    metaDirty = true;
    return record;
  }

  function hasPendingChanges() {
    return Boolean(activeRecord && (metaDirty || dirtyEventFrom < activeRecord.events.length));
  }

  function clearSaveTimers() {
    if (saveTimer) {
      clearTimeout(saveTimer);
      saveTimer = null;
    }
    if (maxWaitTimer) {
      clearTimeout(maxWaitTimer);
      maxWaitTimer = null;
    }
    if (idleHandle !== null && typeof cancelIdleCallback === "function") {
      cancelIdleCallback(idleHandle);
      idleHandle = null;
    }
  }

  async function persistRecord(record) {
    if (!record) return;
    if (isPersisting) {
      pendingPersist = true;
      return;
    }
    isPersisting = true;
    try {
      const tableId = String(record.meta.tableId);
      const latestSidecar = loadTableMeta(tableId);
      if (latestSidecar) record.tableMeta = latestSidecar;

      const totalEvents = record.events.length;
      const chunkCount = Math.ceil(totalEvents / CHUNK_SIZE);

      if (dirtyEventFrom < totalEvents) {
        const startChunk = Math.floor(dirtyEventFrom / CHUNK_SIZE);
        const endChunk = chunkCount - 1;
        for (let c = startChunk; c <= endChunk; c++) {
          const slice = record.events.slice(c * CHUNK_SIZE, (c + 1) * CHUNK_SIZE);
          await GM.setValue(chunkKey(tableId, c), slice);
        }
        dirtyEventFrom = totalEvents;
      }

      const chunkCountChanged = chunkCount !== lastSavedChunkCount;
      if (metaDirty || chunkCountChanged) {
        record.meta.updatedAt = new Date().toISOString();
        await GM.setValue(META_PREFIX + tableId, {
          schemaVersion: record.schemaVersion,
          storageVersion: STORAGE_VERSION,
          chunkSize: CHUNK_SIZE,
          chunkCount,
          meta: record.meta,
          tableMeta: record.tableMeta || null,
          sessions: record.sessions,
          initialGamedatasSnapshots: record.initialGamedatasSnapshots,
          cardCatalog: record.cardCatalog,
        });
        lastSavedChunkCount = chunkCount;
        metaDirty = false;
      }

      let index = GM_getValue(INDEX_KEY, []);
      if (!Array.isArray(index)) index = [];
      const entry = {
        tableId,
        mode: record.meta.mode,
        playerCount: record.meta.playerCount,
        events: totalEvents,
        finished: Boolean(record.meta.finished),
        hasTableMeta: Boolean(record.tableMeta),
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
          await deleteStoredTable(String(removed.tableId));
        }
      }
      await GM.setValue(INDEX_KEY, index);
      cachedStoredCount = index.length;
      scheduleHudUpdate();
    } finally {
      isPersisting = false;
      if (pendingPersist && hasPendingChanges()) {
        pendingPersist = false;
        scheduleSave();
      } else {
        pendingPersist = false;
      }
    }
  }

  function flushSyncForUnload() {
    if (!hasPendingChanges() || !activeRecord) return;
    try {
      const tableId = String(activeRecord.meta.tableId);
      const totalEvents = activeRecord.events.length;
      const chunkCount = Math.ceil(totalEvents / CHUNK_SIZE);
      if (dirtyEventFrom < totalEvents) {
        const startChunk = Math.floor(dirtyEventFrom / CHUNK_SIZE);
        for (let c = startChunk; c < chunkCount; c++) {
          GM_setValue(chunkKey(tableId, c), activeRecord.events.slice(c * CHUNK_SIZE, (c + 1) * CHUNK_SIZE));
        }
        dirtyEventFrom = totalEvents;
      }
      if (metaDirty || chunkCount !== lastSavedChunkCount) {
        activeRecord.meta.updatedAt = new Date().toISOString();
        GM_setValue(META_PREFIX + tableId, {
          schemaVersion: activeRecord.schemaVersion,
          storageVersion: STORAGE_VERSION,
          chunkSize: CHUNK_SIZE,
          chunkCount,
          meta: activeRecord.meta,
          tableMeta: activeRecord.tableMeta || loadTableMeta(tableId),
          sessions: activeRecord.sessions,
          initialGamedatasSnapshots: activeRecord.initialGamedatasSnapshots,
          cardCatalog: activeRecord.cardCatalog,
        });
        lastSavedChunkCount = chunkCount;
        metaDirty = false;
      }
    } catch (_) { }
  }

  function triggerIdlePersist() {
    clearSaveTimers();
    if (!hasPendingChanges() || !activeRecord) return;
    const run = () => {
      idleHandle = null;
      if (hasPendingChanges() && activeRecord) {
        persistRecord(activeRecord).catch((err) => GM_log(`Save failed: ${err?.message || err}`, "error"));
      }
    };
    if (typeof requestIdleCallback === "function") {
      idleHandle = requestIdleCallback(run, { timeout: 2000 });
    } else {
      setTimeout(run, 0);
    }
  }

  function scheduleSave() {
    scheduleHudUpdate();
    if (saveTimer) {
      clearTimeout(saveTimer);
    }
    saveTimer = setTimeout(triggerIdlePersist, SAVE_DEBOUNCE_MS);
    if (!maxWaitTimer) {
      maxWaitTimer = setTimeout(triggerIdlePersist, SAVE_MAX_WAIT_MS);
    }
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
    scheduleSave();
  }

  function downloadJson(filename, dataObj) {
    const json = JSON.stringify(dataObj);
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
    const tid = activeRecord.meta.tableId;
    const latestSidecar = loadTableMeta(tid);
    if (latestSidecar) activeRecord.tableMeta = latestSidecar;
    const mode = activeRecord.meta.mode;
    downloadJson(`fliptoons_${mode}_table_${tid}_v${SCRIPT_VERSION}.json`, activeRecord);
  }

  // 1-click full replay bundle: gamedatas + g_gamelogs + cached /table sidecar metadata + cardCatalog.
  function dumpFullReplayNow() {
    if (!activeRecord || !activeGameUi) return;
    const g = activeGameUi;
    const tid = String(activeRecord.meta.tableId);
    const sidecar = loadTableMeta(tid);
    if (sidecar) activeRecord.tableMeta = sidecar;

    const rawLogs = pageWin.g_gamelogs;
    const clonedGamedatas = safeClone(g.gamedatas, CLONE_MAX_DEPTH, activeRecord, false);
    const clonedLogs = Array.isArray(rawLogs)
      ? safeClone(rawLogs, CLONE_MAX_DEPTH, activeRecord, true)
      : rawLogs && typeof rawLogs === "object"
        ? safeClone(rawLogs, CLONE_MAX_DEPTH, activeRecord, true)
        : null;

    const bundle = {
      schemaVersion: SCHEMA_VERSION,
      scriptVersion: SCRIPT_VERSION,
      bundleType: "replay_full_dump",
      exportedAt: new Date().toISOString(),
      meta: {
        ...activeRecord.meta,
        url: location.href,
        g_archive_mode: Boolean(pageWin.g_archive_mode),
        g_replayFrom: typeof pageWin.g_replayFrom !== "undefined" ? pageWin.g_replayFrom : null,
        g_gamelogsCount: Array.isArray(clonedLogs) ? clonedLogs.length : null,
      },
      tableMeta: activeRecord.tableMeta || null,
      gamedatas: clonedGamedatas,
      g_gamelogs: clonedLogs,
      cardCatalog: activeRecord.cardCatalog,
      events: activeRecord.events,
    };

    downloadJson(`fliptoons_replay_full_${tid}_v${SCRIPT_VERSION}.json`, bundle);
    GM_log(
      `Dumped full replay #${tid} (g_gamelogs=${Array.isArray(clonedLogs) ? clonedLogs.length : 0}, catalog=${Object.keys(activeRecord.cardCatalog).length}, tableMeta=${Boolean(bundle.tableMeta)})`,
      "info"
    );
  }

  function exportAllTables() {
    const index = GM_getValue(INDEX_KEY, []);
    const tables = [];
    for (const item of Array.isArray(index) ? index : []) {
      const rec = loadStoredTable(String(item.tableId));
      if (rec) tables.push(rec);
    }
    const stamp = new Date().toISOString().replace(/[:.]/g, "-");
    downloadJson(`fliptoons_corpus_${tables.length}games_${stamp}.json`, {
      exportedAt: new Date().toISOString(),
      schemaVersion: SCHEMA_VERSION,
      scriptVersion: SCRIPT_VERSION,
      tableCount: tables.length,
      tables,
    });
  }

  async function clearAllStored() {
    const keys = await GM.listValues();
    for (const k of keys) {
      if (
        k === INDEX_KEY ||
        k.startsWith(LEGACY_TABLE_PREFIX) ||
        k.startsWith(META_PREFIX) ||
        k.startsWith(CHUNK_PREFIX) ||
        k.startsWith(TABLE_META_PREFIX)
      ) {
        await GM.deleteValue(k);
      }
    }
    cachedStoredCount = 0;
    scheduleHudUpdate();
    GM_log("Cleared all stored FlipToons captures and table metadata", "info");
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
              args: safeClone(args[0], CLONE_MAX_DEPTH, activeRecord, true),
            });
          } catch (_) { }
          return orig.apply(this, args);
        };
      }
    }

    if (typeof g.format_string_recursive === "function") {
      const origFormat = g.format_string_recursive;
      g.format_string_recursive = function (log, args) {
        formatDepth++;
        try {
          if (
            formatDepth === 1 &&
            typeof log === "string" &&
            log.length > 0 &&
            args &&
            typeof args === "object" &&
            !args.processed &&
            log.includes("${")
          ) {
            pushEvent("log_entry", {
              log,
              args: safeClone(args, CLONE_MAX_DEPTH, activeRecord, true),
            });
          }
        } catch (_) { }
        try {
          return origFormat.apply(this, arguments);
        } finally {
          formatDepth--;
        }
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
            if (activeRecord) {
              activeRecord.meta.finished = true;
              metaDirty = true;
            }
          }
          pushEvent("state", {
            stateName,
            state: safeClone(stateObj, CLONE_MAX_DEPTH, activeRecord, true),
            board: readBoardSnapshot(g),
          });
          if (isEnd && activeRecord) {
            clearSaveTimers();
            persistRecord(activeRecord).then(() => {
              if (cfgAutoDownload()) exportCurrentTable();
            });
          }
        } catch (_) { }
        return res;
      };
    }

    if (typeof g.bgaPerformAction === "function") {
      const origAction = g.bgaPerformAction;
      g.bgaPerformAction = function (actionName, args, opts) {
        try {
          pushEvent("player_action", {
            actionName,
            args: safeClone(args, CLONE_MAX_DEPTH, activeRecord, true),
            board: readBoardSnapshot(g),
          });
        } catch (_) { }
        return origAction.apply(this, arguments);
      };
    }

    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "hidden") {
        flushSyncForUnload();
      }
    });

    window.addEventListener("pagehide", flushSyncForUnload);
  }

  function renderHudNow() {
    hudTimer = null;
    if (!hudStatusEl) return;
    const evCount = activeRecord ? activeRecord.events.length : 0;
    const mode = activeRecord ? activeRecord.meta.mode : "wait";
    const logLen = Array.isArray(pageWin.g_gamelogs) ? pageWin.g_gamelogs.length : 0;
    const metaTag = activeRecord?.tableMeta ? " · meta" : "";
    const extra = mode === "replay" && logLen > 0 ? ` · ${logLen} logs` : "";
    hudStatusEl.textContent = `FT [${mode}] ${evCount} ev${extra}${metaTag} · ${cachedStoredCount} saved`;
  }

  function scheduleHudUpdate() {
    if (!hudStatusEl || hudTimer) return;
    hudTimer = setTimeout(renderHudNow, HUD_THROTTLE_MS);
  }

  function injectHudStyles() {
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
      #ft-cap-hud button.ft-dump {
        background: #10b981;
      }
      #ft-cap-hud button.ft-sec {
        background: #374151;
      }
      #ft-cap-hud button:hover {
        filter: brightness(1.12);
      }
    `);
  }

  function mountHud() {
    if (!cfgShowHud() || hudEl) return;
    injectHudStyles();

    const isReplay = activeRecord?.meta?.mode === "replay";
    hudEl = document.createElement("div");
    hudEl.id = "ft-cap-hud";
    hudEl.innerHTML = `
      <span class="ft-cap-status">FT init...</span>
      ${isReplay ? '<button type="button" class="ft-dump" data-act="dump">Dump Replay</button>' : ""}
      <button type="button" data-act="one">Export</button>
      <button type="button" class="ft-sec" data-act="all">All</button>
    `;
    hudStatusEl = hudEl.querySelector(".ft-cap-status");
    const dumpBtn = hudEl.querySelector('[data-act="dump"]');
    if (dumpBtn) dumpBtn.addEventListener("click", dumpFullReplayNow);
    hudEl.querySelector('[data-act="one"]').addEventListener("click", exportCurrentTable);
    hudEl.querySelector('[data-act="all"]').addEventListener("click", exportAllTables);
    document.body.appendChild(hudEl);
    renderHudNow();
  }

  function registerMenus() {
    GM_registerMenuCommand("Dump full FlipToons replay (1-click JSON)", dumpFullReplayNow);
    GM_registerMenuCommand("Export current FlipToons table (JSON)", exportCurrentTable);
    GM_registerMenuCommand("Export all stored FlipToons tables (JSON)", exportAllTables);
    GM_registerMenuCommand("Clear all stored FlipToons captures", () => {
      if (confirm("Delete all locally stored FlipToons captures and table metadata?")) {
        clearAllStored();
      }
    });
  }

  // --- /table?table=<id> Sidecar Metadata Scraper (Elo, Arena, Options) ---

  function isFlipToonsTablePage() {
    if (document.querySelector('a[href*="game=fliptoons"], link[href*="/games/fliptoons/"], img[src*="/games/fliptoons/"]')) {
      return true;
    }
    const title = (document.title || "").toLowerCase();
    if (title.includes("fliptoons")) return true;
    const h = document.querySelector("h1, h2, .game_name");
    return Boolean(h && /fliptoons/i.test(h.textContent || ""));
  }

  function parseDeltaAndAfter(text) {
    if (!text) return null;
    // Matches patterns like "+13 -> 1729", "-23 -> 1653 pts", "+10 → 380", or "(+13) 1729"
    const arrow = text.match(/([+-]?\d+)\s*(?:->|→)\s*(\d+)/);
    if (arrow) {
      const delta = Number(arrow[1]);
      const after = Number(arrow[2]);
      return { before: after - delta, after, delta };
    }
    const afterOnly = text.match(/(\d+)\s*(?:pts|elo)?/i);
    if (afterOnly) {
      return { before: null, after: Number(afterOnly[1]), delta: null };
    }
    return null;
  }

  function scrapeTablePageMeta(tableId) {
    const bodyText = (document.body?.innerText || "").replace(/\r/g, "");
    const lines = bodyText.split("\n").map((s) => s.trim()).filter(Boolean);

    const options = {};
    const optLabels = [
      ["gameMode", /^Game mode$/i],
      ["gameSpeed", /^Game speed$/i],
      ["game", /^Game$/i],
      ["combineGames", /^Combine Games$/i],
      ["startingCards", /^Starting Cards$/i],
      ["includePig", /^Include Pig$/i],
    ];
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      for (const [key, rx] of optLabels) {
        if (rx.test(line) && i + 1 < lines.length && !(key in options)) {
          options[key] = lines[i + 1];
        } else {
          const inlineMatch = line.match(/^([^:]+):\s*(.+)$/);
          if (inlineMatch && rx.test(inlineMatch[1].trim()) && !(key in options)) {
            options[key] = inlineMatch[2].trim();
          }
        }
      }
    }

    const durationMatch = bodyText.match(/Game duration:\s*([^\n]+)/i);
    const createdMatch = bodyText.match(/Created\s+([^\n]+)/i);

    const players = [];
    const playerRows = document.querySelectorAll(
      ".table_player_result, .player_result, [class*='table-player'], tr"
    );
    const seenNames = new Set();

    for (let i = 0; i < playerRows.length; i++) {
      const row = playerRows[i];
      const nameLink = row.querySelector('a[href*="/player?id="], a[href*="player?id="]');
      if (!nameLink) continue;
      const name = (nameLink.textContent || "").trim();
      if (!name || seenNames.has(name)) continue;

      const href = nameLink.getAttribute("href") || "";
      const idMatch = href.match(/[?&]id=(\d+)/);
      const rowText = (row.innerText || row.textContent || "").replace(/\s+/g, " ").trim();
      const rankMatch = rowText.match(/\b(\d+)(?:st|nd|rd|th)\b/i);
      const auxMatch = rowText.match(/\((\d+)\)/);

      const eloNode = row.querySelector("[class*='elo'], [class*='gamerank'], [title*='Elo']");
      const arenaNode = row.querySelector("[class*='arena'], [title*='Arena']");
      const eloParsed = parseDeltaAndAfter(eloNode?.textContent || "");
      const arenaParsed = parseDeltaAndAfter(arenaNode?.textContent || "");

      // Fallback regex scan across rowText if dedicated nodes are absent
      let fallbackElo = eloParsed;
      let fallbackArena = arenaParsed;
      if (!fallbackElo || !fallbackArena) {
        const allArrows = [...rowText.matchAll(/([+-]\d+)\s*(?:->|→)\s*(\d+)/g)];
        if (!fallbackElo && allArrows.length >= 1) {
          const d = Number(allArrows[0][1]);
          const a = Number(allArrows[0][2]);
          fallbackElo = { before: a - d, after: a, delta: d };
        }
        if (!fallbackArena && allArrows.length >= 2) {
          const d = Number(allArrows[1][1]);
          const a = Number(allArrows[1][2]);
          fallbackArena = { before: a - d, after: a, delta: d };
        }
      }

      seenNames.add(name);
      players.push({
        playerId: idMatch ? idMatch[1] : null,
        name,
        rank: rankMatch ? Number(rankMatch[1]) : players.length + 1,
        auxScore: auxMatch ? Number(auxMatch[1]) : null,
        eloBefore: fallbackElo?.before ?? null,
        eloAfter: fallbackElo?.after ?? null,
        eloDelta: fallbackElo?.delta ?? null,
        arenaBefore: fallbackArena?.before ?? null,
        arenaAfter: fallbackArena?.after ?? null,
        arenaDelta: fallbackArena?.delta ?? null,
        rawRowText: rowText.slice(0, 260),
      });
    }

    return {
      schemaVersion: 1,
      tableId: String(tableId),
      capturedAt: new Date().toISOString(),
      url: location.href,
      duration: durationMatch ? durationMatch[1].trim() : null,
      createdAt: createdMatch ? createdMatch[1].trim() : null,
      gameMode: options.gameMode || null,
      gameSpeed: options.gameSpeed || null,
      combineGames: options.combineGames || null,
      startingCards: options.startingCards || null,
      includePig: options.includePig || null,
      options,
      players,
    };
  }

  function bootTableSummaryPage() {
    const params = new URLSearchParams(location.search);
    const tableId = params.get("table");
    if (!tableId) return;

    const start = Date.now();
    const timer = setInterval(() => {
      if (!isFlipToonsTablePage()) {
        if (Date.now() - start > 10000) clearInterval(timer);
        return;
      }
      const meta = scrapeTablePageMeta(tableId);
      const hasRichData = meta.players.length > 0 || Boolean(meta.combineGames || meta.gameMode);
      if (hasRichData || Date.now() - start > 8000) {
        clearInterval(timer);
        GM_setValue(tableMetaKey(tableId), meta);
        GM_log(
          `Saved FlipToons /table sidecar #${tableId} (mode=${meta.gameMode}, players=${meta.players.length})`,
          "info"
        );
        if (cfgShowHud() && !hudEl) {
          injectHudStyles();
          hudEl = document.createElement("div");
          hudEl.id = "ft-cap-hud";
          hudEl.innerHTML = `
            <span class="ft-cap-status">FT meta #${tableId} (${meta.players.length}p)</span>
            <button type="button" data-act="meta">Meta JSON</button>
          `;
          hudEl.querySelector('[data-act="meta"]').addEventListener("click", () => {
            downloadJson(`fliptoons_table_meta_${tableId}_v${SCRIPT_VERSION}.json`, meta);
          });
          document.body.appendChild(hudEl);
        }
        GM_registerMenuCommand("Export FlipToons /table metadata (JSON)", () => {
          downloadJson(`fliptoons_table_meta_${tableId}_v${SCRIPT_VERSION}.json`, meta);
        });
      }
    }, 400);
  }

  function bootGameOrReplayFrame() {
    const initialIndex = GM_getValue(INDEX_KEY, []);
    cachedStoredCount = Array.isArray(initialIndex) ? initialIndex.length : 0;

    const start = Date.now();
    const timer = setInterval(() => {
      const g = pageWin.gameui;
      if (g && g.game_name && g.game_name !== "fliptoons") {
        clearInterval(timer);
        return;
      }
      if (g && g.game_name === "fliptoons" && g.gamedatas && g.market && g.playerArea) {
        clearInterval(timer);
        activeGameUi = g;
        finalFlipActive = Boolean(document.querySelector("#jj-final-turn-notice p") || g.gamedatas?.finalFlip);
        activeRecord = createOrLoadRecord(g);
        hookGameUi(g);
        registerMenus();
        mountHud();
        scheduleSave();
        GM_log(
          `FlipToons capture v${SCRIPT_VERSION} attached (table=${activeRecord.meta.tableId}, mode=${activeRecord.meta.mode})`,
          "info"
        );
        return;
      }
      if (Date.now() - start > 30000) {
        clearInterval(timer);
      }
    }, 300);
  }

  function boot() {
    const path = location.pathname;
    // Top-level /tablereplay wrapper embeds the game inside <iframe name="Archive">; let the iframe run.
    if (path.startsWith("/tablereplay")) {
      return;
    }
    if (path === "/table" || path.endsWith("/table")) {
      bootTableSummaryPage();
      return;
    }
    bootGameOrReplayFrame();
  }

  boot();
})();