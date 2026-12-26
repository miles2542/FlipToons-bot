#!/usr/bin/env node
"use strict";

/**
 * E2E Fixture Replay + SIMD128 WASM Latency Benchmark (Node 18).
 * Feeds every Market turn from fixtures/games/*.json through extension/state_tracker.js
 * into the compiled extension/wasm/fliptoons_wasm_bg.wasm and asserts:
 *  - 0 parse errors, 0 panics, 100% legal recommendations (both instant & search)
 *  - advise_instant < 20 ms, advise_search < 500 ms
 */

const fs = require("fs");
const path = require("path");
const vm = require("vm");
const { performance } = require("perf_hooks");

const { FlipToonsStateTracker } = require("../extension/state_tracker.js");

function loadWasm() {
  const gluePath = path.join(__dirname, "..", "extension", "wasm", "fliptoons_wasm.js");
  const wasmPath = path.join(__dirname, "..", "extension", "wasm", "fliptoons_wasm_bg.wasm");
  const glue = fs.readFileSync(gluePath, "utf8");
  const wasmBytes = fs.readFileSync(wasmPath);

  const ctx = {
    console,
    performance,
    TextDecoder,
    TextEncoder,
    WebAssembly,
    URL,
    Uint8Array,
    Int32Array,
    Float32Array,
    Float64Array,
    BigInt64Array,
    BigUint64Array,
    DataView,
    ArrayBuffer,
    Math,
    Number,
    String,
    Boolean,
    Object,
    Array,
    Error,
    TypeError,
    RangeError,
    Symbol,
    Promise,
  };
  ctx.self = ctx;
  ctx.globalThis = ctx;
  vm.runInNewContext(glue + "\nthis.__wb = wasm_bindgen;", ctx);
  ctx.__wb.initSync({ module: wasmBytes });
  const initInfo = JSON.parse(ctx.__wb.init());
  return { wb: ctx.__wb, initInfo };
}

function quantile(sorted, q) {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.floor(q * (sorted.length - 1)));
  return sorted[idx];
}

function main() {
  const fixtures = process.argv.slice(2);
  const files =
    fixtures.length > 0
      ? fixtures
      : [
          path.join(__dirname, "..", "fixtures", "games", "fliptoons_play_table_960577811.json"),
          path.join(__dirname, "..", "fixtures", "games", "fliptoons_play_table_960578538.json"),
        ];

  const { wb, initInfo } = loadWasm();
  console.log("WASM init:", JSON.stringify(initInfo));
  if (!initInfo.ok || !initInfo.simd128) {
    console.error("FAIL: WASM init failed or SIMD128 not enabled");
    process.exit(1);
  }

  let totalTurns = 0;
  let instantLegal = 0;
  let searchLegal = 0;
  let finalTurns = 0;
  const instantMs = [];
  const searchMs = [];
  const failures = [];

  // Warmup JIT/WASM tier-up on a single pass (doesn't count toward latency distribution).
  let warmedUp = false;

  for (const file of files) {
    const raw = JSON.parse(fs.readFileSync(file, "utf8"));
    const tracker = new FlipToonsStateTracker();
    const snap = raw.initialGamedatasSnapshots && raw.initialGamedatasSnapshots[0];
    if (!snap) {
      console.error(`FAIL: missing initialGamedatasSnapshots[0] in ${file}`);
      process.exit(1);
    }
    const gd = snap.gamedatas || snap;
    tracker.initFromGamedatas(gd, raw.cardCatalog || null);
    if (snap.board) tracker.syncFromBoardSnapshot(snap.board);

    const evaluateCurrentTurn = (label) => {
      const stateInput = tracker.toAdvisorStateInput();
      const stateJson = JSON.stringify(stateInput);

      if (!warmedUp) {
        wb.advise_instant(stateJson);
        wb.advise_search(stateJson, 250);
        warmedUp = true;
      }

      totalTurns += 1;
      if (stateInput.final_flip_triggered) finalTurns += 1;

      const t0 = performance.now();
      const inst = JSON.parse(wb.advise_instant(stateJson));
      const dtInst = performance.now() - t0;
      instantMs.push(dtInst);

      if (!inst.top_actions || inst.top_actions.length === 0) {
        failures.push(`${label}: advise_instant returned 0 actions`);
      } else {
        const vInst = JSON.parse(
          wb.verify_actions_legal(stateJson, JSON.stringify([inst.top_actions[0].action]))
        );
        if (vInst.all_legal) {
          instantLegal += 1;
        } else {
          failures.push(`${label}: instant top action illegal (${vInst.illegal_reason})`);
        }
      }

      const t1 = performance.now();
      const srch = JSON.parse(wb.advise_search(stateJson, 300));
      const dtSrch = performance.now() - t1;
      searchMs.push(dtSrch);

      if (!srch.candidates || srch.candidates.length === 0) {
        failures.push(`${label}: advise_search returned 0 candidates`);
      } else {
        const vSrch = JSON.parse(
          wb.verify_actions_legal(stateJson, JSON.stringify(srch.candidates[0].actions))
        );
        if (vSrch.all_legal) {
          searchLegal += 1;
        } else {
          failures.push(
            `${label}: search top sequence illegal (${vSrch.illegal_reason}) -> ${srch.candidates[0].summary}`
          );
        }
      }
    };

    if (gd.gamestate && gd.gamestate.name === "playerPerformAction") {
      evaluateCurrentTurn(`${path.basename(file)}:init`);
    }

    for (const ev of raw.events || []) {
      if (ev.kind === "notif") {
        tracker.applyNotif(ev.name, ev.args);
      } else if (ev.kind === "log_entry") {
        tracker.applyLogEntry(ev.log, ev.args);
      } else if (ev.kind === "state") {
        const isDecision = tracker.applyStateEvent(ev.stateName, ev.state, ev.board);
        if (isDecision) {
          evaluateCurrentTurn(`${path.basename(file)}:seq=${ev.seq}:${ev.stateName}`);
        }
      }
    }
  }

  instantMs.sort((a, b) => a - b);
  searchMs.sort((a, b) => a - b);
  const mean = (arr) => arr.reduce((s, x) => s + x, 0) / Math.max(1, arr.length);

  const summary = {
    total_turns: totalTurns,
    final_market_turns: finalTurns,
    instant_legal: `${instantLegal}/${totalTurns} (${((100 * instantLegal) / Math.max(1, totalTurns)).toFixed(1)}%)`,
    search_legal: `${searchLegal}/${totalTurns} (${((100 * searchLegal) / Math.max(1, totalTurns)).toFixed(1)}%)`,
    instant_ms: {
      mean: Number(mean(instantMs).toFixed(2)),
      p50: Number(quantile(instantMs, 0.5).toFixed(2)),
      p95: Number(quantile(instantMs, 0.95).toFixed(2)),
      max: Number((instantMs[instantMs.length - 1] || 0).toFixed(2)),
    },
    search_ms: {
      mean: Number(mean(searchMs).toFixed(2)),
      p50: Number(quantile(searchMs, 0.5).toFixed(2)),
      p95: Number(quantile(searchMs, 0.95).toFixed(2)),
      max: Number((searchMs[searchMs.length - 1] || 0).toFixed(2)),
    },
  };

  console.log("E2E_SUMMARY:", JSON.stringify(summary, null, 2));

  if (failures.length > 0) {
    console.error(`FAIL: ${failures.length} legality/parse error(s):`);
    for (const f of failures.slice(0, 20)) console.error("  -", f);
    process.exit(1);
  }
  if (totalTurns === 0) {
    console.error("FAIL: 0 turns evaluated (vacuous run)");
    process.exit(1);
  }
  if (summary.instant_ms.max >= 20.0) {
    console.error(`FAIL: advise_instant max ${summary.instant_ms.max} ms >= 20 ms budget`);
    process.exit(1);
  }
  if (summary.search_ms.max >= 500.0) {
    console.error(`FAIL: advise_search max ${summary.search_ms.max} ms >= 500 ms budget`);
    process.exit(1);
  }
  runTrackerUnitRegressions(wb);
  console.log("E2E_PASS: 100% legal recommendations within latency budgets!");
}

function runTrackerUnitRegressions(wb) {
  const assert = (cond, msg) => {
    if (!cond) throw new Error(`Tracker regression failed: ${msg}`);
  };

  // 1. Canonical 3P clockwise seat ordering via playerNo (overriding viewer-rotated playerorder)
  //    + mid-game refresh (dismissed starter subtracted, acted_this_market inferred).
  const t1 = new FlipToonsStateTracker();
  t1.initFromGamedatas({
    baseGame: "fliptoons2",
    playerorder: [300, 100, 200],
    players: {
      100: { playerNo: "1", name: "Alice", firstPlayer: "1", scoreAux: "10", deck: "3", display: [], dismiss: [{ id: 901, typeArg: 102 }] },
      200: { playerNo: "2", name: "Bob", firstPlayer: "0", scoreAux: "8", deck: "3", display: [], dismiss: [] },
      300: { playerNo: "3", name: "Cara", firstPlayer: "0", scoreAux: "9", deck: "3", display: [], dismiss: [] },
    },
    display: [{ id: 10, typeArg: 114, locationArg: 0 }],
    discard: [{ id: 11, typeArg: 120 }],
    gamestate: {
      name: "playerPerformAction",
      active_player: 300,
      args: { iconFame: 9, performedActions: 1, totalActions: 2, action: { type: "MarketAction", source: "" } },
    },
  });
  const s1 = t1.toAdvisorStateInput();
  assert(t1.playerOrder.join(",") === "100,200,300", `expected playerNo order 100,200,300 got ${t1.playerOrder}`);
  assert(s1.active_player === 2 && s1.first_player === 0, "expected active=2, first=0");
  assert(s1.players[0].acted_this_market === true && s1.players[1].acted_this_market === true && s1.players[2].acted_this_market === false, "expected mid-Market acted_this_market=[true,true,false]");
  assert(s1.players[0].deck.filter((x) => x === 102).length === 1, "expected dismissed starter Mosquito subtracted from P0 deck");

  // 2. marketDeckShuffled clears marketDiscard and restores unseen toon deck count.
  const beforeShuffle = s1.toon_deck.length;
  t1.applyNotif("marketDeckShuffled", {});
  assert(t1.toAdvisorStateInput().toon_deck.length === beforeShuffle + 1, "expected marketDeckShuffled to clear marketDiscard");

  // 3. Real BGA playerPerformAction subphases (Panther DismissAction, CrowAction, Alligator DismissAction) + isUndo rollback.
  t1.applyNotif("toonCardHired", { playerId: 300, source: "MARKET ACTION", iconFame: 3, isUndo: false, toonCard: { id: 10, typeArg: 114 } });
  assert(t1.players[2].spendable_fame === 6 && t1.players[2].actions_remaining === 1, "expected fame=6 and actions=1 after Market hire");
  assert(
    t1.applyStateEvent("playerPerformAction", {
      active_player: 300,
      args: { action: { type: "DismissAction", source: "PANTHER", actionArgs: { toonCards: [] } } },
    }),
    "expected Panther DismissAction to be a decision state"
  );
  assert(t1.toAdvisorStateInput().subphase === "panther_dismiss", "expected subphase=panther_dismiss");

  t1.applyNotif("toonCardHired", { playerId: 300, source: "MARKET ACTION", iconFame: 3, isUndo: true, toonCard: { id: 10, typeArg: 114, location: "display", locationArg: 0 } });
  assert(t1.players[2].spendable_fame === 9 && t1.players[2].actions_remaining === 2, "expected isUndo to restore fame=9 and actions=2");

  // 4. CrowAction in Market vs AfterFlip + negative slot (-3) + Firefly +2 + Alligator target slot.
  t1.applyStateEvent("playerPerformAction", { active_player: 300, args: { action: { type: "CrowAction", source: "CROW" } } });
  assert(t1.toAdvisorStateInput().phase === "market" && t1.toAdvisorStateInput().subphase === "crow_hire", "expected market/crow_hire");
  t1.applyStateEvent("afterFlipStart", {});
  t1.applyStateEvent("playerPerformAction", { active_player: 300, args: { action: { type: "CrowAction", source: "CROW" } } });
  assert(t1.toAdvisorStateInput().phase === "after_flip" && t1.toAdvisorStateInput().subphase === "crow_hire", "expected after_flip/crow_hire");
  t1.applyStateEvent("playerPerformAction", {
    active_player: 300,
    args: { action: { type: "DismissAction", source: "ALLIGATOR", actionArgs: { toonCards: [{ location: "display-300--3" }] } } },
  });
  const sAlli = t1.toAdvisorStateInput();
  assert(sAlli.subphase === "alligator_dismiss" && sAlli.alligator_target_slot === 3, `expected alligator_target_slot=3 got ${sAlli.alligator_target_slot}`);
  t1.applyLogEntry("Firefly", { iconToonCard1: "FIREFLY", playerId: 300, iconFame2: 2 });
  assert(t1.players[2].spendable_fame === 11, "expected Firefly +2");

  // 5. Forced AfterMarket DismissAction (GROUNDHOG, DONKEY, VULTURE) must not map to panther_dismiss.
  for (const forcedSrc of ["GROUNDHOG", "DONKEY", "VULTURE"]) {
    assert(
      !t1.applyStateEvent("playerPerformAction", {
        active_player: 300,
        args: { action: { type: "DismissAction", source: forcedSrc, actionArgs: { toonCards: [] } } },
      }),
      `expected ${forcedSrc} DismissAction to be a non-decision state`
    );
  }

  // 6. Verify WASM rejects out-of-bounds alligator_target_slot cleanly without panic.
  let threw = false;
  try {
    wb.advise_instant(JSON.stringify({ ...sAlli, alligator_target_slot: 99 }));
  } catch (_) {
    threw = true;
  }
  assert(threw, "expected WASM advise_instant to return error on out-of-bounds alligator_target_slot");

  // 7. DismissAction must honor BGA's actionArgs.toonCards whitelist without mutating tracker grid.
  t1.players[2].grid = [
    { bga_slot: 0, depth: 1, type_arg: 115, id: 901, face_down: false }, // OPOSSUM (cannot be dismissed)
    { bga_slot: 1, depth: 1, type_arg: 121, id: 902, face_down: false }, // FOX (allowed)
    { bga_slot: 2, depth: 1, type_arg: 16, id: 903, face_down: false },  // SNAKE (allowed)
    { bga_slot: 2, depth: 2, type_arg: 119, id: 904, face_down: false }, // COYOTE (excluded by BGA)
    { bga_slot: 3, depth: 1, type_arg: 3, id: 905, face_down: false },   // DRAGONFLY (excluded by BGA)
    { bga_slot: 3, depth: 2, type_arg: 114, id: 906, face_down: false }, // PANTHER (allowed)
  ];
  t1.applyStateEvent("playerPerformAction", {
    active_player: 300,
    args: {
      action: {
        type: "DismissAction",
        source: "PANTHER",
        actionArgs: {
          toonCards: [
            { id: 902, typeArg: 121, location: "display-300-1", locationArg: 1 },
            { id: 903, typeArg: 16, location: "display-300-2", locationArg: 1 },
            { id: 906, typeArg: 114, location: "display-300-3", locationArg: 2 },
          ],
        },
      },
    },
  });
  const sPanther = t1.toAdvisorStateInput();
  const p2Grid = sPanther.players[2].grid;
  assert(p2Grid.find((g) => g.id === 905).face_down === true, "expected excluded DRAGONFLY to be masked face_down");
  assert(p2Grid.find((g) => g.id === 904).face_down === true, "expected excluded COYOTE to be masked face_down");
  assert(p2Grid.find((g) => g.id === 902).face_down === false, "expected allowed FOX to stay face_up");
  assert(p2Grid.find((g) => g.id === 906).face_down === false, "expected allowed PANTHER to stay face_up");
  // Underlying tracker grid must remain unmutated.
  assert(t1.players[2].grid.find((g) => g.id === 905).face_down === false, "expected tracker grid to stay unmutated");
  const pantherAdvice = JSON.parse(wb.advise_instant(JSON.stringify(sPanther)));
  for (const rec of pantherAdvice.top_actions || []) {
    assert(
      rec.action.type_arg !== 3 && rec.action.type_arg !== 119,
      `expected WASM never to recommend excluded card, got ${JSON.stringify(rec.action)}`
    );
  }
  console.log("TRACKER_REGRESSIONS_PASS: 6/6 passed");
}

main();
