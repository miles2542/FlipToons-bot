"use strict";

// Dedicated single-threaded SIMD128 WASM Web Worker.
// Protocol:
//   In:  { type: "init", glueUrl?, wasmUrl?, glueCode?, wasmBytes? }
//        { type: "advise", reqId, state, stateJson, deepBudgetMs, fastBudgetMs? }
//        { type: "cancel", reqId? }
//   Out: { type: "ready", info }
//        { type: "snapshot", reqId, phase: "fast"|"deep", progress: 0..1, done: bool, data }
//        { type: "error", reqId, error: string }

const DEFAULT_FAST_BUDGET_MS = 350;
const FALLBACK_SEARCH_BUDGET_MS = 350;
const CHUNK_SLICE_MS = 40;
const PROGRESS_EMIT_INTERVAL_MS = 200;

let wasmReady = false;
let initInfo = null;
let initPromise = null;
let latestReqId = 0;

// Active chunked search session state (never leaked across preemptions/errors).
let activeSession = null;

function hasChunkedApi() {
  return (
    typeof wasm_bindgen !== "undefined" &&
    typeof wasm_bindgen.search_start === "function" &&
    typeof wasm_bindgen.search_step === "function" &&
    typeof wasm_bindgen.search_cancel === "function"
  );
}

function cancelActiveSession() {
  const sess = activeSession;
  if (!sess) return;
  activeSession = null;
  sess.cancelled = true;
  if (sess.timerId !== null) {
    clearTimeout(sess.timerId);
    sess.timerId = null;
  }
  if (sess.sessionId !== null && hasChunkedApi()) {
    try {
      if (wasm_bindgen.search_cancel.length === 0) {
        wasm_bindgen.search_cancel();
      } else {
        wasm_bindgen.search_cancel(sess.sessionId);
      }
    } catch (_) {
      // Ignore cancellation errors on already-closed sessions.
    }
  }
}

function loadGlueScript(glueUrl, glueCode) {
  if (typeof wasm_bindgen !== "undefined") return;
  if (glueUrl) {
    importScripts(glueUrl);
    return;
  }
  if (typeof glueCode === "string" && glueCode.length > 0) {
    const blob = new Blob([glueCode], { type: "application/javascript" });
    const blobUrl = URL.createObjectURL(blob);
    try {
      importScripts(blobUrl);
    } finally {
      URL.revokeObjectURL(blobUrl);
    }
    return;
  }
  throw new Error("Missing glueUrl or glueCode for WASM initialization");
}

async function resolveWasmModuleSource(wasmUrl, wasmBytes) {
  if (wasmBytes !== undefined && wasmBytes !== null) {
    return wasmBytes;
  }
  if (wasmUrl) {
    const resp = await fetch(wasmUrl);
    if (!resp.ok) {
      throw new Error(`Failed to fetch WASM (${resp.status})`);
    }
    return await resp.arrayBuffer();
  }
  throw new Error("Missing wasmUrl or wasmBytes for WASM initialization");
}

async function resolveWeightsBytes(weightsUrl, weightsBytes) {
  if (weightsBytes !== undefined && weightsBytes !== null) {
    return weightsBytes instanceof Uint8Array ? weightsBytes : new Uint8Array(weightsBytes);
  }
  if (weightsUrl) {
    const resp = await fetch(weightsUrl);
    if (!resp.ok) {
      throw new Error(`Failed to fetch weights (${resp.status})`);
    }
    return new Uint8Array(await resp.arrayBuffer());
  }
  return null;
}

async function ensureInit(opts) {
  if (wasmReady) return initInfo;
  if (initPromise) return initPromise;
  const { glueUrl, wasmUrl, glueCode, wasmBytes, weightsUrl, weightsBytes } = opts || {};
  initPromise = (async () => {
    loadGlueScript(glueUrl, glueCode);
    const [moduleSource, extWeights] = await Promise.all([
      resolveWasmModuleSource(wasmUrl, wasmBytes),
      resolveWeightsBytes(weightsUrl, weightsBytes),
    ]);
    wasm_bindgen.initSync({ module: moduleSource });
    if (extWeights && typeof wasm_bindgen.init_with_weights === "function") {
      initInfo = JSON.parse(wasm_bindgen.init_with_weights(extWeights));
    } else {
      initInfo = JSON.parse(wasm_bindgen.init());
    }
    wasmReady = true;
    return initInfo;
  })().catch((err) => {
    initPromise = null;
    throw err;
  });
  return initPromise;
}

function normalizeDeepBudgetMs(raw) {
  if (!Number.isFinite(raw)) return 0;
  return Math.max(0, Number(raw));
}

function normalizeFastBudgetMs(raw) {
  if (!Number.isFinite(raw) || raw <= 0) return DEFAULT_FAST_BUDGET_MS;
  return Math.max(100, Math.min(1000, Number(raw)));
}

function extractSessionId(rawStart) {
  if (typeof rawStart === "number") return rawStart;
  if (typeof rawStart === "string") {
    try {
      const parsed = JSON.parse(rawStart);
      if (parsed && typeof parsed === "object") {
        if (parsed.session_id !== undefined) return parsed.session_id;
        if (parsed.sessionId !== undefined) return parsed.sessionId;
        if (parsed.id !== undefined) return parsed.id;
      }
      return parsed;
    } catch (_) {
      return rawStart;
    }
  }
  if (rawStart && typeof rawStart === "object") {
    if (rawStart.session_id !== undefined) return rawStart.session_id;
    if (rawStart.sessionId !== undefined) return rawStart.sessionId;
    if (rawStart.id !== undefined) return rawStart.id;
  }
  return rawStart;
}

function parseStepResult(rawStep) {
  if (typeof rawStep === "string") {
    return JSON.parse(rawStep);
  }
  return rawStep || {};
}

function runChunkedSearch(reqId, stateJson, fastBudgetMs, deepBudgetMs, preset) {
  cancelActiveSession();

  const useDeep = deepBudgetMs > 0;
  const maxBudgetMs = useDeep ? Math.max(fastBudgetMs, deepBudgetMs) : fastBudgetMs;
  const cfgObj = {
    mode: useDeep ? "deep" : "instant",
    fast_budget_ms: fastBudgetMs,
    max_budget_ms: maxBudgetMs,
  };
  if (useDeep && preset) {
    cfgObj.preset = preset;
  }
  const configJson = JSON.stringify(cfgObj);

  let rawStart;
  if (wasm_bindgen.search_start.length >= 3) {
    rawStart = wasm_bindgen.search_start(stateJson, fastBudgetMs, deepBudgetMs);
  } else if (wasm_bindgen.search_start.length === 2) {
    rawStart = wasm_bindgen.search_start(stateJson, configJson);
  } else {
    rawStart = wasm_bindgen.search_start(stateJson);
  }

  const sessionId = extractSessionId(rawStart);
  const sess = {
    reqId,
    sessionId,
    fastBudgetMs,
    deepBudgetMs,
    totalBudgetMs: maxBudgetMs,
    startedAt: performance.now(),
    fastEmitted: false,
    lastProgressEmitAt: 0,
    timerId: null,
    cancelled: false,
  };
  activeSession = sess;

  const stepLoop = () => {
    if (sess.cancelled || activeSession !== sess || reqId !== latestReqId) {
      return;
    }
    sess.timerId = null;

    try {
      const rawStep =
        wasm_bindgen.search_step.length === 1
          ? wasm_bindgen.search_step(CHUNK_SLICE_MS)
          : wasm_bindgen.search_step(sess.sessionId, CHUNK_SLICE_MS);

      if (sess.cancelled || activeSession !== sess || reqId !== latestReqId) {
        return;
      }

      const step = parseStepResult(rawStep);
      const now = performance.now();
      const elapsed = Math.max(0, now - sess.startedAt);
      const data =
        step.response || step.data || step.snapshot || (Array.isArray(step.candidates) ? step : null);

      const fastOnly = sess.deepBudgetMs <= 0;
      const wasmDone = Boolean(step.done);
      let done = wasmDone;
      if (fastOnly && data) {
        done = true;
      }

      let phase;
      if (step.phase === "fast" || step.phase === "deep") {
        phase = step.phase;
      } else if (!sess.fastEmitted) {
        phase = "fast";
      } else {
        phase = "deep";
      }
      if (fastOnly) {
        phase = "fast";
      }

      let progress;
      if (done) {
        progress = 1;
      } else if (Number.isFinite(step.progress)) {
        progress = Math.max(0, Math.min(1, Number(step.progress)));
      } else {
        progress = Math.max(0, Math.min(0.99, elapsed / Math.max(1, sess.totalBudgetMs)));
      }

      if (data !== null) {
        if (phase === "fast" || !sess.fastEmitted) {
          sess.fastEmitted = true;
        }
        sess.lastProgressEmitAt = now;
        self.postMessage({
          type: "snapshot",
          reqId,
          phase,
          progress,
          done,
          elapsedMs: Math.round(elapsed),
          data,
        });
      } else if (
        (phase === "deep" &&
          sess.fastEmitted &&
          now - sess.lastProgressEmitAt >= PROGRESS_EMIT_INTERVAL_MS) ||
        done
      ) {
        sess.lastProgressEmitAt = now;
        self.postMessage({
          type: "snapshot",
          reqId,
          phase,
          progress,
          done,
          elapsedMs: Math.round(elapsed),
          data: null,
        });
      }

      if (done) {
        if (wasmDone) {
          // WASM already removed the session upon done=true.
          sess.sessionId = null;
        }
        cancelActiveSession();
        return;
      }

      sess.timerId = setTimeout(stepLoop, 0);
    } catch (err) {
      cancelActiveSession();
      if (reqId === latestReqId) {
        self.postMessage({
          type: "error",
          reqId,
          error: err && err.message ? err.message : String(err),
        });
      }
    }
  };

  // Start first slice on next macrotask so immediate cancellations can preempt cleanly.
  sess.timerId = setTimeout(stepLoop, 0);
}

function runFallbackSearch(reqId, stateJson) {
  const raw = wasm_bindgen.advise_search(stateJson, FALLBACK_SEARCH_BUDGET_MS);
  const data = JSON.parse(raw);
  if (reqId !== latestReqId) return;
  self.postMessage({
    type: "snapshot",
    reqId,
    phase: "fast",
    progress: 1,
    done: true,
    data,
  });
}

self.onmessage = async function (ev) {
  const msg = ev.data || {};
  try {
    if (msg.type === "init") {
      const info = await ensureInit({
        glueUrl: msg.glueUrl,
        wasmUrl: msg.wasmUrl,
        glueCode: msg.glueCode,
        wasmBytes: msg.wasmBytes,
        weightsUrl: msg.weightsUrl,
        weightsBytes: msg.weightsBytes,
      });
      self.postMessage({ type: "ready", info });
      return;
    }

    if (msg.type === "cancel") {
      const cancelReqId = msg.reqId !== undefined && msg.reqId !== null ? Number(msg.reqId) : null;
      if (cancelReqId === null || cancelReqId >= latestReqId) {
        if (cancelReqId === null || cancelReqId === latestReqId) {
          latestReqId += 0.5; // Invalidate any in-flight await for this reqId (including cancel(null)).
        }
        cancelActiveSession();
      } else if (activeSession && activeSession.reqId === cancelReqId) {
        cancelActiveSession();
      }
      return;
    }

    if (msg.type === "advise") {
      const reqId = Number(msg.reqId || 0);
      latestReqId = reqId;
      cancelActiveSession();

      await ensureInit({
        glueUrl: msg.glueUrl,
        wasmUrl: msg.wasmUrl,
        glueCode: msg.glueCode,
        wasmBytes: msg.wasmBytes,
        weightsUrl: msg.weightsUrl,
        weightsBytes: msg.weightsBytes,
      });
      if (reqId !== latestReqId) return;

      const stateJson = typeof msg.stateJson === "string" ? msg.stateJson : JSON.stringify(msg.state);
      const deepBudgetMs =
        msg.deepSearch === false
          ? 0
          : normalizeDeepBudgetMs(
              msg.deepBudgetMs !== undefined ? msg.deepBudgetMs : msg.deepSearch ? 120000 : 0
            );
      const fastBudgetMs = normalizeFastBudgetMs(msg.fastBudgetMs);
      const preset = typeof msg.preset === "string" && msg.preset ? msg.preset : undefined;

      if (hasChunkedApi()) {
        runChunkedSearch(reqId, stateJson, fastBudgetMs, deepBudgetMs, preset);
      } else {
        runFallbackSearch(reqId, stateJson);
      }
    }
  } catch (err) {
    cancelActiveSession();
    self.postMessage({
      type: "error",
      reqId: msg.reqId || 0,
      error: err && err.message ? err.message : String(err),
    });
  }
};
