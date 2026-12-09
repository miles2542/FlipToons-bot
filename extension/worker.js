"use strict";

// Dedicated single-threaded SIMD128 WASM Web Worker (no SharedArrayBuffer required).
let wasmReady = false;
let initInfo = null;
let initPromise = null;
let latestReqId = 0;

async function ensureInit(glueUrl, wasmUrl) {
  if (wasmReady) return initInfo;
  if (initPromise) return initPromise;
  initPromise = (async () => {
    if (typeof wasm_bindgen === "undefined") {
      importScripts(glueUrl);
    }
    const resp = await fetch(wasmUrl);
    if (!resp.ok) {
      throw new Error(`Failed to fetch WASM (${resp.status})`);
    }
    const bytes = await resp.arrayBuffer();
    wasm_bindgen.initSync({ module: bytes });
    initInfo = JSON.parse(wasm_bindgen.init());
    wasmReady = true;
    return initInfo;
  })().catch((err) => {
    initPromise = null;
    throw err;
  });
  return initPromise;
}

self.onmessage = async function (ev) {
  const msg = ev.data || {};
  try {
    if (msg.type === "init") {
      const info = await ensureInit(msg.glueUrl, msg.wasmUrl);
      self.postMessage({ type: "ready", info });
      return;
    }

    if (msg.type === "advise") {
      const reqId = Number(msg.reqId || 0);
      latestReqId = reqId;
      await ensureInit(msg.glueUrl, msg.wasmUrl);
      if (reqId !== latestReqId) return;

      const stateJson = typeof msg.stateJson === "string" ? msg.stateJson : JSON.stringify(msg.state);
      const budgetMs = Number.isFinite(msg.budgetMs) ? msg.budgetMs : 350;

      // 1. Instant pass (< 20 ms): single-pass NN policy + V_vec + Flip EV.
      const instantRaw = wasm_bindgen.advise_instant(stateJson);
      const instant = JSON.parse(instantRaw);
      if (reqId !== latestReqId) return;
      self.postMessage({ type: "instant", reqId, data: instant });

      // 2. Search pass (< 500 ms): Final-Flip 1D PMF or 1-Ply Expectimax Sequential Halving.
      const searchRaw = wasm_bindgen.advise_search(stateJson, budgetMs);
      const search = JSON.parse(searchRaw);
      if (reqId !== latestReqId) return;
      self.postMessage({ type: "search", reqId, data: search });
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      reqId: msg.reqId || 0,
      error: err && err.message ? err.message : String(err),
    });
  }
};
