(function () {
  "use strict";

  const MSG_SOURCE = "fliptoons-advisor-page";
  const runtimeApi = typeof browser !== "undefined" ? browser.runtime : chrome.runtime;

  let worker = null;
  let reqCounter = 0;
  let overlayEl = null;
  let lastPlayerNames = [];
  let lastActiveSeat = 0;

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

  function createAdvisorWorker() {
    const workerUrl = runtimeApi.getURL("worker.js");
    const glueUrl = runtimeApi.getURL("wasm/fliptoons_wasm.js");
    const wasmUrl = runtimeApi.getURL("wasm/fliptoons_wasm_bg.wasm");
    const bootstrap = `importScripts(${JSON.stringify(workerUrl)});`;
    const blob = new Blob([bootstrap], { type: "application/javascript" });
    const blobUrl = URL.createObjectURL(blob);
    const w = new Worker(blobUrl);
    URL.revokeObjectURL(blobUrl);
    w.onmessage = (ev) => handleWorkerMessage(ev.data || {});
    w.onerror = () => {
      const el = mountOverlay();
      el.querySelector('[data-role="timing"]').textContent = "WORKER ERR";
    };
    w.postMessage({ type: "init", glueUrl, wasmUrl });
    return { worker: w, glueUrl, wasmUrl };
  }

  let workerCtx = null;

  function mountOverlay() {
    if (overlayEl) return overlayEl;
    const el = document.createElement("div");
    el.id = "ft-advisor-overlay";
    el.innerHTML = `
      <div class="ft-adv-header">
        <span class="ft-adv-title">FlipToons Advisor</span>
        <div class="ft-adv-badges">
          <span class="ft-adv-badge" data-role="badge">INIT</span>
          <button type="button" class="ft-adv-toggle" data-role="toggle" title="Collapse/Expand">−</button>
        </div>
      </div>
      <div class="ft-adv-body">
        <div class="ft-adv-metrics">
          <div class="ft-adv-metric">
            <span class="ft-adv-metric-label">Win Prob</span>
            <span class="ft-adv-metric-val" data-role="win">--</span>
          </div>
          <div class="ft-adv-metric">
            <span class="ft-adv-metric-label">Flip E[Fame]</span>
            <span class="ft-adv-metric-val" data-role="ev">--</span>
          </div>
          <div class="ft-adv-metric">
            <span class="ft-adv-metric-label">P(&ge;30)</span>
            <span class="ft-adv-metric-val" data-role="p30">--</span>
          </div>
        </div>
        <ol class="ft-adv-recs" data-role="recs">
          <li class="ft-adv-rec"><span class="ft-adv-rec-text">Waiting for Market turn...</span></li>
        </ol>
        <div class="ft-adv-footer">
          <span data-role="turn">Read-only · Local WASM</span>
          <span data-role="timing"></span>
        </div>
      </div>
    `;
    const toggleBtn = el.querySelector('[data-role="toggle"]');
    toggleBtn.addEventListener("click", () => {
      const collapsed = el.classList.toggle("ft-collapsed");
      toggleBtn.textContent = collapsed ? "+" : "−";
    });
    document.body.appendChild(el);
    overlayEl = el;
    return el;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function renderInstant(data) {
    const el = mountOverlay();
    const badge = el.querySelector('[data-role="badge"]');
    badge.textContent = data.is_final_market_turn ? "FINAL · INSTANT" : "INSTANT";
    badge.className = data.is_final_market_turn ? "ft-adv-badge ft-final" : "ft-adv-badge ft-instant";

    el.querySelector('[data-role="win"]').textContent = `${(data.hero_win_prob * 100).toFixed(1)}%`;
    el.querySelector('[data-role="ev"]').textContent = `${data.flip_ev.mean_fame.toFixed(1)}`;
    el.querySelector('[data-role="p30"]').textContent = `${(data.flip_ev.p_ge_30 * 100).toFixed(0)}%`;

    const recsEl = el.querySelector('[data-role="recs"]');
    const items = (data.top_actions || []).slice(0, 3);
    recsEl.innerHTML = items
      .map(
        (r, i) => `
      <li class="ft-adv-rec${i === 0 ? " ft-best" : ""}">
        <span class="ft-adv-rec-text">${i + 1}. ${escapeHtml(r.action.label)}</span>
        <span class="ft-adv-rec-score">${(r.policy_prob * 100).toFixed(0)}%</span>
      </li>`
      )
      .join("");

    const activeName = lastPlayerNames[lastActiveSeat] || `P${lastActiveSeat + 1}`;
    el.querySelector('[data-role="turn"]').textContent = `Turn: ${activeName}`;
    el.querySelector('[data-role="timing"]').textContent = `NN ${data.elapsed_ms.toFixed(1)} ms`;
  }

  function renderSearch(data) {
    const el = mountOverlay();
    const badge = el.querySelector('[data-role="badge"]');
    const isFinal = data.is_final_market_turn;
    badge.textContent = isFinal ? "FINAL · SOLVED" : "SEARCH";
    badge.className = isFinal ? "ft-adv-badge ft-final" : "ft-adv-badge ft-search";

    const bestWin = data.candidates && data.candidates[0] ? data.candidates[0].win_prob : data.v_vec[data.active_player] || 0;
    el.querySelector('[data-role="win"]').textContent = `${(bestWin * 100).toFixed(1)}%`;
    el.querySelector('[data-role="ev"]').textContent = `${data.current_flip_ev.mean_fame.toFixed(1)}`;
    el.querySelector('[data-role="p30"]').textContent = `${(data.current_flip_ev.p_ge_30 * 100).toFixed(0)}%`;

    const recsEl = el.querySelector('[data-role="recs"]');
    const items = (data.candidates || []).slice(0, 3);
    recsEl.innerHTML = items
      .map(
        (c, i) => `
      <li class="ft-adv-rec${i === 0 ? " ft-best" : ""}">
        <span class="ft-adv-rec-text">${i + 1}. ${escapeHtml(c.summary)}</span>
        <span class="ft-adv-rec-score">${(c.win_prob * 100).toFixed(1)}%</span>
      </li>`
      )
      .join("");

    const activeName = lastPlayerNames[lastActiveSeat] || `P${lastActiveSeat + 1}`;
    el.querySelector('[data-role="turn"]').textContent = `Turn: ${activeName} (${data.total_rollouts} sims)`;
    el.querySelector('[data-role="timing"]').textContent = `${data.elapsed_ms.toFixed(0)} ms`;
  }

  function handleWorkerMessage(msg) {
    if (msg.type === "ready") {
      const el = mountOverlay();
      const badge = el.querySelector('[data-role="badge"]');
      badge.textContent = msg.info && msg.info.simd128 ? "SIMD READY" : "READY";
    } else if (msg.type === "instant" && msg.reqId === reqCounter) {
      renderInstant(msg.data);
    } else if (msg.type === "search" && msg.reqId === reqCounter) {
      renderSearch(msg.data);
    } else if (msg.type === "error") {
      const el = mountOverlay();
      el.querySelector('[data-role="timing"]').textContent = "ERR";
    }
  }

  window.addEventListener("message", (ev) => {
    if (ev.origin !== window.location.origin) return;
    const msg = ev.data;
    if (!msg || msg.source !== MSG_SOURCE || msg.type !== "decision_state") return;

    lastPlayerNames = Array.isArray(msg.playerNames) ? msg.playerNames : [];
    lastActiveSeat = Number(msg.state?.active_player || 0);
    reqCounter += 1;

    if (!workerCtx) {
      workerCtx = createAdvisorWorker();
      worker = workerCtx.worker;
    }
    worker.postMessage({
      type: "advise",
      reqId: reqCounter,
      glueUrl: workerCtx.glueUrl,
      wasmUrl: workerCtx.wasmUrl,
      state: msg.state,
      budgetMs: 350,
    });
  });

  async function init() {
    mountOverlay();
    workerCtx = createAdvisorWorker();
    worker = workerCtx.worker;
    await injectPageScript("state_tracker.js");
    await injectPageScript("page_hook.js");
  }

  window.addEventListener("pagehide", () => {
    if (worker) {
      worker.terminate();
      worker = null;
      workerCtx = null;
    }
  });

  init().catch(() => {});
})();
