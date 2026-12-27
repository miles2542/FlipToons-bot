(function () {
  "use strict";

  const HOST_ID = "ft-board-overlay-host";
  const BASE_Z_INDEX = 9500;
  const MODAL_Z_FLOOR = 10050;
  const SETTLE_TIMEOUT_MS = 800;
  const VELOCITY_CAP_MS = 600;
  const VELOCITY_THRESHOLD_PX = 2;
  const STABLE_EPSILON_PX = 1;
  const STABLE_FRAMES_REQUIRED = 2;

  const STYLES = `
    :host {
      --ft-ink: #1F242B;
      --ft-paper: #F7F3E9;
      --ft-teal: #1E8C93;
      --ft-terracotta: #C94A2A;
      --ft-ochre: #D99B26;
      --ft-badge-size: 20px;
      --ft-badge-top: -10px;
      --ft-radius: 6px;
      all: initial;
      position: fixed;
      inset: 0;
      pointer-events: none;
      z-index: ${BASE_Z_INDEX};
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }

    * {
      box-sizing: border-box;
      pointer-events: none;
    }

    .ft-layer {
      position: fixed;
      inset: 0;
      pointer-events: none;
      overflow: hidden;
    }

    .ft-layer[hidden] {
      display: none;
    }

    .ft-frame {
      position: fixed;
      top: 0;
      left: 0;
      will-change: transform, opacity;
      border-radius: var(--ft-radius);
      transition: opacity 110ms ease-out;
    }

    .ft-frame.ft-dimmed {
      opacity: 0.2 !important;
    }

    .ft-frame.ft-suppressed {
      opacity: 0 !important;
      visibility: hidden;
    }

    /* Double-ring dark-mode halo: outer 1.5px #1F242B + inner 1.5px #F7F3E9 around colored stroke */
    .ft-frame-hire-primary {
      border: 2.5px solid var(--ft-teal);
      box-shadow:
        0 0 0 1.5px var(--ft-ink),
        inset 0 0 0 1.5px var(--ft-paper);
    }

    .ft-frame-dismiss-primary {
      border: 2.5px solid var(--ft-terracotta);
      box-shadow:
        0 0 0 1.5px var(--ft-ink),
        inset 0 0 0 1.5px var(--ft-paper);
    }

    .ft-frame-hire-upcoming {
      border: 2px dashed var(--ft-teal);
      opacity: 0.7;
      box-shadow:
        0 0 0 1.5px var(--ft-ink),
        inset 0 0 0 1.5px var(--ft-paper);
    }

    .ft-frame-dismiss-upcoming {
      border: 2px dashed var(--ft-terracotta);
      opacity: 0.7;
      box-shadow:
        0 0 0 1.5px var(--ft-ink),
        inset 0 0 0 1.5px var(--ft-paper);
    }

    .ft-frame-action {
      border: 2.5px solid var(--ft-ochre);
      border-radius: 5px;
      box-shadow:
        0 0 0 1.5px var(--ft-ink),
        inset 0 0 0 1.5px var(--ft-paper);
    }

    .ft-frame-action-upcoming {
      border: 2px dashed var(--ft-ochre);
      border-radius: 5px;
      opacity: 0.7;
      box-shadow:
        0 0 0 1.5px var(--ft-ink),
        inset 0 0 0 1.5px var(--ft-paper);
    }

    .ft-frame-planb {
      border: 2.5px dashed var(--ft-ochre);
      box-shadow:
        0 0 0 1.5px var(--ft-ink),
        inset 0 0 0 1.5px var(--ft-paper);
    }

    .ft-frame-alt {
      border: 2.5px dashed var(--ft-ochre);
      box-shadow:
        0 0 0 1.5px var(--ft-ink),
        inset 0 0 0 1.5px var(--ft-paper);
    }

    /* Top-edge centered 20x20px badge */
    .ft-badge {
      position: absolute;
      top: var(--ft-badge-top);
      left: 50%;
      transform: translateX(-50%);
      min-width: var(--ft-badge-size);
      height: var(--ft-badge-size);
      padding: 0 4px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-size: 11px;
      font-weight: 800;
      line-height: 1;
      letter-spacing: -0.02em;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
      box-shadow: 0 0 0 1.5px var(--ft-ink), 0 1px 2px rgba(31, 36, 43, 0.35);
    }

    .ft-badge-circle {
      border-radius: 999px;
    }

    .ft-badge-square {
      border-radius: 3px;
    }

    .ft-badge-hire-primary {
      background: var(--ft-teal);
      color: var(--ft-paper);
      border: 1.5px solid var(--ft-paper);
    }

    .ft-badge-dismiss-primary {
      background: var(--ft-terracotta);
      color: var(--ft-paper);
      border: 1.5px solid var(--ft-paper);
    }

    .ft-badge-hire-upcoming {
      background: var(--ft-paper);
      color: var(--ft-teal);
      border: 1.5px solid var(--ft-teal);
    }

    .ft-badge-dismiss-upcoming {
      background: var(--ft-paper);
      color: var(--ft-terracotta);
      border: 1.5px solid var(--ft-terracotta);
    }

    .ft-badge-action {
      background: var(--ft-ochre);
      color: var(--ft-ink);
      border: 1.5px solid var(--ft-paper);
      border-radius: 999px;
    }

    .ft-badge-action-upcoming {
      background: var(--ft-paper);
      color: var(--ft-ink);
      border: 1.5px solid var(--ft-ochre);
      border-radius: 999px;
    }

    /* Vintage 2px-radius stamp for staged Plan B (OR 1 (+4%) / OR 1× (+4%)) */
    .ft-badge-planb {
      background: var(--ft-ochre);
      color: var(--ft-ink);
      border: 1.5px solid var(--ft-ink);
      border-radius: 2px;
      padding: 0 6px;
      height: 20px;
      font-size: 10.5px;
      font-weight: 800;
      letter-spacing: 0.01em;
      box-shadow: 2px 2px 0 rgba(31, 36, 43, 0.32), 0 0 0 1px var(--ft-paper);
    }

    .ft-badge-alt {
      background: var(--ft-paper);
      color: var(--ft-ink);
      border: 1.5px solid var(--ft-ochre);
      border-radius: 999px;
      padding: 0 5px;
    }

    /* Strictly pointer-events: none off-screen Step 1 cue pill */
    .ft-offscreen-pill {
      position: fixed;
      top: 0;
      left: 0;
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 4px 10px;
      border-radius: 999px;
      background: var(--ft-ink);
      color: var(--ft-paper);
      border: 1.5px solid var(--ft-paper);
      box-shadow: 0 0 0 1.5px var(--ft-ink), 2px 2px 0 rgba(31, 36, 43, 0.28);
      font-size: 11px;
      font-weight: 700;
      line-height: 1.2;
      white-space: nowrap;
      will-change: transform;
      pointer-events: none;
    }

    .ft-offscreen-pill[hidden] {
      display: none;
    }
  `;

  function isDismissKind(kind) {
    return kind === "dismiss" || kind === "target_dismiss" || kind === "horse_discard";
  }

  function isActionBarKind(kind) {
    return (
      kind === "pass" ||
      kind === "confirm" ||
      kind === "skip" ||
      kind === "horse_cycle" ||
      kind === "pig_place"
    );
  }

  function parseZIndex(value) {
    if (!value || value === "auto") return 0;
    const n = Number.parseInt(value, 10);
    return Number.isFinite(n) ? n : 0;
  }

  function isElementVisible(el) {
    if (!el || !el.isConnected) return false;
    const style = window.getComputedStyle(el);
    if (
      style.display === "none" ||
      style.visibility === "hidden" ||
      Number.parseFloat(style.opacity) === 0
    ) {
      return false;
    }
    const r = el.getBoundingClientRect();
    return r.width > 1 && r.height > 1;
  }

  function isUndoLikeButton(el) {
    const id = (el.id || "").toLowerCase();
    const cls = typeof el.className === "string" ? el.className.toLowerCase() : "";
    const text = (el.textContent || "").trim().toLowerCase();
    if (id.includes("undo") || id.includes("restart") || cls.includes("undo")) {
      return true;
    }
    if (/\bundo\b|\brestart\b|\breset turn\b/i.test(text)) {
      return true;
    }
    return false;
  }

  function findActionButton(target) {
    if (target.buttonId) {
      const exact = document.getElementById(target.buttonId);
      if (exact && isElementVisible(exact) && !isUndoLikeButton(exact)) {
        return exact;
      }
    }

    const roots = [
      document.getElementById("generalactions"),
      document.getElementById("page-title"),
    ].filter(Boolean);

    const candidates = [];
    for (const root of roots) {
      const nodes = root.querySelectorAll("a.action-button, a.bgabutton, button, [role='button']");
      for (const node of nodes) {
        if (!isElementVisible(node) || isUndoLikeButton(node)) continue;
        if (!candidates.includes(node)) candidates.push(node);
      }
    }
    if (candidates.length === 0) return null;

    if (target.buttonText) {
      const needle = String(target.buttonText).trim().toLowerCase();
      if (needle) {
        const byText = candidates.find((el) =>
          (el.textContent || "").trim().toLowerCase().includes(needle)
        );
        if (byText) return byText;
      }
    }

    const kind = target.kind;
    let rx = null;
    if (kind === "confirm") {
      rx = /\bconfirm\b|\bdone\b|\bvalidate\b|\bfinish\b/i;
    } else if (kind === "pass") {
      rx = /\bpass\b|\bend turn\b|\bno action\b|\bconfirm\b|\bdone\b/i;
    } else if (kind === "skip") {
      rx = /\bskip\b|\bno thanks\b|\bdecline\b/i;
    } else if (kind === "pig_place") {
      rx = /\bpig\b|\bdeck\b|\bplace\b/i;
    } else if (kind === "horse_cycle") {
      rx = /\bhorse\b|\bcycle\b|\bdiscard\b/i;
    }

    if (rx) {
      const matched = candidates.find((el) => rx.test((el.textContent || "").trim()));
      if (matched) return matched;
    }

    return null;
  }

  function findCardElement(target, activeModalEl) {
    // Expected selection modal search first when targeting modal cards
    if (target.zone === "modal" && activeModalEl) {
      if (target.cardId != null) {
        const inModal = activeModalEl.querySelector(`#fl-toon-card-${CSS.escape(String(target.cardId))}`);
        if (inModal && isElementVisible(inModal)) return inModal;
      }
      if (typeof target.slot === "number") {
        const cards = activeModalEl.querySelectorAll(".fl-toon-card");
        if (cards[target.slot] && isElementVisible(cards[target.slot])) {
          return cards[target.slot];
        }
      }
    }

    // O(1) primary lookup via #fl-toon-card-<id>
    if (target.cardId != null && target.cardId !== "") {
      const byId = document.getElementById("fl-toon-card-" + String(target.cardId));
      if (byId && isElementVisible(byId)) {
        return byId;
      }
    }

    // Explicit selector fallback
    if (target.selector) {
      try {
        const selEl = document.querySelector(target.selector);
        if (selEl && isElementVisible(selEl)) return selEl;
      } catch (_err) {
        // Ignore invalid selector
      }
    }

    // Market fallback inside #fl-market-area-display
    if (target.zone === "market" || target.kind === "hire" || target.kind === "crow_hire") {
      const market = document.getElementById("fl-market-area-display");
      if (market) {
        const cards = market.querySelectorAll(".fl-toon-card");
        if (typeof target.slot === "number" && cards[target.slot] && isElementVisible(cards[target.slot])) {
          return cards[target.slot];
        }
      }
    }

    // Player grid fallback inside #fl-player-area-display-<pid>
    if (
      (target.zone === "grid" || isDismissKind(target.kind)) &&
      target.playerId != null
    ) {
      const grid = document.getElementById("fl-player-area-display-" + String(target.playerId));
      if (grid) {
        const slotIdx = typeof target.slot === "number" ? target.slot : null;
        const slotEl =
          slotIdx != null
            ? grid.querySelector('.slot[data-slot-id="' + String(slotIdx) + '"]') ||
              grid.querySelectorAll(".slot")[slotIdx]
            : null;
        if (slotEl) {
          const cardsInSlot = slotEl.querySelectorAll(".fl-toon-card");
          if (cardsInSlot.length > 0) {
            const depthIdx =
              typeof target.depth === "number" && target.depth >= 1
                ? Math.min(cardsInSlot.length - 1, target.depth - 1)
                : cardsInSlot.length - 1;
            if (isElementVisible(cardsInSlot[depthIdx])) {
              return cardsInSlot[depthIdx];
            }
          }
        }
        const allCards = grid.querySelectorAll(".fl-toon-card");
        if (slotIdx != null && allCards[slotIdx] && isElementVisible(allCards[slotIdx])) {
          return allCards[slotIdx];
        }
      }
    }

    // Deck / target zone fallback
    if (target.zone === "deck" || target.kind === "pig_place") {
      if (target.playerId != null) {
        const pDeck =
          document.getElementById("fl-player-area-deck-" + String(target.playerId)) ||
          document.getElementById("fl-player-deck-" + String(target.playerId)) ||
          document.getElementById("fl-player-area-display-" + String(target.playerId));
        if (pDeck && isElementVisible(pDeck)) return pDeck;
      }
      const sharedDeck =
        document.getElementById("fl-deck") ||
        document.getElementById("fl-toon-deck") ||
        document.getElementById("fl-market-area-deck");
      if (sharedDeck && isElementVisible(sharedDeck)) return sharedDeck;
    }

    return null;
  }

  function resolveTargetElement(target, activeModalEl) {
    if (!target) return { el: null, tier: "board" };
    if (target.zone === "modal" || target.kind === "raccoon_hire") {
      const modalCard = findCardElement({ ...target, zone: "modal" }, activeModalEl);
      if (modalCard) {
        const inModal = Boolean(activeModalEl && activeModalEl.contains(modalCard));
        return { el: modalCard, tier: inModal ? "modal" : "board" };
      }
    }
    if (target.zone === "action_bar" || isActionBarKind(target.kind)) {
      const btn = findActionButton(target);
      if (btn) return { el: btn, tier: "action_bar" };
      // pig_place can target a deck zone if no action button matches
      if (target.kind === "pig_place") {
        const deckEl = findCardElement({ ...target, zone: "deck" }, activeModalEl);
        if (deckEl) return { el: deckEl, tier: "board" };
      }
      return { el: null, tier: "action_bar" };
    }
    const cardEl = findCardElement(target, activeModalEl);
    return { el: cardEl, tier: "board" };
  }

  /**
   * Phase 0 verified stacked-card exposedRect computation.
   * When cards share a `.slot` parent (even with tied zIndex: "1"), subtract the
   * union of later-paint-order sibling rects (higher zIndex, then later DOM order)
   * and frame only the largest remaining exposed strip.
   */
  function computeExposedRect(el) {
    const base = el.getBoundingClientRect();
    const cardRect = {
      left: base.left,
      top: base.top,
      right: base.right,
      bottom: base.bottom,
      width: base.width,
      height: base.height,
    };

    const parent = el.parentElement;
    if (!parent || !parent.classList.contains("slot")) {
      return { rect: cardRect, occluded: false };
    }

    const siblings = Array.from(parent.querySelectorAll(".fl-toon-card"));
    if (siblings.length <= 1) {
      return { rect: cardRect, occluded: false };
    }

    const elIndex = siblings.indexOf(el);
    if (elIndex === -1) {
      return { rect: cardRect, occluded: false };
    }

    const elZ = parseZIndex(window.getComputedStyle(el).zIndex);
    let unionLeft = Infinity;
    let unionTop = Infinity;
    let unionRight = -Infinity;
    let unionBottom = -Infinity;
    let hasOccluder = false;

    for (let i = 0; i < siblings.length; i++) {
      if (i === elIndex) continue;
      const sib = siblings[i];
      if (!isElementVisible(sib)) continue;
      const sibZ = parseZIndex(window.getComputedStyle(sib).zIndex);
      const paintedAfter = sibZ > elZ || (sibZ === elZ && i > elIndex);
      if (!paintedAfter) continue;

      const sr = sib.getBoundingClientRect();
      const ixLeft = Math.max(cardRect.left, sr.left);
      const ixTop = Math.max(cardRect.top, sr.top);
      const ixRight = Math.min(cardRect.right, sr.right);
      const ixBottom = Math.min(cardRect.bottom, sr.bottom);

      if (ixRight - ixLeft > 1 && ixBottom - ixTop > 1) {
        hasOccluder = true;
        if (ixLeft < unionLeft) unionLeft = ixLeft;
        if (ixTop < unionTop) unionTop = ixTop;
        if (ixRight > unionRight) unionRight = ixRight;
        if (ixBottom > unionBottom) unionBottom = ixBottom;
      }
    }

    if (!hasOccluder) {
      return { rect: cardRect, occluded: false };
    }

    const strips = [];
    if (unionTop > cardRect.top + 4) {
      strips.push({
        left: cardRect.left,
        top: cardRect.top,
        right: cardRect.right,
        bottom: unionTop,
      });
    }
    if (cardRect.bottom > unionBottom + 4) {
      strips.push({
        left: cardRect.left,
        top: unionBottom,
        right: cardRect.right,
        bottom: cardRect.bottom,
      });
    }
    if (unionLeft > cardRect.left + 4) {
      strips.push({
        left: cardRect.left,
        top: cardRect.top,
        right: unionLeft,
        bottom: cardRect.bottom,
      });
    }
    if (cardRect.right > unionRight + 4) {
      strips.push({
        left: unionRight,
        top: cardRect.top,
        right: cardRect.right,
        bottom: cardRect.bottom,
      });
    }

    if (strips.length === 0) {
      return { rect: cardRect, occluded: true };
    }

    let best = strips[0];
    let bestArea = (best.right - best.left) * (best.bottom - best.top);
    for (let i = 1; i < strips.length; i++) {
      const s = strips[i];
      const area = (s.right - s.left) * (s.bottom - s.top);
      if (area > bestArea) {
        best = s;
        bestArea = area;
      }
    }

    return {
      rect: {
        left: best.left,
        top: best.top,
        right: best.right,
        bottom: best.bottom,
        width: best.right - best.left,
        height: best.bottom - best.top,
      },
      occluded: false,
    };
  }

  /**
   * Modal-Awareness Gate (v3-B):
   * Detects visible .dijitDialogUnderlay + centered .dijitDialog (>100x100px),
   * explicitly excluding .chatwindow, #chatbar, .dijitTooltip.
   */
  function detectActiveModal() {
    const underlay = document.querySelector(".dijitDialogUnderlay, .dijitDialogUnderlayWrapper");
    const underlayVisible = underlay ? isElementVisible(underlay) : false;

    const dialogs = document.querySelectorAll(".dijitDialog");
    let topModal = null;
    let topZ = 0;

    for (const dlg of dialogs) {
      if (
        dlg.closest(".chatwindow, #chatbar, .dijitTooltip, .dijitTooltipDialog") ||
        dlg.matches(".chatwindow, #chatbar, .dijitTooltip, .dijitTooltipDialog")
      ) {
        continue;
      }
      if (!isElementVisible(dlg)) continue;
      const r = dlg.getBoundingClientRect();
      if (r.width <= 100 || r.height <= 100) continue;

      // Verify roughly centered or backed by visible underlay
      const centerX = r.left + r.width / 2;
      const centerY = r.top + r.height / 2;
      const vw = window.innerWidth || 1;
      const vh = window.innerHeight || 1;
      const roughlyCentered =
        Math.abs(centerX - vw / 2) < vw * 0.35 &&
        Math.abs(centerY - vh / 2) < vh * 0.35;

      if (!roughlyCentered && !underlayVisible) continue;

      const z = parseZIndex(window.getComputedStyle(dlg).zIndex);
      if (!topModal || z >= topZ) {
        topModal = dlg;
        topZ = z;
      }
    }

    if (topModal) {
      return { open: true, modalEl: topModal, zIndex: topZ };
    }
    if (underlayVisible) {
      const uz = parseZIndex(window.getComputedStyle(underlay).zIndex);
      return { open: true, modalEl: null, zIndex: uz };
    }
    return { open: false, modalEl: null, zIndex: 0 };
  }

  function computeBoardClipRect() {
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    let top = 0;
    let left = 0;
    let right = vw;
    let bottom = vh;

    const playArea = document.getElementById("game_play_area");
    if (playArea && isElementVisible(playArea)) {
      const pr = playArea.getBoundingClientRect();
      top = Math.max(top, pr.top);
      left = Math.max(left, pr.left);
      right = Math.min(right, pr.right);
      bottom = Math.min(bottom, pr.bottom);
    }

    const pageTitle = document.getElementById("page-title");
    if (pageTitle && isElementVisible(pageTitle)) {
      const tr = pageTitle.getBoundingClientRect();
      // Strictly below dynamic #page-title.getBoundingClientRect().bottom
      top = Math.max(top, tr.bottom);
    }

    return {
      top: Math.max(0, Math.min(vh, top)),
      left: Math.max(0, Math.min(vw, left)),
      right: Math.max(0, Math.min(vw, right)),
      bottom: Math.max(0, Math.min(vh, bottom)),
      vw,
      vh,
    };
  }

  function buildFrameDescriptor(item, role, isDimmed) {
    const kind = item.kind || "hire";
    const dismiss = isDismissKind(kind);
    const actionBar = item.zone === "action_bar" || isActionBarKind(kind);

    if (role === "planB") {
      const badgeText =
        item.badgeText ||
        `OR 1${item.deltaText ? " (" + item.deltaText + ")" : ""}`;
      return {
        frameClass: "ft-frame ft-frame-planb",
        badgeClass: "ft-badge ft-badge-planb",
        badgeText,
      };
    }

    if (role === "alt") {
      const rank = item.altRank || 2;
      return {
        frameClass: "ft-frame ft-frame-alt",
        badgeClass: "ft-badge ft-badge-alt",
        badgeText: `#${rank}`,
      };
    }

    const stepNum = item.stepNum || 1;
    const isPrimary = stepNum === 1;
    let frameClass = "ft-frame ";
    let badgeClass = "ft-badge ";
    let badgeText = "";

    if (actionBar) {
      frameClass += isPrimary ? "ft-frame-action" : "ft-frame-action-upcoming";
      badgeClass += isPrimary ? "ft-badge-action" : "ft-badge-action-upcoming";
      badgeText = String(stepNum);
    } else if (dismiss) {
      frameClass += isPrimary ? "ft-frame-dismiss-primary" : "ft-frame-dismiss-upcoming";
      badgeClass += isPrimary
        ? "ft-badge-square ft-badge-dismiss-primary"
        : "ft-badge-square ft-badge-dismiss-upcoming";
      badgeText = String(stepNum);
    } else {
      frameClass += isPrimary ? "ft-frame-hire-primary" : "ft-frame-hire-upcoming";
      badgeClass += isPrimary
        ? "ft-badge-circle ft-badge-hire-primary"
        : "ft-badge-circle ft-badge-hire-upcoming";
      badgeText = String(stepNum);
    }

    if (isDimmed) {
      frameClass += " ft-dimmed";
    }

    return { frameClass, badgeClass, badgeText };
  }

  function createBoardOverlay(options) {
    const opts = options || {};
    let host = null;
    let shadow = null;
    let boardLayer = null;
    let actionLayer = null;
    let modalLayer = null;
    let offscreenPill = null;

    let currentModel = null;
    let listenersAttached = false;
    let resizeObserver = null;
    let mutationObserver = null;
    let observedPlayArea = null;

    let rafId = null;
    let settleStartTs = 0;
    let settleDeadlineTs = 0;
    let stableFrames = 0;
    let lastClipSig = "";
    let lastOffscreenDir = null;

    // key -> { el, badgeEl, tier, prevRect, lastApplied }
    const renderedNodes = new Map();

    function ensureMounted() {
      if (host && host.isConnected) return;
      const existing = document.getElementById(HOST_ID);
      if (existing) existing.remove();

      host = document.createElement("div");
      host.id = HOST_ID;
      host.setAttribute("aria-hidden", "true");
      host.style.cssText = `position:fixed;inset:0;pointer-events:none;z-index:${BASE_Z_INDEX};`;

      shadow = host.attachShadow({ mode: "open" });
      const styleEl = document.createElement("style");
      styleEl.textContent = STYLES;
      shadow.appendChild(styleEl);

      boardLayer = document.createElement("div");
      boardLayer.className = "ft-layer";
      shadow.appendChild(boardLayer);

      actionLayer = document.createElement("div");
      actionLayer.className = "ft-layer";
      shadow.appendChild(actionLayer);

      modalLayer = document.createElement("div");
      modalLayer.className = "ft-layer";
      modalLayer.hidden = true;
      shadow.appendChild(modalLayer);

      offscreenPill = document.createElement("div");
      offscreenPill.className = "ft-offscreen-pill";
      offscreenPill.hidden = true;
      shadow.appendChild(offscreenPill);

      document.documentElement.appendChild(host);
    }

    function hasActiveItems(model) {
      if (!model || model.enabled === false) return false;
      const hasSteps =
        Array.isArray(model.steps) && model.steps.some((s) => s && !s.completed);
      const hasPlanB = Boolean(model.planB);
      const hasPreview =
        Array.isArray(model.previewSteps) && model.previewSteps.length > 0;
      return hasSteps || hasPlanB || hasPreview;
    }

    function onLayoutTrigger() {
      if (!currentModel || !hasActiveItems(currentModel)) return;
      scheduleSettle();
    }

    function attachListeners() {
      if (listenersAttached) return;
      listenersAttached = true;

      window.addEventListener("scroll", onLayoutTrigger, { passive: true, capture: true });
      window.addEventListener("resize", onLayoutTrigger, { passive: true });

      const playArea = document.getElementById("game_play_area");
      observedPlayArea = playArea;
      if (playArea) {
        playArea.addEventListener("transitionrun", onLayoutTrigger, { passive: true, capture: true });
        playArea.addEventListener("animationstart", onLayoutTrigger, { passive: true, capture: true });
        if (typeof ResizeObserver === "function") {
          resizeObserver = new ResizeObserver(onLayoutTrigger);
          resizeObserver.observe(playArea);
        }
      }

      if (typeof MutationObserver === "function" && document.body) {
        mutationObserver = new MutationObserver((mutations) => {
          for (const m of mutations) {
            if (m.type === "childList") {
              for (const n of m.addedNodes) {
                if (
                  n &&
                  n.nodeType === 1 &&
                  (n.classList.contains("dijitDialog") ||
                    n.classList.contains("dijitDialogUnderlay") ||
                    n.classList.contains("dijitDialogUnderlayWrapper"))
                ) {
                  onLayoutTrigger();
                  return;
                }
              }
              for (const n of m.removedNodes) {
                if (
                  n &&
                  n.nodeType === 1 &&
                  (n.classList.contains("dijitDialog") ||
                    n.classList.contains("dijitDialogUnderlay") ||
                    n.classList.contains("dijitDialogUnderlayWrapper"))
                ) {
                  onLayoutTrigger();
                  return;
                }
              }
            } else if (
              m.type === "attributes" &&
              m.target &&
              m.target.nodeType === 1 &&
              (m.target.classList.contains("dijitDialog") ||
                m.target.classList.contains("dijitDialogUnderlay") ||
                m.target.classList.contains("dijitDialogUnderlayWrapper"))
            ) {
              onLayoutTrigger();
              return;
            }
          }
        });
        mutationObserver.observe(document.body, {
          childList: true,
          subtree: false,
          attributes: true,
          attributeFilter: ["style", "class"],
        });
      }
    }

    function detachListeners() {
      if (!listenersAttached) return;
      listenersAttached = false;

      window.removeEventListener("scroll", onLayoutTrigger, true);
      window.removeEventListener("resize", onLayoutTrigger);

      if (observedPlayArea) {
        observedPlayArea.removeEventListener("transitionrun", onLayoutTrigger, true);
        observedPlayArea.removeEventListener("animationstart", onLayoutTrigger, true);
        observedPlayArea = null;
      }
      if (resizeObserver) {
        resizeObserver.disconnect();
        resizeObserver = null;
      }
      if (mutationObserver) {
        mutationObserver.disconnect();
        mutationObserver = null;
      }
    }

    function stopRaf() {
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
    }

    function scheduleSettle() {
      const now = performance.now();
      settleStartTs = now;
      settleDeadlineTs = now + SETTLE_TIMEOUT_MS;
      stableFrames = 0;
      if (rafId === null) {
        rafId = requestAnimationFrame(tick);
      }
    }

    function notifyOffscreen(direction, step) {
      if (direction === lastOffscreenDir) return;
      lastOffscreenDir = direction;
      const cb = (currentModel && currentModel.onOffscreenChange) || opts.onOffscreenChange;
      if (typeof cb === "function") {
        try {
          cb({ direction, step: direction ? step : null });
        } catch (_err) {
          // Ignore callback errors
        }
      }
    }

    function hideAllLayers() {
      if (boardLayer) boardLayer.hidden = true;
      if (actionLayer) actionLayer.hidden = true;
      if (modalLayer) modalLayer.hidden = true;
      if (offscreenPill) offscreenPill.hidden = true;
      notifyOffscreen(null, null);
    }

    function clearRenderedNodes() {
      for (const entry of renderedNodes.values()) {
        entry.el.remove();
      }
      renderedNodes.clear();
    }

    function getOrCreateNode(key, tier) {
      const parentLayer =
        tier === "modal" ? modalLayer : tier === "action_bar" ? actionLayer : boardLayer;
      let entry = renderedNodes.get(key);
      if (entry && entry.tier !== tier) {
        entry.el.remove();
        renderedNodes.delete(key);
        entry = null;
      }
      if (!entry) {
        const el = document.createElement("div");
        const badgeEl = document.createElement("div");
        el.appendChild(badgeEl);
        parentLayer.appendChild(el);
        entry = { el, badgeEl, tier, prevRect: null, lastApplied: null };
        renderedNodes.set(key, entry);
      }
      return entry;
    }

    function collectRenderItems(model) {
      const items = [];
      const isPreviewingAlt = model.previewAltIndex != null;
      const steps = Array.isArray(model.steps) ? model.steps : [];

      for (let i = 0; i < steps.length; i++) {
        const step = steps[i];
        if (!step || step.completed) continue;
        const stepNum = step.stepNum || i + 1;
        // Only render up to step 3 to avoid board clutter
        if (stepNum > 3) continue;
        items.push({
          key: `step-${stepNum}-${step.cardId ?? step.slot ?? step.kind}`,
          role: "step",
          item: { ...step, stepNum },
          dimmed: isPreviewingAlt && stepNum === 1,
        });
      }

      if (model.planB) {
        items.push({
          key: `planb-${model.planB.cardId ?? model.planB.slot ?? model.planB.kind}`,
          role: "planB",
          item: model.planB,
          dimmed: false,
        });
      }

      if (isPreviewingAlt && Array.isArray(model.previewSteps)) {
        for (let i = 0; i < model.previewSteps.length; i++) {
          const pStep = model.previewSteps[i];
          if (!pStep) continue;
          items.push({
            key: `alt-${model.previewAltIndex}-${i}-${pStep.cardId ?? pStep.slot ?? pStep.kind}`,
            role: "alt",
            item: { ...pStep, altRank: pStep.altRank || model.previewAltIndex },
            dimmed: false,
          });
        }
      }

      return items;
    }

    function tick(now) {
      rafId = null;
      if (!currentModel || !hasActiveItems(currentModel)) {
        hideAllLayers();
        return;
      }

      ensureMounted();
      host.style.display = "block";

      // Modal-Awareness Gate (v3-B)
      const modal = detectActiveModal();
      const expectedSelectionModal =
        modal.open && currentModel.modalMode === "raccoon_hire" && modal.modalEl;

      if (modal.open && !expectedSelectionModal) {
        host.style.zIndex = String(BASE_Z_INDEX);
        hideAllLayers();
        return;
      }

      if (expectedSelectionModal) {
        host.style.zIndex = String(Math.max(modal.zIndex + 20, MODAL_Z_FLOOR));
        boardLayer.hidden = true;
        actionLayer.hidden = true;
        modalLayer.hidden = false;
        offscreenPill.hidden = true;
        notifyOffscreen(null, null);
      } else {
        host.style.zIndex = String(BASE_Z_INDEX);
        boardLayer.hidden = false;
        actionLayer.hidden = false;
        modalLayer.hidden = true;
      }

      // Compute clip rect for board-tier overlays
      const clip = computeBoardClipRect();
      const clipTop = Math.round(clip.top);
      const clipRight = Math.max(0, Math.round(clip.vw - clip.right));
      const clipBottom = Math.max(0, Math.round(clip.vh - clip.bottom));
      const clipLeft = Math.round(clip.left);
      const clipSig = `${clipTop},${clipRight},${clipBottom},${clipLeft}`;
      let anyMoved = clipSig !== lastClipSig;
      if (anyMoved) {
        lastClipSig = clipSig;
        boardLayer.style.clipPath = `inset(${clipTop}px ${clipRight}px ${clipBottom}px ${clipLeft}px)`;
      }

      const elapsed = now - settleStartTs;
      const allowVelocitySuppress = elapsed < VELOCITY_CAP_MS;
      const items = collectRenderItems(currentModel);
      const activeKeys = new Set();

      let step1Offscreen = null;
      let step1Obj = null;

      for (const spec of items) {
        const resolved = resolveTargetElement(spec.item, expectedSelectionModal ? modal.modalEl : null);
        if (expectedSelectionModal && resolved.tier !== "modal") {
          continue;
        }
        if (!expectedSelectionModal && resolved.tier === "modal") {
          continue;
        }
        if (!resolved.el) continue;

        const exposed = computeExposedRect(resolved.el);
        if (exposed.occluded) continue;
        const rect = exposed.rect;
        if (rect.width <= 1 || rect.height <= 1) continue;

        // Track off-screen Step 1 (board-tier only)
        if (spec.role === "step" && spec.item.stepNum === 1 && resolved.tier === "board") {
          step1Obj = spec.item;
          if (rect.bottom < clip.top + 8) {
            step1Offscreen = "above";
          } else if (rect.top > clip.bottom - 8) {
            step1Offscreen = "below";
          }
        }

        activeKeys.add(spec.key);
        const entry = getOrCreateNode(spec.key, resolved.tier);

        // Velocity & stability check
        let suppressed = false;
        if (entry.prevRect) {
          const dx = Math.abs(rect.left - entry.prevRect.left);
          const dy = Math.abs(rect.top - entry.prevRect.top);
          const dw = Math.abs(rect.width - entry.prevRect.width);
          const dh = Math.abs(rect.height - entry.prevRect.height);
          const maxDelta = Math.max(dx, dy, dw, dh);
          if (maxDelta > STABLE_EPSILON_PX) {
            anyMoved = true;
          }
          if (allowVelocitySuppress && Math.max(dx, dy) > VELOCITY_THRESHOLD_PX) {
            suppressed = true;
          }
        } else {
          anyMoved = true;
        }
        entry.prevRect = rect;

        const desc = buildFrameDescriptor(spec.item, spec.role, spec.dimmed);
        const targetClass = suppressed ? `${desc.frameClass} ft-suppressed` : desc.frameClass;
        if (entry.el.className !== targetClass) {
          entry.el.className = targetClass;
        }
        if (entry.badgeEl.className !== desc.badgeClass) {
          entry.badgeEl.className = desc.badgeClass;
        }
        if (entry.badgeEl.textContent !== desc.badgeText) {
          entry.badgeEl.textContent = desc.badgeText;
        }

        const rx = Math.round(rect.left * 2) / 2;
        const ry = Math.round(rect.top * 2) / 2;
        const rw = Math.round(rect.width * 2) / 2;
        const rh = Math.round(rect.height * 2) / 2;
        const prevApp = entry.lastApplied;
        if (
          !prevApp ||
          prevApp.rx !== rx ||
          prevApp.ry !== ry ||
          prevApp.rw !== rw ||
          prevApp.rh !== rh
        ) {
          entry.el.style.transform = `translate3d(${rx}px, ${ry}px, 0)`;
          entry.el.style.width = `${rw}px`;
          entry.el.style.height = `${rh}px`;
          entry.lastApplied = { rx, ry, rw, rh };
        }
      }

      // Prune stale nodes
      for (const [key, entry] of renderedNodes.entries()) {
        if (!activeKeys.has(key)) {
          entry.el.remove();
          renderedNodes.delete(key);
        }
      }

      // Render off-screen Step 1 cue pill (strictly pointer-events: none)
      if (!expectedSelectionModal && step1Offscreen) {
        const text =
          step1Offscreen === "below" ? "↓ Step 1 below view" : "↑ Step 1 above view";
        if (offscreenPill.textContent !== text) {
          offscreenPill.textContent = text;
        }
        offscreenPill.hidden = false;
        const pillRect = offscreenPill.getBoundingClientRect();
        const centerX = (clip.left + clip.right) / 2 - pillRect.width / 2;
        const clampedX = Math.max(
          clip.left + 4,
          Math.min(clip.right - pillRect.width - 4, centerX)
        );
        const y =
          step1Offscreen === "below"
            ? Math.max(clip.top + 4, clip.bottom - pillRect.height - 4)
            : clip.top + 4;
        offscreenPill.style.transform = `translate3d(${Math.round(clampedX)}px, ${Math.round(y)}px, 0)`;
        notifyOffscreen(step1Offscreen, step1Obj);
      } else {
        offscreenPill.hidden = true;
        notifyOffscreen(null, null);
      }

      // Bounded settle loop: early-exit after 2 consecutive stable frames or 800ms cap
      if (!anyMoved) {
        stableFrames += 1;
      } else {
        stableFrames = 0;
      }

      if (stableFrames < STABLE_FRAMES_REQUIRED && now < settleDeadlineTs) {
        rafId = requestAnimationFrame(tick);
      } else if (now >= settleDeadlineTs) {
        // Ensure no frames stay velocity-suppressed on final timeout frame
        for (const entry of renderedNodes.values()) {
          entry.el.classList.remove("ft-suppressed");
        }
      }
    }

    function update(boardModel) {
      currentModel = boardModel || null;
      if (!hasActiveItems(currentModel)) {
        clear();
        return;
      }
      ensureMounted();
      attachListeners();
      scheduleSettle();
    }

    function clear() {
      currentModel = null;
      stopRaf();
      detachListeners();
      clearRenderedNodes();
      hideAllLayers();
      if (host) {
        host.style.display = "none";
      }
      lastClipSig = "";
    }

    function destroy() {
      clear();
      if (host && host.isConnected) {
        host.remove();
      }
      host = null;
      shadow = null;
      boardLayer = null;
      actionLayer = null;
      modalLayer = null;
      offscreenPill = null;
    }

    return {
      update,
      clear,
      destroy,
    };
  }

  const overlayApi = {
    createBoardOverlay,
  };
  if (typeof globalThis !== "undefined") globalThis.FlipToonsBoardOverlay = overlayApi;
  if (typeof window !== "undefined") window.FlipToonsBoardOverlay = overlayApi;
})();
