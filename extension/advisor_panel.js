(function () {
  "use strict";

  const HOST_ID = "ft-advisor-panel-host";
  const POS_STORAGE_KEY = "ft_advisor_pos_v1";
  const FLOAT_WIDTH_PX = 264;
  const FLOAT_Z_INDEX = 9600;
  const DRAG_THRESHOLD_PX = 4;
  const HOVER_INTENT_MS = 100;

  const SVG_PIN = `<svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5.5 2.5h5l-.8 4 2.3 2.2v1.3H4V8.7l2.3-2.2-.8-4Z"/><path d="M8 10v4"/></svg>`;
  const SVG_GEAR = `<svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="8" cy="8" r="2.2"/><path d="M8 2v1.4M8 12.6V14M2 8h1.4M12.6 8H14M3.8 3.8l1 1M11.2 11.2l1 1M12.2 3.8l-1 1M4.8 11.2l-1 1"/></svg>`;
  const SVG_FOLD = `<svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 9.5 8 5.5l4 4"/></svg>`;
  const SVG_UNFOLD = `<svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 6.5 8 10.5l4-4"/></svg>`;
  const SVG_COIN = `<svg class="ft-coin" viewBox="0 0 14 14" width="12" height="12" aria-hidden="true"><circle cx="7" cy="7" r="5.5" fill="#D99B26" stroke="#1F242B" stroke-width="1.3"/><circle cx="7" cy="7" r="2.6" fill="none" stroke="#1F242B" stroke-width="1"/></svg>`;

  const STYLES = `
    :host {
      --ft-paper: #F7F3E9;
      --ft-tint: #EFE9DA;
      --ft-ink: #1F242B;
      --ft-muted: #5C574D;
      --ft-line: rgba(31, 36, 43, 0.14);
      --ft-teal: #1E8C93;
      --ft-terracotta: #C94A2A;
      --ft-ochre: #D99B26;
      --ft-radius: 6px;
      --ft-shadow: 3px 3px 0 rgba(31, 36, 43, 0.16);
      all: initial;
      display: block;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      color: var(--ft-ink);
      font-size: 12px;
      line-height: 1.35;
      -webkit-font-smoothing: antialiased;
    }

    * {
      box-sizing: border-box;
    }

    .ft-card {
      position: relative;
      width: 100%;
      background: var(--ft-paper);
      color: var(--ft-ink);
      border: 1.5px solid var(--ft-ink);
      border-radius: var(--ft-radius);
      box-shadow: var(--ft-shadow);
      overflow: visible;
    }

    .ft-card.ft-folded {
      height: 30px;
      overflow: hidden;
    }

    /* Band 1: 32px header / drag handle */
    .ft-band1 {
      height: 32px;
      padding: 0 6px 0 10px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      background: var(--ft-tint);
      border-bottom: 1px solid var(--ft-line);
      border-radius: 4.5px 4.5px 0 0;
      cursor: grab;
      user-select: none;
      touch-action: none;
    }

    .ft-card.ft-folded .ft-band1 {
      height: 27px;
      border-bottom: none;
      border-radius: 4.5px;
    }

    .ft-band1:active {
      cursor: grabbing;
    }

    .ft-status-left {
      display: flex;
      align-items: center;
      gap: 6px;
      min-width: 0;
      flex: 1 1 auto;
    }

    .ft-dot {
      width: 6px;
      height: 6px;
      border-radius: 999px;
      flex-shrink: 0;
      background: var(--ft-muted);
    }

    .ft-dot-hero { background: var(--ft-teal); }
    .ft-dot-final { background: var(--ft-ochre); }
    .ft-dot-opp { background: var(--ft-muted); }
    .ft-dot-warn { background: var(--ft-terracotta); }

    .ft-status-text {
      font-size: 11px;
      font-weight: 800;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: var(--ft-ink);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      font-variant-numeric: tabular-nums;
    }

    .ft-header-actions {
      display: flex;
      align-items: center;
      gap: 1px;
      flex-shrink: 0;
    }

    .ft-icon-btn {
      appearance: none;
      border: none;
      background: transparent;
      color: var(--ft-ink);
      width: 24px;
      height: 24px;
      padding: 0;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      border-radius: 4px;
      cursor: pointer;
      opacity: 0.78;
    }

    .ft-icon-btn:hover {
      background: rgba(31, 36, 43, 0.08);
      opacity: 1;
    }

    .ft-icon-btn:focus-visible {
      outline: 2px solid var(--ft-teal);
      outline-offset: -1px;
    }

    .ft-icon-btn[hidden] {
      display: none;
    }

    /* Band 2a: 2-col Scoreboard */
    .ft-band2a {
      display: grid;
      grid-template-columns: 1fr 1fr;
      border-bottom: 1px solid var(--ft-line);
    }

    .ft-score-col {
      padding: 7px 10px 6px;
      min-width: 0;
    }

    .ft-score-col + .ft-score-col {
      border-left: 1px solid var(--ft-line);
    }

    .ft-micro-label {
      font-size: 9.5px;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--ft-muted);
      line-height: 1.2;
      margin-bottom: 2px;
    }

    .ft-win-row {
      display: flex;
      align-items: baseline;
      gap: 4px;
    }

    .ft-win-val {
      font-size: 22px;
      font-weight: 800;
      line-height: 1.1;
      letter-spacing: -0.02em;
      font-variant-numeric: tabular-nums;
      color: var(--ft-ink);
    }

    .ft-settled-check {
      display: inline-flex;
      align-items: center;
      font-size: 9px;
      font-weight: 800;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      padding: 1px 5px;
      border-radius: 3px;
      line-height: 1.3;
      color: var(--ft-teal);
      background: rgba(30, 140, 147, 0.12);
    }

    .ft-settled-check.ft-searching {
      color: #9A6400;
      background: rgba(217, 155, 38, 0.22);
    }

    .ft-opp-line-hdr {
      margin-bottom: 4px;
    }

    .ft-ev-row {
      display: flex;
      align-items: center;
      gap: 4px;
    }

    .ft-ev-val {
      font-size: 16px;
      font-weight: 700;
      line-height: 1.15;
      font-variant-numeric: tabular-nums;
      color: var(--ft-ink);
    }

    .ft-coin {
      flex-shrink: 0;
      display: inline-block;
      vertical-align: middle;
    }

    .ft-ev-sub {
      font-size: 10.5px;
      color: var(--ft-muted);
      line-height: 1.25;
      margin-top: 2px;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .ft-ev-sub.ft-bold {
      font-weight: 700;
      color: var(--ft-ink);
    }

    /* Band 2b: Opponents */
    .ft-band2b {
      padding: 5px 10px;
      border-bottom: 1px solid var(--ft-line);
      display: flex;
      flex-direction: column;
      gap: 3px;
    }

    .ft-band2b.ft-grid-2col {
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
      column-gap: 8px;
      row-gap: 3px;
    }

    .ft-band2b[hidden] {
      display: none;
    }

    .ft-opp-row {
      display: flex;
      align-items: center;
      gap: 5px;
      min-width: 0;
      font-size: 11px;
      line-height: 1.3;
    }

    .ft-seat-dot {
      width: 8px;
      height: 8px;
      border-radius: 999px;
      flex-shrink: 0;
      border: 1px solid rgba(31, 36, 43, 0.45);
    }

    .ft-opp-name {
      flex: 1 1 auto;
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      color: var(--ft-ink);
    }

    .ft-cc-tag {
      flex-shrink: 0;
      font-size: 10px;
      font-weight: 800;
      color: #8A5D0A;
      font-variant-numeric: tabular-nums;
    }

    .ft-opp-pct {
      flex-shrink: 0;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
      color: var(--ft-ink);
    }

    /* Band 3: Move Sequence */
    .ft-band3 {
      position: relative;
      padding: 6px 10px 8px;
      border-bottom: 1px solid var(--ft-line);
    }

    .ft-band3[hidden] {
      display: none;
    }

    .ft-step-list {
      display: flex;
      flex-direction: column;
      gap: 5px;
    }

    .ft-step-row {
      display: flex;
      align-items: flex-start;
      gap: 7px;
      min-width: 0;
    }

    .ft-step-row.ft-completed {
      opacity: 0.45;
    }

    .ft-step-row.ft-completed .ft-step-main {
      text-decoration: line-through;
    }

    .ft-step-badge {
      width: 18px;
      height: 18px;
      flex-shrink: 0;
      margin-top: 1px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-size: 10.5px;
      font-weight: 800;
      line-height: 1;
      font-variant-numeric: tabular-nums;
    }

    .ft-sb-hire-1 {
      border-radius: 999px;
      background: var(--ft-teal);
      color: var(--ft-paper);
    }

    .ft-sb-hire-n {
      border-radius: 999px;
      background: var(--ft-paper);
      color: var(--ft-teal);
      border: 1.5px solid var(--ft-teal);
    }

    .ft-sb-dismiss-1 {
      border-radius: 3px;
      background: var(--ft-terracotta);
      color: var(--ft-paper);
    }

    .ft-sb-dismiss-n {
      border-radius: 3px;
      background: var(--ft-paper);
      color: var(--ft-terracotta);
      border: 1.5px solid var(--ft-terracotta);
    }

    .ft-sb-action-1 {
      border-radius: 999px;
      background: var(--ft-ochre);
      color: var(--ft-ink);
    }

    .ft-sb-action-n {
      border-radius: 999px;
      background: var(--ft-paper);
      color: var(--ft-ink);
      border: 1.5px solid var(--ft-ochre);
    }

    .ft-sb-done {
      border-radius: 999px;
      background: transparent;
      color: var(--ft-teal);
      border: 1.5px solid var(--ft-teal);
    }

    .ft-step-body {
      flex: 1 1 auto;
      min-width: 0;
    }

    .ft-step-line {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 6px;
      min-width: 0;
    }

    .ft-step-main {
      font-size: 12px;
      font-weight: 600;
      color: var(--ft-ink);
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    .ft-step-row.ft-step-primary .ft-step-main {
      font-weight: 700;
    }

    .ft-step-right {
      display: inline-flex;
      align-items: baseline;
      gap: 5px;
      flex-shrink: 0;
    }

    .ft-step-offscreen {
      font-size: 10px;
      font-weight: 700;
      color: var(--ft-muted);
      white-space: nowrap;
    }

    .ft-step-cost {
      font-size: 11.5px;
      font-weight: 700;
      color: var(--ft-muted);
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }

    .ft-step-subline {
      font-size: 11px;
      color: var(--ft-muted);
      line-height: 1.25;
      margin-top: 1px;
    }

    .ft-substep {
      display: flex;
      align-items: baseline;
      gap: 4px;
      padding-left: 25px;
      font-size: 11px;
      color: var(--ft-muted);
      line-height: 1.3;
    }

    .ft-substep-arrow {
      flex-shrink: 0;
      color: var(--ft-muted);
    }

    .ft-offplan-row {
      font-size: 11px;
      color: var(--ft-muted);
      padding: 2px 0 3px;
      border-bottom: 1px dashed var(--ft-line);
      margin-bottom: 4px;
      font-variant-numeric: tabular-nums;
    }

    .ft-reassess {
      margin-top: 4px;
      padding-left: 25px;
      font-size: 11px;
      font-style: italic;
      color: var(--ft-muted);
    }

    .ft-state-msg {
      padding: 6px 0;
      font-size: 11.5px;
      color: var(--ft-muted);
    }

    .ft-unsupported-banner {
      padding: 4px 0;
      font-size: 11.5px;
      color: var(--ft-ink);
      line-height: 1.4;
    }

    .ft-unsupported-title {
      font-weight: 700;
      color: var(--ft-terracotta);
      margin-bottom: 2px;
    }

    .ft-cold-bar-track {
      margin-top: 6px;
      height: 3px;
      width: 100%;
      background: rgba(31, 36, 43, 0.1);
      border-radius: 2px;
      overflow: hidden;
    }

    .ft-cold-bar-fill {
      height: 100%;
      width: 40%;
      background: var(--ft-teal);
      animation: ft-indeterminate 1.2s ease-in-out infinite;
    }

    @keyframes ft-indeterminate {
      0% { transform: translateX(-100%); }
      100% { transform: translateX(260%); }
    }

    /* 3px bottom progress bar */
    .ft-progress-hairline {
      position: absolute;
      left: 0;
      right: 0;
      bottom: 0;
      height: 3px;
      background: transparent;
      overflow: hidden;
    }

    .ft-progress-hairline.ft-active {
      background: rgba(30, 140, 147, 0.16);
    }

    .ft-progress-fill {
      height: 100%;
      width: 0%;
      background: var(--ft-teal);
      transition: width 120ms linear;
    }

    /* Band 4: 32px Alternatives Footer / In-Place Upgrade Strip */
    .ft-band4 {
      min-height: 32px;
      padding: 0 10px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      background: var(--ft-paper);
      border-radius: 0 0 4.5px 4.5px;
    }

    .ft-band4[hidden] {
      display: none;
    }

    .ft-band4.ft-planb-two-line {
      min-height: 44px;
      flex-direction: column;
      align-items: stretch;
      justify-content: center;
      padding: 4px 10px;
      gap: 2px;
    }

    .ft-alt-toggle {
      appearance: none;
      border: none;
      background: transparent;
      width: 100%;
      height: 32px;
      padding: 0;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      color: var(--ft-muted);
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
      text-align: left;
      font-variant-numeric: tabular-nums;
    }

    .ft-alt-toggle:hover {
      color: var(--ft-ink);
    }

    .ft-alt-toggle-right {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      flex-shrink: 0;
    }

    .ft-planb-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      width: 100%;
      height: 32px;
    }

    .ft-band4.ft-planb-two-line .ft-planb-top {
      height: 20px;
    }

    .ft-planb-stamp {
      display: inline-flex;
      align-items: center;
      padding: 1px 6px;
      border-radius: 2px;
      background: var(--ft-ochre);
      color: var(--ft-ink);
      border: 1.5px solid var(--ft-ink);
      font-size: 10.5px;
      font-weight: 800;
      line-height: 1.3;
      white-space: nowrap;
      font-variant-numeric: tabular-nums;
    }

    .ft-planb-controls {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      flex-shrink: 0;
    }

    .ft-planb-switch {
      appearance: none;
      border: 1px solid var(--ft-ink);
      background: var(--ft-ink);
      color: var(--ft-paper);
      font-size: 10.5px;
      font-weight: 700;
      padding: 2px 8px;
      border-radius: 3px;
      cursor: pointer;
      line-height: 1.3;
    }

    .ft-planb-switch:hover {
      background: #303742;
    }

    .ft-planb-dismiss {
      appearance: none;
      border: none;
      background: transparent;
      color: var(--ft-muted);
      width: 20px;
      height: 20px;
      padding: 0;
      font-size: 14px;
      line-height: 1;
      cursor: pointer;
      border-radius: 3px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
    }

    .ft-planb-dismiss:hover {
      background: rgba(31, 36, 43, 0.08);
      color: var(--ft-ink);
    }

    .ft-planb-headline {
      font-size: 11px;
      color: var(--ft-ink);
      font-weight: 600;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    /* Previewing #2 / #3 strip */
    .ft-preview-strip {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      padding: 4px 10px;
      background: rgba(217, 155, 38, 0.16);
      border-top: 1px solid var(--ft-line);
      font-size: 11px;
      font-weight: 700;
      color: var(--ft-ink);
    }

    .ft-preview-back {
      appearance: none;
      border: none;
      background: transparent;
      color: var(--ft-teal);
      font-size: 11px;
      font-weight: 700;
      cursor: pointer;
      padding: 0;
      text-decoration: underline;
    }

    /* Alternatives Drawer (below Band 4) */
    .ft-alt-drawer {
      border-top: 1px solid var(--ft-line);
      background: var(--ft-tint);
      border-radius: 0 0 4.5px 4.5px;
      padding: 4px 0;
    }

    .ft-alt-drawer[hidden] {
      display: none;
    }

    .ft-alt-row {
      appearance: none;
      border: none;
      background: transparent;
      width: 100%;
      padding: 5px 10px;
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 6px;
      text-align: left;
      cursor: pointer;
      color: var(--ft-ink);
      font-size: 11.5px;
      line-height: 1.3;
    }

    .ft-alt-row:hover {
      background: rgba(31, 36, 43, 0.06);
    }

    .ft-alt-row.ft-alt-pinned {
      background: rgba(217, 155, 38, 0.22);
      font-weight: 700;
    }

    .ft-alt-rank {
      font-weight: 800;
      color: var(--ft-muted);
      margin-right: 4px;
      font-variant-numeric: tabular-nums;
    }

    .ft-alt-summary {
      flex: 1 1 auto;
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    .ft-alt-delta {
      flex-shrink: 0;
      font-size: 11px;
      font-weight: 700;
      color: var(--ft-muted);
      font-variant-numeric: tabular-nums;
    }

    /* Settings Popover (overlaid, never pushes #player_boards) */
    .ft-settings-popover {
      position: absolute;
      top: 34px;
      right: 6px;
      width: 224px;
      z-index: 50;
      background: var(--ft-paper);
      border: 1.5px solid var(--ft-ink);
      border-radius: var(--ft-radius);
      box-shadow: 4px 4px 0 rgba(31, 36, 43, 0.22);
      padding: 8px 10px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }

    .ft-settings-popover[hidden] {
      display: none;
    }

    .ft-setting-group {
      display: flex;
      flex-direction: column;
      gap: 4px;
    }

    .ft-setting-label {
      font-size: 10px;
      font-weight: 800;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      color: var(--ft-muted);
    }

    .ft-seg-row {
      display: flex;
      border: 1px solid rgba(31, 36, 43, 0.28);
      border-radius: 4px;
      overflow: hidden;
      background: var(--ft-tint);
    }

    .ft-seg-btn {
      appearance: none;
      border: none;
      border-right: 1px solid rgba(31, 36, 43, 0.18);
      background: transparent;
      color: var(--ft-ink);
      flex: 1 1 0;
      padding: 4px 4px;
      font-size: 10.5px;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
      text-align: center;
    }

    .ft-seg-btn:last-child {
      border-right: none;
    }

    .ft-seg-btn:hover {
      background: rgba(31, 36, 43, 0.06);
    }

    .ft-seg-btn.ft-active {
      background: var(--ft-ink);
      color: var(--ft-paper);
      font-weight: 700;
    }

    .ft-select {
      width: 100%;
      padding: 4px 6px;
      border: 1px solid rgba(31, 36, 43, 0.28);
      border-radius: 4px;
      background: var(--ft-tint);
      color: var(--ft-ink);
      font-size: 11px;
      font-weight: 600;
    }

    .ft-diag-row {
      display: flex;
      gap: 6px;
      align-items: center;
    }

    .ft-diag-btn,
    .ft-diag-link {
      flex: 1 1 0;
      padding: 4px 6px;
      border: 1px solid rgba(31, 36, 43, 0.28);
      border-radius: 4px;
      background: var(--ft-tint);
      color: var(--ft-ink);
      font-size: 10.5px;
      font-weight: 600;
      text-align: center;
      text-decoration: none;
      cursor: pointer;
      white-space: nowrap;
    }

    .ft-diag-btn:hover,
    .ft-diag-link:hover {
      background: rgba(31, 36, 43, 0.08);
    }

    .ft-ev-delta {
      font-size: 11px;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
      margin-left: 2px;
    }

    .ft-ev-delta-pos {
      color: var(--ft-teal);
    }

    .ft-ev-delta-neg {
      color: var(--ft-terracotta);
    }

    .ft-alt-ev {
      flex-shrink: 0;
      font-size: 10.5px;
      font-weight: 600;
      color: var(--ft-muted);
      font-variant-numeric: tabular-nums;
      margin-right: 4px;
    }

    .ft-telemetry {
      padding: 3px 10px 4px;
      border-top: 1px solid var(--ft-line);
      background: var(--ft-tint);
      border-radius: 0 0 4.5px 4.5px;
      font-size: 9.5px;
      font-weight: 600;
      letter-spacing: 0.02em;
      color: var(--ft-muted);
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .ft-telemetry[hidden] {
      display: none;
    }

    @media (max-width: 600px) {
      .ft-card {
        max-height: calc(100vh - 24px);
        overflow-y: auto;
        -webkit-overflow-scrolling: touch;
      }

      .ft-settings-popover {
        left: 6px;
        right: 6px;
        width: auto;
      }
    }

    @media (pointer: coarse) {
      .ft-band1 {
        height: 36px;
      }

      .ft-card.ft-folded {
        height: 34px;
      }

      .ft-card.ft-folded .ft-band1 {
        height: 31px;
      }

      .ft-icon-btn {
        width: 30px;
        height: 30px;
      }

      .ft-alt-toggle,
      .ft-alt-row {
        min-height: 34px;
      }
    }
  `;

  function loadPositionState() {
    try {
      const raw = window.localStorage.getItem(POS_STORAGE_KEY);
      if (!raw) return { floating: false, x: null, y: null, folded: false };
      const parsed = JSON.parse(raw);
      return {
        floating: Boolean(parsed.floating),
        x: typeof parsed.x === "number" ? parsed.x : null,
        y: typeof parsed.y === "number" ? parsed.y : null,
        folded: Boolean(parsed.folded),
      };
    } catch (_err) {
      return { floating: false, x: null, y: null, folded: false };
    }
  }

  function savePositionState(state) {
    try {
      window.localStorage.setItem(POS_STORAGE_KEY, JSON.stringify(state));
    } catch (_err) {
      // Ignore quota / storage errors
    }
  }

  function normalizeHexColor(color) {
    if (!color) return "#818181";
    const s = String(color).trim();
    if (!s) return "#818181";
    return s.startsWith("#") ? s : `#${s}`;
  }

  function formatPercent(val) {
    if (typeof val !== "number" || !Number.isFinite(val)) return "--";
    const pct = val <= 1 ? val * 100 : val;
    return `${Math.round(pct)}%`;
  }

  function formatDelta(val) {
    if (typeof val !== "number" || !Number.isFinite(val)) return "";
    const pp = Math.abs(val) <= 1 ? val * 100 : val;
    const sign = pp > 0 ? "+" : "";
    return `${sign}${pp.toFixed(1)}%`;
  }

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

  function formatCost(step) {
    if (!step) return "";
    const kind = step.kind || "";
    if (isDismissKind(kind) || kind === "pass" || kind === "skip" || kind === "confirm") {
      return "";
    }
    if (step.cost === 0 || step.cost === "free") return "free";
    if (typeof step.cost === "number" && Number.isFinite(step.cost)) {
      return String(step.cost);
    }
    if (typeof step.cost === "string" && step.cost.trim() !== "") {
      return step.cost.trim();
    }
    return "";
  }

  function canDockInRightSide() {
    const rightSide = document.getElementById("right-side");
    if (!rightSide || !rightSide.isConnected) return false;
    const style = window.getComputedStyle(rightSide);
    if (style.display === "none" || style.visibility === "hidden") return false;
    const r = rightSide.getBoundingClientRect();
    return r.width >= 120;
  }

  function createAdvisorPanel(callbacks) {
    const cbs = callbacks || {};
    let host = null;
    let shadow = null;
    let cardEl = null;

    // Band elements
    let band1El = null;
    let statusDotEl = null;
    let statusTextEl = null;
    let pinBtn = null;
    let gearBtn = null;
    let foldBtn = null;

    let band2aEl = null;
    let winValEl = null;
    let settledEl = null;
    let flipLabelEl = null;
    let evValEl = null;
    let evSubEl = null;

    let band2bEl = null;

    let band3El = null;
    let band3ContentEl = null;
    let progressFillEl = null;

    let band4El = null;
    let previewStripEl = null;
    let altDrawerEl = null;
    let telemetryEl = null;
    let settingsPopoverEl = null;
    let lastSettingsKey = null;

    let posState = loadPositionState();
    let fallbackFoldedStrip = false;
    let userToggledFallbackFold = false;
    let settingsOpen = false;
    let drawerOpen = false;
    let drawerSnapshotKey = null;
    let drawerSnapshotAlts = [];
    let hoverTimer = null;
    let lastViewModel = null;
    let activeDebugBlobUrl = null;

    function revokeBlobUrlSoon(url, delayMs) {
      if (!url) return;
      const doRevoke = () => {
        try {
          URL.revokeObjectURL(url);
        } catch (_) {}
      };
      if (delayMs > 0) {
        setTimeout(doRevoke, delayMs);
      } else {
        doRevoke();
      }
    }

    // Drag state
    let dragging = false;
    let dragPointerId = null;
    let dragStartX = 0;
    let dragStartY = 0;
    let dragOriginLeft = 0;
    let dragOriginTop = 0;
    let hasMovedPastThreshold = false;

    function clampFloatCoords(x, y) {
      const vw = window.innerWidth || 1024;
      const vh = window.innerHeight || 768;
      const rect = host ? host.getBoundingClientRect() : { width: FLOAT_WIDTH_PX, height: 180 };
      const w = Math.max(rect.width || FLOAT_WIDTH_PX, 180);
      const h = Math.max(rect.height || 32, 32);
      const maxX = Math.max(8, vw - w - 8);
      const maxY = Math.max(8, vh - Math.min(h, vh - 16) - 8);
      return {
        x: Math.round(Math.max(8, Math.min(maxX, x))),
        y: Math.round(Math.max(8, Math.min(maxY, y))),
      };
    }

    function applyPlacement() {
      if (!host) return;
      const dockable = canDockInRightSide();
      const shouldFloat = posState.floating || !dockable;
      fallbackFoldedStrip = !dockable && !posState.floating;

      if (shouldFloat) {
        if (host.parentElement !== document.body && document.body) {
          document.body.appendChild(host);
        }
        host.style.position = "fixed";
        host.style.zIndex = String(FLOAT_Z_INDEX);
        host.style.margin = "0";

        if (fallbackFoldedStrip) {
          host.style.width = "auto";
          host.style.minWidth = "180px";
          host.style.maxWidth = `min(${FLOAT_WIDTH_PX}px, calc(100vw - 24px))`;
          host.style.left = "auto";
          host.style.top = "auto";
          host.style.right = "12px";
          host.style.bottom = "12px";
        } else {
          host.style.width = `${FLOAT_WIDTH_PX}px`;
          host.style.minWidth = "";
          host.style.maxWidth = "";
          host.style.right = "auto";
          host.style.bottom = "auto";
          const defaultX = Math.max(12, (window.innerWidth || 1024) - FLOAT_WIDTH_PX - 16);
          const defaultY = 80;
          const clamped = clampFloatCoords(
            posState.x != null ? posState.x : defaultX,
            posState.y != null ? posState.y : defaultY
          );
          posState.x = clamped.x;
          posState.y = clamped.y;
          host.style.left = `${clamped.x}px`;
          host.style.top = `${clamped.y}px`;
        }
      } else {
        const rightSide = document.getElementById("right-side");
        const playerBoards = document.getElementById("player_boards");
        if (rightSide) {
          if (playerBoards && playerBoards.parentElement === rightSide) {
            if (host.parentElement !== rightSide || host.nextElementSibling !== playerBoards) {
              rightSide.insertBefore(host, playerBoards);
            }
          } else if (host.parentElement !== rightSide) {
            rightSide.insertBefore(host, rightSide.firstChild);
          }
        }
        host.style.position = "relative";
        host.style.zIndex = "20";
        host.style.left = "";
        host.style.top = "";
        host.style.right = "";
        host.style.bottom = "";
        host.style.width = "100%";
        host.style.minWidth = "";
        host.style.maxWidth = "";
        host.style.margin = "0 0 8px 0";
      }

      if (pinBtn) {
        pinBtn.hidden = !(posState.floating && dockable);
      }
    }

    function redock() {
      if (!canDockInRightSide()) return;
      posState.floating = false;
      savePositionState(posState);
      applyPlacement();
    }

    function onWindowResize() {
      if (!host) return;
      applyPlacement();
    }

    function onDocumentPointerDown(ev) {
      if (!settingsOpen || !host) return;
      const path = typeof ev.composedPath === "function" ? ev.composedPath() : [];
      if (path.includes(settingsPopoverEl) || path.includes(gearBtn)) return;
      setSettingsOpen(false);
    }

    function setSettingsOpen(open) {
      settingsOpen = Boolean(open);
      if (settingsPopoverEl) {
        settingsPopoverEl.hidden = !settingsOpen;
      }
      if (gearBtn) {
        gearBtn.setAttribute("aria-expanded", String(settingsOpen));
      }
      if (settingsOpen && lastViewModel) {
        lastSettingsKey = null;
        renderSettingsPopover(lastViewModel);
      }
    }

    function onHeaderPointerDown(ev) {
      if (ev.button !== 0) return;
      if (ev.target && ev.target.closest && ev.target.closest("button")) return;

      dragging = true;
      hasMovedPastThreshold = false;
      dragPointerId = ev.pointerId;
      dragStartX = ev.clientX;
      dragStartY = ev.clientY;
      const rect = host.getBoundingClientRect();
      dragOriginLeft = rect.left;
      dragOriginTop = rect.top;

      try {
        band1El.setPointerCapture(ev.pointerId);
      } catch (_err) {
        // Ignore capture failures
      }
    }

    function onHeaderPointerMove(ev) {
      if (!dragging || ev.pointerId !== dragPointerId) return;
      const dx = ev.clientX - dragStartX;
      const dy = ev.clientY - dragStartY;

      if (!hasMovedPastThreshold) {
        if (Math.hypot(dx, dy) < DRAG_THRESHOLD_PX) return;
        hasMovedPastThreshold = true;
        if (!posState.floating) {
          posState.floating = true;
          posState.x = dragOriginLeft;
          posState.y = dragOriginTop;
          applyPlacement();
        }
      }

      const clamped = clampFloatCoords(dragOriginLeft + dx, dragOriginTop + dy);
      posState.x = clamped.x;
      posState.y = clamped.y;
      host.style.left = `${clamped.x}px`;
      host.style.top = `${clamped.y}px`;
    }

    function onHeaderPointerUp(ev) {
      if (!dragging || ev.pointerId !== dragPointerId) return;
      dragging = false;
      try {
        band1El.releasePointerCapture(ev.pointerId);
      } catch (_err) {
        // Ignore
      }
      if (hasMovedPastThreshold) {
        savePositionState(posState);
      }
      dragPointerId = null;
      hasMovedPastThreshold = false;
    }

    function clearHoverTimer() {
      if (hoverTimer !== null) {
        clearTimeout(hoverTimer);
        hoverTimer = null;
      }
    }

    function buildDom() {
      host = document.createElement("div");
      host.id = HOST_ID;
      shadow = host.attachShadow({ mode: "open" });

      const styleEl = document.createElement("style");
      styleEl.textContent = STYLES;
      shadow.appendChild(styleEl);

      cardEl = document.createElement("div");
      cardEl.className = "ft-card";
      shadow.appendChild(cardEl);

      // Band 1
      band1El = document.createElement("div");
      band1El.className = "ft-band1";
      band1El.title = "Drag to float · Double-click to re-dock";

      const statusLeft = document.createElement("div");
      statusLeft.className = "ft-status-left";
      statusDotEl = document.createElement("span");
      statusDotEl.className = "ft-dot ft-dot-opp";
      statusTextEl = document.createElement("span");
      statusTextEl.className = "ft-status-text";
      statusTextEl.textContent = "FLIPTOONS";
      statusLeft.appendChild(statusDotEl);
      statusLeft.appendChild(statusTextEl);

      const actions = document.createElement("div");
      actions.className = "ft-header-actions";

      pinBtn = document.createElement("button");
      pinBtn.type = "button";
      pinBtn.className = "ft-icon-btn";
      pinBtn.title = "Re-dock panel";
      pinBtn.setAttribute("aria-label", "Re-dock panel");
      pinBtn.innerHTML = SVG_PIN;
      pinBtn.hidden = true;
      pinBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        redock();
      });

      gearBtn = document.createElement("button");
      gearBtn.type = "button";
      gearBtn.className = "ft-icon-btn";
      gearBtn.title = "Advisor settings";
      gearBtn.setAttribute("aria-label", "Advisor settings");
      gearBtn.setAttribute("aria-expanded", "false");
      gearBtn.innerHTML = SVG_GEAR;
      gearBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        setSettingsOpen(!settingsOpen);
      });

      foldBtn = document.createElement("button");
      foldBtn.type = "button";
      foldBtn.className = "ft-icon-btn";
      foldBtn.title = "Fold panel";
      foldBtn.setAttribute("aria-label", "Fold panel");
      foldBtn.innerHTML = SVG_FOLD;
      foldBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        if (fallbackFoldedStrip && !userToggledFallbackFold) {
          userToggledFallbackFold = true;
          posState.folded = false;
        } else {
          posState.folded = !posState.folded;
        }
        savePositionState(posState);
        if (lastViewModel) render(lastViewModel);
        else updateFoldUi(posState.folded);
      });

      actions.appendChild(pinBtn);
      actions.appendChild(gearBtn);
      actions.appendChild(foldBtn);
      band1El.appendChild(statusLeft);
      band1El.appendChild(actions);
      cardEl.appendChild(band1El);

      band1El.addEventListener("pointerdown", onHeaderPointerDown);
      band1El.addEventListener("pointermove", onHeaderPointerMove);
      band1El.addEventListener("pointerup", onHeaderPointerUp);
      band1El.addEventListener("pointercancel", onHeaderPointerUp);
      band1El.addEventListener("dblclick", (ev) => {
        if (ev.target && ev.target.closest && ev.target.closest("button")) return;
        if (posState.floating) redock();
      });

      // Band 2a
      band2aEl = document.createElement("div");
      band2aEl.className = "ft-band2a";

      const leftCol = document.createElement("div");
      leftCol.className = "ft-score-col";
      const winLabel = document.createElement("div");
      winLabel.className = "ft-micro-label";
      winLabel.textContent = "YOUR WIN";
      const winRow = document.createElement("div");
      winRow.className = "ft-win-row";
      winValEl = document.createElement("span");
      winValEl.className = "ft-win-val";
      winValEl.textContent = "--";
      settledEl = document.createElement("span");
      settledEl.className = "ft-settled-check";
      settledEl.textContent = "✓";
      settledEl.hidden = true;
      winRow.appendChild(winValEl);
      winRow.appendChild(settledEl);
      leftCol.appendChild(winLabel);
      leftCol.appendChild(winRow);

      const rightCol = document.createElement("div");
      rightCol.className = "ft-score-col";
      flipLabelEl = document.createElement("div");
      flipLabelEl.className = "ft-micro-label";
      flipLabelEl.textContent = "NEXT FLIP";
      const evRow = document.createElement("div");
      evRow.className = "ft-ev-row";
      evValEl = document.createElement("span");
      evValEl.className = "ft-ev-val";
      evValEl.textContent = "--";
      const coinWrap = document.createElement("span");
      coinWrap.innerHTML = SVG_COIN;
      evRow.appendChild(evValEl);
      evRow.appendChild(coinWrap.firstChild);
      evSubEl = document.createElement("div");
      evSubEl.className = "ft-ev-sub";
      evSubEl.hidden = true;
      rightCol.appendChild(flipLabelEl);
      rightCol.appendChild(evRow);
      rightCol.appendChild(evSubEl);

      band2aEl.appendChild(leftCol);
      band2aEl.appendChild(rightCol);
      cardEl.appendChild(band2aEl);

      // Band 2b
      band2bEl = document.createElement("div");
      band2bEl.className = "ft-band2b";
      band2bEl.hidden = true;
      cardEl.appendChild(band2bEl);

      // Band 3
      band3El = document.createElement("div");
      band3El.className = "ft-band3";
      band3ContentEl = document.createElement("div");
      band3El.appendChild(band3ContentEl);
      const progressTrack = document.createElement("div");
      progressTrack.className = "ft-progress-hairline";
      progressFillEl = document.createElement("div");
      progressFillEl.className = "ft-progress-fill";
      progressTrack.appendChild(progressFillEl);
      band3El.appendChild(progressTrack);
      cardEl.appendChild(band3El);

      // Previewing strip (shown when an alt is pinned)
      previewStripEl = document.createElement("div");
      previewStripEl.className = "ft-preview-strip";
      previewStripEl.hidden = true;
      cardEl.appendChild(previewStripEl);

      // Band 4
      band4El = document.createElement("div");
      band4El.className = "ft-band4";
      cardEl.appendChild(band4El);

      // Alternatives drawer (below Band 4)
      altDrawerEl = document.createElement("div");
      altDrawerEl.className = "ft-alt-drawer";
      altDrawerEl.hidden = true;
      cardEl.appendChild(altDrawerEl);

      // Compact live state + solver telemetry strip
      telemetryEl = document.createElement("div");
      telemetryEl.className = "ft-telemetry";
      telemetryEl.hidden = true;
      cardEl.appendChild(telemetryEl);

      // Settings popover (overlaid anchored to Gear)
      settingsPopoverEl = document.createElement("div");
      settingsPopoverEl.className = "ft-settings-popover";
      settingsPopoverEl.hidden = true;
      settingsPopoverEl.addEventListener("keydown", (ev) => {
        if (ev.key === "Escape") setSettingsOpen(false);
      });
      cardEl.appendChild(settingsPopoverEl);
    }

    function updateFoldUi(isFolded) {
      if (!cardEl || !foldBtn) return;
      cardEl.classList.toggle("ft-folded", isFolded);
      foldBtn.innerHTML = isFolded ? SVG_UNFOLD : SVG_FOLD;
      foldBtn.title = isFolded ? "Expand panel" : "Fold panel";
      foldBtn.setAttribute("aria-label", isFolded ? "Expand panel" : "Fold panel");
      if (isFolded) {
        setSettingsOpen(false);
      }
    }

    function renderSettingsPopover(vm) {
      const settings = vm.settings || {};
      const oppMode = settings.opponentTurns || "outlook";
      const boardOn = settings.boardHighlights !== false;
      const deepOn =
        typeof settings.deepSearch === "boolean"
          ? settings.deepSearch
          : typeof settings.deepSearchMs === "number"
          ? settings.deepSearchMs > 0
          : true;
      const recentLimit =
        typeof settings.recentGamesLimit === "number" ? settings.recentGamesLimit : 3;
      const seatsKey = Array.isArray(vm.seats) ? vm.seats.map((s) => s.seatIndex).join(",") : "";
      const nextKey = `${oppMode}|${boardOn}|${deepOn}|${recentLimit}|${Boolean(vm.isSpectating)}|${vm.followedSeat}|${seatsKey}`;
      if (settingsOpen && lastSettingsKey === nextKey && settingsPopoverEl.childElementCount > 0) {
        return;
      }
      lastSettingsKey = nextKey;

      settingsPopoverEl.innerHTML = "";

      function makeSegGroup(labelText, options, activeVal, onSelect) {
        const grp = document.createElement("div");
        grp.className = "ft-setting-group";
        const lbl = document.createElement("div");
        lbl.className = "ft-setting-label";
        lbl.textContent = labelText;
        const row = document.createElement("div");
        row.className = "ft-seg-row";
        for (const opt of options) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "ft-seg-btn" + (opt.value === activeVal ? " ft-active" : "");
          btn.textContent = opt.label;
          btn.addEventListener("click", (ev) => {
            ev.stopPropagation();
            if (typeof onSelect === "function") onSelect(opt.value);
          });
          row.appendChild(btn);
        }
        grp.appendChild(lbl);
        grp.appendChild(row);
        return grp;
      }

      settingsPopoverEl.appendChild(
        makeSegGroup(
          "Opponent turns",
          [
            { label: "Outlook", value: "outlook" },
            { label: "Best", value: "best" },
            { label: "Auto-fold", value: "autofold" },
          ],
          oppMode,
          (val) => {
            if (typeof cbs.onSettingChange === "function") {
              cbs.onSettingChange("opponentTurns", val);
            }
          }
        )
      );

      settingsPopoverEl.appendChild(
        makeSegGroup(
          "Board highlights",
          [
            { label: "On", value: true },
            { label: "Off", value: false },
          ],
          boardOn,
          (val) => {
            if (typeof cbs.onSettingChange === "function") {
              cbs.onSettingChange("boardHighlights", val);
            }
          }
        )
      );

      settingsPopoverEl.appendChild(
        makeSegGroup(
          "Deep search",
          [
            { label: "On", value: true },
            { label: "Off", value: false },
          ],
          deepOn,
          (val) => {
            if (typeof cbs.onSettingChange === "function") {
              cbs.onSettingChange("deepSearch", val);
            }
          }
        )
      );

      settingsPopoverEl.appendChild(
        makeSegGroup(
          "Saved games",
          [
            { label: "3", value: 3 },
            { label: "5", value: 5 },
            { label: "10", value: 10 },
          ],
          recentLimit,
          (val) => {
            if (typeof cbs.onSettingChange === "function") {
              cbs.onSettingChange("recentGamesLimit", val);
            }
          }
        )
      );

      // Follow seat selector ONLY when spectating
      if (vm.isSpectating && Array.isArray(vm.seats) && vm.seats.length > 0) {
        const grp = document.createElement("div");
        grp.className = "ft-setting-group";
        const lbl = document.createElement("div");
        lbl.className = "ft-setting-label";
        lbl.textContent = "Follow seat";
        const sel = document.createElement("select");
        sel.className = "ft-select";
        for (const seat of vm.seats) {
          const opt = document.createElement("option");
          opt.value = String(seat.seatIndex);
          opt.textContent = seat.name || `Seat ${seat.seatIndex + 1}`;
          if (seat.seatIndex === vm.followedSeat) opt.selected = true;
          sel.appendChild(opt);
        }
        sel.addEventListener("change", () => {
          const nextSeat = Number.parseInt(sel.value, 10);
          if (typeof cbs.onFollowSeat === "function") {
            cbs.onFollowSeat(nextSeat);
          } else if (typeof cbs.onSettingChange === "function") {
            cbs.onSettingChange("followedSeat", nextSeat);
          }
        });
        grp.appendChild(lbl);
        grp.appendChild(sel);
        settingsPopoverEl.appendChild(grp);
      }

      // Diagnostics: manual zero-overhead Copy / Save Debug JSON (no auto-logging, no synthetic click)
      if (typeof cbs.getDebugJson === "function") {
        const diagGrp = document.createElement("div");
        diagGrp.className = "ft-setting-group";
        const diagLbl = document.createElement("div");
        diagLbl.className = "ft-setting-label";
        diagLbl.textContent = "Diagnostics";

        let selectedTableId = "__current__";
        const recentGames =
          typeof cbs.getRecentGames === "function" ? cbs.getRecentGames() : [];
        let gameSelectEl = null;
        if (Array.isArray(recentGames) && recentGames.length > 0) {
          gameSelectEl = document.createElement("select");
          gameSelectEl.className = "ft-select";
          gameSelectEl.style.marginBottom = "6px";
          const curOpt = document.createElement("option");
          curOpt.value = "__current__";
          curOpt.textContent = "Current game";
          gameSelectEl.appendChild(curOpt);
          for (const g of recentGames) {
            if (!g || !g.tableId) continue;
            const opt = document.createElement("option");
            opt.value = g.tableId;
            opt.textContent = g.label || g.tableId;
            gameSelectEl.appendChild(opt);
          }
          gameSelectEl.addEventListener("click", (ev) => ev.stopPropagation());
          gameSelectEl.addEventListener("pointerdown", (ev) => ev.stopPropagation());
        }

        const diagRow = document.createElement("div");
        diagRow.className = "ft-diag-row";

        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "ft-diag-btn";
        copyBtn.textContent = "Copy Debug JSON";
        copyBtn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          const payload = cbs.getDebugJson(selectedTableId);
          if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
            navigator.clipboard
              .writeText(payload)
              .then(() => {
                copyBtn.textContent = "Copied ✓";
                setTimeout(() => {
                  copyBtn.textContent = "Copy Debug JSON";
                }, 1400);
              })
              .catch(() => {
                copyBtn.textContent = "Copy failed";
                setTimeout(() => {
                  copyBtn.textContent = "Copy Debug JSON";
                }, 1400);
              });
          }
        });

        let refreshDownloadHref = null;
        if (typeof cbs.onSaveDebugJson === "function") {
          const saveBtn = document.createElement("button");
          saveBtn.type = "button";
          saveBtn.className = "ft-diag-btn";
          saveBtn.textContent = "Save .json";
          saveBtn.addEventListener("click", (ev) => {
            ev.stopPropagation();
            saveBtn.textContent = "Saving…";
            Promise.resolve(cbs.onSaveDebugJson(selectedTableId))
              .then((res) => {
                saveBtn.textContent = res && res.ok ? "Saved ✓" : "Save failed";
                setTimeout(() => {
                  saveBtn.textContent = "Save .json";
                }, 1500);
              })
              .catch(() => {
                saveBtn.textContent = "Save failed";
                setTimeout(() => {
                  saveBtn.textContent = "Save .json";
                }, 1500);
              });
          });
          diagRow.appendChild(copyBtn);
          diagRow.appendChild(saveBtn);
        } else {
          const saveLink = document.createElement("a");
          saveLink.className = "ft-diag-link";
          saveLink.textContent = "Save .json";
          saveLink.download = "fliptoons-debug.json";
          saveLink.href = "#";
          let blobRefreshToken = 0;
          refreshDownloadHref = () => {
            const token = ++blobRefreshToken;
            try {
              const payload = cbs.getDebugJson(selectedTableId);
              const filename =
                typeof cbs.getDebugFilename === "function"
                  ? cbs.getDebugFilename(selectedTableId)
                  : `fliptoons-debug-${new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19)}.json`;
              saveLink.download = filename;

              const setLocalFallback = () => {
                if (token !== blobRefreshToken) return;
                const prevUrl = activeDebugBlobUrl;
                const blob = new Blob([payload], { type: "application/json;charset=utf-8" });
                activeDebugBlobUrl = URL.createObjectURL(blob);
                saveLink.href = activeDebugBlobUrl;
                if (prevUrl && prevUrl !== activeDebugBlobUrl) {
                  revokeBlobUrlSoon(prevUrl, 1500);
                }
              };

              if (typeof cbs.requestDebugBlobUrl === "function") {
                Promise.resolve(cbs.requestDebugBlobUrl(payload))
                  .then((pageBlobUrl) => {
                    if (token !== blobRefreshToken) return;
                    if (pageBlobUrl) {
                      saveLink.href = pageBlobUrl;
                    } else {
                      setLocalFallback();
                    }
                  })
                  .catch(() => setLocalFallback());
              } else {
                setLocalFallback();
              }
            } catch (_) {}
          };
          refreshDownloadHref();
          saveLink.addEventListener("pointerenter", refreshDownloadHref);
          saveLink.addEventListener("focus", refreshDownloadHref);
          saveLink.addEventListener("click", (ev) => {
            ev.stopPropagation();
          });
          diagRow.appendChild(copyBtn);
          diagRow.appendChild(saveLink);
        }
        if (gameSelectEl) {
          gameSelectEl.addEventListener("change", () => {
            selectedTableId = gameSelectEl.value || "__current__";
            if (refreshDownloadHref) refreshDownloadHref();
          });
        }
        diagGrp.appendChild(diagLbl);
        if (gameSelectEl) diagGrp.appendChild(gameSelectEl);
        diagGrp.appendChild(diagRow);
        settingsPopoverEl.appendChild(diagGrp);
      }
    }

    function renderOpponents(opponents) {
      if (!Array.isArray(opponents) || opponents.length === 0) {
        band2bEl.hidden = true;
        band2bEl.innerHTML = "";
        return;
      }
      band2bEl.hidden = false;
      band2bEl.classList.toggle("ft-grid-2col", opponents.length >= 3);
      band2bEl.innerHTML = "";

      for (const opp of opponents) {
        const row = document.createElement("div");
        row.className = "ft-opp-row";

        const dot = document.createElement("span");
        dot.className = "ft-seat-dot";
        dot.style.background = normalizeHexColor(opp.color);
        row.appendChild(dot);

        const nameEl = document.createElement("span");
        nameEl.className = "ft-opp-name";
        nameEl.textContent = opp.name || "Opponent";
        nameEl.title = opp.name || "Opponent";
        row.appendChild(nameEl);

        if (opp.criticsChoice) {
          const cc = document.createElement("span");
          cc.className = "ft-cc-tag";
          cc.textContent = "+3";
          cc.title = "Critic's Choice (+3 Fame)";
          row.appendChild(cc);
        }

        const pct = document.createElement("span");
        pct.className = "ft-opp-pct";
        pct.textContent = formatPercent(opp.winProb);
        row.appendChild(pct);

        band2bEl.appendChild(row);
      }
    }

    function createStepBadge(step) {
      const badge = document.createElement("span");
      badge.className = "ft-step-badge ";
      if (step.completed) {
        badge.className += "ft-sb-done";
        badge.textContent = "✓";
        return badge;
      }

      const num = step.stepNum || 1;
      const isPrimary = num === 1;
      const kind = step.kind || "hire";
      if (isActionBarKind(kind)) {
        badge.className += isPrimary ? "ft-sb-action-1" : "ft-sb-action-n";
        badge.textContent = String(num);
      } else if (isDismissKind(kind)) {
        badge.className += isPrimary ? "ft-sb-dismiss-1" : "ft-sb-dismiss-n";
        badge.textContent = String(num);
      } else {
        badge.className += isPrimary ? "ft-sb-hire-1" : "ft-sb-hire-n";
        badge.textContent = String(num);
      }
      return badge;
    }

    function renderBand3(vm) {
      const lifecycle = vm.lifecycle || "active";
      const settings = vm.settings || {};
      const oppMode = settings.opponentTurns || "outlook";

      // Hide Band 3 on opponent turns in outlook-only mode, or at game end
      if (
        (lifecycle === "opponent_turn" && oppMode === "outlook") ||
        lifecycle === "game_end"
      ) {
        band3El.hidden = true;
        return;
      }

      band3El.hidden = false;
      band3ContentEl.innerHTML = "";

      if (lifecycle === "cold_start") {
        const msg = document.createElement("div");
        msg.className = "ft-state-msg";
        msg.textContent = "Loading engine…";
        const track = document.createElement("div");
        track.className = "ft-cold-bar-track";
        const fill = document.createElement("div");
        fill.className = "ft-cold-bar-fill";
        track.appendChild(fill);
        msg.appendChild(track);
        band3ContentEl.appendChild(msg);
        progressFillEl.style.width = "0%";
        return;
      }

      if (lifecycle === "unsupported") {
        const box = document.createElement("div");
        box.className = "ft-unsupported-banner";
        const title = document.createElement("div");
        title.className = "ft-unsupported-title";
        title.textContent = "Unsupported game mode";
        const body = document.createElement("div");
        body.textContent =
          vm.unsupportedReason ||
          "Multiplayer (2P–4P+) only — Solo mode is not supported.";
        box.appendChild(title);
        box.appendChild(body);
        band3ContentEl.appendChild(box);
        progressFillEl.style.width = "0%";
        return;
      }

      if (lifecycle === "calculating") {
        const msg = document.createElement("div");
        msg.className = "ft-state-msg";
        msg.textContent = "Calculating…";
        band3ContentEl.appendChild(msg);
        const pct = typeof vm.searchProgress === "number" ? Math.max(8, Math.min(100, Math.round(vm.searchProgress * 100))) : 25;
        progressFillEl.style.width = `${pct}%`;
        return;
      }

      // Path B off-plan note
      if (vm.offPlanNote) {
        const note = document.createElement("div");
        note.className = "ft-offplan-row";
        const deltaStr =
          vm.offPlanNote.deltaText ||
          (typeof vm.offPlanNote.delta === "number" ? ` (${formatDelta(vm.offPlanNote.delta)})` : "");
        note.textContent = `✓ Played: ${vm.offPlanNote.label || ""}${deltaStr}`;
        band3ContentEl.appendChild(note);
      }

      const steps = Array.isArray(vm.steps) ? vm.steps : [];
      if (steps.length === 0) {
        const empty = document.createElement("div");
        empty.className = "ft-state-msg";
        empty.textContent = vm.emptyMessage || "Waiting for market turn…";
        band3ContentEl.appendChild(empty);
      } else {
        if (vm.isOpponentTurn) {
          const oppHdr = document.createElement("div");
          oppHdr.className = "ft-micro-label ft-opp-line-hdr";
          oppHdr.textContent = "LIKELY OPPONENT LINE";
          band3ContentEl.appendChild(oppHdr);
        }
        const list = document.createElement("div");
        list.className = "ft-step-list";

        for (let i = 0; i < steps.length; i++) {
          const step = steps[i];
          if (!step) continue;

          const row = document.createElement("div");
          row.className = "ft-step-row";
          if (step.completed) row.classList.add("ft-completed");
          else if ((step.stepNum || i + 1) === 1) row.classList.add("ft-step-primary");

          row.appendChild(createStepBadge({ ...step, stepNum: step.stepNum || i + 1 }));

          const body = document.createElement("div");
          body.className = "ft-step-body";

          const line = document.createElement("div");
          line.className = "ft-step-line";

          const main = document.createElement("span");
          main.className = "ft-step-main";
          main.textContent = step.label || "";
          main.title = step.label || "";
          line.appendChild(main);

          const right = document.createElement("span");
          right.className = "ft-step-right";

          if (!step.completed && (step.offscreen === "below" || step.offscreen === "above")) {
            const cue = document.createElement("span");
            cue.className = "ft-step-offscreen";
            cue.textContent = step.offscreen === "below" ? "↓ below" : "↑ above";
            right.appendChild(cue);
          }

          const costStr = formatCost(step);
          if (costStr !== "") {
            const costEl = document.createElement("span");
            costEl.className = "ft-step-cost";
            costEl.textContent = costStr;
            right.appendChild(costEl);
          }

          line.appendChild(right);
          body.appendChild(line);

          if (step.subline) {
            const sub = document.createElement("div");
            sub.className = "ft-step-subline";
            sub.textContent = step.subline;
            body.appendChild(sub);
          }

          row.appendChild(body);
          list.appendChild(row);

          if (Array.isArray(step.substeps) && step.substeps.length > 0) {
            for (const subItem of step.substeps) {
              const subRow = document.createElement("div");
              subRow.className = "ft-substep";
              const arrow = document.createElement("span");
              arrow.className = "ft-substep-arrow";
              arrow.textContent = "↳";
              const txt = document.createElement("span");
              txt.textContent = typeof subItem === "string" ? subItem : subItem.label || "";
              subRow.appendChild(arrow);
              subRow.appendChild(txt);
              list.appendChild(subRow);
            }
          }
        }

        band3ContentEl.appendChild(list);

        if (vm.truncatedAtReveal) {
          const reass = document.createElement("div");
          reass.className = "ft-reassess";
          reass.textContent = "then reassess after reveal";
          band3ContentEl.appendChild(reass);
        }
      }

      const progress =
        typeof vm.searchProgress === "number" && vm.searchProgress > 0 && vm.searchProgress < 1
          ? Math.round(vm.searchProgress * 100)
          : vm.deepState === "searching"
          ? 12
          : 0;
      progressFillEl.style.width = `${progress}%`;
      if (progressFillEl.parentElement) {
        progressFillEl.parentElement.classList.toggle("ft-active", progress > 0);
      }
    }

    function renderAltDrawer(alts, pinnedAltIndex) {
      altDrawerEl.innerHTML = "";
      if (!drawerOpen || !Array.isArray(alts) || alts.length === 0) {
        altDrawerEl.hidden = true;
        return;
      }
      altDrawerEl.hidden = false;

      for (let i = 0; i < alts.length; i++) {
        const alt = alts[i];
        const rank = alt.rank || i + 2;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "ft-alt-row" + (pinnedAltIndex === rank ? " ft-alt-pinned" : "");

        const sum = document.createElement("span");
        sum.className = "ft-alt-summary";
        const rankEl = document.createElement("span");
        rankEl.className = "ft-alt-rank";
        rankEl.textContent = `#${rank}`;
        sum.appendChild(rankEl);
        sum.appendChild(document.createTextNode(alt.summary || ""));
        sum.title = alt.summary || "";

        const delta = document.createElement("span");
        delta.className = "ft-alt-delta";
        delta.textContent =
          alt.deltaText != null ? alt.deltaText : formatDelta(alt.delta);

        btn.appendChild(sum);
        if (typeof alt.flipEv === "number" && Number.isFinite(alt.flipEv)) {
          const evSpan = document.createElement("span");
          evSpan.className = "ft-alt-ev";
          evSpan.textContent = `~${alt.flipEv.toFixed(1)}`;
          btn.appendChild(evSpan);
        }
        btn.appendChild(delta);

        btn.addEventListener("mouseenter", () => {
          clearHoverTimer();
          hoverTimer = setTimeout(() => {
            hoverTimer = null;
            if (typeof cbs.onHoverAlt === "function") cbs.onHoverAlt(rank);
          }, HOVER_INTENT_MS);
        });
        btn.addEventListener("mouseleave", () => {
          clearHoverTimer();
          if (typeof cbs.onHoverAlt === "function") cbs.onHoverAlt(null);
        });
        btn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          clearHoverTimer();
          const nextPin = pinnedAltIndex === rank ? null : rank;
          if (typeof cbs.onPinAlt === "function") cbs.onPinAlt(nextPin);
        });

        altDrawerEl.appendChild(btn);
      }
    }

    function renderBand4(vm) {
      const lifecycle = vm.lifecycle || "active";
      const settings = vm.settings || {};
      const oppMode = settings.opponentTurns || "outlook";
      const boardOn = settings.boardHighlights !== false;

      // Previewing strip
      if (vm.pinnedAltIndex != null) {
        previewStripEl.hidden = false;
        previewStripEl.innerHTML = "";
        const lbl = document.createElement("span");
        lbl.textContent = `Previewing #${vm.pinnedAltIndex}`;
        const backBtn = document.createElement("button");
        backBtn.type = "button";
        backBtn.className = "ft-preview-back";
        backBtn.textContent = "Back to #1";
        backBtn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          if (typeof cbs.onPinAlt === "function") cbs.onPinAlt(null);
        });
        previewStripEl.appendChild(lbl);
        previewStripEl.appendChild(backBtn);
      } else {
        previewStripEl.hidden = true;
      }

      if (
        lifecycle === "cold_start" ||
        lifecycle === "unsupported" ||
        lifecycle === "game_end" ||
        (lifecycle === "opponent_turn" && oppMode === "outlook")
      ) {
        band4El.hidden = true;
        altDrawerEl.hidden = true;
        return;
      }

      band4El.hidden = false;
      band4El.innerHTML = "";
      band4El.classList.remove("ft-planb-two-line");

      const incomingAlts = Array.isArray(vm.alternatives) ? vm.alternatives : [];
      const turnKey = vm.turnKey != null ? String(vm.turnKey) : null;

      // v3-A: Preserve open drawer list if turnKey hasn't changed while async Plan B arrives
      const turnChanged = turnKey !== drawerSnapshotKey;
      if (turnChanged) {
        drawerOpen = false;
        drawerSnapshotKey = turnKey;
        drawerSnapshotAlts = incomingAlts;
      } else if (!drawerOpen) {
        drawerSnapshotAlts = incomingAlts;
      }

      // Async Plan B >= 2.0 pp in-place swap
      if (vm.planB) {
        const twoLine = !boardOn && Boolean(vm.planB.headline);
        if (twoLine) band4El.classList.add("ft-planb-two-line");

        const topRow = document.createElement("div");
        topRow.className = "ft-planb-top";

        const stamp = document.createElement("span");
        stamp.className = "ft-planb-stamp";
        const isDismiss = isDismissKind(vm.planB.kind);
        const deltaStr =
          vm.planB.deltaText ||
          (typeof vm.planB.delta === "number" ? formatDelta(vm.planB.delta) : "");
        stamp.textContent =
          vm.planB.badgeText ||
          `OR 1${deltaStr ? " (" + deltaStr + ")" : ""}`;

        const controls = document.createElement("div");
        controls.className = "ft-planb-controls";

        const switchBtn = document.createElement("button");
        switchBtn.type = "button";
        switchBtn.className = "ft-planb-switch";
        switchBtn.textContent = "Switch";
        switchBtn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          drawerOpen = false;
          if (typeof cbs.onAcceptPlanB === "function") cbs.onAcceptPlanB();
        });

        const dismissBtn = document.createElement("button");
        dismissBtn.type = "button";
        dismissBtn.className = "ft-planb-dismiss";
        dismissBtn.title = "Dismiss suggestion";
        dismissBtn.setAttribute("aria-label", "Dismiss suggestion");
        dismissBtn.textContent = "×";
        dismissBtn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          if (typeof cbs.onDismissPlanB === "function") cbs.onDismissPlanB();
        });

        controls.appendChild(switchBtn);
        controls.appendChild(dismissBtn);
        topRow.appendChild(stamp);
        topRow.appendChild(controls);
        band4El.appendChild(topRow);

        if (twoLine) {
          const hl = document.createElement("div");
          hl.className = "ft-planb-headline";
          hl.textContent = vm.planB.headline;
          hl.title = vm.planB.headline;
          band4El.appendChild(hl);
        }

        // v3-A: Keep open drawer intact underneath Band 4 if it was already open
        renderAltDrawer(drawerSnapshotAlts, vm.pinnedAltIndex);
        return;
      }

      // Default Band 4: Alternatives footer
      const alts = drawerOpen ? drawerSnapshotAlts : incomingAlts;
      const toggle = document.createElement("button");
      toggle.type = "button";
      toggle.className = "ft-alt-toggle";
      toggle.disabled = alts.length === 0;

      const leftText = document.createElement("span");
      leftText.textContent =
        alts.length === 0
          ? "No alternatives"
          : alts.length === 1
          ? "1 alternative"
          : `${alts.length} alternatives`;

      const rightWrap = document.createElement("span");
      rightWrap.className = "ft-alt-toggle-right";

      if (alts.length > 0) {
        const bestAlt = alts[0];
        const deltaSpan = document.createElement("span");
        deltaSpan.textContent =
          bestAlt.deltaText != null ? bestAlt.deltaText : formatDelta(bestAlt.delta);
        const chev = document.createElement("span");
        chev.textContent = drawerOpen ? "▴" : "▾";
        rightWrap.appendChild(deltaSpan);
        rightWrap.appendChild(chev);
      }

      toggle.appendChild(leftText);
      toggle.appendChild(rightWrap);
      toggle.addEventListener("click", (ev) => {
        ev.stopPropagation();
        if (alts.length === 0) return;
        drawerOpen = !drawerOpen;
        if (drawerOpen) {
          drawerSnapshotKey = turnKey;
          drawerSnapshotAlts = incomingAlts;
        }
        renderBand4(vm);
      });

      band4El.appendChild(toggle);
      renderAltDrawer(alts, vm.pinnedAltIndex);
    }

    function mount() {
      if (host && host.isConnected) {
        applyPlacement();
        return;
      }
      const existing = document.getElementById(HOST_ID);
      if (existing) existing.remove();

      buildDom();
      applyPlacement();
      updateFoldUi(posState.folded || fallbackFoldedStrip);

      window.addEventListener("resize", onWindowResize, { passive: true });
      document.addEventListener("pointerdown", onDocumentPointerDown, true);
    }

    function render(viewModel) {
      const vm = viewModel || {};
      lastViewModel = vm;
      if (!host || !host.isConnected) {
        mount();
      } else {
        applyPlacement();
      }

      const settings = vm.settings || {};
      const lifecycle = vm.lifecycle || "active";
      const autoFolded =
        lifecycle === "opponent_turn" && settings.opponentTurns === "autofold";
      const fallbackDefaultFolded = fallbackFoldedStrip && !userToggledFallbackFold;
      const effectiveFolded = posState.folded || fallbackDefaultFolded || autoFolded;
      updateFoldUi(effectiveFolded);

      // Band 1 status dot & text
      const winStr = formatPercent(vm.heroWinProb);
      const baseTurnText = vm.statusText || "FLIPTOONS";
      statusTextEl.textContent = effectiveFolded
        ? `${baseTurnText}${winStr !== "--" ? " · " + winStr : ""}`
        : baseTurnText;

      statusDotEl.className = "ft-dot ";
      if (lifecycle === "unsupported") {
        statusDotEl.className += "ft-dot-warn";
      } else if (vm.isEndgame || vm.isFinalFlip || vm.statusKind === "final") {
        statusDotEl.className += "ft-dot-final";
      } else if (lifecycle === "active" || vm.statusKind === "hero") {
        statusDotEl.className += "ft-dot-hero";
      } else {
        statusDotEl.className += "ft-dot-opp";
      }

      if (effectiveFolded) {
        return;
      }

      // Band 2a Scoreboard
      const showScoreboard = lifecycle !== "unsupported" && lifecycle !== "cold_start";
      band2aEl.hidden = !showScoreboard;
      if (showScoreboard) {
        winValEl.textContent = winStr;
        if (vm.deepState === "searching" && lifecycle !== "waiting" && lifecycle !== "game_end") {
          settledEl.hidden = false;
          settledEl.className = "ft-settled-check ft-searching";
          const sec =
            typeof vm.searchElapsedMs === "number" && vm.searchElapsedMs >= 1000
              ? ` ${Math.floor(vm.searchElapsedMs / 1000)}s`
              : "";
          settledEl.textContent = `DEEPENING${sec}…`;
        } else if (vm.settled) {
          settledEl.hidden = false;
          settledEl.className = "ft-settled-check";
          const deepOnSetting =
            vm.settings && typeof vm.settings.deepSearch === "boolean"
              ? vm.settings.deepSearch
              : true;
          settledEl.textContent =
            vm.searchMode === "final_market_exact_pmf"
              ? "✓ EXACT"
              : vm.clockGuardActive
              ? "CLOCK <10s"
              : !deepOnSetting
              ? "NN"
              : "✓ DONE";
        } else {
          settledEl.hidden = true;
        }

        const isEndgame = Boolean(vm.isEndgame || vm.isFinalFlip);
        flipLabelEl.textContent = vm.isOpponentTurn
          ? isEndgame
            ? "OPP FINAL FLIP"
            : "OPP NEXT FLIP"
          : isEndgame
          ? "FINAL FLIP"
          : "NEXT FLIP";
        evValEl.textContent = "";
        if (typeof vm.flipEv === "number" && Number.isFinite(vm.flipEv)) {
          evValEl.appendChild(document.createTextNode(`~${vm.flipEv.toFixed(1)}`));
          if (
            typeof vm.flipEvDelta === "number" &&
            Number.isFinite(vm.flipEvDelta) &&
            Math.abs(vm.flipEvDelta) >= 0.2
          ) {
            const dSpan = document.createElement("span");
            dSpan.className =
              "ft-ev-delta " + (vm.flipEvDelta > 0 ? "ft-ev-delta-pos" : "ft-ev-delta-neg");
            dSpan.textContent = ` (${vm.flipEvDelta > 0 ? "+" : ""}${vm.flipEvDelta.toFixed(1)})`;
            evValEl.appendChild(dSpan);
          }
        } else {
          evValEl.textContent = "--";
        }

        evSubEl.classList.remove("ft-bold");
        if (isEndgame && vm.heroHasCriticsChoice) {
          evSubEl.hidden = false;
          evSubEl.textContent = "incl. +3 bonus";
        } else if (typeof vm.hit30Prob === "number" && Number.isFinite(vm.hit30Prob)) {
          const pct30 = vm.hit30Prob <= 1 ? vm.hit30Prob * 100 : vm.hit30Prob;
          if (pct30 < 1) {
            evSubEl.hidden = true;
          } else {
            evSubEl.hidden = false;
            evSubEl.textContent = `${Math.round(pct30)}% hit 30+`;
            if (pct30 >= 50) evSubEl.classList.add("ft-bold");
          }
        } else {
          evSubEl.hidden = true;
        }
      }

      // Band 2b Opponents
      if (showScoreboard) {
        renderOpponents(vm.opponents);
      } else {
        band2bEl.hidden = true;
      }

      // Band 3 Move Sequence
      renderBand3(vm);

      // Band 4 Alternatives Footer / Plan B Swap
      renderBand4(vm);

      // Compact live state + solver telemetry strip
      if (telemetryEl) {
        const showTelemetry = showScoreboard && Boolean(vm.telemetryText);
        telemetryEl.hidden = !showTelemetry;
        if (showTelemetry) {
          telemetryEl.textContent = vm.telemetryText;
          telemetryEl.title = vm.telemetryText;
        }
      }

      // Settings Popover
      renderSettingsPopover(vm);
    }

    function destroy() {
      clearHoverTimer();
      if (activeDebugBlobUrl) {
        revokeBlobUrlSoon(activeDebugBlobUrl, 0);
        activeDebugBlobUrl = null;
      }
      window.removeEventListener("resize", onWindowResize);
      document.removeEventListener("pointerdown", onDocumentPointerDown, true);
      if (host && host.isConnected) {
        host.remove();
      }
      host = null;
      shadow = null;
      cardEl = null;
      lastViewModel = null;
    }

    return {
      mount,
      render,
      destroy,
    };
  }

  const panelApi = {
    createAdvisorPanel,
  };
  if (typeof globalThis !== "undefined") globalThis.FlipToonsAdvisorPanel = panelApi;
  if (typeof window !== "undefined") window.FlipToonsAdvisorPanel = panelApi;
})();
