(function () {
  "use strict";

  const isFirefox = typeof browser !== "undefined" && Boolean(browser.runtime);
  const api = isFirefox
    ? browser
    : typeof chrome !== "undefined" && chrome.runtime
    ? chrome
    : null;

  if (!api || !api.runtime || !api.runtime.onMessage) return;

  api.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg || msg.type !== "download_debug_json") return false;

    const downloads = api.downloads;
    if (!downloads || typeof downloads.download !== "function") {
      sendResponse({ ok: false, error: "downloads API unavailable" });
      return false;
    }

    const filename =
      typeof msg.filename === "string" && msg.filename.trim()
        ? msg.filename.trim().replace(/[^a-zA-Z0-9._-]/g, "_")
        : "fliptoons-debug.json";
    const payload = typeof msg.payload === "string" ? msg.payload : "{}";

    let url = null;
    let revokeLater = false;
    try {
      if (
        typeof Blob !== "undefined" &&
        typeof URL !== "undefined" &&
        typeof URL.createObjectURL === "function"
      ) {
        const blob = new Blob([payload], { type: "application/json;charset=utf-8" });
        url = URL.createObjectURL(blob);
        revokeLater = true;
      } else {
        url = "data:application/json;charset=utf-8," + encodeURIComponent(payload);
      }
    } catch (_) {
      url = "data:application/json;charset=utf-8," + encodeURIComponent(payload);
    }

    const cleanup = () => {
      if (revokeLater && url) {
        setTimeout(() => {
          try {
            URL.revokeObjectURL(url);
          } catch (_) {}
        }, 60000);
      }
    };

    if (isFirefox) {
      return downloads
        .download({ url, filename, saveAs: true })
        .then((downloadId) => {
          cleanup();
          return { ok: true, downloadId: downloadId || null };
        })
        .catch((err) => {
          cleanup();
          return {
            ok: false,
            error: err && err.message ? err.message : "Download cancelled",
          };
        });
    }

    try {
      downloads.download({ url, filename, saveAs: true }, (downloadId) => {
        cleanup();
        const lastErr = api.runtime && api.runtime.lastError;
        if (lastErr) {
          sendResponse({ ok: false, error: lastErr.message || "Download failed" });
        } else {
          sendResponse({ ok: Boolean(downloadId), downloadId: downloadId || null });
        }
      });
    } catch (err) {
      cleanup();
      sendResponse({
        ok: false,
        error: err && err.message ? err.message : "Download failed",
      });
      return false;
    }

    return true;
  });
})();
