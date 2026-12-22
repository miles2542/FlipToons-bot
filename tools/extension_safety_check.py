#!/usr/bin/env python3
"""Static Fair Play & bundle safety audit for extension/."""

import json
import os
import re
import sys
from pathlib import Path

MAX_BUNDLE_BYTES = 12 * 1024 * 1024  # 12 MB (accommodates FTN4 Large 5.30 MB weights + SIMD128 WASM)

TEXT_EXTS = {".js", ".mjs", ".cjs", ".ts", ".json", ".html", ".css"}

FORBIDDEN_PATTERNS = [
    ("BGA action caller (bgaPerformAction)", re.compile(r"\bbgaPerformAction\b")),
    ("BGA actions API (performAction)", re.compile(r"\.\s*performAction\s*\(")),
    ("BGA legacy AJAX caller (ajaxcall)", re.compile(r"\bajaxcall\b")),
    ("Dojo XHR caller (dojo.xhr*)", re.compile(r"\bdojo\s*\.\s*xhr\w*\b")),
    ("BGA action endpoint (actPerformAction)", re.compile(r"\bactPerformAction\b")),
    ("BGA action endpoint (actConfirmActions)", re.compile(r"\bactConfirmActions\b")),
    ("BGA action endpoint (actUndoLast)", re.compile(r"\bactUndoLast\b")),
    ("BGA action endpoint (actRestartTurn)", re.compile(r"\bactRestartTurn\b")),
    ("BGA action endpoint (actPass)", re.compile(r"\bactPass\b")),
    ("XMLHttpRequest usage", re.compile(r"\bXMLHttpRequest\b")),
    ("WebSocket usage", re.compile(r"\bWebSocket\b")),
    ("navigator.sendBeacon usage", re.compile(r"\bsendBeacon\s*\(")),
    ("HTTP POST/PUT/DELETE method", re.compile(r"""method\s*:\s*["'`](POST|PUT|DELETE|PATCH)["'`]""", re.IGNORECASE)),
    ("External or relative HTTP fetch", re.compile(r"""\bfetch\s*\(\s*["'`](https?://|/)""", re.IGNORECASE)),
    ("Synthetic .click() call", re.compile(r"\.\s*click\s*\(")),
    ("Synthetic form .submit()/.requestSubmit() call", re.compile(r"\.\s*(requestSubmit|submit)\s*\(")),
    ("Synthetic dispatchEvent() call", re.compile(r"\bdispatchEvent\s*\(")),
    ("SharedArrayBuffer usage (forbidden without COOP/COEP)", re.compile(r"\bSharedArrayBuffer\b")),
]

# Dynamic fetch(...) is forbidden everywhere except extension-local WASM loading in worker.js / wasm glue.
DYNAMIC_FETCH_RX = re.compile(r"\bfetch\s*\(")
ALLOWED_LOCAL_FETCH_RELS = {Path("worker.js"), Path("wasm/fliptoons_wasm.js")}


def strip_js_comments_source(text: str) -> str:
    # Lexes JS string/template literals so // or /* inside strings cannot mask trailing code.
    out = []
    i = 0
    n = len(text)
    in_str = None
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_str is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ("'", '"', "`"):
            in_str = ch
            out.append(ch)
            i += 1
        elif ch == "/" and nxt == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def audit_extension(ext_dir: Path, check_manifest_and_budget: bool = True) -> int:
    if not ext_dir.is_dir():
        print(f"FAIL: extension directory not found: {ext_dir}", file=sys.stderr)
        return 1

    violations = []
    scanned_files = 0
    total_bytes = 0
    size_by_ext = {}

    for root, _dirs, files in os.walk(ext_dir):
        for fname in sorted(files):
            fpath = Path(root) / fname
            rel = fpath.relative_to(ext_dir)
            fsize = fpath.stat().st_size
            total_bytes += fsize
            ext = fpath.suffix.lower() or "<none>"
            size_by_ext[ext] = size_by_ext.get(ext, 0) + fsize

            if ext not in TEXT_EXTS:
                continue
            scanned_files += 1
            try:
                text = fpath.read_text(encoding="utf-8")
            except Exception as exc:
                violations.append(f"{rel}: failed to read UTF-8 ({exc})")
                continue

            cleaned_text = strip_js_comments_source(text) if ext in {".js", ".mjs", ".cjs", ".ts"} else text
            raw_lines = text.splitlines()
            for lineno, line in enumerate(cleaned_text.splitlines(), start=1):
                raw_line = raw_lines[lineno - 1] if lineno - 1 < len(raw_lines) else line
                for label, rx in FORBIDDEN_PATTERNS:
                    if rx.search(line):
                        violations.append(f"{rel}:{lineno}: {label} -> {raw_line.strip()}")
                if rel not in ALLOWED_LOCAL_FETCH_RELS and DYNAMIC_FETCH_RX.search(line):
                    violations.append(f"{rel}:{lineno}: Disallowed fetch() outside WASM loader -> {raw_line.strip()}")

    if scanned_files == 0:
        print(f"FAIL: no source files scanned under {ext_dir}", file=sys.stderr)
        return 1

    if check_manifest_and_budget:
        manifest_path = ext_dir / "manifest.json"
        if not manifest_path.is_file():
            violations.append("manifest.json: missing")
        else:
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest.get("manifest_version") != 3:
                    violations.append(f"manifest.json: expected manifest_version 3, got {manifest.get('manifest_version')}")
                gecko = manifest.get("browser_specific_settings", {}).get("gecko", {})
                if not gecko.get("id"):
                    violations.append("manifest.json: missing browser_specific_settings.gecko.id for Firefox compatibility")
            except Exception as exc:
                violations.append(f"manifest.json: invalid JSON ({exc})")

        if total_bytes >= MAX_BUNDLE_BYTES:
            violations.append(
                f"bundle size {total_bytes} bytes ({total_bytes / (1024 * 1024):.2f} MB) exceeds {MAX_BUNDLE_BYTES / (1024 * 1024):.2f} MB budget"
            )

    if violations:
        print(f"FAIR PLAY SAFETY AUDIT FAILED ({len(violations)} violation(s)):", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    breakdown = ", ".join(f"{k}={v:,}B" for k, v in sorted(size_by_ext.items()))
    print(
        f"FAIR PLAY SAFETY AUDIT PASS: scanned={scanned_files} files, "
        f"total={total_bytes:,} bytes ({total_bytes / (1024 * 1024):.3f} MB < {MAX_BUNDLE_BYTES / (1024 * 1024):.3f} MB), "
        f"breakdown=[{breakdown}]"
    )
    return 0


def main() -> int:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("extension")
    check_full = len(sys.argv) <= 1 or (target / "manifest.json").is_file()
    return audit_extension(target, check_manifest_and_budget=check_full)


if __name__ == "__main__":
    raise SystemExit(main())
