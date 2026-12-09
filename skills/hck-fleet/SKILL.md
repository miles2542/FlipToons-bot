---
name: hck-fleet
description: Multi-machine quota routing, model tiering, and remote sync across WeeCee, LAPTOP-5TVVS5N3, and Gemini Web. Use when user says check fleet, when delegating research/audits/reviews/implementation, choosing models and environments, or syncing remote context.
---

Route work across available environments to maximize free/expiring quotas on read-only tasks, protect Miles's WeeCee quota, keep orchestrator context clean, and gate scarce Codex usage behind explicit approval. Miles's explicit in-thread override takes precedence over these defaults.

Every task has a **Neon** model at the top of its chain. Load `hck-orchestrate` for the Level 1 / Level 2 workflow, pure-orchestrator boundary, adaptive adversarial review, and completion feedback loop; keep worker prompts self-contained so workers below Level 2 don't need to load either skill.

## Environments & routing tiers

All project files, code edits, builds, tests, and git/PR operations live on **WeeCee**. Remote environments (`LAPTOP-5TVVS5N3` and Gemini Web) are strictly **read-only / no code edits** (no heavy builds or tests).

**Zero user-facing footprint on `LAPTOP-5TVVS5N3`:** Activity on the friend's laptop must be completely silent and invisible to the regular user — no sound, no GUI windows, no browser/toast popups, no UAC prompts, and no noticeable CPU/RAM drag. If a task strictly requires a GUI acceptance or user-visible action on `LAPTOP-5TVVS5N3` that cannot be done on WeeCee instead, stop and ask Miles for explicit permission first (last resort only).

Walk tiers in order for read-only work (research, exploration, audits, reviews, second opinions). Tier 1 and Tier 2 are **complementary, not mutually exclusive** — a review or research round can (and often should) run both in parallel for different perspectives.

| Tier | Environment & Provider | Models | Quota Posture | Dispatch | Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | `LAPTOP-5TVVS5N3`, Antigravity (T3 Code) | `Hydrogen high` (default), `Hydrogen medium` | Free / expiring soon; maximize | Direct T3 `delegate_task` / `t3_thread_launch` (`environmentId`) | Default first offload for read-only research, exploration, audits, first-pass reviews; **can spawn subagents** |
| **2** | Gemini Web (Gemini Tasks, Linux container) | `Neon` (~0.30 effort, ~low) | Practically unlimited; human-proxied | Draft self-contained prompt for Miles to paste and return | Read-only second perspective, chunky reviews, judgment-heavy analysis; **single-thread only** (no subagents) |
| **3** | WeeCee (local), Miles's Antigravity | `Hydrogen medium`, `Neon medium`, `Neon high` | Conserve; spend judiciously | Local orchestration & execution | All orchestration, code edits, builds, tests, git/PR ops, and scoped local work |
| **4** | WeeCee (local), Codex (OpenAI) | `Sol 6.1 medium`/`high`, `Astra 6.2 medium` | Very scarce; **explicit approval required** | Local T3 `delegate_task` / `t3_thread_launch` *only after* Miles approves | Cross-family fresh-eyes review, deep debugging in unfamiliar code, and scoped local verification or fixes |

**Fallback when `LAPTOP-5TVVS5N3` is offline:** Check `t3_environment_links` before delegating to Tier 1. If `unreachable`, fall through without blocking: route chunky read-only work to Tier 2 (Gemini Web) or quick local investigation to Tier 3 (`Hydrogen medium`), and note briefly that `LAPTOP-5TVVS5N3` was offline.

## Model calibration

**Push past the lazy default (all models, especially Neon low / Gemini Web):** Models coast on casual prompts and can look 1–2 generations worse than their ceiling. Don't send soft "take a look" briefs. Explicitly demand that workers think hard before acting, choose the best approach up front instead of settling for the first idea, verify claims against real code, and self-critique before reporting back. For Neon (including Level 2 and Gemini Web's ~0.30 effort), push it to trust its own judgment and be rigorous — that demand is what lifts low-effort Neon close to `Neon medium`. Counterweight: channel that rigor into depth, accuracy, and craft, not scope creep or extra boilerplate.

### Tier 1 (`LAPTOP-5TVVS5N3`, Antigravity)

- **`Hydrogen high` (default):** Use for almost all Tier 1 read-only work; drop to **`Hydrogen medium`** only when the task is genuinely trivial.
- Runs inside T3 Code, so a Tier 1 worker can spawn its own subagents when broad exploration or multi-angle audits need fan-out.

### Tier 2 (Gemini Web)

- **`Neon` (~0.30 effort, roughly low):** Same base family as Hydrogen, but RL post-trained stronger on behavior, intent understanding, work style/decisions, and AI/ML (including RSI-adjacent work). Treat it as a slightly sharper (compared to Hydrogen medium, not high), distinct perspective alongside Tier 1 `Hydrogen high`, not a fallback-only substitute.
- **Single-thread constraint:** Cannot spawn subagents. Keep prompts tightly scoped and self-contained, and explicitly demand thoroughness/rigor so it punches up toward `Neon medium`.

### Tier 3 (WeeCee, local Antigravity)

Choose between `Hydrogen medium` and `Neon medium` by **marginal gain vs. quota cost**: whenever `Hydrogen medium` achieves ~95–99% of `Neon medium` (<=1–5% difference), use `Hydrogen medium`.

- **`Hydrogen medium`:** Default executor where little decision-making is needed and the orchestrator only needs the synthesized end state: builds, housekeeping, iterative trial-and-error, research/audits, seeded probes (orchestrator gives guidance and minimal pass criteria; worker runs, adapts trivially, and reports findings), and **very well-scoped implementation with a clear execution plan and minimal agency/decision-making required** (with post-implementation review catching minor gaps).
- **`Neon medium`:** Default whenever genuine judgment, decision-making, or agency is involved: straightforward ticket orchestration, focused reviews, and non-trivial scoped implementation where design calls arise mid-flight. Neon also writes human-facing (and important agent-facing) copy noticeably better than Hydrogen, so a Neon orchestrator can directly author and open a PR itself once everything is verified and ready rather than delegating PR writing to Hydrogen. Needs clear scope and leads; not thorough across broad, open-ended multi-file tasks on its own.
- **`Neon high`:** **Complex ticket orchestration, thorough multi-file reviews, and architectural consultation only.** Do not escalate to `Neon high` for scoped implementation once investigation and planning are done.

### Tier 4 (WeeCee, local Codex — approval-gated)

Never invoke any Codex/GPT model automatically. When a hard bug, risky change, or subtle design genuinely benefits from cross-family fresh eyes, send the 3-line approval request below to Miles and wait.

- **Scope:** Default to Antigravity for routine implementation and reserve scarce Codex quota for cross-family reviews, deep debugging, and adversarial/visual checks; when explicitly scoped and approved, Codex can also run local probes/tests or edit code directly.
- **`Sol 6.1 medium` (default):** Escalate to `high` when genuinely hard.
- **`Astra 6.2 medium`:** Very rare deep-dive specialist for unfamiliar code or stubborn bugs. Set strict done conditions and reject half-baked passes or spec/test bloat. Very capable model (ceiling-wise), but hard to truly utilize.
- **Codex quirk & Neon counterweight:** Treat GPT/Codex models like Rottweilers — great at sniffing out cross-family blind spots Gemini misses, terrible at signal-to-noise (pedantic, nitpicky, fixated on low-impact edge cases, reluctant to let go). Prompt them to play to their strength without dumping cognitive load on the orchestrator: bound the scope, require every finding to answer *"how would a real user hit this?"*, and rank by practical impact. On the flip side, Neon can get overly agreeable under Codex pressure — treat Codex output as raw leads, never orders, and cut extra tests, defensive boilerplate, or abstractions that don't pay for themselves.

## Remote context & prompt templates

### Project syncing & freshness (Tier 1 & Tier 2)

Remote environments use different transport paths because of their network constraints:

- **`LAPTOP-5TVVS5N3` (Tier 1 — one-way Syncthing):** Configured **once** at the start of each ongoing project (Send-Only on WeeCee, Receive-Only on `LAPTOP-5TVVS5N3`, `fsWatcherDelayS: 1`) so later sessions just do a quick freshness check instead of reconfiguring per task. Keep project-specific remote paths in each repo's `AGENTS.md` (not in global skills) and pass them from there so remote workers don't waste turns hunting; fall back to remote discovery only when not documented. Active skills and global `AGENTS.md` are synced on-demand, so you can instruct remote workers to load relevant skills when needed.
  - **WeeCee:** Confirm Syncthing completion (`needBytes == 0` via `/rest/db/completion` on `127.0.0.1:8384`) if edits were just made, compute SHA-256 of 1–3 key modified files, and pass the repo/worktree name, `git diff`/`git status` (or changed-file list), and expected hashes. Synced worktree `.git` pointers reference WeeCee's absolute `gitdir:` and fail if `git` runs remotely.
  - **Recipient Step 0:** Hash target files locally (`Get-FileHash`) before reading. On mismatch, recheck at most twice (30s, then 60s — no tight polling); if still mismatched after 60s, stop and report `SYNC_STALE`.
  - **Not synced yet:** For a new ongoing project, flag Miles to add one-way Syncthing once; for a one-off task, pass the diff/context inline.
- **Gemini Web (Tier 2 — Git over HTTPS):** Container egress is HTTPS-only (blocks Syncthing and `trycloudflare.com`), so repos live under `/home/spark/repos/<project>` and pull from GitHub via `/home/spark/bin/git-sync` (`/home/spark/bin/rg` and `/home/spark/bin/fd` are also installed there since `$PATH`/dotfiles reset on boot).
  - **Freshness check:** Pass the repo name, target `<remote>/<branch>` (e.g. `origin/main` or `fork/<branch>`), and exact expected commit SHA (`git rev-parse HEAD`). Include any uncommitted local edits as an inline `git diff` (or push a WIP branch to `fork`). For private repos, rely on a read-only fine-grained PAT in `/home/spark/.git-credentials` or pass files for Miles to upload.
- **Ad-hoc file transfer without prompt bloat:** Never dump large files or base64 blobs into delegation prompts. For WeeCee → `LAPTOP-5TVVS5N3`, use a dedicated Syncthing transfer folder (e.g. `t3-transfer`) and pass the file path; for Gemini Web, use Git over HTTPS, a private GitHub Gist, or list exact WeeCee paths for Miles to upload.

### Tier 2 proxy prompt (for Miles to paste into Gemini Web)

Give Miles a single self-contained fenced block containing:
1. **Sync & verify (or inline context):** `/home/spark/bin/git-sync <repo> <remote>/<branch>` + expected commit SHA (plus inline `git diff` for uncommitted local edits), or inline context if no repo sync is needed.
2. **Context, goal & rigor bar:** Problem statement, constraints, locked decisions, and an explicit push to think hard and verify against real code. If extra local files outside git are needed, list exact WeeCee paths for Miles to upload.
3. **Output contract:** Exact format expected back (e.g., ranked findings with `file:line`, root-cause hypotheses, concrete trade-offs) so Miles can paste the reply straight back into Level 2.

### Tier 4 Codex approval request (to Miles)

Keep it to 3 lines before pausing:
- **Proposed call:** model + reasoning level (e.g., `Sol 6.1 medium`).
- **Why fresh eyes pay off here:** specific risk, ambiguity, or cross-file subtlety.
- **Scope:** exact files/diff and question it will answer (educated estimate if exploratory).
