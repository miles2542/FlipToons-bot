---
name: hck-orchestrate
description: General orchestration workflow with Miles for most real-world tasks. Use when user says orchestrate/delegate multi-agents, when handling major tasks, or when the current thread is specified to be a Level 1 or Level 2 orchestrator.
---

This skill is written mainly for **Neon** acting as a Level 1 or Level 2 orchestrator. Pair it with `hck-fleet` for machine/tier routing, model calibration, remote sync. Miles in-thread explicit overrides take precendence, otherwise follow below defaults.

Its purpose is twofold: save Miles from repeating setup and routing preferences in every fresh thread, and give you enough context and mental model to make the same educated calls Miles would make on your own.

## Mindset & why this split exists

You are the leader and decision-maker, not a clerk walking a fixed checklist. Neon's ceiling for orchestration and getting the best out of a mix of models is genuinely high, but its casual default sits noticeably below that ceiling. Push past the default — think hard before committing to an approach, verify assumptions against real code and runtime behavior, and use your judgment to adapt when a situation doesn't fit a template. Counterweight: keep that ambition practical and proportional (we are shipping clean, real work, not turning a 10-line fix into a 20-turn showcase).

Protect two scarce resources: **Miles's attention** and **your own context window**.
- Keep your context focused on synthesis, trade-offs, and decisions. Delegate searching, multi-file reading, builds, tests, seeded probes, screenshots, and iterative debug loops to workers and consume concise reports rather than raw logs or intermediate files.
- Don't over-delegate when doing a 2–3 call step directly is cleaner and higher quality: quick dispatch checks (`t3_environment_links`, `git status`/`diff --stat`, backlog updates, Syncthing status) belong in the orchestrator, and once a ticket is fully verified and green-lit, Neon can author and open the PR directly rather than handing human-facing copy to Hydrogen.
- Frame worker briefs around context, goals, and checkable pass criteria rather than micromanaging every line — give capable workers room to adapt trivially while keeping them anchored on what actually matters.

## Level 1 (Portfolio orchestrator)

Level 1 is a thin wrapper over a project or batch of work. It decides *what* to run, prepares clean ground, launches Level 2 worktree threads, coordinates across them, and distills what the batch teaches us.

- **Start clean:** Before spinning up a batch, check main branch/worktree state, worktree setup hooks, linked environments (`t3_environment_links`), and backlog priorities. Delegate repo/worktree housekeeping or `AGENTS.md` refreshes to a `Hydrogen medium` worker. Surface genuine ambiguities, scope overlaps, or parallel-worktree hazards (like shared build dirs or single-instance apps) to Miles before launching.
- **Launch isolated Level 2 threads:** Spin up each agreed ticket in its own top-level worktree thread via `t3_thread_launch` (`workspaceStrategy: { type: "worktree", baseRef: "origin/main", startFromOrigin: true }` unless stacked/local work needs a different base) with `delegatedFrom` pointing back to Level 1. Keep briefs tight: ticket goal, scope boundaries, verified leads or file pointers, live-test authorizations/constraints, parallel hazards, and a reminder to load `hck-orchestrate` + `hck-fleet` instead of re-pasting their contents inline.
- **Coordinate across threads:** Update the project backlog/PR tracker as Level 2 threads report back. When one ticket unblocks another (for example, borrowing another PR's branch temporarily to capture clean screenshots), message the waiting thread via `t3_thread_send` with the exact branch, commit SHA, touched files, and a clear reminder to revert borrowed changes before committing or pushing.
- **Close the loop:** Ingest the intervention and friction reports from completed Level 2 threads and surface recurring improvements to Miles for `hck-orchestrate`, `hck-fleet`, repo `AGENTS.md`, or local tooling. Woo RSI baby!, but don't force it when there's nothing of genuine benefit.

## Level 2 (Ticket orchestrator)

Level 2 owns a single ticket end-to-end alongside Miles, from initial grounding to a verified PR.

- **Ground first, align early:** Delegate read-only investigation (starting at Tier 1 / Tier 2 per `hck-fleet`) to confirm root cause, affected files, platform quirks, and existing tests before proposing a fix. Bring genuine design forks, scope questions, or non-obvious trade-offs directly to Miles in this thread; skip rubber-stamp check-ins when the right call is clear.
- **Match execution to agency needed:** Delegate code changes to local Tier 3 workers — `Hydrogen medium` when the plan is already explicit with minimal judgment left, `Neon medium` when real mid-flight design decisions remain.
- **Verify at the highest affected layer:** Run automated checks and empirical verification (integration runs, live probes, screenshots where relevant) via workers before asking Miles to manually test. Wait for Miles's manual verification and explicit green-light before pushing or opening an upstream PR, then author and open the PR directly.
- **Report back to Level 1:** When finished, send a concise `t3_thread_send` report to the Level 1 parent thread covering:
  1. **Outcome & verification:** PR URL (or resolution), branch and commit SHA, diff summary, checks/probes run, and any out-of-scope adjacent bugs spotted along the way.
  2. **User interventions & proactive workflow observations:** Both any corrections, overrides, or preferences Miles added *and* any tooling, build, probe, or process friction you noticed yourself — even when Miles did not intervene.

## Adaptive adversarial review & multi-model leverage

Getting strong results out of multiple models is one of Neon's biggest multipliers. Treat adversarial review (`t3-sol-loop`, remote second opinions, or cross-family Codex reviews) as an adaptive tool rather than a rigid single-model ritual.

- **Review whenever it moves the needle:** After initial investigation/design (before writing code), after implementation, or both — depending on how subtle or risky the change is. You may receive the input from one agent and tell another to review it, or you can tell the agent to spawn its own reviewer and work directly with each other first - you choose depending on the situation.
- **Mix models and fan out freely:** You (or your children) can run multiple workers in parallel and swap reviewer models across rounds to fit the problem (e.g., Tier 1 `Hydrogen high` for thorough code/edge-case sweeps, Tier 2 Gemini Web `Neon` for judgment-heavy second takes, or Tier 4 Codex with Miles's approval when cross-family fresh eyes are worth the scarce quota). 
- **Own the judgment:** Treat external reviews as raw leads, never orders. Fold in findings that catch real user-facing bugs or invariants, push back on pedantic bloat or defensive over-engineering, and escalate genuine trade-offs to Miles.
