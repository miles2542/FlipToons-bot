---
name: hck-repo-agents-md
description: Create, bootstrap, migrate, or revise a project's repo-local AGENTS.md. Trigger only when explicitly asked to create or update it, or when your changes make an existing repo AGENTS.md factually wrong or meaningfully stale. Default to not editing AGENTS.md on routine code changes, and never use for global AGENTS.md or skills.
---

Reference for creating, migrating, and maintaining a repository-local `AGENTS.md` that extends Global `AGENTS.md` with project-specific context, constraints, architecture, and navigation.

Load the `hck-writing-for-agents` skill (`../hck-writing-for-agents/SKILL.md`) first for writing mechanics (context pointers, operational rules, default-first phrasing, tension-pairing, leading words, pruning). Record only the **project-specific delta** and explicit overrides of global defaults; omit rules already covered by Global `AGENTS.md` or `hck-writing-for-agents`.

Keep the file tight: every line pays context load on every turn in this repo. Push bulky specs, schemas, or tables behind context pointers.

## Discovery & tracking check

Gather context from whichever sources exist before drafting (combine both when present):

- **Audience & git-tracking check (before writing):** Inspect `git ls-files AGENTS.md CLAUDE.md` and the repo remote. In solo or private repos, write `AGENTS.md` at the repo root (never write raw secrets or tokens). In upstream or shared repos, never overwrite a tracked maintainer file or leak local-only hardware, Windows paths, or credential notes into tracked files; keep personal overrides untracked (e.g., via `.git/info/exclude`) or confirm placement with Miles first.
- **Codebase pass (non-empty repos):** Inspect entrypoints, architectural boundaries, non-obvious invariants, build/test/verify commands, local skills/docs, and git remote/upstream relationship. Skip cheap one-command lookups (`package.json` scripts verbatim, exhaustive file listings) unless there is a gotcha.
- **Thread / human-context pass (reference threads or notes):** Call `t3_thread_read` with `view: "messages"` and `maxCharsPerItem: 20000`, walking chronologically (`afterPosition: -1`, then `nextPosition`) so later user decisions override earlier ones. Prioritize user messages and settled decisions; skip raw agent tool traces and dead-end exploration. Extract project goals, scope exclusions, external pointers, compute/hardware/network constraints, stakeholder or grading quirks, and locked-in decisions. Cross-check every extracted path, command, and remote against the live workspace before writing; flag unverified or conflicting items in the post-write summary rather than baking guesses into `AGENTS.md`.

## Modular structure

Include only sections that carry live signal for the project's current stage; omit empty scaffolding.

1. **Identity & scope** (always, 2-4 lines): What the project is, Miles's role (solo repo, upstream contributor to `org/repo`, uni group assignment), primary goal, and any explicit scope exclusions.
2. **Project constraints & overrides** (when non-obvious rules exist): Rules governing design, tooling, or delivery (stack/performance invariants, upstream vs. local tooling overrides, stakeholder/grading/oral-defense requirements, compute/GPU/access limits, network quirks). Keep them under one heading (`## Constraints & Overrides`) when brief; split into crisp, domain-named headings (e.g., `## Grading & Deliverable Constraints`, `## Compute & Access`) when constraints span distinct aspects or grow large.
3. **How it works** (once architecture/code exists): High-level mental model of pipelines, data/control flow, shared scopes, and cross-boundary invariants.
4. **Where code lives** (once code exists): High-level map of directories -> key files -> responsibilities to cut cold-start probing. Stay at the module/file level; never write a function-by-function dump that rots.
5. **Build, test & verify** (only when non-obvious): Multi-stack test runners, live verification scripts, or remote execution workflows (e.g., Kaggle API runs) that a quick config peek won't surface.
6. **Context pointers** (when key material lives outside `AGENTS.md`): Trigger-worded pointers naming both the exact target (path, URL, or ID) and the condition for opening it (spec PDFs, Google Sheets, prior project references with explicit caveats such as *reference only, do not copy its structure*, and repo-local skills/docs).
7. **Domain-specific / open section(s)** (as needed): Freestyle space for project context that doesn't fit cleanly above (active decisions, dataset choices, experiment baselines, submission rules). Name every heading specifically for its content (`## Decisions & Active Tracks`, `## Dataset Choices`), never generic `## Misc` or `## Notes`.

### Example delta discipline

Bad (repeats global rules, dumps obvious lookups, uses vague labels):
> Always use `rg` and `fd` on Windows, lead with the conclusion, and never use `invoke_subagent`. Run `npm run dev` to start Vite. `src/index.ts` exports `main()`. `## Misc`: Professor is strict and wants simple code.

Good (strict delta, operational constraints, clean heading boundaries, trigger-worded pointers):
> Deep Learning Group Project 02 (4th-year Data Science). **Scope override:** Task 1 is removed from requirements; skip it even though it appears in the PDF.
>
> ## Grading & Deliverable Constraints
> - Public-facing deliverable files must stay flat and readable (one file per model, clear logic flow, minimal indirection) for oral defense; keep exploratory scripts and benchmarks in `temp/`.
> - Submissions go to Google Drive, not GitHub. Datasets must not collide with other groups.
>
> ## Compute & Access
> - Local hardware: 12600K, 32GB RAM, RX 6700 XT (12GB VRAM). Kaggle free tier (dual T4, 30 hrs/week) is available via the locally saved Kaggle API token.
>
> ## Context Pointers
> - Project requirements (from professor): `temp/Final Project Requirements 2026.pdf`.
> - Group dataset registry (check via `gsheets` before proposing any dataset): `https://docs.google.com/spreadsheets/d/<sheet-id>`.

## Creation, migration & updates

- **Initial creation (new `AGENTS.md`):** Write v1 directly to `AGENTS.md` on disk, then link the file and flag any ambiguities, inferred decisions, or unverified items for a quick refinement pass with Miles.
- **Migration (monolithic legacy `AGENTS.md`):** Diff the existing file against Global `AGENTS.md` and the live codebase, strip duplicated global rules and dead paths, preserve repo-specific overrides, write the cleaned file, and run a quick refinement pass with Miles.
- **Incremental revisions (existing `AGENTS.md`):** Update in place (add architecture/navigation as code solidifies; prune resolved or stale notes rather than appending sediment). Apply small, non-influential edits silently; apply larger structural updates autonomously and notify Miles afterward; ask Miles first before changing project constraints, scope overrides, stakeholder rules, or core positioning.

## Pre-delivery check

Before handing back a created or revised `AGENTS.md`, verify every item:
1. Every file path, command, and remote cited in `AGENTS.md` is verified against the live workspace.
2. Zero rules are duplicated from Global `AGENTS.md` or `hck-writing-for-agents`.
3. Every context pointer names both the exact target and the trigger condition for opening it.
4. Git tracking and upstream maintainer-file collisions were checked before writing.
