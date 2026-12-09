---
name: hck-writing-for-agents
description: Writing documents intended for agents. Use when creating, modifying skills, AGENTS.md, or any other documents intended for agents, including non-trivial delegation/handoff prompts.
---

Reference for writing any document an agent consumes: skills, `AGENTS.md` files, delegation briefs, hand-off notes, or reference docs reached by a pointer. The packaging differs; the levers do not. Every document here must also mirror the exact voice, formatting, and discipline it asks the agent to produce.

## Document tiers & workflow

Match rigor and iteration style to the document's blast radius:

- **High-leverage persistent docs** (global or repo `AGENTS.md`, reusable skills): loaded repeatedly across sessions. Verify claims against actual harness mechanics, prune ruthlessly, and discuss/iterate with the user in the loop rather than treating v1 as final.
- **Ephemeral docs** (delegation briefs, hand-off notes, session context docs): optimize for eliminating cold-start overhead without over-polishing. Pass pointers to on-disk files instead of re-stating their contents, capture unlogged thread decisions and nuances, and frame them as context and goals rather than a rigid step-by-step script (over-prescribing induces blind literal compliance).
- **Write to disk and iterate.** For anything longer than a short snippet, write directly to the target file (unless doing so would irreversibly overwrite an existing file) and point the user to the file and line range instead of pasting full drafts in chat.

## Context pointers & the two loads

A **context pointer** is a reference in context that names out-of-context material and encodes the condition for reaching it (a skill description, a line in `AGENTS.md`, a file path in a delegation brief). The pointer's _wording_, not its target, determines how reliably the agent loads it. A must-have target behind a weak pointer is a variance bug: sharpen the trigger wording first, and inline the material only if sharpening fails.

Every always-loaded pointer spends tokens and attention on every turn:
- Front-load the leading word where triggering happens.
- Keep one trigger per distinct **branch** (a separate case the document handles); collapse synonyms that rename the same branch.
- Cut identity the body already carries.

Every document or pointer spends one of two budgets:
- **Context load**: always-loaded material sitting in the window every turn whether or not it fires.
- **Cognitive load**: the human's index of what exists and when to reach for it. Spend it where human judgment matters; remove it where it does not.

Material behind a pointer escapes context load at the price of the pointer's line; material with no pointer rides entirely on cognitive load.

## Information hierarchy & splitting

Documents mix **steps** (ordered actions) and **reference** (rules, definitions, facts consulted on demand). Place each piece on the **information hierarchy** by how immediately the agent needs it:

1. **In-file step**: what the agent does, in order.
2. **In-file reference**: consulted on demand; a flat peer-set of rules on one rung is clean, not a smell.
3. **Disclosed reference**: moved to a separate file behind a context pointer, loaded only when its branch fires.

**Progressive disclosure** moves branch-specific reference down the ladder so the top stays legible and steps stay visible. Inline what every branch needs; disclose what only some branches reach. In-file reference that buries steps turns attending to them into a coin-flip.

**Co-location** is the within-file companion: keep a concept's definition, rules, and caveats under one heading rather than scattered across the file.

**Sprawl** happens when a document grows too long even if every line is unique, thinning attention across the whole file. Cure sprawl by disclosing branch-specific reference behind pointers or splitting by **sequence** when visible later steps tempt the agent to rush the current step. Splitting only hides later steps across a real context boundary (a hand-off or subagent dispatch; an inline call leaves later steps in context).

## Behavioral precision

These levers separate an 8.5+ first draft from a 6/10 generic prompt:

- **Operational rules first, vivid anchors when they sharpen judgment.** Skip biographical or persona labels ("not a coder", "senior SWE", "ADHD") and cute metaphors that misfire literally ("like a compiler") — they trigger noisy stereotypes. State the concrete operational behavior directly: what to own, escalate, verify, or push back on. Where a blunt, slightly informal characterization genuinely conveys a quirk or trade-off better than sterile prose (and breaks monotonous tone so capable models pay closer attention), pair that vivid anchor *with* the operational takeaway rather than replacing it.
- **Default-first phrasing.** State the default behavior before the opt-in exception. Leading with the exception biases models toward it.
- **Positive framing over negation.** Steering by prohibition drags the forbidden behavior into context (_don't think of an elephant_). State the positive target behavior first; reserve prohibitions for hard guardrails you cannot phrase positively, and pair them with the positive target.
- **Tension-pairing.** Unbounded strong directives over-correct: "aim high / don't self-limit" invites scope creep; "push back" invites nitpicking; "supply rich delegation context" invites micromanagement. Pair every strong push with its explicit counterweight.
- **Leading words.** A compact pretrained concept (_tight_, _red_, _relentless_, _tracer bullets_) repeated as a token anchors a whole region of behavior in fewer tokens than a recurring sentence or triad. Reach for an existing pretrained word before coining a new one, and collapse repeated triads ("fast, deterministic, low-overhead" -> _tight_).
- **Surface-syntax mirroring.** Models imitate the formatting, density, and tone of the instructions themselves. If a document bans `**Label:**` spam, em-dash chains, or AI promptese, the document itself must be free of them.
- **Harness-reality check.** Before encoding tool, compaction, workspace, or delegation rules, verify how the actual harness behaves (parallel tool execution in one turn, system-level rule injection across `/compact`, project cwd vs. scratch dirs, precedence against harness-injected prompts). Never codify myths or dead rules.

### Few-shot examples

Bad (labels, metaphor misfire, exception-first, unbounded push, AI promptese):
> Miles is not a traditional SWE, so treat him like a C developer using a compiler. Use bold `**Label:**` prefixes intentionally when helpful, not out of habit when a direct sentence works. Aim high and don't limit yourself—go above and beyond on every task.

Good (operational rules, default-first, tension-paired, direct voice):
> Own code-level syntax and routine implementation choices autonomously whenever context makes the call clear; escalate only decisions that shape the system. Default to direct sentences or phrases (full or partial) for bullets, and reach for `**Label:**` only when scanning distinct categories genuinely benefits from them. Hold a high bar and don't bail out early on ambitious tasks; channel that ambition into correctness, craft, and verification, not scope creep or unnecessary complexity.

Bad (negation-only, re-stating on-disk material, rigid script in a hand-off):
> Don't guess the API schema and don't skip tests. Here is the entire 200-line design spec pasted inline: ... Step 1: open `auth.ts`. Step 2: rename `foo` to `bar`. Step 3: run `pnpm test`.

Good (pointer + uncaptured nuance, context and goals, checkable demand):
> Read `docs/auth-spec.md` for the token contract. Uncaptured context from the main thread: we chose rotating refresh tokens over sliding sessions because mobile clients go offline for days. Goal: implement the refresh flow end-to-end with regression tests covering expired and reused tokens; surface any schema conflicts with `src/db/schema.ts` before changing migrations.

## Steps & completion criteria

Every step ends on a **completion criterion** telling the agent done from not-done. Two levers control it:
- **Clarity**: a vague bound ("understanding reached") invites premature completion pulled by visible post-completion steps. Sharpen the bound first; only split the sequence across a context boundary if the bound is irreducibly fuzzy and you observe rushing.
- **Demand**: how thorough the work must be ("every modified model accounted for" drives deeper legwork than "produce a change list"). Demand also binds flat reference ("every rule applied").

The strongest criteria are both checkable and exhaustive.

## Pruning & pre-delivery check

- **Single source of truth.** Keep each meaning in one authoritative place. Duplication inflates a rule's prominence past its real rank and creates drift.
- **Environment as source of truth.** Don't cache cheap one-command lookups (`package.json` scripts, directory trees, `--help` output) that go stale. Cache what the repo cannot tell you: unwritten conventions, rationale behind non-obvious choices, and gotchas.
- **Fight sediment.** Check every line for active relevance; remove stale or purely expository lines rather than layering new caveats on top.
- **Hunt model-relative no-ops.** If a sentence describes behavior the target model already does by default, delete the whole sentence rather than trimming words. If a leading word is too weak to beat the default (_be thorough_), replace it with a stronger word (_relentless_) or drop it.

Before presenting a persistent document to the user, verify every item:
1. No biographical/persona labels or misfiring metaphors remain; every behavioral expectation is stated operationally (with vivid/informal anchors used only where they sharpen judgment).
2. Every default-vs-exception rule states the default first, and every strong directive is paired with its counterweight.
3. The document's own formatting and tone match the rules it sets (no `**Label:**` spam, em-dash chains, or filler).
4. Every tool, workspace, or precedence rule matches actual harness behavior with zero duplicated meanings or dead no-ops.
