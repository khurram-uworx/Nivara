# Extract SpaceOps docs and compile-gate the agent-tool example (#1934)

## GitHub issues log

- [ ] #1934 — compile-gate the SpaceOps MEAI agent-tool registration example; addressed by this plan (extract SpaceOps into `docs/SPACEOPS.md` + add gated example).

## Problem

- `docs/DECISION-MODELS.md` mixes three layers (MEAI decision abstraction, Laya, Venn VDM) and also carries a growing SpaceOps section (primitives, frame overloads, MEAI agent-tool contract). SpaceOps is a distinct lower-level geometric surface (`Nivara.AI.SpaceOps`, no MEVD/MEAI/head/training) and is expanding (#1934 adds a compile-gated agent-tool example). Keeping it inside DECISION-MODELS makes the overview noisy.
- #1934: the SpaceOps agent-tool registration/invocation example is only prose/README text (`samples/NivaraVdm/README.md`, outside the doc-snippet scan scope; `docs/DECISION-MODELS.md` describes it prose-only) so it can drift from the real API. No fenced csharp example is compiled by `DocumentationSnippetTests`.

## Proposed changes

1. **Create `docs/SPACEOPS.md` (gated doc)** — focused SpaceOps page.
   - Move the SpaceOps content out of `docs/DECISION-MODELS.md` (primitives + semantics/cost caveats, frame-native overloads + frame example, MEAI agent-tool contract/caveats). Keep caveats prominent: results are geometric / **not a posterior**; population-shift **p-value is not P(shifted)**.
   - Keep the frame example compilable/gated (TopLevel) or explicitly excluded with a stable reason; prefer a gated, compiling block (real Nivara APIs).
   - Add a small, self-contained **gated** `csharp` block that registers `SpaceOpsAIFunctions.CreateAll()` on `ChatOptions.Tools` and invokes `spaceNearestReference` via `AIFunctionArguments` + `JsonSerializer.SerializeToElement` (illustrative flat arrays/labels, no real model/embedder). This is the #1934 acceptance artifact.
   - Add "Where it fits" (link back to `docs/DECISION-MODELS.md` / VDM story) and "See also" (`docs/DECISION-MODELS.md`, `samples/NivaraVdm/README.md`).
   - Add stable symbol references in text (e.g. `Nivara.AI.SpaceOps`, `Nivara.Samples.SpaceOpsAIFunctions.CreateAll`) but **no new `path::symbol` / `path:line` citations** (avoids moving citation pins).

2. **Slim `docs/DECISION-MODELS.md`** — replace the detailed SpaceOps section with a short "Space operations" subsection that states where it fits (lower-level geometric layer beneath VDM modes, complements `OutcomeStore.DecideNearestOutcomeAsync`) and links to `docs/SPACEOPS.md`. Keep VDM/OutcomeStore sections (composition, heads, ranking/epsilon-greedy/outcome logging, mapping, sample) unchanged.

3. **Reconcile `samples/NivaraVdm/README.md`** — keep the README agent-tools snippet text aligned with the compiled example's shape (same registration/invocation pattern, same tool name). README remains outside gate scan scope but must not diverge.

4. **Update doc gate / pins (mechanical, same change)**.
   - `tests/Nivara.Tests/Docs/DocSnippet.cs`: add `"docs/SPACEOPS.md"` to `GatedDocuments` (alphabetical). Remove no existing entry; DECISION-MODELS remains ungated.
   - `tests/Nivara.Tests/Docs/DocumentationSnippetTests.cs`: update `Coverage_IsFullyAccountedForAcrossTheWholeRepository` counts with arithmetic comments. Expected delta: DECISION-MODELS loses 1 ungated csharp block (frame example moved) and gains nothing; SPACEOPS adds 2 gated csharp blocks (frame example + agent-tool example) compiled (or 1 compiled + 1 excluded — decide during implementation; prefer 2 compiled). Net: gated compiled +2, excluded unchanged, ungated -1, total +1 (269 -> 270) OR as measured. Recompute from the real extractor before committing.
   - `tests/Nivara.Tests/Docs/DocsCoveragePins.cs`: `ExpectedDocumentCount` 64 -> 65 (+1, new docs/SPACEOPS.md). `ExpectedDocumentReferenceCount` increases by the new markdown refs introduced (DECISION-MODELS <-> SPACEOPS links; recompute from gate). Citation/code-citation counts unchanged (no new citations). Update arithmetic comments.

5. **No public API changes.**

## Grounding / G1 notes (to confirm before implementation)

- Gate scope: `DocSnippetExtractor.MarkdownFiles()` scans `docs/**/*.md` (excluding `docs/TODO.md`, `docs/plan/`, `docs/plans/`) so `docs/SPACEOPS.md` is scanned automatically.
- DECISION-MODELS.md is currently in `UngatedDocuments` (`DocSnippet.cs`) and contributes 2 ungated csharp blocks (VDM composition illustrative, gate-comment-excluded style but counted as ungated because the doc is ungated; SpaceOps frame example ungated). Moving frame example to a gated SPACEOPS.md changes accounting — confirm actual counts via extractor/tests.
- Gate authoring contract: ADR-005 (`docs/adr/005-snippet-gate-authoring-contract.md`) — `<!-- gate -->` keys `mode/preamble/locals/exclude/reason`, TopLevel default supports await, `preamble` must resolve to one declared namespace (we will not add a preamble; use in-block usings). `SpaceOpsAIFunctions` lives in `Nivara.Samples` (test project references `samples/Nivara.Samples/Nivara.Samples.csproj`) and MEAI types live in `Microsoft.Extensions.AI` — both resolvable.
- Runtime/compile probe: before committing the gated agent-tool example, confirm the exact shape compiles (collection-expression target typing for `ChatOptions.Tools = [.. tools]`, `AIFunctionArguments` + `JsonSerializer.SerializeToElement`, `InvokeAsync` return). Also confirm the moved frame example compiles as TopLevel (it contains in-block `using` directives and real Nivara APIs: `NivaraFrame.Create`, `NivaraColumn.Create`, `ColumnExpressions.Col`, `SortDirection.Descending`, `AsQueryFrame().Where/Sort/Collect`, `KnnOutlierScoresFrame`, `MembershipFrame`).
- Issue #1934 acceptance: "compiled by the documentation snippet gate (or an equivalent test) and fails on API drift"; counts consistent; README matches; `dotnet test ... --filter FullyQualifiedName~Nivara.Tests.Docs` passes; `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` passes.

## Blast radius

- Docs only: `docs/DECISION-MODELS.md` (section moved/slimmed), new `docs/SPACEOPS.md`.
- Sample README text: `samples/NivaraVdm/README.md` (reconcile snippet text only; no code).
- Doc tests/pins: `tests/Nivara.Tests/Docs/DocSnippet.cs`, `tests/Nivara.Tests/Docs/DocumentationSnippetTests.cs`, `tests/Nivara.Tests/Docs/DocsCoveragePins.cs`.
- No `src/` changes, no public API changes, no sample code changes.
- Risk: doc-gate count/pin drift (mechanical, caught by the docs test suite) and a gated example that doesn't compile (caught by the gate / local probe).

## Verification steps (ask before running tests)

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --no-restore --filter "FullyQualifiedName~Nivara.Tests.Docs"` (includes `EveryGatedBlock_CompilesWithoutErrors` and coverage pins)
- Confirm `samples/NivaraVdm/README.md` snippet matches the compiled shape (manual review).

## Planned commits

1. `docs: plan SpaceOps doc split and #1934 in TODO.md`
2. `docs: extract SpaceOps into docs/SPACEOPS.md and gate agent-tool example` (doc split + gated example + README reconcile + gate/pin updates together as one logical unit, since pins/counts must match the new doc state)
3. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## Reminder

As each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the GitHub issues log above. Do not rely on memory or wait until the end of the plan.