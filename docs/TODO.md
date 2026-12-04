# Plan: #1631 NivaraChat eval E4 query strata and reporting hygiene

## Problem

Issue #1631 (milestone 1.5.6, `khurram-uworx/Nivara`) tracks remaining Wave E4 scope from `docs/plan/NIVARACHAT-EVALS.md` (Wave E4, P2/P6 reporting subset). Partial work landed in `0ed9ebdf`:

- `EvalGroundTruth` carries stratum metadata (4th TSV column) with backward-compatible load/derive/save (`samples/Nivara.Samples/Chat/Helpers/EvalGroundTruth.cs`).
- `RagEvalMode` prints per-stratum metrics with an "auto strata are regression checks..." caveat (`samples/NivaraChat/Modes/RagEvalMode.cs:330-352`).
- `RagEvalMetricsTests` covers backward-compat/explicit stratum parsing.

Remaining gaps (mapped to acceptance criteria):

1. **Stratum taxonomy/metadata review/complete** — taxonomy is `curated`, `generated`, `auto-heading`, `auto-title`; backward compat required. Current code also normalizes `heading`/`title` aliases and generic `auto` (e.g. `auto: fixture` -> `auto`) and passes unknowns through (`_ => s`). Need to make taxonomy explicit/documented in code and ensure auto* are treated as regression-check strata consistently.
2. **Per-stratum reporting clarity** — pooled aggregate table and pooled fused-vs-content-only win/loss/sign-test/Cohen's d are computed over ALL queries mixed (`RagEvalMode.cs:317-360`). This can present auto/easy strata as headline. Need explicit headline vs regression-check separation/labeling.
3. **`--rag-queries` candidate generation** — not implemented, no CLI flag. Gate G1 (human-review owner) not assigned. Must defer explicitly (no silent generation/commit/overwrite). Record deferral in issue/PR.
4. **DocsCoveragePins** — no `docs/` files planned; verify no doc/citation changes require pin updates (review before PR).

## Blast radius

- `samples/Nivara.Samples/Chat/Helpers/EvalGroundTruth.cs` — stratum taxonomy helper (small, additive). Callers: `RagEvalMode` (load/save/derive), tests.
- `samples/Nivara.Samples/Chat/Helpers/RagEvalMetrics.cs` — add pure helper(s) for stratum classification/grouping/report rows (testable, no IO). Callers: `RagEvalMode`, tests.
- `samples/NivaraChat/Modes/RagEvalMode.cs` — reporting: separate headline (curated/generated) vs regression-check (auto*) aggregates; label pooled/mixed clearly; per-stratum detail; keep win/loss meaningful (headline-only when headline strata exist, else clearly labeled). Add stratum to JSON report payload.
- `tests/Nivara.Tests/Samples/RagEvalMetricsTests.cs` (and/or `RagEvalModeTests.cs`) — tests for taxonomy normalization/classification and stratified aggregate selection.
- No public library API changes (`src/Nivara*` untouched). No docs touched. No `--rag-queries` code added.

## Grounding (G1)

- Code-memory MCP: symbol map confirms `EvalGroundTruth`/`EvalQuery`/`RagEvalMetrics`/`ConfigMetrics`/`RagEvalMode`/`RagEvalLabels` locations; `EvalGroundTruth.DeriveFromChunks` references `EvalQuery`.
- Source read: confirmed current behavior (pooled aggregate + per-stratum block + pooled win/loss) and existing tests.
- Fixture confirms backward-compat case: `fixture-queries.tsv` has 3 columns with note `auto: fixture` -> derives to `auto` (regression-check bucket).
- No .NET tensor/vector/BFloat16 API surface involved; no microsoft-learn API verification required. Change is sample-only reporting/metadata hygiene.
- No red flags / no unresolved decisions requiring human input identified. Gate G1 deferral for `--rag-queries` is explicit (no owner) per issue instructions.

## Proposed changes

1. **Taxonomy helper (EvalGroundTruth or RagEvalMetrics):** make canonical strata explicit: `curated`, `generated`, `auto-heading`, `auto-title` are named; `auto` (generic, from legacy `auto:` notes) treated as regression-check. Add `IsRegressionCheckStratum(stratum)` / `IsHeadlineStratum(stratum)` (headline = curated or generated). Keep `NormalizeStratum` backward-compatible; normalize unknown/blank via existing derivation; keep generic `auto` recognized (do not break fixture).
2. **Reporting (RagEvalMode):** compute per-config aggregates separately for headline strata and regression-check strata. Print:
   - headline section (curated/generated) when present, labeled as improvement-claim-eligible;
   - regression-check section (auto*) when present, labeled "regression checks, not improvement claims";
   - per-stratum detail (existing, kept);
   - if no headline strata, state that clearly (no headline claim).
   Win/loss/sign-test/Cohen's d: report for headline strata when present; otherwise report for all with explicit "regression-check only / no headline claim" label. Avoid presenting pooled-all-mixed as headline.
3. **Report JSON:** include `stratum` per query and per-stratum summaries so report artifacts are auditable.
4. **No `--rag-queries`:** do not add flag or generation path. Record explicit Gate G1 deferral in PR (and issue comment if needed).
5. **Tests:** add pure tests for stratum classification/taxonomy normalization edge cases and for stratified metric aggregation selection (headline-only vs regression-check) using existing metric helpers.

## Verification

- `dotnet build Nivara.slnx -c Release`
- Ask before running tests. Then targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~RagEval|FullyQualifiedName~RetrievalTrainerTests"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Docs namespace tests not required (no docs touched); confirm DocsCoveragePins unaffected.

## Planned commits

1. `docs: plan #1631 eval strata reporting hygiene in TODO.md`
2. `Report rag-eval headline vs regression strata separately` (code + tests)
3. `docs: remove TODO.md — plan executed` (after G2 review clears)

## GitHub issues log

- [ ] #1631 — this issue (E4 remaining scope). Gate G1 deferral: no human-review owner assigned for `--rag-queries` candidate generation; defer generation, record deferral in PR (no silent generation/overwrite).
