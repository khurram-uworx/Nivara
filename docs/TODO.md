# Plan: Issue #1623 — NivaraChat eval E1 deterministic judge and label provenance

## Problem

Issue [#1623](https://github.com/khurram-uworx/Nivara/issues/1623) (Wave E1 from `docs/plan/NIVARACHAT-EVALS.md` §11) asks for deterministic, fail-loud judge runs and self-describing label provenance so eval results are reproducible/debuggable before any large cloud re-grade.

Most of E1 is already present on `main`:
- `0d8c5f25` — deterministic ordering, explicit seed/temperature, bounded retry, fail-loud parse/transport handling, no fabricated zero persistence.
- `7574af85` — provenance header schema, load/validate, offline mismatch refusal, provenance-aware save/load.

Checkout confirmed the five issue acceptance criteria are already satisfied by current code/tests. Remaining gaps are in-scope quality/completeness items from the issue body:

1. **Judge failure/reporting stats not surfaced** — `RagEvalJudge.GradeBatchResult` captures attempts/parse failures/transport failures, but `GradeChunksAsync` discards them and `RagEvalMode` does not report calls/retries/parse failures. Issue scope: "Report calls/retries/parse failures."
2. **JSON response format not explicitly requested** — `GradeBatchAsync` sets `Temperature` and `Seed` but not `ChatOptions.ResponseFormat`. Issue scope: "Pass explicit request options through the actual client path used (temperature, seed where supported, format/JSON mode where supported)." Microsoft Learn grounding confirms `ChatOptions.ResponseFormat = ChatResponseFormat.Json` is supported in Microsoft.Extensions.AI.Abstractions (`ResponseFormat` property; clients may ignore unsupported formats, so defensive parsing remains required).
3. **Versioned/new-path generation policy is implicit** — incompatible provenance is refused (no silent merge), and `--regenerate ...` refuses overwrite without `--force`, but normal online grading resumes into the same compatible label file. This satisfies "do not silently merge incompatible generations"; the "new path or explicitly versioned output" clause is partially implicit. Plan keeps behavior explicit and documents it; no destructive path change unless needed.

## Grounding (G1)

- **microsoft-learn MCP**: `microsoft_docs_search` + `microsoft_code_sample_search` for "Microsoft.Extensions.AI ChatOptions ResponseFormat Json ChatResponseFormat.Json GetResponseAsync". Confirmed: `ChatOptions.ResponseFormat` can be `ChatResponseFormat.Text`, `ChatResponseFormat.Json`, or `ChatResponseFormatJson` schema; client may ignore unrecognized format. Repo uses `Microsoft.Extensions.AI` / `Microsoft.Extensions.AI.Abstractions` 11.0.1 (`Directory.Packages.props:21-22`).
- **code-memory MCP**: enumerated symbols via `sql_query` for `RagEvalJudge`, `RagEvalLabels`, `RagEvalMode`, `RagEvalProvenance`, and test fixtures. `trace_dependency` reported no indexed relationship edges for these symbols (index limitation observed); blast radius assessed from symbol records + grep/read.
- **Runtime/API probe**: not required; `ChatResponseFormat.Json` is a documented MEAI abstraction property and repo already references MEAI 11.0.1.

## Blast radius

| Area | Files/symbols | Risk | Coverage |
| --- | --- | --- | --- |
| Judge request/stats | `samples/NivaraChat/Helpers/RagEvalJudge.cs` (`GradeChunksAsync`, `GradeBatchAsync`, `GradeBatchWithRetryAsync`, `GradeBatchResult`, `ParseGrades`) | Low-medium: signature/behavior change for callers; JSON format request may be ignored by some clients but parse remains defensive | `tests/Nivara.Tests/Samples/RagEvalJudgeTests.cs` |
| Label provenance | `samples/NivaraChat/Helpers/RagEvalLabels.cs`, `RagEvalProvenance` | Low: no schema change planned; only behavior/docs/tests if needed | `tests/Nivara.Tests/Samples/RagEvalLabelsTests.cs` |
| Eval mode reporting | `samples/NivaraChat/Modes/RagEvalMode.cs` | Low: console/reporting only; no eval metric logic change | RagEval tests + targeted manual review; mode is sample code |
| Docs/plan | `docs/plan/NIVARACHAT-EVALS.md` not changed unless needed; no docs gate expected | None | Docs namespace only if docs touched |

Out of scope per issue: 200-query human-reviewed campaign, large cloud judge re-grade/run-of-record, blog claim corrections, `--rag-queries` generation workflow (E4/E5).

## Proposed changes

### 1) Surface judge run stats / reporting

- Add a small stats/report type (e.g. `RagEvalJudgeRunStats` or extend result) carrying calls, batches, retries, parse failures, transport failures, total attempts. Keep `GradeBatchResult` internal detail; expose aggregate through `GradeChunksAsync` return shape without breaking tests more than necessary.
- Update `RagEvalMode` to accumulate and print judge stats for queries graded in the run (calls/retries/parse failures/transport failures). Offline/no-missing-label runs report zero judge calls.

### 2) Request JSON response format where supported

- In `GradeBatchAsync`, set `ResponseFormat = ChatResponseFormat.Json` on `ChatOptions` alongside `Temperature` and `Seed`.
- Keep existing defensive `ParseGrades` extraction (array slice, int/string parsing, count validation, fail-loud) because clients may ignore `ResponseFormat`.

### 3) Tests / acceptance verification

- Add/adjust judge tests for: JSON response format requested on options; run stats reported/aggregated; existing ordering/malformed/retry/failure/no-zero behavior preserved.
- Add/adjust labels/mode tests only if needed for reporting/provenance behavior touched. Keep coverage focused.
- Confirm existing E1 acceptance criteria remain green.

## Verification

- `dotnet build Nivara.slnx -c Release`
- Ask before running tests; then run targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~RagEval"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Docs namespace tests only if docs touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`

## Planned commits

1. `docs: plan issue 1623 RagEval E1 gap closure in TODO.md`
2. `Report RagEval judge retry and parse failure stats` (or similar imperative message) — stats surface + mode reporting + tests
3. `Request JSON response format for RagEval judge` (if kept separate; may fold with step 2 if small/logical) — ChatOptions.ResponseFormat + tests
4. `docs: remove TODO.md — plan executed` (after G2 review clears)

## GitHub issues log

- [ ] #1623 — NivaraChat eval E1: deterministic judge and label provenance (this plan)

<!-- As each task executes, if you find deferred work or a concern outside this plan, create a tracked issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number here. Do not rely on memory or wait until the end of the plan. -->
