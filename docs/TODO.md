# Plan: #1673 — Fine-tuning eval harness report + provenance (W2)

## Problem

Issue #1673 (W2, depends on closed #1672/W1): make `ft-eval` / `ft-lora` the explicit fine-tuning evaluation harness for Qwen worklog LoRA, with a clear before/after case-success summary and reproducible report provenance.

W1 is already implemented (case-success metric/counters/rate in `WorklogEvalMetrics`, evaluator computes it, `ToReport()` leads with `case_success`, evaluator tests exist). Remaining gaps are W2 surfacing/report/provenance.

Observed gaps (evidence):
- Console headline/delta not in the exact requested shape. `RunFtEval` CPU prints `ToReport()` then `Delta ...` percent lines and stores `EvalDeltas` **without** `case_success` (`samples/NivaraFineTuning/Program.cs` ~1511-1562). `RunFtLora` CPU includes `case_success` but percent format. `FormatWorklogEvalDeltas` includes `case_success` but percent format; used by Silk paths.
- `LoraSftRunReport` lacks additive provenance/metadata fields (dataset path/name, provenance hash from `samples/data/worklog/provenance.json` when available, decode mode `greedy`, eval max new tokens, timestamp UTC, optional command/argv snapshot).
- Markdown report has no top Summary block with before/after case-success + delta; existing sections retained.
- ft-lora integrated eval and ft-eval should use the same metric/report shape.
- Optional: per-case JSONL output (`--per-case-out <path>`).

## Proposed changes

### 1. `samples/NivaraFineTuning/LoraSftRunReport.cs` (additive, backward-compatible)
- Add nullable/additive JSON fields (keep existing names/semantics stable):
  - `datasetPath` (string?), `datasetName` (string?), `datasetProvenanceHash` (string?)
  - `decodeMode` (string?, expected `"greedy"` when eval ran)
  - `evalMaxNewTokens` (int?)
  - `timestampUtc` (string?, ISO-8601 UTC)
  - `commandLine` (string?, optional argv snapshot)
- Add `static string? TryReadDatasetProvenanceHash(string? datasetPath)` helper: looks for `provenance.json` next to dataset (or in dataset dir) and reads `provenanceHash`; returns null on missing/malformed (no throw).
- Add `static string FormatCaseSuccessHeadline(WorklogEvalMetrics? baseMetrics, WorklogEvalMetrics? adaptedMetrics)` / summary helper for console+markdown reuse.
- Update `ToMarkdown()`: add top `## Summary` block (before existing sections) showing headline `Tool-call/behavior success` for base/adapted as `x/y (P%)` and delta as `+R pp (x% -> y%)` when metrics present; keep all existing sections.

### 2. `samples/NivaraFineTuning/Program.cs` (shape unification)
- Add shared helper(s) for worklog eval console/report shaping:
  - headline lines: `Tool-call/behavior success (base): {correct}/{total} ({rate:P1})` etc.
  - delta line: `Delta: +R.R pp (x.x% -> y.y%)` (percentage points; signed). Also keep component deltas.
  - `FormatWorklogEvalDeltas` updated to include `case_success` and use pp for headline? (keep component lines clear; ensure case_success is present). Use same helper for CPU ft-eval, CPU ft-lora, Silk eval path.
- Fix `RunFtEval` CPU: store `EvalDeltas` including `case_success`; print headline+delta in requested shape then component breakdown.
- Fix `RunFtLora` CPU: use same shaping; include provenance/metadata fields.
- Fix `RunFtEvalSilkWithSession` / `EvaluateSilkWorklogGeneration` / `RunFtLoraSilk`: same shaping and metadata.
- Populate new report fields at all report construction sites: `Mode/Backend/Device/Model/Template` already set; add dataset path/name/provenance hash, decodeMode=`greedy` when eval ran, evalMaxNewTokens, timestampUtc=`DateTime.UtcNow.ToString("o")`, commandLine=`string.Join(' ', Environment.GetCommandLineArgs())` (optional snapshot).

### 3. Optional (small): per-case JSONL output
- Add `--per-case-out <path>` to `CliArgs` + parser.
- Add small per-case record/writer (sample-local). Record fields: index, caseKind (tool_call/clarification/multi_ticket/convention as applicable), expected, predicted, parsedCalls, success, reason.
- Wire into ft-eval/ft-lora eval paths only when path provided. Reuse evaluator parsing so success matches aggregate.

### 4. Tests
- `tests/Nivara.Tests/FineTuning/LoraSftRunReportTests.cs`: round-trip includes new additive fields; markdown contains top Summary + case-success before/after/delta and retains existing sections; missing provenance returns null.
- If per-case added: add focused test for writer/record (one record per case, success/failure consistent).

## Docs decision (for #1674 follow-up, not #1673)
- #1673 acceptance does not require doc edits. #1674 (W4) owns docs.
- Primary doc target for LoRA eval/report contract: `samples/NivaraFineTuning/LORA-TUNING.md` (already owns CLI/Evaluation/Report artifacts). `README.md` only landing/pointer.

## Blast radius

- `samples/NivaraFineTuning/LoraSftRunReport.cs` — additive properties + markdown/summary; existing JSON names unchanged. Consumers deserializing existing fields unaffected.
- `samples/NivaraFineTuning/Program.cs` — console output/report construction only; no model/training logic changes. Affects ft-eval/ft-lora/ft-eval --silk/ft-lora --silk console+report paths.
- `samples/NivaraFineTuning/WorklogSftEvaluator.cs` — no behavior change expected (W1 already done); only read/used.
- Tests: `tests/Nivara.Tests/FineTuning/LoraSftRunReportTests.cs` (extend). Possibly new small per-case test file if added.
- No `src/` library changes. No public API changes.

## Verification

- Ask before running tests.
- `dotnet build Nivara.slnx -c Release`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~LoraSftRunReportTests|FullyQualifiedName~WorklogSftEvaluatorTests"`
- If per-case added, include its test filter.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Manual sanity check: report JSON round-trip and markdown summary via tests (no human-run model eval).

## Planned commits

1. `docs: plan #1673 ft-eval harness report/provenance`
2. `Add provenance and summary fields to LoRA SFT run report`
3. `Unify ft-eval/ft-lora case-success headline and deltas`
4. (optional) `Add optional per-case JSONL eval output` / fold into (3) if small
5. `test: cover report summary and provenance fields` (may be combined with code commits per logical unit)
6. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## GitHub issues log

- [ ] #1673 — this task (W2 harness/report/provenance)
- [ ] #1674 — follow-up docs (W4), depends on #1673 final field/command names
- [ ] #1675 — follow-up run-of-record (W5), human-run

Deferred work found during execution: create issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record number here.
