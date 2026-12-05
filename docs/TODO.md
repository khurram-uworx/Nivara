# TODO: Issue #1672 — worklog case-success metric (W1)

Branch: `khurram/1672` (off `khurram/1653`)
Issue: https://github.com/khurram-uworx/Nivara/issues/1672
Plan source: `docs/plan/FINETUNING-EVALS.md` (W0/W1)

## Problem

`WorklogSftEvaluator` reports component metrics (valid structure, ticket/hours/date, multi-ticket, clarification, convention) but no single headline "case success / successful tool call" metric. `ft-eval` and `ft-lora` compare base vs adapted, but the headline `x% -> y%` is not explicit/testable.

## Agreed metric definition (W0/W1, from issue/plan)

- Case success = 1 when output matches expected behavior for that case.
- Tool-call case (`ExpectedClarification == false`): structurally valid tool-call response AND predicted `LogTime` calls exactly match expected calls as a multiset of `(ticket, hours, date)` with correct count.
- Clarification case (`ExpectedClarification == true`): clarification AND no `LogTime` tool call.
- Otherwise 0.

## Proposed changes

1. **`samples/NivaraFineTuning/WorklogSftEvaluator.cs` — `WorklogEvalMetrics`**
   - Add additive counters/rate: `CaseSuccessCorrect` (int) and `CaseSuccessTotal` (int) as positional params at the end with defaults (`= 0`) to preserve existing positional construction/JSON deserialization.
   - Add derived `CaseSuccessRate => CaseSuccessTotal == 0 ? 0 : (double)CaseSuccessCorrect / CaseSuccessTotal`.
   - Preserve all existing JSON fields/semantics unchanged.

2. **`WorklogSftEvaluator.Evaluate`**
   - Track `caseOk` per example.
   - Clarification case: success when `predClar` is true (and by definition no parsed tool calls).
   - Tool-call case: success when `predCalls.Count > 0 && exactCount && AllTuplesMatch(expected.ExpectedCalls, predCalls)` (exact tuple multiset + correct count; structurally valid tool-call response).
   - `caseTotal = total` (every case scored); increment `caseOk` on success.
   - Return metrics including case-success counters.

3. **`WorklogEvalMetrics.ToReport()`**
   - Lead with case success line: `case_success={CaseSuccessCorrect}/{CaseSuccessTotal} ({CaseSuccessRate:P1})`.
   - Keep existing component breakdown lines after it.

4. **`samples/NivaraFineTuning/Program.cs` (minimal, metric-surfacing only)**
   - Add `case_success` to `FormatWorklogEvalDeltas` (headline first) so ft-eval/ft-lora delta output includes the new headline.
   - Add `case_success` delta to the two inline delta blocks (ft-lora CPU eval path, ft-eval CPU path) for consistency.
   - No provenance/CLI shape changes (out of scope per issue).

5. **Tests — `tests/Nivara.Tests/FineTuning/WorklogSftEvaluatorTests.cs`**
   - Extend existing perfect-prediction test to assert case-success counters/rate.
   - Add case-success failure case: wrong field on tool-call case => case success 0.
   - Add clarification case success/failure (clarification expected but tool call predicted; clarification predicted correctly).
   - Add multi-ticket case: exact match => success; missing/wrong count/field => failure.
   - Add malformed tool-call case (missing params / bad hours) => no parsed call => case failure for tool-call expectation.
   - Do not weaken existing tests.

6. **`tests/Nivara.Tests/FineTuning/LoraSftRunReportTests.cs`**
   - Update positional constructions only as needed to remain compatible (defaults should keep them compiling) and/or add an assertion that case-success fields round-trip when present. Keep existing assertions intact.

## Verification steps

- `dotnet build Nivara.slnx -c Release`
- (ask before running) `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~WorklogSftEvaluatorTests"`
- (ask before running) `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~WorklogSftEvaluatorTests|FullyQualifiedName~LoraSftRunReportTests|FullyQualifiedName~WorklogSftGenerationTests"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Review branch diff; revise DocsCoveragePins only if required (no docs/citation changes expected).

## Planned commits

1. `docs: plan worklog case-success metric (issue 1672)`
2. `feat(samples): add worklog case-success eval metric`
3. `test(finetuning): cover worklog case-success metric`
4. (if needed) fix/format follow-ups
5. `docs: remove TODO.md — plan executed` (only after G2 review clears)

## Blast radius

- `samples/NivaraFineTuning/WorklogSftEvaluator.cs` — `WorklogEvalMetrics` record shape (additive) + `Evaluate` + `ToReport`. Directly consumed by `WorklogSftGeneration.Evaluate`, `Program.cs` (ft-eval/ft-lora CPU+Silk paths), `LoraSftRunReport` (typed `BaseWorklogMetrics`/`AdaptedWorklogMetrics`).
- `samples/NivaraFineTuning/Program.cs` — delta formatting only (small, local).
- `samples/NivaraFineTuning/LoraSftRunReport.cs` — no code change expected; JSON/markdown already carry the metric object/string.
- Tests: `WorklogSftEvaluatorTests`, `LoraSftRunReportTests` (compat), `WorklogSftGenerationTests` unaffected.
- No `src/` library changes. No docs/citations changes. No DocsCoveragePins impact expected.

## Grounding / G1 notes

- Grounded codebase via code-memory MCP (symbol lookup + `Evaluate` dependency/relationship graph): `Evaluate` depends on `FromExample/ParseLogTimeCalls/IsClarification/AllFieldMatches/AllTuplesMatch/DetectConvention/ConventionSatisfied` and constructs `WorklogEvalMetrics`. Consumers: `WorklogSftGeneration.Evaluate`, Program ft-eval/ft-lora paths, report model.
- Metric definition confirmed against issue #1672 and `docs/plan/FINETUNING-EVALS.md` (W0/W1). No ambiguous product decision remains; definition is explicit.
- .NET/runtime risk: positional record parameter defaults and System.Text.Json deserialization for additive fields — low risk; defaulted positional params keep source compat, and missing JSON fields deserialize to defaults for value types. Will confirm with build/tests.
- No new/unstable .NET tensor/half/bfloat16 API usage.
- Red flags/decisions needing human: none identified. If implementation reveals a compat break in existing positional construction or JSON behavior, stop and escalate.

## GitHub issues log

- [ ] #1672 — worklog case-success metric (W1) (this task)
- [ ] (add discoveries here immediately during execution)

Reminder: as each task executes, if you find deferred work or a concern, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the log — don't rely on memory or wait until the end of the plan.
