# Plan: enrich OutcomeDecisionLog with decision context and export helpers

Branch: `khurram/1920`. Implements #1920. The human already chose the shape: decision knobs plus a caller metadata map, both log paths, and `ToJson` / `ToJsonLines` plus a one-row-per-log `ToFrame`.

## GitHub issues log

- No new issues yet. Create one at discovery time if a deferred concern appears, and record it here. Do not hold follow-ups in memory.

## Problem

`OutcomeDecisionLog.FromDecision` copies the answer, sampled action, propensity, exploratory flag, goal, and per-option evidence ids. It does not copy `K`, `MinSupport`, `DistanceMetric`, `ReadAfterWrite`, or `UnsupportedValue`, and there is no caller metadata slot and no export helper. `VdmActionMetadata.ToLog` builds the same record and drops the search knobs. The type is already in `PublicAPI.Shipped.txt` against baseline 1.5.9, so the positional constructor and `Deconstruct` must stay.

## Blast radius

- `Nivara.AI.OutcomeDecisionLog` in `src/Nivara.Extensions/AI/OutcomeRecord.cs`. Shipped constructor and `Deconstruct` stay. New members are init-only properties, one overload, and three export methods.
- `Nivara.AI.VdmActionMetadata` in `src/Nivara.Extensions/AI/VdmActionMetadata.cs`. Unshipped. Positional constructor stays. `FromDecision` and `ToLog` gain the four search knobs. `UnsupportedValue` is already positional. Metadata stays off this type because it is attached to MEAI answers.
- Callers of `FromDecision`: `samples/NivaraVdm/Program.cs` and three tests in `tests/Nivara.Tests/Vdm/OutcomeStoreTests.cs`. Existing field mapping must not change. Sample stdout must not change; `NivaraVdmCliArgumentTests` pins the line shape.
- Callers of `ToLog`: `VdmDecisionPolicyTests` (`GetDecisionAsync_EpsilonExplore_KeepsEvidenceAnswerAndReportsAction`, `GetDecisionAsync_IncludeDecisionTrace_AttachesAnswerWithoutSampling`).
- `PublicAPI.Unshipped.txt` only. No `CompatibilitySuppressions.xml`. No shipped-file edit.
- Docs: `docs/DECISION-MODELS.md`, `samples/NivaraVdm/README.md`, `CHANGELOG.md`. Prose only. No new fence and no new `File.cs` citation, so `DocsCoveragePins` should not move.
- No new package reference. No estimator. No connector. No frame explode of evidence against metadata.

## Proposed changes

### Audit properties

Keep the seven-argument constructor. Add init-only properties, validated in the setter so `with` cannot store garbage:

- `int? K` — null, or `>= 0`.
- `int? MinSupport` — null, or `>= 1`. No `MinSupport <= K` cross-check.
- `string? DistanceMetric`, `string? ReadAfterWrite` — null, or non-whitespace.
- `double? UnsupportedValue` — null, or finite.
- `IReadOnlyDictionary<string, string>? Metadata` — null means not supplied. A non-null map is copied into a new ordinal dictionary. Blank keys and null values throw. An empty map stays empty.

Null on a knob means not captured. Do not default `K` to 0.

`FromDecision(stateId, decision)` keeps today's evidence copy and action/propensity/goal mapping, and sets the five knobs from the decision. `Metadata` stays null. New overload `FromDecision(stateId, decision, metadata)` is the only factory that sets the map.

`VdmActionMetadata` gets the same four missing knobs as init-only properties, with the same validation. Its `FromDecision` copies them. `ToLog` sets them plus the existing `UnsupportedValue`, and leaves `Metadata` null. A hand-built metadata record still logs with null knobs.

No `OutcomeOptionSummary`, no `OutcomeEvidence`, no reward, no IPS/SNIPS/ESS.

### Export

`ToJson()` and `ToJsonLines` use `Utf8JsonWriter` in this PascalCase order: `StateId`, `Answer`, `Action`, `ActionProbability`, `Exploratory`, `Goal`, `K`, `MinSupport`, `DistanceMetric`, `ReadAfterWrite`, `UnsupportedValue`, `EvidenceIdsByOption`, `Metadata`. Null scalars are JSON null. Option keys and metadata keys are sorted ordinal on export only. Evidence-id list order is preserved. `ToJsonLines` writes one object per line, with a trailing newline on every line including the last. An empty sequence returns `""`. A null sequence or null entry throws.

`ToFrame` is synchronous, one row per log, input order. Columns, snake_case, fixed order:

`state_id`, `answer`, `action`, `action_probability`, `exploratory`, `goal`, `k`, `min_support`, `distance_metric`, `read_after_write`, `unsupported_value`, `evidence_ids`, `metadata`

Nullable strings use `NivaraColumn.Create`. Nullable numbers use `CreateFromNullable`. `evidence_ids` is the same canonical JSON object as `ToJson` (`{}` when empty, never null). `metadata` is that object, or null. An empty sequence is a zero-row frame with those columns present. Do not explode evidence or metadata.

### Docs

Extend the outcome-logging and evaluation-boundary paragraphs. README row mentions the knobs and the three helpers, and says the sample print format is unchanged. Changelog Added bullet under Unreleased. State that null knobs mean not captured, rewards are joined by evidence id, and export is not an estimator.

## Verification

Ask before any `dotnet test` that was not already authorized. The human authorized the PR test plan. Targeted runs:

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm.OutcomeStoreTests|FullyQualifiedName~Nivara.Tests.Vdm.VdmDecisionPolicyTests"`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` after the doc edit
- `dotnet build src/Nivara.Extensions/Nivara.Extensions.csproj -c Release` so PublicAPI analyzers run
- Pack validation for Extensions if the public surface change needs it: `dotnet pack src/Nivara.Extensions/Nivara.Extensions.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci`

## Planned commits

1. `docs: plan OutcomeDecisionLog audit context in TODO.md`
2. `feat: copy decision knobs into OutcomeDecisionLog`
3. `feat: export OutcomeDecisionLog as JSON and a frame`
4. `docs: document decision-log audit context and export`
5. `docs: remove TODO.md — plan executed` after G2

## G1 notes

Grounded after the plan commit. No new decision. The human already chose the shape and asked to implement it, so implementation proceeds.

- Microsoft Learn: a positional record's synthesized `Deconstruct` extracts only positional parameters. Extra init-only properties stay out of the shipped constructor and `Deconstruct`. `with` copies the record and runs the new setters.
- `Utf8JsonWriter.WriteNumber` for `double` uses StandardFormat `G` on .NET. Non-finite numbers are not valid JSON numbers, so export rejects a non-finite `ActionProbability` instead of calling `WriteNumber`.
- Code-memory impact of `OutcomeDecisionLog` is `FromDecision`, `ToLog`, and the three `OutcomeStoreTests` methods. Sample stdout reads only the existing fields. No test constructs `VdmActionMetadata` on both sides of `Equals`.
