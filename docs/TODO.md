# Plan: VDM shared head seam for VdmDecisionClient (#1908)

## Problem

`VdmDecisionClient` only accepts a concrete `VdmLinearChoiceHead?` and calls
`Predict(ReadOnlyMemory<float>)` against its fixed `Options`. There is no shared
seam for other VDM heads/scorers, and the question/option-aware
`VdmCosineAbstentionChoiceHead` cannot be wired into the client without changing
the client type or adding sample-level glue.

## Proposed changes

1. Introduce a context-aware public head seam in `Nivara.Extensions`:
   - `IVdmChoiceHead.DecideAsync(VdmChoiceContext, CancellationToken)` returning
     `ValueTask<VdmChoiceDecision?>`. `null` means "not applicable; fall back";
     a non-null decision is final (abstention/refusal included).
   - `VdmChoiceOption(string Id, string? Description)`.
   - `VdmChoiceContext` exposing state embedding, state text, `DecisionQuestion`,
     per-call options, and `EmbedTextAsync` backed by the client's `OutcomeStore`.
2. Make `VdmLinearChoiceHead` implement `IVdmChoiceHead` while preserving its
   existing `Predict`/`Options` API and exact behavior. Return `null` when its
   fixed options do not cover the requested option ids.
3. Make `VdmCosineAbstentionChoiceHead` implement `IVdmChoiceHead` via
   `VdmChoiceContext`, lazily embedding the question and options through
   `EmbedTextAsync`. Return `null` when question instructions are missing/blank.
4. Change `VdmDecisionClient` to store `IVdmChoiceHead?` and add a new
   `VdmDecisionClient(OutcomeStore, IVdmChoiceHead, string? = null)` overload.
   Keep the existing concrete linear-head constructor overload source/binary
   compatible.
5. Preserve current decision semantics:
   - Head applicable and returns success -> report requested probabilities as
     observed (no renormalization), metadata `Source="head"`, propagate
     `Calibrated`/`NoneProbability`.
   - Head abstains or chooses none -> refusal with `Source="head"`, preserving
     metadata; never fall back to nearest-outcome evidence.
   - Head returns `null`/not configured -> nearest-outcome fallback; no supported
     evidence -> refusal `Source="nearest_outcome"`.
   - Head wins over nearest-outcome evidence when both are available.
6. Update `src/Nivara.Extensions/PublicAPI.Unshipped.txt`, XML docs, and
   `docs/DECISION-MODELS.md` with the seam and selection/fallback/refusal rules.

## Blast radius

- `src/Nivara.Extensions/AI/VdmChoiceHead.cs`
- `src/Nivara.Extensions/AI/VdmCosineAbstentionChoiceHead.cs`
- `src/Nivara.Extensions/AI/VdmDecisionClient.cs`
- `src/Nivara.Extensions/PublicAPI.Unshipped.txt`
- `tests/Nivara.Tests/Vdm/VdmDecisionClientTests.cs` (additive; existing tests unchanged)
- `docs/DECISION-MODELS.md`
- `tests/Nivara.Tests/Docs` coverage pins if new docs/citations/fences require it.

Downstream callers: `samples/NivaraVdm/Program.cs` keeps compiling through the
existing concrete constructor overload. Existing linear-head tests must remain
green without modification.

## Verification steps

- `dotnet build Nivara.slnx -c Release`
- `dotnet format Nivara.slnx whitespace` then
  `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted tests:
  `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm"`
- Docs tests if `docs/` changed:
  `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- API compat/package validation on PR/CI.

## Planned commits

1. `docs: plan VDM shared head seam in TODO.md`
2. `feat: add shared VDM head seam and wire cosine head`
3. `test: cover VDM head seam selection fallback and refusal`
4. `docs: document VDM head seam and remove executed plan`

## GitHub issues log

- None yet.
