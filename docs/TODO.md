# Plan: #1830 — Route NivaraVdm sample /v1/systemone through VdmDecisionClient

## Problem

PR #1829 promoted VDM engine pieces to `Nivara.AI` and added `VdmDecisionClient : IDecisionClient`. The `samples/NivaraVdm` sample still serves a hand-rolled SystemOne-shaped `/v1/systemone` JSON endpoint that maps requests directly to `OutcomeStore`/`VdmLinearChoiceHead`. This duplicates mapping/decision logic and means the sample endpoint does not exercise/demonstrate the promoted MEAI client.

Issue: https://github.com/khurram-uworx/Nivara/issues/1830

## Decisions (from human)

- Refusal/abstention: return an explicit abstained/error shape (do not silently pick best when the client refuses).
- Plumb configurable knob(s) for nearest-outcome decision parameters.
- Expose/preserve head metadata another way (not by bypassing the client).

## Proposed changes

### 1. `VdmDecisionClient` — configurable nearest knobs (`src/Nivara.Extensions/AI/VdmDecisionClient.cs`)

- Add init-only properties to `VdmDecisionClient` (non-breaking, no constructor signature change):
  - `public int NearestK { get; init; } = 5;`
  - `public int MinSupport { get; init; } = 1;`
  - `public string Goal { get; init; } = "maximize";`
- Pass `NearestK`, `MinSupport`, `Goal` to `store.DecideNearestOutcomeAsync(...)` in the nearest-outcome fallback path.
- Store validates ranges; keep behavior consistent (no extra validation beyond what store already enforces).

### 2. `VdmDecisionClient` — preserve/expose VDM metadata (`src/Nivara.Extensions/AI/VdmDecisionClient.cs`)

- Add `VdmDecisionMetadata` record (public, in `Nivara.AI`) carrying VDM-specific decision metadata:
  - `bool Calibrated`, `double NoneProbability`, `bool Abstained`, `double Confidence`, `string Source` (`"head"` or `"nearest_outcome"`).
- Add well-known `AdditionalProperties` keys (const strings) and helper:
  - `public static bool TryGet(DecisionAnswer answer, out VdmDecisionMetadata? metadata)`
  - internal/static helper to attach metadata to an answer's `AdditionalProperties`.
- When `VdmDecisionClient` produces answers:
  - head path (choice): attach metadata from `VdmChoiceDecision` (`Calibrated`, `NoneProbability`, `Abstained`, `Confidence`, `Source="head"`).
  - nearest path (distribution produced): attach metadata (`Calibrated=false, NoneProbability=0, Abstained=false, Confidence=maxProbability, Source="nearest_outcome"`).
  - refusal (`UnansweredDecisionAnswer`): attach metadata (`Calibrated=false, NoneProbability=0, Abstained=true, Confidence=0.0, Source` reflecting evaluated path where known; default `"nearest_outcome"`). Mark abstained.
- This keeps MEAI `GetDecisionAsync` as the decision path while making head metadata available to adapters (sample endpoint) without bypassing the client.

### 3. Sample endpoint adapter (`samples/NivaraVdm/Program.cs`)

- Create `VdmDecisionClient` as serve-time decision path (wrapping `serveStore` + `serveHead`), configured with `NearestK = 3` to preserve the sample's previous nearest fallback behavior and surface the knob. Default model id `"nivara-vdm"`.
- Replace hand-rolled decision block in `/v1/systemone` handler:
  - Keep request parsing/shape (`state`, `questions` object).
  - Keep unsupported-question-type guard (`type != choice` => existing error payload).
  - For each choice question: build `ChoiceDecisionQuestion` with `DecisionCandidate` per criteria entry (exclude `no_match`; default to `options` when criteria missing/empty) preserving names/descriptions.
  - Build `DecisionRequest` with `State = JsonSerializer.SerializeToElement(stateText)` and the choice question.
  - Call `await decisionClient.GetDecisionAsync(request, cancellationToken: http.RequestAborted)`.
  - Map result to existing sample response shape:
    - `ChoiceDecisionAnswer` => `choice=SelectedCandidateId`, `confidence` from `VdmDecisionMetadata` (fallback selected probability), `probabilities` as dictionary from answer probabilities, `venn={calibrated, none_probability, abstained}` from metadata.
    - `UnansweredDecisionAnswer` => explicit abstained/error shape (per human decision): stable fields `type="choice"`, `choice=null`, `confidence=0.0`, `probabilities` as zeros for requested options, `venn={calibrated:false, none_probability:1.0, abstained:true}`, `error="refused"`, `refusalReason=<reason>`.
  - Echo `model`/`state` as before.
- Remove dead local `NearestToChoice` helper if no longer used.
- Keep demo/benchmark paths unchanged (they intentionally show direct store/head usage).

### 4. Docs (`samples/NivaraVdm/README.md`)

- Update architecture / "Nivara APIs demonstrated" / limitations text to note endpoint routes through `VdmDecisionClient` (MEAI decision path) and preserves SystemOne-shaped JSON.
- Document explicit abstained/error response shape for refusal/no-evidence.
- Keep the documented curl example unchanged.

### 5. Public API / tests

- Update `src/Nivara.Extensions/PublicAPI.Unshipped.txt` for new public members (`VdmDecisionClient.NearestK/MinSupport/Goal`, `VdmDecisionMetadata` + helpers/constants as chosen).
- Update/add tests:
  - `VdmDecisionClientTests`: metadata attached on head choice answer; metadata attached on refusal; nearest-knob is honored (observable via nearest path behavior / configured k).
  - Consider a small mapping-focused test only if an adapter helper is extracted (avoid ASP.NET test harness).
- Revise `DocsCoveragePins` if required by doc/citation changes (review before G2).

## Blast radius

- `src/Nivara.Extensions/AI/VdmDecisionClient.cs` — public API addition (init properties + metadata type/helpers). Existing behavior preserved by defaults (`NearestK=5, MinSupport=1, Goal="maximize"`).
- `src/Nivara.Extensions/PublicAPI.Unshipped.txt` — new API entries.
- `samples/NivaraVdm/Program.cs` — sample endpoint path only; demo/benchmark unchanged.
- `samples/NivaraVdm/README.md` — docs only.
- `tests/Nivara.Tests/Vdm/VdmDecisionClientTests.cs` — additive tests.
- Possible `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` only if doc/citation counts change.

No core `Nivara` changes. No existing `VdmDecisionClient` behavior change except additive metadata/properties.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet build Nivara.slnx -c Release`
- Targeted tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Vdm"`
- Docs gate if docs changed: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- Manual smoke per issue: run sample with `--embedder hash` and confirm README curl example returns expected shape/choice. Also confirm refusal case returns explicit abstained/error shape.

## Planned commits

1. `docs: plan #1830 VdmDecisionClient sample routing`
2. `feat: add VDM decision metadata and nearest knobs`
3. `refactor: route NivaraVdm endpoint through VdmDecisionClient`
4. `docs: update NivaraVdm README for MEAI decision path` (if needed separate)
5. `docs: remove TODO.md — plan executed` (after G2 clears)

## GitHub issues log

- [ ] #1830 — NivaraVdm sample: route SystemOne endpoint through VdmDecisionClient (this plan)

## Notes

- As each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record it here.
- Grounding (G1): MEAI `AdditionalProperties` exists on `ChoiceDecisionAnswer`/`DecisionAnswer`/`DecisionResponse`/`UnansweredDecisionAnswer` in `Microsoft.Extensions.AI.Abstractions` 11.1.0 (confirmed by reflection). This is an appropriate provider-metadata carrier consistent with MEAI patterns.
- Runtime probe: no new Tensor/.NET type member assumptions; API surface is MEAI abstractions already in use.
EOF
