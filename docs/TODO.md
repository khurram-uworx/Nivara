# Plan: NivaraVdm pluggable choice heads (#1927)

Branch: `khurram/1927` off `main` (`37fe6a28`).

As each task executes, if deferred work or a concern appears outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record it in the log below. Do not hold it in memory.

## GitHub issues log

- (none yet)

## Problem

`#1908` / PR `#1923` added `IVdmChoiceHead` and `VdmDecisionClient(OutcomeStore, IVdmChoiceHead, ...)`. Docs and unit tests cover the seam. `samples/NivaraVdm` still serves only `VdmLinearChoiceHead`. The Silk cosine score in `Program.cs` calls `Score` directly and is not injected into the client. Library users have no runnable sample of cosine, a custom head, or a custom AutoDiff head through `VdmDecisionClient`.

Out of scope: a trainable multi-agent organization. No library API change. No `docs/*.md` edit other than this plan file (excluded from the doc scan).

## Grounding (G1)

- Decision answers stay on `Microsoft.Extensions.AI` (`ChoiceDecisionAnswer`, `UnansweredDecisionAnswer`, `DecisionRequest`, `ChoiceDecisionQuestion`). Learn search also returns the Azure OpenAI Decisions API (`DecisionsChoiceAnswer` / `DecisionsRefusalAnswer`). That is a different surface. Do not use it. The sample already references `Microsoft.Extensions.AI`.
- `TensorPrimitives.SoftMax(ReadOnlySpan<float>, Span<float>)` is the public softmax (`System.Numerics.Tensors`, .NET 11). Docs say exact results may differ across OS/architecture. `VdmChoicePolicy.Softmax` is `internal`, so the sample cannot call it. Inference probabilities in the learned head use `TensorPrimitives.SoftMax`. The CLI test must not pin cross-machine probability digits. Same-runtime repeat of the printed lines is the determinism check, matching `NivaraVdmCliArgumentTests`.
- Training uses public Nivara AutoDiff only: `Linear<float>`, `KaimingUniformInitializer<float>(seed)`, `Adam<float>`, `CrossEntropyLoss<float>`, `GradientUtils.Grad()`, `ReverseGradTensor<float>.FromMatrix`. `GradTensor.AsSpan()` is internal; parameter summaries use the public indexer and `Length`. Scalar loss is `loss[0]`, the same public indexer `VdmLinearChoiceHead` already uses from Extensions.
- `VdmDecisionMapping.ContentsToText` is internal. Question text in the custom head reads `DecisionQuestion.Instructions` as `TextContent`. Option text is already `VdmChoiceOption.Description`.
- Head refusal classification is fixed: `Choice` of `none`/`no_match` with `Confidence <= NoneProbability` is `natural_none`; any other abstention is `threshold`. The custom refusal sets `Abstained` and `AbstentionThreshold` without a none choice so metadata reports `threshold`.

No grounding decision needs a human. Scope matches the approved plan.

## Blast radius

- `samples/NivaraVdm/Program.cs` — new early-exit flag after `--decision-log`, before the 300-epoch served-head train. Existing modes and `/v1/systemone` stay on `VdmLinearChoiceHead`.
- `samples/NivaraVdm/ChoiceHeadDemo.cs` — new sample-local heads and the mode runner. Not a library type.
- `samples/NivaraVdm/README.md` — document `--choice-heads`. No new `File.cs::Symbol` citation, so `DocsCoveragePins` should not move.
- `tests/Nivara.Tests/Samples/NivaraVdmCliArgumentTests.cs` — coverage for the new mode. Not `InferenceCliArgumentTests` (that fixture is `samples/NivaraInference`).

Downstream: none. No public symbol changes. Existing VDM unit tests should be untouched. `--benchmark`, `--space-ops`, `--space-ops-tools`, and `--decision-log` remain earlier and win if combined with `--choice-heads`.

## Proposed changes

Add `--choice-heads`. It requires the existing `--embedder` guard, builds the same outcome store, prints greppable lines, and exits before head training and the endpoint.

Three clients, one store:

1. Zero-shot cosine. CPU: `VdmCosineAbstentionChoiceHead.Heuristic(dimensions)`. `--silk`: `SilkVdmCosineAbstentionChoiceHead` (`HeadId` `silk-cosine`). Requests:
   - Billing overlap copied from `GetDecisionAsync_CosineHead_WiresThroughSharedSeam` so hash selects `billing`, `Source=head`, `HeadId=cosine`.
   - Blank instructions → nearest-outcome fallback, `FallbackReason=missing_question`.
   - A `no_match` option → `FallbackReason=none_label`.
2. Custom `KeywordMarginChoiceHead : IVdmIdentifiedChoiceHead`, `HeadId=keyword-margin`.
   - Instructions that name a team, state overlapping that description → `ChoiceDecisionAnswer`, `Source=head`.
   - Instructions containing the token `defer` → `ReportNotApplicable(FallbackReasonNotApplicable)` and `null` → nearest-outcome fallback.
   - Instructions containing the token `abstain` → non-null abstention with `AbstentionThreshold`, final `UnansweredDecisionAnswer`, `Source=head`, `AbstentionReason=threshold`. No fallback.
3. `SampleLearnedChoiceHead : IVdmIdentifiedChoiceHead`, `HeadId=sample-linear`. Owns a seeded `Linear<float>` (bias on, Kaiming seed 1), `Adam<float>(0.05f)`, `CrossEntropyLoss<float>(Reduction.Mean)`. Trains inside `GradientUtils.Grad()` on frozen store embeddings of the six train seeds (not `acct-3`/`bill-3`/`ship-3`). Embeddings are not updated. Prints the query decision, `loss`, and `bias0` before training and after. Stays CPU even when `--silk` is set. Epoch count starts at 80; raise only if a Release hash run does not show a loss drop.

Printed lines use invariant culture and a stable prefix `choice-heads `. Completion line: `--choice-heads: demo complete.`

Do not change the served endpoint. Do not add a gated docs snippet.

## Verification

Ask is already granted for this plan's targeted checks (user: test the PR test plan). Do not start the full suite.

1. `dotnet build Nivara.slnx -c Release` (or at least the sample + test project).
2. `dotnet run --project samples/NivaraVdm -c Release -- --choice-heads --embedder hash`
3. `dotnet format Nivara.slnx whitespace` then `--verify-no-changes --no-restore`.
4. `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~NivaraVdmCliArgumentTests"`
5. `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm"` only if a library file changed. This plan should not change `src/`.

CLI assertions:

- `--choice-heads` without `--embedder` fails with `Missing required --embedder` and does not print `choice-heads`.
- `--choice-heads --embedder hash` exits 0, does not serve, repeats identical `choice-heads ` lines, and pins cosine `selected=billing` / `source=head` / `headId=cosine`, both fallback reasons, custom decide/defer/refuse metadata, and a finite learned loss that dropped.

## Planned commits

1. `docs: plan choice-head sample in TODO.md` (this file).
2. Add `--choice-heads` and the sample-local heads.
3. Document the mode in `samples/NivaraVdm/README.md`.
4. Cover the mode in `NivaraVdmCliArgumentTests`.
5. Fix commits only if verification fails.
6. After G2, `docs: remove TODO.md — plan executed`.
