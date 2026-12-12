# Plan: VDM as in-process MEAI IDecisionClient (khurram/vdm)

## Problem

`samples/NivaraVdm` composes MEAI + MEVD + Nivara AutoDiff into a Venn-style Vector Decision Model (VDM) but only exposes decisions via a hand-rolled SystemOne-shaped HTTP endpoint and sample-local types. With the MEAI decision abstraction (`IDecisionClient`, MEAI001, `Microsoft.Extensions.AI.Abstractions` 11.1.0, dotnet/extensions #7795/#7796/#7999) now in place and already consumed by the repo, the VDM can be exposed as an in-process `IDecisionClient` — a local decision maker over enterprise vectors — and the reusable VDM engine pieces can be promoted to `Nivara.Extensions` so they are a supported Nivara.AI surface rather than sample-only code.

## Decisions (confirmed with human)

- Promote the VDM in-process `IDecisionClient` **and** the VDM engine pieces to `src/Nivara.Extensions` (`Nivara.AI` namespace). `HashEmbeddingGenerator` stays in samples.
- Use MEAI abstraction types as the interchange; no new engine-side decision types.
- Support `Choice`, `Binary`, and `Score` question kinds. Abstention / cannot-decide → `UnansweredDecisionAnswer` with `Reason = Refusal` (in-band; other answers preserved). Honor per-question option restriction (SystemOne-style criteria).
- Laya in-process client stays in `samples/NivaraInference` (no move).

## Proposed changes

1. **Move VDM engine pieces to `src/Nivara.Extensions/AI/`** (namespace `Nivara.AI`):
   - `OutcomeRecord.cs` (`OutcomeRecord`, `EmbeddingProfile`, `OutcomeEvidence`, `NearestOutcomeDecision`)
   - `OutcomeStore.cs` (MEVD search + NivaraFrame reduction; no behavior change)
   - `VdmChoiceHead.cs` (`VdmLinearChoiceHead`, `LabeledExample`, `VdmChoiceDecision`, `TrainingSummary`)
   - Remove the sample copies from `samples/Nivara.Samples/Vdm/` (keep `HashEmbeddingGenerator.cs` there).
   - Update `samples/NivaraVdm/Program.cs` and `tests/Nivara.Tests/Vdm/VdmSampleTests.cs` to `using Nivara.AI;` (keep `using Nivara.Samples.Vdm;` for `HashEmbeddingGenerator`).

2. **Add `VdmDecisionClient : IDecisionClient`** in `src/Nivara.Extensions/AI/VdmDecisionClient.cs`:
   - Ctor: `(OutcomeStore store, VdmLinearChoiceHead? head = null, string? defaultModelId = null)` (store owns embedding/profile).
   - `GetDecisionAsync`: validates request has state or non-empty contents (`ArgumentException`); flattens state/contents to text (string JSON state -> text, null/undefined -> empty, other JSON -> raw text; `TextContent` contents appended; other content -> `NotSupportedException`); embeds once per request; returns one answer per question in request order.
   - Decision path per question (MEAI contract, #7795):
     - **Choice**: candidate ids are the option set (per-question restriction). If a head is present and every candidate id is a head option, take head probabilities for those candidate ids (reported as observed, not renormalized) and select the max; else fall back to nearest-outcome over those candidate ids. Probabilities are reported per candidate id; missing evidence yields a 0 probability entry (observed) but unsupported/no-evidence -> `UnansweredDecisionAnswer(DecisionKind.Choice, Reason=Refusal)`.
     - **Binary**: fixed engine option ids `true`/`false`. Map to the same decision path over `["true","false"]`; answer is `BinaryDecisionAnswer(questionId, trueProbability)` where `trueProbability` is the probability of `true` (0 when absent). If the engine cannot decide those options (no evidence/support) -> `UnansweredDecisionAnswer(DecisionKind.Binary, Reason=Refusal)`.
     - **Score**: option ids = ordered level ids. Map to the same decision path over level ids; answer is `ScoreDecisionAnswer(questionId, score, probabilities)` with per-level `DecisionProbability` list (level-id keyed) and `score` = expected level position (weighted by level position over reported probabilities, normalized by their total; same semantics as `ScoreDecisionAnswer.GetExpectedScore`). If cannot decide -> `UnansweredDecisionAnswer(DecisionKind.Score, Reason=Refusal)`.
   - Abstention rule: when the selected outcome is `none`/`no_match` OR the option set has no supported evidence (nearest_outcome answer is "none"/unsupported), return `UnansweredDecisionAnswer` with `Reason = DecisionUnansweredReason.Refusal` (keeps the question's Kind). Other answers in the batch are preserved.
   - `GetService` exposes `DecisionClientMetadata` (ProviderName="nivara-vdm", SupportedKinds binary|choice|score) / self / null for keyed.
   - `Dispose`: no-op (store/head owned by caller, matching how samples compose them).

3. **State/contents flattening**: add a small internal/static helper (`VdmDecisionMapping.StateToText(DecisionRequest)`) in Extensions reusing the MEAI-aligned flattening rules (string JSON state -> text, null/undefined -> empty, other JSON -> raw text; `TextContent` contents appended; other content -> `NotSupportedException`). No new engine-side types.

4. **Public API / docs**:
   - Add moved/new public types to `src/Nivara.Extensions/PublicAPI.Unshipped.txt`.
   - Update `docs/DECISION-MODELS.md` VDM section to mention the in-process `IDecisionClient` surface.
   - No ADR change; no new dependency; MEAI.Abstractions already referenced.

## Blast radius

- **Moved (source) but same behavior**: `OutcomeStore`, `VdmLinearChoiceHead`, `OutcomeRecord`/records — move only, namespace `Nivara.Samples.Vdm` -> `Nivara.AI`. Downstream: `samples/NivaraVdm/Program.cs`, `tests/Nivara.Tests/Vdm/VdmSampleTests.cs` (namespace update). `HashEmbeddingGenerator` remains `Nivara.Samples.Vdm`.
- **New public surface (Nivara.Extensions)**: `VdmDecisionClient` (+ moved VDM types now public in Extensions). Gated by PublicApiAnalyzers/PublicAPI.Unshipped.txt.
- **No change** to `Nivara.Samples.Inference.NivaraLayaDecisionMapping`, `NivaraInference.NivaraLayaDecisionClient`, core Nivara, or Silk.
- **Tests**: `tests/Nivara.Tests/Vdm/VdmSampleTests.cs` (updated imports) + new `VdmDecisionClient` tests (choice/binary/score, subset restriction, abstention/refusal, validation, unsupported content).

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before committing/pushing).
- `dotnet build Nivara.slnx -c Release` (PublicApi/pack-surface sanity).
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Vdm"`.
- Docs/snippet gate when docs change: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (and revise DocsCoveragePins if required per coupling rules).

## Planned commits

1. `docs: plan VDM IDecisionClient promotion in TODO.md`
2. `refactor: move VDM engine pieces to Nivara.Extensions AI`
3. `feat: add VdmDecisionClient MEAI in-process decision adapter`
4. `test: cover VdmDecisionClient choice/binary/score and abstention`
5. `docs: document VDM decision client surface`
6. `docs: remove TODO.md — plan executed` (only after G2 clears)

## Grounding (G1) — completed

- MEAI decision contract confirmed from shipped `Microsoft.Extensions.AI.Abstractions` 11.1.0 local package XML (`.../lib/net11.0/Microsoft.Extensions.AI.Abstractions.xml`) and dotnet/extensions PR #7795 (merged 2026-12-05): one answer per question in request order; each answer keeps the question's `Kind`; abstention is in-band `UnansweredDecisionAnswer(questionId, kind)` with `Reason=Refusal`; probabilities reported as observed (not renormalized, may be partial/any order); `BinaryDecisionAnswer(questionId,trueProbability)`; `ScoreDecisionAnswer(questionId, score?, probabilities)` + `GetExpectedScore(question)` (weights by level position, ignores unknown ids, order-independent); request must provide state or contents; unsupported content -> `NotSupportedException`; provider-output-mapping failure -> `InvalidOperationException`; transport/provider exceptions propagate. Microsoft Learn has no .NET IDecisionClient doc yet (search confirmed), so package XML + PR + in-repo usage are the authoritative sources.
- No new NuGet dependency: `src/Nivara.Extensions/Nivara.Extensions.csproj` already references `Microsoft.Extensions.AI.Abstractions`; `Directory.Packages.props` pins 11.1.0.
- `Nivara.AI` is the established Extensions AI namespace (all existing files under `src/Nivara.Extensions/AI/`).
- Blast radius (grep, excluding obj): VDM engine types referenced only by `samples/Nivara.Samples/Vdm/{OutcomeRecord,OutcomeStore,VdmChoiceHead}.cs`, `samples/NivaraVdm/Program.cs`, `tests/Nivara.Tests/Vdm/VdmSampleTests.cs`. `HashEmbeddingGenerator` stays in samples and is referenced by sample/tests. `EmbeddingProfile` name collides in text search only with `EmbeddingGemma2EmbeddingProfile` (different type) — no symbol collision.
- G1 decision/red-flag check: no unresolved design decision or red flag remains; the binary/score mapping and abstention semantics are grounded in the MEAI contract above. Implementation may proceed.

## GitHub issues log

- (none yet — create immediately if deferred work/concern is found during execution)

## Follow-ups (post-implementation, per user request)

- Review branch changes and revise DocsCoveragePins if required.
- Push and create PR (human-confirmed by user request in this session).
- Test branch changes / PR test plan and fix any identified issue.
- When all issues sorted: update PR description marking things are dandy; add concluding PR comment what was tested and how.