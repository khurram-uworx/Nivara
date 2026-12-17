# Plan: LoRA merge/export model-level numeric parity and exporter coverage (#1872)

## Problem

Issue #1872 audits the merge/export evidence for the weight-rewriting path:

- `tests/Nivara.Tests/AutoDiff/LoraMergedModelExporterTests.cs` has one smoke test that
  uses `rank: 2, alpha: 2f` (scale `1.0`) and a zero template. It never exercises
  `alpha/rank`, never checks `W + (alpha/rank) * (A @ B)`, never loads the exported file
  back into a model, and never covers FFN, non-float storage, or the path overload.
- `MergeAllAdapters` has no direct model-level parity test.
- Module-level merge math is covered (`LoRALinearTests.LoRALinear_Merge_EquivalentToUnmerged`),
  but not the model wiring: slot -> projection mapping, all-layer fan-out, and export/import
  round trip.

The acceptance bar: tests must fail if `alpha/rank` is wrong, if A/B transpose or slot mapping
is wrong, or if the merge lands on the wrong projection; and the exported file must produce
the same logits as the adapted (unmerged) model.

## Proposed changes

All changes are tests plus one test helper. No production code change is planned. If a new
test exposes a real defect, stop and escalate rather than weakening the test.

### 1. Shared deterministic test kit

New file `tests/Nivara.Tests/AutoDiff/LoraMergeTestKit.cs` (internal static helper) providing:

- Fixed tiny config: `vocab 16`, `hidden 8`, `layers 2`, `heads 2`, `kvHeads 1` (kv width 4),
  `intermediate 12`, `maxPositionEmbeddings 16`, `AttentionBias = false`,
  `TieWordEmbeddings = true`. Rank `2`, alpha `5f` => scale `2.5` (non-1).
- `CreateBaseTensors<TWeight>()`: deterministic LCG-filled non-zero weights for every
  model-owned key, with norm weights near `1.0` and projection weights in `[-0.1, 0.1]`.
  Values are stable across runs and differ per projection/layer.
- `CreateArtifact(path, targets)`: canonical `.nva` artifact with per-slot deterministic
  non-zero A `[in, rank]` / B `[rank, out]`, distinct per target and layer, saved in the
  model's slot order (per layer: `q,v` or `gate,up,down`).
- Slot shape mapping matching `LlamaForCausalLM.GetLoraSlotShapes`.
- `ExpectedMergedWeight(...)`: oracle
  `W_merged[j * in + i] = W_base[j * in + i] + (alpha/rank) * sum_k A[i,k] * B[k,j]`.
- `AssertLogitsClose(...)`: absolute + relative bound helper for `ReverseGradTensor<float>`.
- `LoadModel<TModel, TWeight>(tensors)`: `Nivara.Samples.LlamaLoader.Load` with
  `requiresGrad: false` and the shared config.

### 2. Strengthen the exporter tests

`tests/Nivara.Tests/AutoDiff/LoraMergedModelExporterTests.cs`:

- Replace the weak zero-template smoke test with
  `SaveMergedSafeTensors_Qv_ExportsExactMergedWeights`: non-zero base, rank 2 / alpha 5,
  assert every q/v element equals the oracle within `1e-6`, and assert `k/o/gate/up/down`
  are byte-identical to the base template.
- `SaveMergedSafeTensors_Qv_ExportedModelLogitsMatchAdaptedModel`: capture logits from an
  adapted-unmerged model (attach + `LoraCpuApplier.Apply`), export from a fresh model, read
  the SafeTensors back with `SafeTensorsLoader.Read<float>`, load it into a fresh model, and
  assert logits match within a tight bound.
- `SaveMergedSafeTensors_Ffn_ExportsExactMergedWeightsAndLogitParity`: same for
  `gate,up,down`; assert attention projections unchanged and FFN weights match the oracle.
- `SaveMergedSafeTensors_PathOverload_NivaraArtifact_RoutesThroughLoadAuto`: call the
  `string adapterPath` overload with a `.nva` file and assert the merged q/v weights match
  the oracle (proves `LoadAuto` routing).
- `SaveMergedSafeTensors_PathOverload_PeftDirectory_RoutesThroughLoadAuto`: export the
  artifact to a PEFT directory with `PeftLoraAdapterIO.Save(..., Float32)`, call the path
  overload with the directory, and assert merged weights/logits match the adapted model.
  This also exercises the PEFT A/B transpose on import.
- `SaveMergedSafeTensors_HalfWeights_MergedLogitsMatchAdaptedModel`: `TWeight = Half`,
  `TModel = float`; assert the exported model's logits track the adapted model within a
  documented Half-storage bound (merge rounds the delta and sum to Half). Assert exported
  q/v weights match the Half oracle within a Half-appropriate bound.

Keep the existing validation tests (unsupported dtype, missing key, shape mismatch,
template-only key, tied `lm_head`, expected base/targets mismatch, repeated export,
pre-existing adapters) as-is; they cover #1871's validate-before-mutate contract.

### 3. `MergeAllAdapters` model-level parity

`tests/Nivara.Tests/AutoDiff/LlamaCausalLMTests.cs`:

- `MergeAllAdapters_Qv_MatchesUnmergedLogitsAndMergesEverySlot`: load with the kit, attach
  q/v, apply the artifact, capture logits, assert adapters are unmerged, call
  `MergeAllAdapters()`, assert every q/v adapter reports `IsMerged`, assert k/o/FFN adapters
  remain null, assert q/v weights match the oracle, and assert logits match the unmerged
  capture. Call `MergeAllAdapters()` again to pin idempotence.
- `MergeAllAdapters_Ffn_MatchesUnmergedLogitsAndMergesEverySlot`: same for `gate,up,down`.

## Verification

1. Build the test project: `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release`.
2. Targeted acceptance run:
   `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~LoraMergedModelExporterTests|FullyQualifiedName~LlamaCausalLMTests"`.
3. Formatting: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.
4. Confirm no `docs/` change other than the plan file, so `DocsCoveragePins` and the docs
   gates are unaffected. If the plan file changes the doc scan (it is excluded), re-check.
5. Do **not** run the full suite unprompted.

## Planned commits

1. `docs: plan LoRA merge/export parity coverage in TODO.md`
2. `test: add deterministic LoRA merge test kit`
3. `test: assert merged export weights and exported-model logit parity`
4. `test: cover FFN, path overload, and Half merged export`
5. `test: cover MergeAllAdapters model-level parity`
6. Any fix commit required by a failing test (diagnose first; do not relax assertions).
7. `docs: remove TODO.md — plan executed` after both G2 reviews clear.

## Blast radius

- Files: `tests/Nivara.Tests/AutoDiff/LoraMergeTestKit.cs` (new),
  `tests/Nivara.Tests/AutoDiff/LoraMergedModelExporterTests.cs`,
  `tests/Nivara.Tests/AutoDiff/LlamaCausalLMTests.cs`.
- Symbols under test: `LoraMergedModelExporter.SaveMergedSafeTensors` (both overloads),
  `LlamaForCausalLM.MergeAllAdapters`, `LoRALinear.Merge`, `LoraCpuApplier.Apply`,
  `SafeTensorsLoader.Read`, `PeftLoraAdapterIO.Save/Load`.
- Downstream callers: tests only; no production surface changes. No public API changes, so
  `PublicAPI.*` and package validation are unaffected.
- Existing tests that must stay green: all current `LoraMergedModelExporterTests` validation
  cases and `LlamaCausalLMTests` attach/export cases.

## G1 grounding notes

- microsoft-learn: `T.CreateChecked` performs checked-range conversion but does **not**
  guarantee exact representation; `Half`/`BFloat16` narrow conversions round. This is why the
  Half export test asserts a documented storage-rounding bound instead of exact equality.
- microsoft-learn: `BFloat16` is .NET 11 `System.Numerics` and is not an IEEE-defined format;
  the test kit therefore uses `Half` for the narrow-storage case and avoids bit-pattern
  assumptions.
- code-memory: `LoraMergedModelExporter` and `MergeAllAdapters` have no downstream production
  dependencies indexed; only test symbols reference them. Blast radius is test-only.

## GitHub issues log

- No issues created yet. Create one immediately if implementation surfaces deferred work or a
  concern outside this plan, and record the number here.
