# Silk-native VDM heads (#1913)

Issue #1913 proposed documenting the CPU-only head boundary and deferring a Silk path until a measured bottleneck. That deferral is overridden: NivaraVdm is a showcase, so both heads get a real Silk path now. The issue's honesty rules stay: explicit selection, loud OpenCL failure, no silent CPU fallback, a stated parity bound, and no speedup claim. Per-call head math is a few thousand FMAs; launch overhead will dominate. This is a showcase, not a throughput recommendation.

## GitHub issues log

- [ ] #1913 — VDM heads are CPU-only today; this plan implements the Silk showcase the issue deferred (existing issue, not a new one)

Create a GitHub issue immediately when deferred work or a concern appears, and record its number here. Do not hold it in memory. Follow-up suggestions at the end of the work are shared with the human before any new issue is opened.

## Problem

- `VdmLinearChoiceHead` trains and predicts with CPU AutoDiff (`Linear<float>`, `CrossEntropyLoss<float>`, `Adam<float>`).
- `VdmCosineAbstentionChoiceHead` scores with CPU `TensorPrimitives` dots and normalization.
- `samples/NivaraVdm` already runs MiniLM and EmbeddingGemma-2 readers on Silk, and `--silk` already switches SpaceOps. The trained head, the with-none head, calibration, the benchmark, and the served client stay on CPU.
- `docs/SILK-PARITY.md` has no VDM head row. The sample README still lists a Silk head as future work.

## Proposed changes

CPU heads stay the default and the numeric reference. Do not dispatch them to Silk. Do not route this through CLBlast or `IDeviceBlasContext` (ADR-013: Silk remains the model-specific seam).

### 1. `SilkVdmLinearChoiceHead` (`Nivara.Silk`)

Public, sealed, `IVdmChoiceHead`, `IDisposable`. Borrows a caller-owned `SilkRuntime` and does not dispose it. Null runtime throws `ArgumentNullException`. F32 only. No BF16, FP16, or quantization.

Constructor matches the sample's seeded CPU constructor: dimensions, options, `weightSeed`, learning rate, `includeNone`, temperature, abstention threshold. Initial weights come from `KaimingUniformInitializer<float>(weightSeed)` on the host (bias zero), then upload. Do not reimplement Kaiming on the device. Also accept an uploaded CPU layout (`[out, in]` plus bias) so parity tests can copy `VdmLinearChoiceHead` weights.

Device layout matches `GpuTextLinearClassifier`: weight stored `[in, out]`, so the CPU `[out, in]` matrix is transposed once at upload. Forward is `SilkLauncher.GemmEpilogue` on `SilkKernels.GemmBias`. `gemm_row4` already bounds-checks columns, so 3–4 classes are valid. Backward follows the classifier: mean cross-entropy input gradient at scale `1/batch` (CPU `CrossEntropyLoss` mean divides by batch size; per-example training is batch 1, scale 1), `ColSum` for bias, `GemmTn` for `dW = xᵀ·dZ`, then `SilkLauncher.AdamUpdate` with weight decay 0. Silk `adam_update` hardcodes β1=0.9, β2=0.999, and the zero-decay branch. CPU `Adam<float>(learningRate)` uses those same defaults and weight decay 0. Bias corrections are `1-β^t`, computed on the host, one shared step counter. Moments are zeroed at construction and stay resident. `Train` does not reset them, so repeated `Train` calls continue the trajectory the way the CPU optimizer does.

`Train(examples, epochs)` is one Adam step per example, in order, no shuffle. `Train(examples, epochs, batchSize)` is the CPU mini-batch trajectory: contiguous batches, shorter tail, no shuffle. `batchSize == 1` is the per-example path. Loss reported for the last epoch is the mean per-example cross-entropy, matching `TrainingSummary`.

`Predict`, `DecideAsync`, temperature, abstention, `CalibrateTemperature`, `SelectAbstentionThreshold`, and `EvaluateCalibration` use the same host policy as the CPU head over downloaded logits. `DecideAsync` returns null when the requested option ids are not a subset of the head options. `IsCalibrated` means a temperature fit was applied, not ECE certification.

### 2. `SilkVdmCosineAbstentionChoiceHead` (`Nivara.Silk`)

Public, sealed, `IVdmChoiceHead`. Borrows `SilkRuntime`. Heuristic only: `HasNoneMlp` stays false, none logit stays the constant intercept. No none MLP.

`Score` runs the characteristic math on device: center the question and each option by the option centroid, `L2Normalize`, then dots via `GemmNt` (state against the centered option matrix) scaled by `1/headTemperature`. The centroid of a handful of option vectors is a host reduction unless an existing subtract/mean kernel already does it; do not add a kernel for a 3-vector mean. Softmax, threshold, and `CalibrateTemperature` stay on the host over the downloaded logits, reusing `VdmTemperatureFit`. `DecideAsync` still embeds question and option text through the context callback, then scores on Silk. Zero or non-finite norms throw, matching the CPU head.

### 3. Shared host policy

Move the CPU head's softmax, threshold resolution, temperature fit wrapper, abstention-threshold selection, and calibration diagnostics into one internal helper in `Nivara.AI` so the Silk heads call the same algorithm. CPU method signatures and results stay unchanged. This is a behavior-preserving move, committed on its own, with the existing VDM tests as the guard.

### 4. Sample

`--silk` already constructs `SilkRuntime` and fails if OpenCL is missing. Do not catch that and fall back. When the flag is set, train, predict, the with-none head, the benchmark, and the served `VdmDecisionClient` use the Silk heads. Without `--silk`, the head stays CPU even when `--embedder minilm` or `embeddinggemma2` already runs the reader on Silk. Those are separate knobs.

Dispose every Silk head before the borrowed runtime is disposed, including the `--no-serve` and `--benchmark` returns. The served head and the with-none head must not dispose the shared runtime.

Print the backend in the head decision line. Hash plus `--silk` is the no-weights showcase.

### 5. Docs and public surface

- `samples/NivaraVdm/README.md`: replace the future-work Silk head line. State the boundary, the loud failure, and that this is not a speed claim.
- `docs/SILK.md` public API table: one new row. Do not restructure the table.
- `docs/SILK-PARITY.md`: add inference and training rows to the existing tables. Status **Supported (best-effort / documented limits)**. Not a release claim. F32 only. Calibration and threshold are host by design. Mention NivaraVdm on the existing `--silk` knob row. Precision, quant, flash-decode, and KV cache stay N/A. Do not remove tokens pinned by `SilkParityContractGateTests`.
- `docs/SILK-PARITY-EVIDENCE.md`: map the new rows to the tests.
- `docs/DECISION-MODELS.md` section 3: one paragraph. No new fenced csharp block and no new source citation.
- `CHANGELOG.md` Unreleased Added: the two public types and the sample flag.
- `PublicAPI.Unshipped.txt`: the new public members. Not a break of the CPU heads.

### Out of scope

- CLBlast / `IDeviceBlasContext`.
- BF16, FP16, quantization, none-MLP.
- Changing CPU head algorithms or the reader Silk path.
- A speedup claim, an agent-run benchmark, or a release-evidence bundle.
- Bit-identical 300-epoch weights.

## Parity contract

- Identical uploaded weights: logits within `2e-4` of the CPU head, same argmax. This is the GPU text-classifier summation-order bound, not bit identity.
- One Adam step, same seed or same uploaded weights, weight decay 0: weights within a bound measured against `Adam<float>`, not a guessed constant. Start from the classifier gradient bound `5e-4` and tighten only if the measured step is inside it.
- Hash fixture after the sample's 300-epoch run: same served choice as the CPU head. That is a decision check, not a weight-identity check.
- Cosine: logits within `2e-4`, same argmax and abstention on the fixture. Zero-norm inputs still throw.

## Verification

Ask is already covered for the post-PR test pass. During implementation, build before each commit. Targeted tests, not the full suite:

- `dotnet build Nivara.slnx -c Release`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm"`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkVdm|FullyQualifiedName~SilkParityContractGateTests"`
- Docs filter if `docs/` changes: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`

GPU tests use `[Category("Gpu")]` and `Assert.Ignore` when OpenCL is missing, matching `SilkSpaceOpsTests`. No timing assertions.

## Blast radius

- New types: `Nivara.Silk.SilkVdmLinearChoiceHead`, `Nivara.Silk.SilkVdmCosineAbstentionChoiceHead`. Callers: the NivaraVdm sample and new tests. Downstream of `IVdmChoiceHead`: `VdmDecisionClient` already accepts any head; no client change required if `DecideAsync` matches the CPU applicability rules.
- Moved host policy: every caller of `VdmLinearChoiceHead.Predict` / `CalibrateTemperature` / `SelectAbstentionThreshold` / `EvaluateCalibration` and `VdmCosineAbstentionChoiceHead.Score` / `CalibrateTemperature`. Existing tests in `tests/Nivara.Tests/Vdm/` are the guard. No signature change.
- Sample `Program.cs`: `--silk` changes which head type is constructed. Default (no flag) stays CPU. `--space-ops` behavior stays.
- Docs pins: no new `docs/*.md` file, no new citation, no new fenced csharp block. `docs/TODO.md` is scan-excluded. Pins should not move. Re-check at G2.
- Public API: additive Unshipped entries only. Package validation is the pre-push check, not a per-commit check.

## Planned commits

1. `docs: plan Silk-native VDM heads in TODO.md`
2. `docs: record G1 grounding for Silk-native VDM heads` — only if grounding amends the plan
3. Share the CPU head decision policy without changing results
4. Add `SilkVdmLinearChoiceHead` and its parity tests
5. Add `SilkVdmCosineAbstentionChoiceHead` and its parity tests
6. Wire NivaraVdm `--silk` to the Silk heads
7. Document the showcase boundary and the parity rows
8. Fix commits only if a review or test finds a gap

## Grounding notes

Grounded after the plan commit, before implementation. No new decision.

- Microsoft Learn documents `TensorPrimitives.Dot`, `Subtract`, `Multiply`, and `SumOfSquares` on `ReadOnlySpan<float>`. Remarks say exact results may differ across operating systems or architectures. That confirms the `2e-4` summation-order bound and rules out bit identity. `CosineSimilarity` exists; the CPU head does not use it, and switching the reference to it would change results. Do not.
- No new BCL tensor member is prescribed. No compile probe is required.
- `VdmLinearChoiceHead` impact is confined to `VdmChoiceHead.cs`. Public signatures stay. The sample and `tests/Nivara.Tests/Vdm/` call those signatures.
- `SilkLauncher.GemmEpilogue` (`gemm_row4_bias`), `GemmTn`, `ColSum`, `AdamUpdate`, and `L2Normalize` already exist. `GpuTextLinearClassifier` uses the same forward/backward/Adam shape with `numClasses` as small as 2. `gemm_row4` bounds-checks columns, so 3–4 options are valid. `l2_normalize` does not throw on a zero norm; the cosine head must keep the CPU throw on the host before the kernel.
- `adam_update` hardcodes β1=0.9, β2=0.999, and the zero-decay branch. `Adam<float>(learningRate)` uses those defaults and weight decay 0. No formula choice left open.
- Blast radius in the plan still matches.
