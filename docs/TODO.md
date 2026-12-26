# Retire the TensorPrimitives research note and close the two remaining gaps

Continue on `khurram/tensors`. Do not open a new branch. The human already landed the non-high swaps (scalar-left subtract/divide, AdaptiveAvgPool2d) and asked for three things: delete `docs/research/TENSORS.md` if nothing in it is still a backlog, keep the review rules as a skill, and close the two gaps that were offered as follow-ups instead of filing issues.

## GitHub issues log

Do not file the rejected sites. The human said those follow-ups are not issues: the standing rejections go into the skill, and the two gaps are this plan. Create an issue only if execution finds a new defect outside this plan.

- [ ] (none yet)

## Problem

`docs/research/TENSORS.md` is a closed survey. Its "Done" rows are already on this branch. Its "Rejected" rows are standing decisions, not remaining work. Nothing in the file is a backlog, a citation, or a fenced csharp block. Keeping it invites the next pass to retry `SoftMax`, `DistanceSquared`, and `IndexOfMax`.

Two gaps were left open on purpose and the human reopened them on this branch:

1. Chunked `Sum` / `Mean` / `Min` / `Max` still walk the indexer when `TryGetSpan` is false. `ChunkedColumn.ChunkStorages` already exposes contiguous chunk spans. Materializing the column just to call `TensorPrimitives` is the wrong trade. Reducing each chunk and combining the partials is the right one.
2. `EmbeddingGemma2CpuTextEncoder` is still a hand loop for float sum-of-squares, dots, and the masked attention mix. The human asked for the constrained swap, not a mechanical one: `Dot` / `SumOfSquares` / `Multiply` where the algorithm is that operation, keep the double L2 accumulator, do not call `SoftMax` on masked scores, leave RoPE and GeLU scalar.

## Proposed changes

### 1. Skill, then delete the note

Add `.agents/skills/tensor-primitives-review/SKILL.md`. It is a review skill, not an implementation skill. Front-load triggers: "review tensor loops", "TensorPrimitives audit", "periodic tensor review".

The skill must carry the standing rules so deleting the note does not lose them:

- Ground every suggested API in Microsoft Learn before recommending it. `SoftMax` is `Exp(x) / sum(Exp)` with no max subtraction, and exact results may differ by architecture. There is no `TensorPrimitives.DistanceSquared`. `IndexOfMax` is IEEE 754 maximum (first NaN, `+0 > -0`). `IsFiniteAll` / `IsZeroAll` return false on an empty span. `Average<T>` returns `T` and throws on empty. No comparison writes `Span<bool>`. No null-aware reduction.
- Prefer the in-repo patterns: stable softmax is `GradKernels.SoftmaxSingle` (`Subtract` / `Exp` / `Sum` / `Divide`); row sum-of-squares is `SumOfSquares` or `Dot(row, row)` then `Multiply`; narrow floats widen through `WidenPrimitives`, they do not call `SumOfSquares<Half>`.
- Standing rejections, copied from the note: `MomentsKernel.Variance`, `Sampler.Sample`, Laya and VDM softmax / NLL / argmax, `OutcomeStore.SquaredL2`, `MaxPool2d`, `RotaryEmbedding.EnsureCache`, `AttentionKernels`, `NivaraSeries`, `NivaraColumn` comparisons, `SpaceOps` variance, `FusedKernel`, prefix sums, quantizers, Silk, scalar `Math.Sqrt`. Do not reopen one unless the human explicitly reopens it, or a measured hot path shows the recorded reason no longer holds.
- A review reports findings. It does not edit `src/` and does not file issues unless the human asks.

Then delete `docs/research/TENSORS.md`. Nothing links to it. It has no citation and no fenced csharp block. `DocsCoveragePins.ExpectedDocumentCount` is 62 and the scanner includes `docs/research/*.md` (`DocSnippetExtractor.MarkdownFiles` walks `docs/` recursively; only `docs/plan/`, `docs/plans/`, and `docs/TODO.md` are excluded). New count is 61. Extend the arithmetic comment: `62 - 1 (docs/research/TENSORS.md retired; the standing rules moved to .agents/skills/tensor-primitives-review)`. Do not touch the citation or reference pins unless the coverage test says they moved.

### 2. Chunk-wise reductions

In `src/Nivara/Tensors/NivaraTensorExtensions.cs`, when `!column.HasNulls` and `TryGetSpan` is false and `column.Storage` is a `ChunkedColumn<T>`:

- `Sum`: `TensorPrimitives.Sum` on each chunk span, then add the partials. If any chunk refuses a span, fall back to the indexer. Do not call `AsSpan()` on the chunked column. That materializes.
- `Mean`: the same partial sum, then `double.CreateChecked(sum) / count`. Do not call `Average<T>`.
- `Min` / `Max`: `TensorPrimitives.Min` / `Max` per chunk, then `T.Min` / `T.Max` across partials. Same span-refusal fallback.

Leave the null-bearing loops alone. Null positions are not a TensorPrimitives input.

Tests in `tests/Nivara.Tests/NivaraColumnTests.cs`, next to the existing reduction tests:

- Chunked `int` column, two chunks: `Sum` / `Min` / `Max` exact, `Mean` exact.
- Chunked `float` column: `Sum` / `Mean` / `Min` / `Max` within `1e-5`. Float partial sums are not bit-identical to the indexer. Do not tighten an existing threshold in this commit.
- Existing null and empty tests stay as they are.

### 3. EmbeddingGemma CPU reference, constrained

In `src/Nivara.Extensions/AI/EmbeddingGemma2CpuTextEncoder.cs`:

- RMS rows (`RmsNorm`, `RmsNormPerHead`, the PLE RMS in `ComputePle`): `TensorPrimitives.SumOfSquares` on the contiguous row, then `Multiply` by the inverse RMS and by the weight. Same `ss / dim + eps` formula.
- `MatMul`, `Project`, and the unmasked Q·K score: `TensorPrimitives.Dot` on the two equal-length slices.
- Attention softmax stays the current stable form: scalar `>` max, `-inf` contributes 0, zero sum writes a zero row. Do not call `SoftMax`. The weighted value mix stays scalar. `FusedMultiplyAdd` rounds differently from `+= a * b`.
- `MeanPool` stays scalar for the same reason. Keep `MathF.Max(denom, 1f)`.
- `L2Normalize` stays a double accumulator. Do not call `SumOfSquares<float>` or `Norm`.
- `ApplyRoPE` and `GeluTanh` stay scalar.
- Rewrite the type comment. It must not still say the whole forward is hand-written correctness-first math. Say float reductions use TensorPrimitives, L2 stays double, and masked attention is not `SoftMax`.

Silk parity (`SilkEmbeddingGemma2ParityTests`, abs `1e-3f`, `Gpu` category) compares Silk to this CPU reference. Changing the CPU side moves the baseline. Do not loosen `1e-3f`. After the swap, run that fixture. If OpenCL is absent it skips; record the skip and do not claim parity. If it fails, the swap is wrong for this reference: revert the encoder math and stop. Do not edit the tolerance.

Add a non-Gpu CPU test only if one can be written without a checkpoint and without copying the Silk fixture's tensor builder wholesale. A unit-norm check on `L2Normalize` is not available while that method stays private. Do not widen it to internal just to test a method this change does not edit. The encoder change is covered by build plus the Silk fixture when a device is present.

## Verification

- `dotnet build` the touched project, Release, before each code commit.
- Targeted tests, Release: `FullyQualifiedName~NivaraColumnTests` after the chunk change; `FullyQualifiedName~DocsCoverageTests` after the pin change; `FullyQualifiedName~SilkEmbeddingGemma2ParityTests` after the encoder change (skip is an allowed result, failure is not).
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before deleting this plan.

## Blast radius

- Deleting `docs/research/TENSORS.md` moves `ExpectedDocumentCount` only. No markdown file links to it.
- Chunk reductions: callers of `NivaraColumn<T>.Sum/Mean/Min/Max`. Contiguous and null paths stay. Chunked no-null float sums may differ in the last bits from the indexer. Integer sums stay exact.
- Encoder: `EmbeddingGemma2CpuTextEncoder.ForwardPooled` and the Silk runner that keeps a CPU fallback instance. GPU parity tests are the cross-backend gate. CI does not run `Gpu`. A green filtered suite does not prove Silk still matches.

## Planned commits

1. `docs: plan research-note retirement and the two remaining gaps in TODO.md`
2. `Replace the TensorPrimitives research note with a review skill`
3. `Reduce chunked columns per chunk without materializing`
4. `Use TensorPrimitives in the EmbeddingGemma CPU reference where the algorithm matches`
5. `docs: remove TODO.md — plan executed` (only after G2)

## Grounding note (G1)

Cleared. No new decision. The Silk baseline move was already accepted when this gap was reopened. One plan clause is tightened by the docs, not by a guess.

- `ChunkedColumn.ChunkStorages` is an internal span of `ColumnStorage<T>`. Each storage's `TryGetSpan` is a contiguous view when the chunk has no nulls. `AsSpan()` on the chunked column materializes. Do not call it.
- [Dot](https://learn.microsoft.com/dotnet/api/system.numerics.tensors.tensorprimitives.dot?view=net-11.0) requires equal lengths and returns NaN if any input is NaN. The encoder slices are equal by construction.
- [Min](https://learn.microsoft.com/dotnet/api/system.numerics.tensors.tensorprimitives.min?view=net-11.0) is IEEE 754 `minimum` (first NaN, `-0 < +0`) and throws on an empty span. Chunks are non-empty. Combining partial mins with `T.Min` matches ordinary values. It is not a claim about NaN or signed zero across a chunk boundary. The contiguous path already uses `TensorPrimitives.Min`.
- [FusedMultiplyAdd](https://learn.microsoft.com/dotnet/api/system.numerics.tensors.tensorprimitives.fusedmultiplyadd?view=net-11.0) allows in-place overlap when `addend` and `destination` start at the same location, but it rounds once after a fused product-add. The encoder's `+= a * b` is the non-fused sequence. Do not use `FusedMultiplyAdd` for `MeanPool` or the attention mix. Those loops stay scalar.
