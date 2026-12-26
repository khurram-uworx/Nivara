---
name: tensor-primitives-review
description: Use when reviewing the Nivara repo for TensorPrimitives opportunities, auditing manual numeric loops, or when a note proposes swapping a handwritten span loop to System.Numerics.Tensors. Front-load triggers "review tensor loops", "TensorPrimitives audit", "periodic tensor review". Read-only. Do not edit src/ and do not file issues unless the human asks.
---

# TensorPrimitives review

Periodic, read-only audit of manual numeric loops against `TensorPrimitives` on .NET 11. A review reports what is a real swap and what is a standing rejection. It does not implement, and it does not file a GitHub issue unless the human asks.

`docs/research/TENSORS.md` was retired after the survey closed. This skill is the record of those decisions.

## How to review

1. Locate candidate loops with the code-memory MCP (`sql_query` on `SymbolRecord` for `Softmax`, `L2Normalize`, `SumOfSquares`, `RmsNorm`, `ArgMax`, `Variance`) and a local read of the method. Do not trust a previous note's line numbers.
2. Before naming an API, fetch its Microsoft Learn page (`microsoft_docs_search`, then `microsoft_docs_fetch`, view `net-11.0`). If Learn does not list the method, it does not exist. `TensorPrimitives.DistanceSquared` is not on the .NET 11 surface.
3. Classify each site: already done, accept, or standing rejection. An accept needs a contiguous 1D span, the same numeric type as the loop, and the same empty/NaN/mask contract. Architecture-dependent exactness is a reason to reject a pinned, seeded, or reference loop, not a reason to reject a predicate.
4. Report the classification, the Learn URL, and the blast radius (callers via `impact_analysis`). Stop there.

## API facts that keep getting restated

- `SoftMax` is documented as `Exp(x[i]) / sum(Exp(x))`. It does not subtract the max. Exact results may differ by OS and architecture. The in-repo stable softmax is `GradKernels.SoftmaxSingle`: scalar max, then `Subtract` / `Exp` / `Sum` / `Divide`, with an all-`-inf` row zeroed.
- `SumOfSquares` and `Dot(row, row)` are the sum-of-squares reductions. `Norm` is `Sqrt(SumOfSquares)` and still needs a caller's zero guard. A loop that accumulates in `double` is not `SumOfSquares<float>`.
- `IsFiniteAll` and `IsZeroAll` return false for an empty span. `IsFinite(span, Span<bool>)` allocates a mask to answer a bool.
- `Average<T>` returns `T` and throws on empty. A double mean stays `double.CreateChecked(Sum) / count`.
- `IndexOfMax` and `Min` / `Max` follow IEEE 754 `maximum` / `minimum`: the first NaN wins, and `+0 > -0` / `-0 < +0`. A `>` loop does not.
- `Dot` and `Distance` require equal lengths. `Distance` returns the Euclidean length, not a squared distance, and throws on empty.
- `FusedMultiplyAdd` rounds once after a fused product-add. It is not a substitute for `+= a * b`.
- No TensorPrimitives method writes `Span<bool>`, and none takes a null mask. Comparison and null-skipping reductions stay manual.
- `Half` and `BFloat16` are not the float fast path. Narrow floats widen through `WidenPrimitives` / `NarrowFloatKernels`. Do not call `SumOfSquares<Half>`.

## Already using the right API

Do not re-list these as opportunities:

- `OutcomeStore.IsFinite` / `IsZeroVector`: `IsFiniteAll` / `IsZeroAll`, empty span still true.
- `MiniLMEmbeddingGenerator.L2Normalize(float[])`: `SumOfSquares`, then `Multiply`, guard `norm > 1e-12f`. The generic overload still widens to float first.
- `NumericTensorKernels` scalar-left subtract and divide: `WidenPrimitives`, which calls `Subtract(scalar, span, destination)` and `Divide(scalar, span, destination)` below the narrow-float gate.
- `AdaptiveAvgPool2d`: one `Sum` per channel, then `Fill`. The contract is the channel spatial mean, not a per-window pool.
- `GradKernels.SoftmaxSingle`, `RMSNormKernel` (`Dot` + `Multiply`), `VdmCosineAbstentionChoiceHead.NormalizeInPlace` (`SumOfSquares` + `Multiply`), `SpaceOps.Score` (double `Dot` identity for squared Euclidean).

## Standing rejections

Do not reopen a row unless the human explicitly reopens it, or a measured hot path shows the recorded reason no longer holds. A review that repeats one of these as a new opportunity has failed.

| Site | Why it stays manual |
|---|---|
| `MomentsKernel.Variance` | `Subtract` + `SumOfSquares` needs a buffer. Group spans are small. Not bit-identical. |
| `Sampler.Sample` | Seeded categorical draw. `SoftMax` is not stable. Top-k sort is the cost. |
| Laya softmax / `BuildFeatures`, VDM softmax / NLL / argmax | Pinned double softmax, small `k`. Top-1 is `probabilities[0]`, not `IndexOfMax`. NLL feeds the temperature search. |
| `OutcomeStore.SquaredL2` | Double accumulator, unequal tails. `Distance` is the wrong metric and type. |
| `MaxPool2d` | Window is not one span. `IndexOfMax` returns the first NaN; the loop uses `>`. |
| `RotaryEmbedding.EnsureCache` | `GetPositionTables` must stay bit-identical with the GPU runner. TP trig may differ from `T.Cos` / `T.Sin`. |
| `AttentionKernels` | Softmax already delegates to `GradKernels`. Online decode softmax is not `SoftMax`. Backward dot accumulates in double. |
| `NivaraSeries` / `NivaraColumn` comparisons | Reductions already dispatch. Comparisons write `Span<bool>` and OR null masks. |
| `SpaceOps` variance | Computed scalars or a short pinned object list, not a stored span. |
| `FusedKernel`, prefix sums, quantizers, Im2Col, Silk | Stack VM, scan, gather, or OpenCL. Not a 1D CPU span. |
| Scalar `Math.Sqrt` / `Math.Exp` | Not a span. |

Chunked `Sum` / `Mean` / `Min` / `Max` walk `ChunkStorages` and call `TensorPrimitives` per chunk. They do not materialize. Null-bearing columns stay on the indexer.

`EmbeddingGemma2CpuTextEncoder` uses `SumOfSquares` and `Multiply` for float RMS rows, and `Dot` for `MatMul`, `Project`, and unmasked Q·K. The double L2 accumulator, the masked stable softmax, `MeanPool`, RoPE, and GeLU stayed manual. `FusedMultiplyAdd` is not used there: it rounds differently from `+= a * b`. Silk parity against this reference is abs `1e-3` in `SilkEmbeddingGemma2ParityTests`. Do not loosen that tolerance to absorb a later swap.

## Report shape

For each new candidate: file and method, the Learn API or the reason no API fits, and whether a swap would move a pinned test, a seeded sample, or a Silk reference. Reduced coverage or a loosened tolerance is a finding, not a recommendation.
