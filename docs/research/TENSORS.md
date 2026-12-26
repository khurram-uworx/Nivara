## Scope

Static survey of manual numeric loops in `src/Nivara` and `src/Nivara.Extensions` against `TensorPrimitives` on `System.Numerics.Tensors` 11.0.1. Code-memory located the named methods. Microsoft Learn (`TensorPrimitives` API, SIMD guidance, tensor-shapes page) is the API source. This note now records what was done on `khurram/tensors` and what was rejected. It is not a perf claim.

## Guidance

- `TensorPrimitives` is the span API for 1D numeric work. It vectorizes internally. Shaped or broadcast work belongs on `Tensor<T>` / `TensorSpan<T>`.
- Learn warns that reductions and trig may differ by architecture. Do not swap a pinned or seeded loop for a reduction whose order is allowed to change.
- Keep null-mask semantics (left OR right; null positions false for comparisons). `TensorPrimitives` has no comparison-to-`Span<bool>` and no null-aware reduction.
- `Half` and `BFloat16` stay scalar inside `TensorPrimitives` on .NET 11. `NarrowFloatKernels` / `WidenPrimitives` are the widen-compute-narrow path, gated by `ShouldWiden`.

## Done

| Site | What landed | Why this API |
|---|---|---|
| `OutcomeStore.IsFinite` / `IsZeroVector` | `IsFiniteAll` / `IsZeroAll`, with an empty-span guard | Both APIs return false on empty; the old scans returned true. `IsFinite(span, Span<bool>)` would allocate a mask to answer a bool. |
| `MiniLMEmbeddingGenerator.L2Normalize(float[])` in `BertModel.cs` | `SumOfSquares`, then `Multiply` by `1/norm` when `norm > 1e-12f` | That is the contiguous float reduction. `Norm` still needs the guard. The generic overload widens to float before squaring, so it stays a loop. |
| `NumericTensorKernels.SubtractFrom` / `DivideBy` | `WidenPrimitives.SubtractFrom` / `DivideBy` | Package 11.0.1 has `Subtract(scalar, span, destination)` and `Divide(scalar, span, destination)`. Float and double, and narrow floats below the length gate, use those. Above the gate, `Half` / `BFloat16` widen once and compute in float, same as span-span subtract and divide. |
| `AdaptiveAvgPool2d` | `Sum` once per channel, then `Span<T>.Fill` | The contract is a channel spatial mean written into every output cell, not a per-window pool. `outputSize` of 1 is what the models and Silk use. A larger grid repeats that mean. |

## Rejected

### High-confidence table

- **`MomentsKernel.Variance`.** `Subtract` plus `SumOfSquares` is the right pair, but the input is read-only, so every call needs a buffer. Group spans are small. `SumOfSquares` is not bit-identical to the sequential deviation loop.
- **`Sampler.Sample`.** `SoftMax` is `Exp(x) / sum(Exp)` with no max subtraction. The in-repo stable softmax is `GradKernels.SoftmaxSingle`. A vectorized exp-sum can change a seeded token. Top-k masking and the categorical draw stay scalar. The vocab sort is the real cost.
- **`NivaraTensorExtensions` Sum/Mean/Min/Max.** The contiguous no-null path already calls `TensorPrimitives`. Chunked columns fail `TryGetSpan` on purpose. `Average<T>` returns `T` and throws on empty; `Mean` must stay a double division. `IndexOfMax` is IEEE 754 maximum (first NaN, `+0 > -0`), which is not the `>` loop.
- **`LayaCalibration` / `LayaHeadScoring` / `VdmChoiceHead` softmax, NLL, argmax.** These are pinned double softmaxes over a small `k`. Top-1 is `probabilities[0]`, not `IndexOfMax`. VDM negative log likelihood feeds the temperature search. The cosine head already uses `TensorPrimitives` for real span ops and keeps this softmax on `Math.Exp`. Changing rounding is the bug.
- **`OutcomeStore.SquaredL2`.** `DistanceSquared` is not on the 11.0.1 surface. `Distance` returns float, takes a square root, and requires equal non-empty lengths. The loop accumulates in double and sums unequal tails.
- **`EmbeddingGemma2CpuTextEncoder`.** Correctness-first CPU reference. Its L2 accumulates in double. Masked attention is not `SoftMax`.
- **`ModernBertModel` L2.** There is no such method. The research row was a false hit.

### Medium table

- **`MaxPool2d`.** Windows are typically 2 or 3 wide, and the window is not one span. `IndexOfMax` returns the first NaN; the loop uses `>` so NaN never wins. Backward is a scatter through `argmax`.
- **`RotaryEmbedding.EnsureCache`.** `SinCos` is the better API, but `GetPositionTables` is the bit-identical rotation the GPU runner must reuse. Learn says TP trig may differ by architecture from `T.Cos` / `T.Sin`. `halfDim` is 32–64, so each position is a short span.
- **`AttentionKernels`.** `SoftmaxRows` already delegates to `GradKernels.SoftmaxRowsInPlace`, which uses `Subtract` / `Exp` / `Sum` / `Divide`. The max scan stays a scalar `>` so a mid-row NaN does not become the max. `DecodeAttention` is an online softmax over a strided cache; `SoftMax` would materialize every score and drop that algorithm. The float path is already `Vector512`. Softmax backward accumulates the dot in `double`; `Dot<T>` returns `T`.
- **`NivaraSeries`.** `Sum` / `Average` / `Min` / `Max` already go through `NumericKernelDispatcher`. Variance already goes through `MomentsKernel`. The other loops are labels, null compaction, `ArgSort`, and `TopK`.
- **`NivaraColumn`.** Arithmetic already dispatches to `TensorPrimitives` or `WidenPrimitives`. Comparisons write `Span<bool>` and must OR null masks. `Tensor.GreaterThan` does not know that rule.
- **`SpaceOps` / `OutcomeStore` variance.** `SpaceOps.cs` leave-one-out diffs are computed scalars, not a stored span. `PopulationShift` already uses `Dot`; the `Sqrt` and `Exp` there are scalars. `OutcomeStore` spread walks a short object list and is pinned as population variance. A TP reduction is allowed to differ by architecture.

### Not a fit (unchanged)

- **Comparison methods in `NumericTensorKernels`.** No TP method writes `Span<bool>`.
- **`NarrowFloatKernels` span-span kernels.** Replacing them with TP would drop the widen path. Scalar-left now uses the same gate instead of bypassing it.
- **`FusedKernel`.** Per-element stack VM with the null mask OR'd in the same pass.
- **Prefix sums and rolling windows.** TP has no scan. A per-window `Max` would be slower than the prefix already there.
- **Embedding, quantizers, Im2Col.** Gather or block scale with a transposed index. A block of 32 is not a contiguous destination span.
- **Silk.** OpenCL kernels, including `adaptive_avgpool2d`, which writes `N*C` only.
- **Scalar `Math.Sqrt` / `Math.Exp`.** Not a span.

## Not a remaining backlog

The original "start with the high-confidence list" steps are closed by the decisions above. Do not reopen a site unless a measured hot path shows the rejected reason no longer holds.
