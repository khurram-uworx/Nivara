# TensorPrimitives swaps for two validated sites

Replace two manual numeric loops with the TensorPrimitives API that official docs and this repo already use for the same operation. Leave the other high-confidence candidates in `docs/research/TENSORS.md` alone: their suggested APIs are the wrong contract, or the site is a reference/calibration path whose rounding must not move.

## GitHub issues log

Follow-ups from the research review are listed under "Out of scope" and are **not filed yet**. The session instruction is to share them with the human after the PR and open issues only if they approve. Do not create those issues during execution.

- [ ] (none yet)

## Problem

`docs/research/TENSORS.md` lists nine "high-confidence" manual loops as TensorPrimitives swaps. A source read plus the .NET 11 TensorPrimitives docs showed that only two are valid drop-ins:

1. `OutcomeStore.IsFinite` / `IsZeroVector` are element scans whose non-empty meaning matches `IsFiniteAll` / `IsZeroAll`. The empty-span result does not: the docs return `false` for an empty span, and the current loops return `true`.
2. `MiniLMEmbeddingGenerator.L2Normalize(float[])` in `BertModel.cs` is a contiguous float sum-of-squares plus scale, with a `norm > 1e-12f` guard. `SumOfSquares` is the named reduction. `Norm` adds nothing because the guard still has to stay.

Everything else in that table is rejected for this branch (see Out of scope).

## Proposed changes

### 1. OutcomeStore predicates

In `src/Nivara.Extensions/AI/OutcomeStore.cs`, replace the scans. Preserve the empty-span result the docs flip:

```csharp
static bool IsFinite(ReadOnlySpan<float> values)
    => values.Length == 0 || TensorPrimitives.IsFiniteAll(values);

static bool IsZeroVector(ReadOnlySpan<float> values)
    => values.Length == 0 || TensorPrimitives.IsZeroAll(values);
```

Use `IsFiniteAll` / `IsZeroAll`, not the `IsFinite<T>(span, Span<bool>)` overload, which would allocate a mask to answer a bool. Do not touch the copies in `SpaceOps`, `SpaceOpsChoiceHead`, `SpaceOpsDecisionClient`, or `SilkSpaceOps`. Do not touch `SquaredL2`.

`InternalsVisibleTo` already includes `Nivara.Tests`. Widen the two helpers from `private` to `internal` so a test can pin the empty-span guard, which the public upsert path never reaches (dimension check short-circuits first). That is not a public API change.

Add one test in `tests/Nivara.Tests/Vdm/OutcomeStoreTests.cs` that asserts exact bools:

- empty span: both true
- NaN and ±Inf: `IsFinite` false
- zeros and `-0`: `IsZeroVector` true
- a nonzero finite vector: `IsFinite` true, `IsZeroVector` false

Existing `UpsertAsync_RejectsInvalidRecord` already covers the public NaN and zero-vector rejections. Do not edit it.

### 2. MiniLM float L2 normalize

In `src/Nivara.Extensions/AI/BertModel.cs`, only `MiniLMEmbeddingGenerator.L2Normalize(float[])` (the CLS embedding-generator helper, not `L2Normalize(ReverseGradTensor<TModel>)`):

```csharp
float sumSq = TensorPrimitives.SumOfSquares(v);
float norm = MathF.Sqrt(sumSq);
if (norm > 1e-12f)
    TensorPrimitives.Multiply(v, 1f / norm, v);
```

`Multiply` in place is legal when source and destination start at the same location. Do not call `Norm`. Do not change the generic overload: it widens each element to float before squaring, and `SumOfSquares<Half>` / `SumOfSquares<BFloat16>` is not that operation.

`SumOfSquares` is documented as architecture-dependent, so this is not bit-identical to the sequential `foreach`. Existing MiniLM checks stay on their current tolerance. Do not tighten them. Do not add a new checkpoint test.

No docs pin move is expected: `docs/TODO.md` is excluded from the doc scan, and this change adds no citation and no fenced csharp block.

## Out of scope

Held for the human. Do not implement, and do not file until they ask.

- `MomentsKernel.Variance`: `Subtract` + `SumOfSquares` is the right pair, but group spans are small and the input is read-only, so every call needs a buffer. Not bit-identical.
- `Sampler.Sample`: `SoftMax` is the wrong API (docs: `Exp(x) / sum(Exp)`, no max subtraction). The in-repo pattern is `GradKernels.SoftmaxSingle`. A vectorized exp-sum can change a seeded token. The vocab sort is the real cost.
- `NivaraTensorExtensions` Sum/Mean/Min/Max: the contiguous no-null path already uses TensorPrimitives. Chunked columns fail `TryGetSpan` on purpose. `Average<T>` returns `T` and throws on empty; `Mean` must stay a double division. `IndexOfMax` is IEEE 754 maximum (first NaN, `+0 > -0`), which is not the `>` loop.
- Laya softmax / `BuildFeatures`: pinned double softmax, small `k`. Top-1 is `probabilities[0]`, not `IndexOfMax`.
- VDM softmax / NLL / argmax: NLL feeds the temperature search. The cosine head already uses TensorPrimitives for real span ops and keeps this softmax in `Math.Exp`.
- `OutcomeStore.SquaredL2`: `TensorPrimitives.DistanceSquared` does not exist. `Distance` returns float, takes a square root, and requires equal non-empty lengths. The loop accumulates in double and sums unequal tails.
- `EmbeddingGemma2CpuTextEncoder`: correctness-first CPU reference. Its L2 accumulates in double. Masked attention is not `SoftMax`.
- `ModernBertModel` L2: no such method.

## Verification

- `dotnet build Nivara.slnx -c Release` after each code commit.
- Targeted tests, Release, no full suite: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~OutcomeStoreTests"`.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before the plan-removal commit.
- Docs pin check only if a gated doc or citation changes. This plan does not expect that. Re-check at G2 and revise `DocsCoveragePins` only if the scan actually moved.

## Blast radius

- `OutcomeStore.IsFinite` / `IsZeroVector`: callers are `ValidateVector` and the two record-vector checks in `OutcomeStore` (search/upsert filters). Downstream is `OutcomeStore` itself. Tests: `tests/Nivara.Tests/Vdm/OutcomeStoreTests.cs`, especially `UpsertAsync_RejectsInvalidRecord`.
- `MiniLMEmbeddingGenerator.L2Normalize(float[])`: called from the single-text and batch embedding factories in the same type. No other symbol. GPU parity tests compare Silk against this CPU path and already use a tolerance; they are `Gpu` category and are not part of the targeted run.
- Public surface: unchanged. Helpers stay non-public. No `PublicAPI.*.txt` or package-validation edit.

## Planned commits

1. `docs: plan tensor primitive swaps in TODO.md`
2. `Use TensorPrimitives for OutcomeStore finite and zero checks`
3. `Use TensorPrimitives.SumOfSquares in MiniLM L2 normalize`
4. `docs: remove TODO.md — plan executed` (only after G2 clears)

## Grounding note (G1)

Cleared. No new decision; the session already authorized this plan, and grounding did not amend it.

- [IsFiniteAll](https://learn.microsoft.com/dotnet/api/system.numerics.tensors.tensorprimitives.isfiniteall?view=net-11.0) and [IsZeroAll](https://learn.microsoft.com/dotnet/api/system.numerics.tensors.tensorprimitives.iszeroall?view=net-11.0): empty span returns `false`. The length guard in the plan is required.
- [SumOfSquares(ReadOnlySpan&lt;float&gt;)](https://learn.microsoft.com/dotnet/api/system.numerics.tensors.tensorprimitives.sumofsquares?view=net-11.0): returns `float`, `0` if empty, no intermediate buffer. Exact results may differ by OS/architecture. That is accepted; this is not a bit-identical claim. Do not use `Norm`.
- Scalar `Multiply(ReadOnlySpan<float>, float, Span<float>)` is the in-place scale already used by `VdmCosineAbstentionChoiceHead.NormalizeInPlace`. Overlap is allowed when the spans start at the same location.
- Learn still has no `TensorPrimitives.DistanceSquared`. `SquaredL2` stays out.
- Code-memory: `IsFinite` callers are `ValidateVector`, `SearchFilteredByDistanceAsync`, and `FindExactMatchAsync`, all in `OutcomeStore.cs`. `L2Normalize(float[])` has no indexed downstream callers outside its declaring type. The other `IsFinite` / `L2Normalize` symbols stay untouched.
