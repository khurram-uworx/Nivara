# Scalar-left TensorPrimitives subtract and divide

`NumericTensorKernels.SubtractFrom` and `DivideBy` still loop because their comments say the pinned BCL has no scalar-left overload. `System.Numerics.Tensors` 11.0.1 does. Route those two methods through it. Leave every other non-high site in `docs/research/TENSORS.md` alone.

## GitHub issues log

Follow-ups from the non-high review are held for the human at the end of this pass. Do not open them during execution.

- [ ] (held) AdaptiveAvgPool2d XML says per-window pooling; the kernel and Silk both implement a 1x1 global mean. Every caller uses `outputSize: 1`.
- [ ] (held) The other medium sites (MaxPool2d, RotaryEmbedding, AttentionKernels, Series, Column, SpaceOps variance) were assessed and rejected. No issue unless the human wants one recorded.

## Problem

`SubtractFrom` computes `scalar - y[i]` and `DivideBy` computes `scalar / y[i]` with a scalar `INumber<T>` loop. The sibling scalar-right methods already forward to `TensorPrimitives`. The comments, and the matching remark on `TensorPrimitivesKernel`, are stale against package 11.0.1 (`lib/net11.0`).

`docs/research/TENSORS.md` repeats that stale reason in the "not a fit" bullet for `NumericTensorKernels`.

## Proposed changes

1. `NumericTensorKernels.SubtractFrom` becomes `TensorPrimitives.Subtract(scalar, y, destination)`.
2. `NumericTensorKernels.DivideBy` becomes `TensorPrimitives.Divide(scalar, y, destination)`.
3. Delete the two method remarks. They exist only to explain the missing overload.
4. Update the `TensorPrimitivesKernel` class remark that still says scalar-first Subtract and Divide stay on the manual kernels.
5. Correct the one sentence in `docs/research/TENSORS.md` that cites those remarks. Do not rewrite the rest of that research note.

Do not add a `WidenPrimitives` scalar-left path. Span-span narrow-float SIMD stays where it is. Scalar-left `TensorPrimitives` is scalar for `Half` and `BFloat16`, which matches the loop being replaced. Do not touch the comparison methods.

Package XML (11.0.1, `lib/net11.0`) already states the contracts:

- `Subtract<T>(T x, ReadOnlySpan<T> y, Span<T> destination)` is `destination[i] = x - y[i]`.
- `Divide<T>(T x, ReadOnlySpan<T> y, Span<T> destination)` is `destination[i] = x / y[i]`. Integer zero in `y` throws `DivideByZeroException`, same as the C# `/` operator the loop uses today.

Callers write into a fresh destination (`applyScalarOp` and `new T[length]` in `TensorPrimitivesKernel`), so the overlap exception does not fire.

## Blast radius

- `NumericTensorKernels<T>.SubtractFrom` / `DivideBy` — the only implementations.
- Downstream: `NumericKernelDispatcher` (column `SubtractFrom` / `DivideBy` and the reverse operators), `TensorPrimitivesKernel.Execute` (fused scalar-left subtract and divide). No public signature change.
- Tests already pin the results: `NivaraColumnTests.ScalarArithmetic_SubtractAndSubtractFrom_MatchColumnAndReverseForms`, `ScalarArithmetic_DivideAndDivideBy_MatchColumnAndReverseForms`, `NullMaskMaintenance_ScalarAndReverseArithmetic_PreservesNullPositions`. Fused scalar-left plans go through the same two methods.
- `DocsCoveragePins` does not move. `docs/TODO.md` is scan-excluded. The research edit adds no file, citation, or fenced csharp block.

## Verification

Ask before `dotnet test`. Planned checks, Release:

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~NivaraColumnTests"`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` because `docs/research/TENSORS.md` changes

## Grounding (G1)

Cleared. No new decision.

- Microsoft Learn, `TensorPrimitives.Divide<T>(T, ReadOnlySpan<T>, Span<T>)`: `destination[i] = x / y[i]`, constraint `IDivisionOperators<T,T,T>`. Integer zero in `y` throws `DivideByZeroException`. `y` and `destination` may overlap only when they start at the same location.
- The pinned package XML (`System.Numerics.Tensors` 11.0.1, `lib/net11.0`) has the matching `Subtract<T>(T, ReadOnlySpan<T>, Span<T>)` member and states `destination[i] = x - y[i]`. Learn's class page lists the same overload family. `NumericTensorKernels<T>` already requires `INumber<T>`, which covers both constraints.
- Code-memory resolves both methods in `NumericTensorKernels.cs` and does not index their generic call edges. Source callers are `NumericKernelDispatcher` (shapes `ScalarLeft`) and `TensorPrimitivesKernel.Execute`. Both write a newly allocated destination, so the overlap exception does not apply.
- Narrow-float scalar-left stays on `TensorPrimitives` (scalar for `Half`/`BFloat16`). A new `WidenPrimitives` scalar-left kernel is out of scope.

## Planned commits

1. `docs: plan scalar-left TensorPrimitives swap in TODO.md`
2. `docs: record scalar-left TensorPrimitives grounding in TODO.md`
3. `Use TensorPrimitives for scalar-left subtract and divide`
4. `docs: remove TODO.md — plan executed`
