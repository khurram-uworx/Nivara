# Close the two TensorPrimitives follow-up gaps

Stay on `khurram/tensors` and update PR #2074. Do not open issues. Do not implement a general per-window adaptive pool.

## GitHub issues log

- [x] No new issue. The human asked to fix the gaps on this branch instead of filing them.

## Problem

1. `AdaptiveAvgPool2d` XML says each output cell averages its own input region. The kernel, the Silk kernel, and every caller implement a channel spatial mean. `outputSize` other than 1 repeats that mean. The forward kernel also recomputes the same sum for every output cell.
2. `SubtractFrom` and `DivideBy` call `TensorPrimitives` directly. Span-span subtract and divide go through `WidenPrimitives`, so `Half` and `BFloat16` above the length gate get widen-compute-narrow. Scalar-left does not.

## Proposed changes

### AdaptiveAvgPool2d — document the real contract and compute the mean once

Do not change the numeric result. Do not add PyTorch window indexing. Silk stays a 1x1 global pool.

- Rewrite the class XML: each channel's spatial mean is written into every cell of that channel's output grid. `outputSize == 1` is the adaptive-pool case the models use.
- Forward: `TensorPrimitives.Sum` once per channel, then `Span<T>.Fill` the output plane with `sum * scale`.
- Backward: `TensorPrimitives.Sum` the grad plane once, then `Fill` the input plane with `gradSum * scale`. The buffer is zero, and each plane is visited once, so fill equals the old nested `+=`.
- Pin `outputSize > 1` in `NnTests`: every output cell is the channel mean, and backward adds `scale * sum(gradOut)` to every input cell.
- Correct the medium row in `docs/research/TENSORS.md` so it no longer says the semantics are unconfirmed.

### Scalar-left narrow-float — same widen gate as span-span

- Add `NarrowFloatKernels` scalar-left subtract and divide for `BFloat16` and `Half`. Widen the scalar once, widen the span, operate in float, narrow back. Same truncation as the existing binary kernels.
- Add `WidenPrimitives.SubtractFrom` and `DivideBy`. Above `ShouldWiden`, dispatch to those kernels. Otherwise `TensorPrimitives.Subtract` / `Divide` scalar-left, which is what float, double, and short spans already do.
- Point `NumericTensorKernels.SubtractFrom` and `DivideBy` at `WidenPrimitives`, matching span-span subtract and divide.
- Extend `WidenPrimitivesPhase1Tests`: toggle on, length above the gate, scalar-left result equals `TensorPrimitives` scalar-left. No new probe project. No performance claim.

## Blast radius

- `AdaptiveAvgPool2d` forward/backward kernels and its XML. Callers (`ResNet18`, `MobileNetV2`, inference, Silk runners) all pass `outputSize: 1`. Silk kernel is untouched.
- Tests: `NnTests` adaptive-pool cases, `AdaptiveAvgPool2dTests` Torch parity (1x1, tolerance already 1e-5 / 1e-4).
- `NumericTensorKernels.SubtractFrom` / `DivideBy` now share the widen gate. Float and double still hit `TensorPrimitives`. `Half` / `BFloat16` above the gate use the new kernels; the new tests require those to match `TensorPrimitives` element for element, which is the existing widen contract.
- `DocsCoveragePins` should not move. No new doc file, citation, or fenced csharp block.

## Verification

Targeted Release runs, not the full suite:

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test ... --filter "FullyQualifiedName~AdaptiveAvgPool2d|FullyQualifiedName~NnTests"`
- `dotnet test ... --filter "FullyQualifiedName~WidenPrimitivesPhase1Tests|FullyQualifiedName~NivaraColumnTests"`
- `dotnet test ... --filter "FullyQualifiedName~Nivara.Tests.Docs"` because `docs/research/TENSORS.md` changes

## Grounding (G1)

Cleared. No new decision.

- `TensorPrimitives.Sum<T>` returns zero for an empty span and NaN if any input is NaN. Reduction order may differ by architecture. The new pin uses values whose mean is exact, so order cannot change the assertion. Existing 1x1 Torch tests already allow 1e-5 / 1e-4.
- `Span<T>.Fill(T)` writes one value to every element. That is the broadcast, not a second numeric kernel.
- Code-memory lists every `AdaptiveAvgPool2d` construction in samples and tests as `outputSize: 1`. Silk's launcher takes `N,C,H,W` and writes `N*C`. Leaving Silk alone is correct.
- Scalar-left `Subtract` / `Divide` were confirmed on package 11.0.1 in the previous pass. `WidenPrimitives` already falls through to those calls when `ShouldWiden` is false. The new branch only runs for `Half` / `BFloat16` above the existing length gate, and the tests require it to match `TensorPrimitives` element for element.

## Planned commits

1. `docs: plan the two TensorPrimitives follow-up gaps in TODO.md`
2. `docs: record follow-up grounding in TODO.md`
3. `State AdaptiveAvgPool2d as a global mean and sum once`
4. `Widen scalar-left subtract and divide for narrow floats`
5. `docs: remove TODO.md — plan executed`
