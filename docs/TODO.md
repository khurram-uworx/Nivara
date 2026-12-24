# Plan: #2032 follow-ups — INT4 prefill-logits gate + INT4 kernel probe

## GitHub issues log

- [ ] #2032 — follow-up hardening (this plan): prefill-logits parity gate + small INT4 perf probe

> Reminder (execution): as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in this log. Do not rely on memory or wait until the end of the plan.

## Problem

PR #2035 added INT4 greedy-decode real-checkpoint parity gates (SmolLM/Qwen) and the CPU INT4 reference. Two follow-ups remain:
- (1) Add an INT4 real-checkpoint prefill-logits parity gate (tighter signal than greedy decode only; mirrors existing F32 prefill-logits gate).
- (2) Add a small CPU `Int4Block32Kernels`/quantizer perf probe (Int4 matmul path is new; a probe makes future perf work measurable).

## Proposed changes

### 1. INT4 prefill-logits parity gate
- `tests/Nivara.Tests/SmolLM/SilkSmolLMRealCheckpointParityTests.cs`: add `RealCheckpoint_Int4_PrefillLogits_CpuMatchesSilk()` mirroring F32 prefill-logits test but using `QuantizeWeightsToInt4()` and `SilkWeightQuantization.Int4Block32`; assert argmax equality and logits within `LogitToleranceScale * scale` (same tolerance shape as F32 gate).
- `tests/Nivara.Tests/Qwen/SilkQwenRealCheckpointParityTests.cs`: same for Qwen.

### 2. Small INT4 matmul perf probe
- `tests/Nivara.SimdProbe/Int4MatmulProbe.cs` (new): compare `Int4Block32Kernels.MatMulTransposedB` vs dequantized-F32 dense matmul reference (and report Int8 for context) on representative shapes; correctness check + timed benchmark.
- `tests/Nivara.SimdProbe/Program.cs`: add `int4-matmul` mode.
- `tests/Nivara.SimdProbe/README.md`: document mode.

## Blast radius

- Test-only additions in existing GPU-gated parity fixtures (additive; no existing tests changed).
- New SimdProbe mode/file (standalone probe project, not shipped). No src/Nivara changes.
- No public API, no docs citations, no DocsCoveragePins impact.

## Verification

- Ask before running `dotnet test`.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.
- Build probe: `dotnet build tests/Nivara.SimdProbe/Nivara.SimdProbe.csproj -c Release`.
- Build tests: `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release`.
- Targeted unit tests (existing INT4 + INT8) still green.
- Real-checkpoint INT4 prefill-logits gates on OpenCL+checkpoint machine (ask first).
- Existing parity regression remains green.

## Planned commits

1. `docs: plan #2032 follow-ups in TODO.md`
2. `test: add Silk INT4 real-checkpoint prefill-logits parity gates`
3. `test: add INT4 matmul SimdProbe mode`
4. `docs: remove TODO.md — plan executed`

## Grounding (G1)

- Code-memory MCP: confirmed existing F32 prefill-logits gate shape and INT4/INT8 kernel symbols.
- No new .NET Tensor/Vector APIs; probe uses existing `Int4Block32Quantizer`/`Int4Block32Kernels`/`Int8Block32Quantizer`/`Int8Block32Kernels`.
