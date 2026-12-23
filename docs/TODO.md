# Plan: Address PR #2031 follow-up gaps (BF16+INT8 prefill kernel/buffer mismatch)

## GitHub issues log

- [ ] #2030 — Silk BF16+INT8 prefill passes F32 buffer to BF16 bias/rope kernel (and same shape for GemmSwiGlu/GemmAdd)

## Problem

#2030 (discovered during #1975 fix): in BF16+INT8 mode (`bf16Weights=true`, `int8Weights=true`) the runner stores INT8 weights (`Wq`) and an F32 dequant copy (`WqF32`) but no BF16 weight buffer. Prefill fused ops select BF16 kernels based on `bf16Weights` and pass `WqPrefill` (returns F32 when INT8 is active), so BF16 kernels receive F32 buffers.

Affected call sites (SmolLM/Qwen): `GemmBias` (selects `GemmBiasBf16`), `ProjectQkLoRABiasRope`/`ProjectQkvPrefill` fused rope (select BF16 rope kernel), `GemmSwiGlu` (selects BF16 SwiGlu), `GemmAdd` (selects BF16 add). The matmul/GemmWithLora path is already fixed by #1975 (uses native INT8 matmul weight + INT8 GemmBase dispatch).

## Grounding (G1)

- Codebase-grounded (source read). No new .NET API. F32 fallback is valid because `WqF32` is always stored in BF16+INT8 constructors and F32 kernels exist for these ops.
- No BF16+INT8 real-checkpoint parity gate exists today; CPU side has no BF16+INT8 reference path exposed the same way. Fix is a type-correctness dispatch fix.

## Proposed changes

- In both runners, when quantized mode is active (`int8Weights || int4Weights`) prefer the F32 fused kernel path for GemmBias/GemmSwiGlu/GemmAdd and fused rope prefill (use `WqF32`/F32 kernel), because no BF16 buffer is retained and no INT8 fused rope/bias/swiglu/add kernel exists.
- Keep BF16-only path unchanged (`bf16Weights && !int8Weights && !int4Weights`).
- Keep F16-only path unchanged.

## Blast radius

- `src/Nivara.Extensions/Silk/SilkSmolLMGpuRunner.cs`, `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs` only. No public API, no kernels, no quantizer.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet build src/Nivara.Extensions/Nivara.Extensions.csproj -c Release`
- `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release`
- Targeted Silk SmolLM/Qwen parity tests (already passing) to confirm no regression.

## Planned commits

1. `docs: plan #2030 BF16+INT8 fused prefill dispatch gap in TODO.md`
2. `fix(silk): use F32 fused prefill kernels for BF16+INT8/INT4 modes`
3. `docs: remove TODO.md — plan executed`
