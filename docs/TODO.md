# TODO: Issue #1875 — mixed-type fused QKV+RoPE parity/hardening

## Problem

Issue #1875 (`khurram-uworx/Nivara#1875`, milestone 1.5.8) asked for a mixed-type fused QKV+RoPE path for GGUF Q4_K_M decode where Q/K share a quant type (Q5_0) and V differs (Q8_0). The implementation landed in #1879/#1880 (`fcd13e0e`), but the issue remains open and the acceptance is not fully pinned:

- `SilkQwenGpuRunner.TryRmsNormGemvQkvRope` (`src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs:1611`) already fuses QK RoPE and projects V separately when `types[0] == types[1]` and types differ overall.
- `DecodeCachedCore` routes the GGUF QKV path through it and skips `RotaryQk` when fused (`SilkQwenGpuRunner.cs:850-913`).
- Subgroup rope launchers fall back to base kernels when subgroups/alignment are unavailable (`SilkLauncher.RmsNormGemvQ5_0SubgroupRope`/`Q8_0SubgroupRope`).
- Gap 1: no parity test covers the mixed Q5_0/Q5_0/Q8_0 composition. Existing `SilkRmsNormGemvGgufRopeTests` cover uniform Q8_0 rope and uniform Q5_0/Q8_0 subgroup-vs-base, but not the mixed QK-fused + V-separate path the runner uses.
- Gap 2: `TryRmsNormGemvQkvRope` does not defensively reject `aRows != 1` before GGUF single-row kernels; the mixed branch also assumes `types[2]` is supported by `RmsNormGemvQuant` and would throw instead of returning `false` for an unsupported V type.
- Gap 3: `docs/plan/QWEN-Q4KM.md` still describes #1875 as deprioritized/lower value even though #1879 delivered the mixed path.

## Blast radius

- `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs` — `TryRmsNormGemvQkvRope` only (private). Called only by `DecodeCachedCore` (code-memory confirms). No public API change.
- `tests/Nivara.Tests/Gpu/SilkRmsNormGemvGgufRopeTests.cs` — add one GPU-gated parity test; existing tests unchanged.
- `docs/plan/QWEN-Q4KM.md` — stale note reconciliation only (no citation/pin impact).
- No storage/kernel/launcher changes; no DocsCoveragePins count change expected.

## Proposed changes

1. **Hardening** (`SilkQwenGpuRunner.TryRmsNormGemvQkvRope`):
   - Return `false` when `aRows != 1` in the GGUF branch (single-row decode kernels only; mirrors launcher guards).
   - In mixed `types[0] == types[1]` branch, only accept a V type supported by `RmsNormGemvQuant` (`Q8_0,Q5_0,Q4_K,Q6_K,F32`) before dispatch; otherwise return `false` so caller falls back cleanly.

2. **Parity test** (`SilkRmsNormGemvGgufRopeTests`):
   - Add `RmsNormGemvMixedQ5Q5Q8Rope_MatchesSeparateQkvAndRotary` (GPU-gated).
   - Build synthetic Q5_0 weights for Q/K and Q8_0 for V (reuse existing encoders), same shape as existing tests (hidden=32, qDim=16, kvDim=8, headDim=8).
   - Fused composition (what runner does): `RmsNormGemvQ5_0SubgroupRope` on [Q,K] + `RmsNormGemvQ8_0Subgroup` on [V].
   - Reference composition (acceptance): `RmsNormGemvQ5_0` on [Q,K] + `RmsNormGemvQ8_0` on [V] + `RotaryQk` on Q/K.
   - Assert Q/K/V close (`AssertClose`, existing tolerance). Also capture kernel dispatch counts and assert no `rotary_qk` dispatch in fused composition and exactly 2 GEMV/rope-related dispatches for fused (1 QK rope + 1 V GEMV) vs 3+rotary for reference? (dispatch count assertion is best-effort; primary assertion is numerical parity + no rotary_qk).

3. **Docs note**: mark #1875 delivered in `docs/plan/QWEN-Q4KM.md` next-step/risk lines.

## Verification

- `dotnet build src/Nivara.Extensions/Nivara.Extensions.csproj -c Release`
- Targeted tests (GPU category; may skip on no-GPU machine): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkRmsNormGemvGgufRopeTests|FullyQualifiedName~SilkQwenGguf"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Docs gate if docs touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`

## Planned commits

1. `docs: plan #1875 mixed QKV rope gap closure in TODO.md`
2. `fix(silk): harden mixed GGUF QKV rope dispatch guards`
3. `test(silk): cover mixed Q5/Q8 GGUF QKV rope parity`
4. `docs: reconcile QWEN plan note for delivered #1875`
5. `docs: remove TODO.md — plan executed` (after G2)

## GitHub issues log

- [ ] #1875 — mixed-type fused QKV+RoPE parity/hardening (this branch closes it)

## G1 grounding / decisions

- Grounded in code (code-memory symbol/call graph + source read): only caller is `DecodeCachedCore`; mixed branch already exists and is exercised by #1880 profile evidence.
- No new .NET/Tensor API surface; OpenCL kernel dispatch names verified in `SilkKernels.cs`.
- No unresolved decisions/red flags requiring human input. Blast radius is trivial/internal.
