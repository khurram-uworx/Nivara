# Issue #2034 — Silk INT4 kernels still produce wrong real-checkpoint output

Silk INT4 prefill/decode does not match CPU `QuantizeWeightsToInt4()` on Intel OpenCL. Branch `khurram/2034` is off `khurram/2032`. PR targets `khurram/2032`.

## GitHub issues log

- #2034 — Silk INT4 kernels still produce wrong real-checkpoint output (this plan).
- #2032 — parent parity-gate issue; already added the failing tests and the incomplete indexing fix (`3690f281`).

As each task executes, if deferred work or a concern appears outside this plan, record it here. Do not open a follow-up issue until the human confirms (task instruction overrides the default "create immediately" rule for concluding suggestions).

## Problem

`SilkSmolLMRealCheckpointParityTests.RealCheckpoint_Int4_GreedyDecode_CpuMatchesSilk` and the Qwen equivalent fail on Intel Ultra 2 / OpenCL 3.0 NEO (32.0.101.8991). Evidence from #2034:

- SmolLM: CPU INT4 first greedy token `7042` (matches CPU F32/INT8), Silk INT4 `56`.
- Qwen: CPU INT4 first greedy token `12095`, Silk INT4 `64299`.
- Silk F32/BF16/INT8 and flash-decode gates pass on the same machine.
- CPU `Int4Block32Quantizer` + `Int4Block32Kernels` is the reference and is plausible.

Commit `3690f281` swapped `gemm_int4` axes and changed `rms_norm_lm_head_int4` to `get_group_id(0)`. That did not fix the mismatch. The first generated token comes from `ForwardPrefill`, before any decode step (`GreedySilk` argmaxes `ForwardPrefill` logits).

## Root cause

### 1. `gemm_int4` does not honor `GemmGrid`

`SilkLauncher.GemmInt4` launches through `GemmGrid`:

- dim 0 = `RoundUp(aRows, 16)` (a row index)
- dim 1 = `RoundUp(bCols, 64) / 4` (not a column index)
- local size `(16, 16)`

Working `gemm_int8` uses `GEMM_ROW4_ACCUMULATE_INT8`: `outRow = get_global_id(0)`, `colBase = get_group_id(1) * TILECOLS`, four outputs per thread. `gemm_int4` still treats `get_global_id(1)` as the output column and writes one element. On real widths (576, 896, 1536) most columns are wrong or never written.

Prefill hits this kernel. `GemmWithLora` → `GemmBase` → `GemmInt4` when `int4Weights`, no LoRA, and `aRows > 1`. That is V and O on SmolLM (no QKV bias) and O on Qwen (`qkvBias` keeps V on F32 `GemmBias`). A wrong O projection flips the first argmax. Decode GEMV is not on this path, so the lm-head indexing fix cannot change token 1.

Nibble unpack is not the bug. `read_int4_scaled` matches `Int4Block32Kernels`: linear index `k * bCols + col`, low nibble = even index, scale at `sc[col * numBlocks + k/32]`. The `sbyte` upload is a raw byte write.

### 2. Decode RoPE GEMV is over-launched

`rms_norm_gemv_int4_rope` groups Q/K by pair columns (`numHeads * headDim / 2`), same as the INT8 kernel. `RmsNormGemvInt8Rope` launches `GemvGlobalCols(pairCols0) + GemvGlobalCols(pairCols1) + GemvGlobalCols(s2.Cols)`. `RmsNormGemvInt4Rope` launches full `s0.Cols` / `s1.Cols` (about twice the Q/K groups). Extra Q groups are interpreted as K, then V. This does not affect token 1. It breaks tokens 2–8 (`MaxNewTokens = 8`). `RmsNormGemvSubgroupInt4Rope` forwards to this launcher.

## Proposed changes

### Commit 1 — this plan

`docs: plan #2034 INT4 Silk tile and RoPE launch in TODO.md`

### Commit 2 — tiled `gemm_int4`

Replace the naive `gemm_int4` body (it stays after `read_int4_scaled`, so the helper is in scope) with the Row4 tile contract. Do not move the kernel up next to `gemm_int8`. Do not `vload4` packed nibbles: INT8's `vload4` is one byte per column; INT4 is one nibble per column, and this Intel NEO driver miscompiles some vector half loads (#1975). Load B with `read_int4x4_scaled` / `read_int4_scaled`. Keep the kernel name and `GemmGrid` launch.

Sketch (inside the existing kernel, after the helpers):

```
uint x = get_local_id(0);
uint y = get_local_id(1);
uint outRow = get_global_id(0);
uint colBase = get_group_id(1) * TILECOLS;
float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
__local float smem[TILE * ROWSTRIDE];
for (uint k0 = 0; k0 < aCols; k0 += TILE) {
    // A tile: same as GEMM_ROW4_ACCUMULATE_INT8 (float vload4, scalar tail)
    // B tile: read_int4x4_scaled(b, bScale, bRow, outCol0, ...) into smem
    GEMM_ACCUMULATE_CORE
}
// store a0..a3 at outRow * bCols + colBase + y * BLOCK, guarded by aRows/bCols
```

A new `#define GEMM_ROW4_ACCUMULATE_INT4` next to the INT8 macro is fine if the B-load helper is duplicated as an inline in the macro, or the body is written out at the kernel site so it can call `read_int4_scaled` (defined later). Prefer an in-kernel body at the current site over a macro that would have to move past the helper. One kernel, one reason.

### Commit 3 — RoPE launch

`RmsNormGemvInt4Rope` launches `pairCols0 = nHeadsQ * (hDim/2)`, `pairCols1 = nHeadsK * (hDim/2)`, plus `s2.Cols`, matching `RmsNormGemvInt8Rope`. Add the same `aRows == 1` and even-`headDim` guards. No kernel change.

### Commit 4 — GPU kernel parity tests

Existing probe modes do not cover this. `tests/Nivara.SimdProbe` is CPU SIMD. `tests/Nivara.GpuProbe` modes (`silk`, `silk-runtime`, `smollm-quant`, `qwen-quant`) are either generic BF16 gates, a construct probe, or end-to-end synthetic tok/s. None compares `SilkLauncher.GemmInt4` to `Int4Block32Kernels.MatMulTransposedB`. No temp harness. Add `tests/Nivara.Tests/Gpu/SilkInt4KernelParityTests.cs`, `[Category("Gpu")]`, same OpenCL skip as `SilkGemmSwiGluParityTests`.

Cases:

- `GemmInt4_MatchesCpuKernel_WhenColsAreNotTheTiledThreadCount` — shape where `bCols != GemmGlobalCols(bCols)`, e.g. 8×64×96 and a SmolLM-like 4×576×576. Exact (or 0 ULP) against `Int4Block32Kernels.MatMulTransposedB`, not against F32.
- `RmsNormGemvInt4Rope_MatchesHost_PairColumnLaunch` — host RMSNorm + `MatMulTransposedB` + half-split RoPE vs `SilkLauncher.RmsNormGemvInt4Rope` at SmolLM head shape (9/3 heads, headDim 64) and a Qwen-like 14/2 shape. This fails if the launch still uses full Q/K widths.
- `GemmGemvInt4_And_LmHead_MatchHost` — single-row `GemmGemvInt4` and `RmsNormLmHeadInt4` against the CPU kernel plus a host RMSNorm, so the decode path that #2034 named is pinned too.

Do not add a docs page. `docs/TODO.md` is scan-excluded, so `DocsCoveragePins` does not move for this plan file.

### Not in this change

Prefill still runs Q/K, MLP, embedding, and the LM head on F32 copies (`W*Prefill`, `GemmSwiGlu`, `GemmAdd`, `Gemm(tokEmbTransposed)`). INT8 passes with that mix. INT4 error may still diverge the KV cache after the kernel fixes. Do not fold that dispatch change in. If the checkpoint gate is still red after commits 2–4, stop and ask rather than widening prefill speculatively.

## Verification

Ask before any `dotnet test` that is not the user-authorized PR test plan. The user authorized testing the branch / PR test plan after the PR exists. During implementation, build the touched projects before each commit. Kernel tests are `[Category("Gpu")]` and need the local OpenCL device; they are the evidence gate before the real-checkpoint run.

Planned checks, in order, after the kernel commits and again as the PR test plan:

1. `dotnet build Nivara.slnx -c Release` (or the Extensions + Tests projects if the full solution is too wide).
2. `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.
3. Targeted GPU kernel tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkInt4KernelParityTests"`.
4. Real-checkpoint gates (long, GPU, checkpoint on disk): `FullyQualifiedName~RealCheckpoint_Int4_GreedyDecode_CpuMatchesSilk`. Persist output. Do not run the full suite.
5. Spot-check that F32/INT8 real-checkpoint filters still pass if the INT4 gate is green and time allows. Do not start the unfiltered suite.

## Planned commits

1. `docs: plan #2034 INT4 Silk tile and RoPE launch in TODO.md`
2. `fix(silk): tile gemm_int4 to the GemmGrid contract`
3. `fix(silk): launch INT4 RoPE GEMV on pair columns`
4. `test: pin Silk INT4 GEMM and RoPE GEMV against the CPU kernel`
5. `docs: remove TODO.md — plan executed` (only after G2 clears)

## Blast radius

- `src/Nivara.Extensions/Silk/SilkKernels.cs` — `gemm_int4` body only. Kernel name unchanged. Callers of `SilkKernels.GemmInt4` (`SilkLauncher.GemmInt4`) do not change.
- `src/Nivara.Extensions/Silk/SilkLauncher.cs` — `RmsNormGemvInt4Rope` launch arithmetic and guards only. `RmsNormGemvSubgroupInt4Rope` inherits the fix because it forwards.
- Downstream of `GemmInt4`: `SilkSmolLMGpuRunner.GemmBase` and `SilkQwenGpuRunner.GemmBase` when `int4Weights && aRows != 1`. That is prefill V/O (SmolLM) and prefill O (Qwen), plus any multi-row `GemmWithLora` INT4 call.
- Downstream of `RmsNormGemvInt4Rope`: decode QKV fused RoPE in both runners (`TryRmsNormGemvQkvRope` when `int4Weights`). Single-row decode only.
- Tests: new `SilkInt4KernelParityTests`; existing `RealCheckpoint_Int4_GreedyDecode_CpuMatchesSilk` is the acceptance gate and is not edited.
- Public API: none. Both types are internal/extension. No `PublicAPI` or package-validation change.
- Docs pins: no reader-facing doc change. Do not bump `DocsCoveragePins` for `docs/TODO.md`.

## Grounding notes

G1, after the plan commit, before implementation. No product decision left open; the amendments below follow from the docs and the in-repo contract.

- Microsoft Learn does not document OpenCL work-item ids. The OpenCL page points at the Khronos registry. The contract to copy is the in-repo one that already passes on this device: `gemm_int8` + `GemmGrid` (`outRow = get_global_id(0)`, `colBase = get_group_id(1) * TILECOLS`, four outputs per thread). Do not `vload4` packed nibbles; the #1975 note is about vector half loads, and INT8's byte `vload4` is one value per column, which INT4 is not.
- `TensorPrimitives.Dot` remarks (Learn, .NET 11): exact results may differ across OS/architecture. The CPU reference accumulates block-32 via `TensorsHelper.MultiplyCore`; the tiled kernel accumulates in K tiles of 16. A 0 ULP assert is the wrong contract. Kernel tests use the existing Silk scaled residual `max(|cpu-silk| / (1+|cpu|)) <= 1e-3`. A wrong-column bug is far above that bound.
- Code-memory has no indexed downstream edges for `SilkLauncher.GemmInt4` / `RmsNormGemvInt4Rope` (call sites are in the runners). Grep is the caller list: `GemmBase` in both GPU runners, and `TryRmsNormGemvQkvRope` plus the subgroup forwarder.
- RoPE launch amendment: the INT4 launcher over-launches versus pair columns, but the kernel partitions by `get_group_id` and the extra groups fall past V and return. That is inconsistent with INT8 and still gets aligned to the INT8 arithmetic, but it is not expected to be why token 1 is wrong.
- Checkpoint evidence after the tile fix (2026-12-24): SmolLM matches through token index 4 and diverges at index 5 (1911 vs 2642). Qwen token 0 moved from 64299 to 576 but CPU is still 12095. Kernel probes passed. Remaining gap is prefill still running the original F32 copies while CPU `QuantizeWeightsToInt4` runs INT4 for Q/K/V/MLP and the tied LM head. Input embedding stays the original row on both sides (`CopyEmbeddingRow` does not use `EmbedInt4`). Fix: upload `Dequantize` into the prefill F32 buffers and `tokEmbTransposed`. Do not invent new prefill epilogue kernels.
