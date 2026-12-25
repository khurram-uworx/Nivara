# Plan: #2043 SIMD throughput probe for flat-accumulation INT8/INT4 CPU block-32 kernels

## GitHub issues log

- (none yet)

## Problem

Issue #2043 (milestone 1.5.9): PR #2041 aligned INT8/INT4 block-32 CPU matmul kernels to flat full-K scalar accumulation (matching Silk accumulation structure, fixing #2039 prefill logit drift). The new kernels are scalar fused dequant+mul+add loops with a contiguous per-block scale gather. This is parity-first but may regress CPU INT8/INT4 prefill throughput vs the old `TensorPrimitives.Dot`/`MultiplyCore` path.

We need a measured probe comparing current flat scalar vs a parity-preserving SIMD variant (and optionally the old block-boundary/MultiplyCore structure as measurement-only baseline), on representative prefill shapes (`SmolLM`/`Qwen` projection dims, `aRows>1`). Only change the kernel if the SIMD path is measurably faster and bitwise/acceptably equivalent for the same flat-order contract.

## Grounding / constraints (to confirm at G1)

- **Parity contract (non-negotiable):** flat full-K accumulation in ascending `k` order, one accumulator per output, no per-block boundary sum (#2039). Plain mul+add (no FMA) to match Silk `gemm_int8`/`gemm_int4` (`FP_CONTRACT OFF`) per kernel remarks.
- **Existing tests pin bitwise equality** for prefill shape (`MatMulTransposedB_PrefillShape_MatchesFlatScalarReference` in both `Int8Block32KernelsTests` and `Int4Block32KernelsTests`) via `BitConverter.SingleToInt32Bits` against a flat scalar reference (`aRows=8, aCols=576, bCols=576`, seed 2039). Any kernel change must remain bit-identical to that flat-order reference.
- **Layout:** weights `[inCols,outCols]` contiguous over `c` for fixed `k` (`baseIdx=k*bCols+c`); scales `[outCols,numBlocks]` strided across `c` by `numBlocks`, already gathered into contiguous `scaleScratch[c]` per block. Output contiguous over `c`. This makes the inner `c` loop SIMD-friendly.
- **INT4 nuance:** nibble unpack per element (branch/bit-twiddle) makes single-pass vectorization harder; dequant-row-to-temp then SAXPY is the lower-risk candidate.
- **No-FMA risk:** `TensorPrimitives.MultiplyAddEstimate`/FMA or JIT-emitted FMA would break bitwise/no-FMA contract. Probe candidates must avoid FMA (separate multiply/add ops, or explicit Vector<float> with verified op order). Need to confirm .NET 11 `TensorPrimitives`/Vector behavior during grounding.
- **Benchmarks are human-run** (AGENTS.md) — agent must not run timing benchmarks; probe will be runnable by human in Release.

## Probe lifecycle (step 0)

- Checked existing modes: `tests/Nivara.SimdProbe/Int4MatmulProbe.cs` (`-- int4-matmul`, #2032 follow-up) measures decode (`aRows==1`) fused INT4/INT8 vs pre-dequantized dense F32 `MultiplyCore` — different question (no prefill `aRows>1`, no flat-vs-old-vs-SIMD comparison). No existing mode covers #2043. Decision: add a new SimdProbe mode (sibling of Int4MatmulProbe) rather than a temp harness; it is reusable for future block-32 kernel regressions.

## Proposed changes

1. **Add `tests/Nivara.SimdProbe/Int8Int4PrefillMatmulProbe.cs`** (new mode `int8-int4-prefill`) with:
   - Correctness gate: for each candidate, assert bitwise equality (`BitConverter.SingleToInt32Bits`) vs the flat scalar reference (same reference logic as tests) on representative prefill shapes. Also verify current kernel matches.
   - Benchmark (human-run, Release): median-of-N interleaved A/B rounds, alternating first-measured side, reporting median ms/iter and ratio vs current flat scalar.
   - Shapes (prefill, `aRows>1`): SmolLM-ish `aRows=8, aCols=576, bCols=576` (matches test); Qwen-ish projections e.g. `aRows=8, aCols=896, bCols=896` (qkv/o), `aRows=8, aCols=896, bCols=4864` (gate/up), `aRows=8, aCols=4864, bCols=896` (down); optionally `aRows=32` variant for longer prefill.
   - Candidates (both INT8 and INT4):
     - `flat-scalar` (current): call real `Int8Block32Kernels.MatMulTransposedB` / `Int4Block32Kernels.MatMulTransposedB`.
     - `flat-scalar-ref` (inline copy of reference loop, confirms baseline) — optional; may just use current kernel as baseline.
     - `old-block-boundary` (measurement-only baseline): reconstructed from `146d5a63^` (per-32-block dequant + `TensorsHelper.MultiplyCore<float>(..., bTransposed:false)` + block sum). Not parity-equivalent; reported for throughput context only, excluded from bitwise-equality gate (or gated against its own expected value only as a sanity check / clearly labeled).
     - `simd-dequant-row-saxpy` (candidate): flat k-order preserved. Per block gather scales (same). For each k: dequant contiguous row into temp float buffer `temp[c] = (float)wData[baseIdx+c] * scaleScratch[c]` (scalar or vectorized), then `outRow[c] += av * temp[c]` via explicit `Vector<float>` loop (separate mul+add, no FMA) over contiguous spans. INT4 variant unpacks nibble during dequant into temp row. This keeps flat k-order and per-element op sequence equivalent (dequant mul, then av mul, then add) — verify bitwise.
   - If a candidate is not bit-identical, report it as `NOT BITWISE` and exclude from "faster+equivalent" recommendation.

2. **Wire probe into SimdProbe**: add `int8-int4-prefill` case in `tests/Nivara.SimdProbe/Program.cs`; document mode in `tests/Nivara.SimdProbe/README.md` (purpose, shapes, contract, how to run, findings placeholder).

3. **Only if a SIMD candidate is measurably faster and bitwise-equivalent** (human confirms benchmark): swap the kernel implementation in `Int8Block32Kernels.cs` / `Int4Block32Kernels.cs` to the winning variant, keeping the flat-k/no-FMA contract and comments updated. Keep old block-boundary only in probe (measurement reference).

4. **Docs/coverage pins**: this change adds no `docs/*.md` file and no public API changes; `DocsCoveragePins` likely unchanged. Re-check during G2. No CHANGELOG required unless kernel behavior/perf contract text changes (probe-only is not a public API change).

## Blast radius

- New files only (probe): `tests/Nivara.SimdProbe/Int8Int4PrefillMatmulProbe.cs`, edits to `tests/Nivara.SimdProbe/Program.cs`, `tests/Nivara.SimdProbe/README.md`. No `src/Nivara` changes unless a SIMD candidate wins (step 3, gated on human-run benchmark evidence).
- If step 3 happens: `src/Nivara/AutoDiff/Nn/Int8Block32Kernels.cs`, `src/Nivara/AutoDiff/Nn/Int4Block32Kernels.cs` (internal static kernels). Call sites unchanged (same signature/semantics): `LlamaDecoderBlock.cs` (decode + prefill projections) and `LlamaForCausalLM.cs` (lm_head). Existing tests `Int8Block32KernelsTests`, `Int4Block32KernelsTests` are the parity guard (bitwise prefill + evidence test).
- Risk: FMA/rounding divergence breaking bitwise parity; INT4 unpack overhead dominating SIMD gain; aRows>1 prefill only (decode aRows==1 path also uses same kernel but probe focuses on prefill shapes per issue).

## Verification (ask before running tests)

- Build: `dotnet build tests/Nivara.SimdProbe/Nivara.SimdProbe.csproj -c Release`
- Targeted tests (ask first): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Int8Block32KernelsTests|FullyQualifiedName~Int4Block32KernelsTests"`
- Probe correctness (fast, not a benchmark timing gate): `dotnet run -c Release --project tests/Nivara.SimdProbe -- int8-int4-prefill --correctness` (agent may run if quick; benchmark mode human-run only).
- Format before commit/push: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Docs gate (if docs touched): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (only needed if docs/pins change).

## Planned commits

1. `docs: plan #2043 INT8/INT4 prefill matmul SIMD probe in TODO.md`
2. `test: add int8-int4 prefill matmul SIMD probe mode` (probe + Program.cs + README)
3. (conditional, only with human-confirmed benchmark win + bitwise proof) `perf: use SIMD flat-accumulation path for INT8/INT4 block-32 prefill matmul`
4. `docs: remove TODO.md — plan executed` (after G2 clears)

## Reminder

As each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the GitHub issues log above. Do not rely on memory or wait until the end of the plan.
