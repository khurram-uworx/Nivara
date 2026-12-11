# TODO — Silk INT4 synthetic probe (SmolLM end-to-end tok/s A/B)

Branch: `khurram/silk-int4`

## Problem

We have Silk/OpenCL INT8 block-quantized decode (`SilkWeightQuantization.Int8Block32`, block-32 symmetric, F32 scale, in-kernel dequant, F32 accumulators; opt-in). Docs report modest synthetic Intel Xe decode gain (~1.54x over BF16). We need to know whether INT4 (4-bit) gives meaningful additional bandwidth/perf headroom on iGPU before investing in GGUF Q4_K_M loader/native support.

User request: "full smollm synthetic weights end to end tok/s A/B figures" in `tests/Nivara.GpuProbe/`.

## Decision / scope (needs human confirmation at G1)

To produce *end-to-end SmolLM tok/s* (not just a GEMV microbench) for INT4, the INT4 format must run through the real `SilkSmolLMSession`/`SilkSmolLMGpuRunner` decode path. That means minimal runtime INT4 support (mirroring INT8), not a standalone probe kernel only.

Proposed minimal scope:
- Add `SilkWeightQuantization.Int4Block32` (experimental/probe-oriented, symmetric block-32 nibble-packed, F32 scale) — same block size as INT8 for fair comparison.
- Add host quantizer (`Int4Block32Quantizer` in core or Silk-side helper mirroring `SilkInt8Quantizer` / `Int8Block32Quantizer`).
- Add OpenCL INT4 GEMV kernels needed by SmolLM decode (mirror INT8 kernels used by decode: `rms_norm_gemv_int4`, `rms_norm_gemv_int4_rope` / fused qkv, `gemm_gemv_int4` / o+gate+up+down paths as used by runner; confirm exact set by reading runner).
- Wire `SilkSmolLMGpuRunner` + `SilkSmolLMSession` to accept `Int4Block32` (quantize weights, upload, dispatch).
- Add `tests/Nivara.GpuProbe` mode (e.g. `silk-int4` / `smollm-quant-ab`) that builds synthetic SmolLM weights (deterministic), runs BF16/INT8/INT4 decode end-to-end, and reports tok/s + correctness sanity.
- Add GpuProbe reference to `Nivara.Extensions` (needed for `SilkSmolLMSession`).

Out of scope / not claimed:
- GGUF Q4_K_M support (different format: k-quant super-blocks/scales+mins/mixed recipe). This probe uses a simple symmetric INT4 block-32 format to answer perf viability only.
- Qwen runner INT4 wiring (can follow if SmolLM proves out).
- CPU path INT4, loader/dequant, quantized training.
- Production-quality INT4 kernel tuning; correctness parity beyond synthetic sanity.

## SmolLM shape (A/B)

Use `SmolLMConfig` defaults (SmolLM-135M): hidden=576, layers=30, heads=9, kv_heads=3, intermediate=1536, vocab=49152, max_pos=2048, rope_theta=10000, rms_norm_eps=1e-5, no attention bias. Synthetic deterministic weights.

## Planned changes (sketch)

1. **Format/quantizer**
   - `SilkWeightQuantization.Int4Block32 = 2`.
   - `Int4Block32Quantizer` (block=32, symmetric, nibble pack 2 values/byte, F32 scale per block). API mirrors `Int8Block32Quantizer` (`Quantize`, `QuantizeFromCheckpoint`, `QuantizeFromBf16`).
   - Quantize rule: scale = max(abs(block))/7, q = round(x/scale) clamped [-8,7], pack (q0 & 0xF) | ((q1 & 0xF) << 4).
2. **Silk kernels (OpenCL C)**
   - INT4 decode GEMV/GEMV-fused kernels mirroring INT8 variants used by SmolLM runner. Dequant: `((nibble signed) * scale)` where nibble is sign-extended from 4 bits.
   - Keep F32 activations/accumulators.
3. **Runner/session wiring**
   - `SilkSmolLMGpuRunner`: accept Int4Block32, quantize+upload packed int4 weights + scales, select INT4 kernels.
   - `SilkSmolLMSession`: accept Int4Block32 (no env var auto-enable; explicit only).
4. **GpuProbe**
   - Add `Nivara.Extensions` project reference.
   - Add mode `smollm-quant` (or `silk-int4`) that runs synthetic SmolLM end-to-end decode for BF16, INT8, INT4; reports tok/s, ms/token, peak-ish alloc not primary; correctness sanity (same prompt tokens -> finite logits/greedy tokens not NaN; optional BF16-vs-INT4 argmax drift note).
   - Document in `tests/Nivara.GpuProbe/README.md`.

## Verification

- `dotnet build tests/Nivara.GpuProbe/Nivara.GpuProbe.csproj -c Release`
- `dotnet build src/Nivara.Extensions/Nivara.Extensions.csproj -c Release`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before push)
- Targeted tests (ask before running): existing Silk INT8 / SmolLM parity tests not affected by default path; add small quantizer roundtrip/correctness test for INT4 if placed in test project.
- Manual probe run (human-run on iGPU): `dotnet run -c Release --project tests/Nivara.GpuProbe -- smollm-quant --rounds 3`
- Docs gate if docs changed.

## Blast radius

- `src/Nivara/AutoDiff/Nn/` or `src/Nivara.Extensions/Silk/` (new INT4 quantizer) - new type/file only.
- `src/Nivara.Extensions/Silk/SilkWeightQuantization.cs` - adds enum member (public API; needs PublicAPI.Unshipped update).
- `src/Nivara.Extensions/Silk/SilkKernels.cs` - adds kernel strings/constants.
- `src/Nivara.Extensions/Silk/SilkSmolLMGpuRunner.cs` (+ maybe partials) - new quantization branch.
- `src/Nivara.Extensions/Silk/SilkSmolLMSession.cs` - constructor accepts new enum value.
- `tests/Nivara.GpuProbe/*` - new mode + project reference.
- Public API: new enum value + any new public types => update PublicAPI.Unshipped.txt; intentional additive.

## GitHub issues log

- (none yet)

## G1 grounding notes (to complete before implementation)

- Confirm INT4 packing/order matches what OpenCL kernel reads (nibble order). Prefer explicit little-endian nibble packing documented in code.
- Confirm SmolLM decode path kernels used by runner for INT8 so INT4 mirrors the same set (no missing kernel at runtime).
- Confirm `Nivara.GpuProbe` adding reference to `Nivara.Extensions` is acceptable (probe project; already references Silk.NET packages).
- Confirm scope with human: full end-to-end SmolLM tok/s A/B requires minimal runtime INT4 support in `src/Nivara.Extensions/Silk` (additive). Alternative was GEMV-only microbench, but user asked for end-to-end figures.
- Blocked decision: if INT4 kernel is slower than INT8 on target iGPU, we still report figures (that's the point of the probe). No "fix by assumption".
