# Fix the two INT8 upload gaps found while evaluating #2051

Stay on `khurram/2051`. Do not file follow-up issues. There is no pull request yet; create one after the work lands, because the earlier instruction was to push and open a PR and this turn asked to update that PR.

As each task executes, if a new concern appears that is outside this plan, stop and ask. Do not file it unless the human says to.

## GitHub issues log

- [x] #2051 — evaluated; closed. These two gaps are the follow-ups, fixed here instead of new issues.

## Problem

1. `UploadTBf16Int8` in both Silk runners passes already-transposed weights to `SilkInt8Quantizer.QuantizeFromBf16`. That method expects checkpoint `[out, in]` and transposes again inside `QuantizeFromCheckpoint`. Decode then reads a wrongly laid-out pack. Prefill still reads the exact F32 copy, so prefill parity does not catch it. CPU `QuantizeLinearInt8` / `QuantizeEmbeddingInt8` pass checkpoint layout and stay correct. Do not change them.

2. Manual INT8 packed uploads use `runtime.Allocate(qw.Length)`, which is `qw.Length * sizeof(float)` bytes. The helper and SmolLM's float token embedding use `AllocateBytes`. INT8 kernels index `b[row * bCols + col]` with `row < inDim` and `col < outDim`, and `vload4` is guarded by `outCol0 + 3 < bCols`, so the logical packed length is the whole read. Shrinking the buffer does not change numerics.

## Proposed changes

`UploadTBf16Int8` in `SilkQwenGpuRunner` and `SilkSmolLMGpuRunner` matches `UploadTHalfInt8`: widen the already-transposed `BFloat16` span with `(float)v` (same bits as `BitConverter.Int32BitsToSingle(bits << 16)`), then `SilkInt8Quantizer.Quantize`. Still return only pack + scale. Constructors keep uploading exact F32 via `UploadTBf16AsF32`. Do not call `Upload` / `UploadWidened`; that would replace the exact prefill copy with a dequantized one.

Packed INT8 allocations switch to `AllocateBytes((ulong)qw.Length)`:

- Qwen: `UploadTInt8`, `UploadTHalfInt8`, `UploadTBf16Int8`, and the three token-embedding sites (float, F16, BF16 constructors).
- SmolLM: `UploadTInt8`, `UploadTHalfInt8`, `UploadTBf16Int8`, and the F16/BF16 token-embedding sites. The float token-embedding site already uses `AllocateBytes`.
- `SilkLlamaLoRATrainer.UploadQuantizedTransposed`: packed handle only. Scales stay `Allocate`, because they are floats.

Classifiers already allocate packed INT8 with `AllocateBytes`. Leave them.

## Tests

- CPU, no GPU: non-square already-transposed BF16 data. `QuantizeFromBf16` of that span differs from `Quantize` of the widened span. Pins the API contract so the wrong call is visible.
- GPU: tiny Qwen and SmolLM, one layer, non-square MLP (`64` hidden, `128` intermediate). BF16+INT8 `ForwardCached` matches the float+INT8 runner built from the same widened weights, bit for bit. Prefill uses exact F32 on both sides, so only decode pins the pack layout.

## Verification

- `dotnet build Nivara.slnx -c Release` after the code change.
- Targeted: `FullyQualifiedName~SilkQuantizerHelperParityTests|FullyQualifiedName~SilkInt4ConstructionParityTests` in Release. Ask is already covered by the earlier instruction to test the branch changes. Do not start the full suite.

## Planned commits

1. `docs: plan INT8 upload gap fixes in TODO.md`
2. `Fix BF16 INT8 layer upload so it quantizes the transposed layout once`
3. `Allocate INT8 packed weights by byte length`
4. `docs: remove TODO.md — plan executed` after G2.

## Blast radius

- Edited symbols: `SilkQwenGpuRunner.LayerWeights.UploadTBf16Int8`, `SilkSmolLMGpuRunner.LayerWeights.UploadTBf16Int8`, the INT8 packed `Allocate` sites listed above, `SilkLlamaLoRATrainer.UploadQuantizedTransposed`.
- Downstream: BF16+INT8 decode in both runners. Prefill numerics unchanged (exact F32 copy stays). Float and Half INT8 numerics unchanged; only their packed buffer size shrinks. CPU quantizers unchanged.
- Tests that cover the decode path: new GPU comparison; existing `RealCheckpoint_Bf16_Int8_*` should move closer to CPU, not away, because CPU already quantizes checkpoint layout once. Those tests need a local checkpoint and are not part of the targeted run.

## Grounding (G1)

- Microsoft Learn / dotnet runtime: `(float)BFloat16` is `BitConverter.Int32BitsToSingle(value._value << 16)`. Same widen as `QuantizeFromBf16`. The bug is the extra transpose, not the conversion.
- `SilkRuntime.Allocate(int)` is `AllocateBytes(count * sizeof(float))`.
- Code-memory: `QuantizeFromBf16` callers are the two `UploadTBf16Int8` methods (wrong layout) and the Llama CPU helpers (checkpoint layout, correct). No other runner caller.
- Kernel bound: `gemm` INT8 reads `b[bRow * bCols + outCol]` only when `bRow < aCols && outCol < bCols`. Packed length `inDim * outDim` covers every read.

No new decision. The human asked to fix both gaps on this branch.
