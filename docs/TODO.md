# Issue #2051 — evaluate SilkInt8Quantizer.Upload in INT8 runner paths

Evaluate whether SmolLM/Qwen INT8 upload sites can switch to `SilkInt8Quantizer.Upload` / `UploadWidened` without a behavior change. The accepted resolution is: they cannot. No runner edit, no new helper, no test change. Record the evaluation on the issue and close it.

As each task executes, if deferred work appears, do not file a follow-up until the human confirms. The human asked to see suggestions first and to open issues only after an explicit ok.

## GitHub issues log

- [ ] BF16 layer INT8 upload may double-transpose — pending human ok before filing. `UploadTBf16Int8` passes already-transposed weights to `QuantizeFromBf16`, which treats the span as checkpoint `[out, in]` and transposes again inside `QuantizeFromCheckpoint`. Not part of this issue (no behavior change intended).

## Problem

PR #2049 added `Dequantize`, `Upload`, and `UploadWidened<T>` to `SilkInt8Quantizer` to mirror `SilkInt4Quantizer`. INT4 runner paths already call the helper. INT8 runner paths still quantize and upload by hand. The issue asks to replace manual upload only where the buffer lifecycle matches the helper contract (packed + scale + dequantized F32), and to keep manual upload where the lifecycle differs on purpose. No behavior change.

## Evaluation

`SilkInt8Quantizer.Upload` always returns three device buffers: packed INT8, scales, and a dequantized F32 copy. `UploadWidened<T>` widens to float, then calls `Upload`. INT4 runners store that third buffer and prefill reads it. `PrefillGemm` takes the dequantized fast path only when `int4Weights && lora is null`.

INT8 does not. Decode reads the pack. Prefill reads a separately owned exact transposed F32 buffer (`*F32` / `tokEmbTransposed`). `W*Prefill` prefers `*F32` when it is non-zero.

Sites that do not match, and stay manual:

- Layer projections, both runners, float / Half / BF16: `UploadTInt8`, `UploadTHalfInt8`, `UploadTBf16Int8` return pack + scale only. Constructors then upload exact transposed F32 via `UploadT`, `UploadTHalfAsF32`, or `UploadTBf16AsF32`.
- Token embeddings, both runners, float / Half / BF16 constructors: INT8 keeps the exact transposed embedding and uploads pack + scale beside it. INT4 releases that buffer and replaces it with the helper's dequantized copy.

Wiring `Upload` into `*F32` would make INT8 prefill a quantized round-trip, which is what INT4 does on purpose and what this issue forbids. Calling the helper and dropping the third buffer would allocate a device buffer nothing owns.

Two further mismatches, even on the pack half:

- Manual INT8 mostly uses `runtime.Allocate(qw.Length)`, which is `qw.Length * sizeof(float)` bytes. The helper uses `AllocateBytes(qw.Length)`. SmolLM's float token-embedding path already uses `AllocateBytes`; Qwen's does not. Switching would shrink those buffers.
- `UploadTBf16Int8` is not an `UploadWidened` swap. See the issues log. `(float)BFloat16` is `BitConverter.Int32BitsToSingle(bits << 16)` (dotnet/runtime `BFloat16.cs`, explicit operator to float; Microsoft Learn `BFloat16.op_Explicit`). That matches `QuantizeFromBf16`'s widen. The layouts still do not match, because of the extra transpose.

Out of the issue's stated runner scope, and also not a match: `GpuText*Classifier.UploadInt8Weights` (preallocated buffers, no dequantized copy; conv weights are flat block-32) and `SilkLlamaLoRATrainer.UploadQuantizedTransposed` (pack + scale only, its own transpose).

`SilkQuantizerHelperParityTests` already pins the helper. No runner test needs to change if no runner path changes. `DocsCoveragePins` does not move: no reader-facing doc, citation, or fenced snippet is added. `docs/TODO.md` is excluded from the doc scan.

## Proposed changes

None in source. After this plan is committed and grounded, comment the evaluation on #2051 and close the issue.

Do not open a pull request. After this file is removed the branch tree matches `main`. An empty PR would not review anything.

## Verification

- Re-read the helper, the six layer upload methods, and the token-embedding INT8 blocks against the comment before posting it.
- No `dotnet test`. No runner path changes, so there is no targeted suite to run. The full suite is not a substitute for a change that was not made.

## Planned commits

1. `docs: plan #2051 INT8 upload evaluation in TODO.md` — this file.
2. `docs: remove TODO.md — plan executed` — after the issue comment is posted, the issue is closed, and both G2 reviews clear.

## Blast radius

Zero source files. Callers of `SilkInt8Quantizer.Upload` stay the helper itself and `SilkQuantizerHelperParityTests`. Runner symbols are read, not edited: `UploadTInt8`, `UploadTHalfInt8`, `UploadTBf16Int8`, and the token-embedding blocks in `SilkQwenGpuRunner` / `SilkSmolLMGpuRunner` (including the `.F16` and `.Bf16` partials).

## Grounding (G1)

- Microsoft Learn: `BFloat16` has an explicit conversion to `float` (`System.Numerics.BFloat16.op_Explicit`, .NET 11). The runtime body is `BitConverter.Int32BitsToSingle(value._value << 16)`. `UploadWidened` with `(float)v` is therefore the same widen as `QuantizeFromBf16`, not a different numeric conversion. It is still the wrong call, because the input layout differs.
- `SilkRuntime.Allocate(int floatCount)` is `AllocateBytes((ulong)floatCount * sizeof(float))`. The helper's packed buffer is byte-sized; the manual INT8 path is not, except SmolLM's float token embedding.
- Code-memory: no caller outside the helper and `SilkQuantizerHelperParityTests` references `SilkInt8Quantizer.Upload`. INT4 runner methods already delegate to `SilkInt4Quantizer.Upload` / `UploadWidened`.

No new decision. The accepted resolution stands: do not switch the call sites.
