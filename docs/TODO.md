# TODO — SilK GGUF Q4_K_M decode: Stage 0 (instrument + device argmax)

Issue: #1843 — Silk GGUF Q4_K_M decode ~10x slower than BF16/safetensors.

## Problem

The GGUF Q4_K_M cached-decode path (`SilkQwenGpuRunner`) lags the native BF16 Silk path by
~10x on the locked Qwen2.5-0.5B artifact. Two structural causes are in scope for Stage 0:

1. **CPU argmax + full-logits readback.** `ForwardCachedArgmax` delegates GGUF to `ForwardCached`
   (src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs:753-759), which allocates a fresh 151936-float
   logits buffer per token (`runtime.Allocate(vocabSize)`, :1163), downloads ~608 KB (:1187), and
   CPU-argmaxes. The non-GGUF path reuses the persistent `logitsBuf` and calls `ArgMaxDevice`
   (`ArgMaxPartial`, :862-872) with a ~4.7 KB partial readback (594 groups).
2. **No GGUF decode profiling.** `ForwardCached` has no `Stopwatch`/`Finish` phase timing, and the
   CLI `profile` mode for `--gguf --silk` routes to `RunBenchmarkSilkFromGguf`
   (samples/NivaraInference/Program.cs:1297-1300), which never enables `ProfilingEnabled`. We cannot
   see where the 10x goes on the real artifact.

Stage 1 (subgroup K-split GGUF kernels + mixed-type QKV+RoPE kernel) is gated on the Stage 0 profile.

## Proposed changes

### 1. Shared decode body + device argmax (SilkQwenGpuRunner.cs)
- Extract private `void DecodeCachedCore(int tokenId, int position)` from `ForwardCached`, merged with
  the `ForwardCachedArgmax` branch union (q4k / int8 / int4 / bf16 / f32). It writes final logits into
  the persistent `logitsBuf` field (`logitsBuf = runtime.Ensure(logitsBuf, vocabSize)`), carries the
  per-phase profiling (`Stopwatch` + `runtime.Finish()`), and accumulates dispatch/copy counters.
- Preserve: `lastLayerWoType = w.WoType` before `DecodeOproj` in the GGUF branch (needed by
  `DecodeOproj` :1708), `EnsureRopeTables(position+1)`, `EnsureWorkspace(1)`, `cachedLen` update.
- `ForwardCachedArgmax`: delete the `q4kWeights` CPU-argmax early branch; call `DecodeCachedCore`
  then `ArgMaxDevice(logitsBuf.Handle, vocabSize)`.
- `ForwardCached`: call `DecodeCachedCore` then `runtime.Download(logitsBuf.Handle, vocabSize)`;
  remove the per-token `Allocate`/`Release`.

### 2. GGUF profile CLI (samples/NivaraInference/Qwen.cs, Program.cs)
- Add a GGUF profile entry point that sets `session.ProfilingEnabled = true` around decode, prints
  `GetDecodeProfile()` via the existing `PrintSilkDecodeProfile`, resets profiling.
- `Program.cs`: route `mode == "profile"` + `--gguf --silk` to it; leave `benchmark` unchanged.

### 3. Tests (tests/Nivara.Tests/AutoDiff/)
- New `SilkQwenGgufArgmaxParityTests`: two identical synthetic sessions (deterministic fixed-seed
  weights); assert `argmax(ForwardCached(...)) == ForwardCachedArgmax(...)` exactly.
- Extend `SilkQwenGgufSyntheticDiagTests`: with profiling on, assert `TokenCount == N`,
  `KernelDispatches > 0`, `QueueCopies > 0`, every phase bucket `>= 0`, `TotalMs == sum(phases)`
  (structural, no wall-clock threshold).

### 4. Docs
- `docs/SILK.md` §14 steady-state contract: GGUF `ForwardCachedArgmax` now uses the device-argmax
  path with no `Finish` when profiling off.
- `docs/plan/QWEN-Q4KM.md`: record Stage 0 and queued subgroup work (Handoff/Task 8).

## Verification

- `dotnet build Nivara.slnx`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkQwenGguf"` (ask before running)
- Docs changed → run `dotnet test … --filter "FullyQualifiedName~Nivara.Tests.Docs"` and the snippet gate.
- Human-run measurement gate: locked Q4_K_M benchmark + `qwen profile --gguf --silk`; agent reads
  `data\qwen-bench\` outputs after confirmation. Then order Stage 1.

## Blast radius

- `SilkQwenGpuRunner.cs`: `ForwardCached`, `ForwardCachedArgmax`, new `DecodeCachedCore`; affects all
  callers of cached decode (Qwen samples, tests). `ForwardCached` must still return full logits.
- `SilkQwenSession.cs`: no API change (already proxies profiling + `ForwardCachedArgmax`).
- `samples/NivaraInference/{Qwen.cs,Program.cs}`: new profile route; no change to benchmark/default.
- Tests: new parity fixture + extended synthetic diag; existing GGUF/rope/plumbing tests unchanged.
- Does **not** touch `SilkKernels.cs` / `SilkLauncher.cs` (Stage 1).

## Planned commits

1. `docs: plan Silk GGUF decode Stage 0 in TODO.md`
2. `refactor(silk): share GGUF cached-decode body and add device argmax`
3. `feat(samples): add GGUF Silk decode profile mode`
4. `test(silk): pin GGUF device-argmax parity and decode profiling`
5. `docs: record Stage 0 decode profile path and queued subgroup work`
6. `docs: remove TODO.md — plan executed` (after G2)

## GitHub issues log

- [x] #1875 — mixed-type fused QKV+RoPE for GGUF Q4_K_M (Q5_0 Q/K + Q8_0 V); #1825 fusion does not fire on the locked artifact (created while reviewing Stage 0 blast radius)
