# TODO — #1827 Silk GGUF Q4_K_M: end-to-end decode gibberish (kernel/layout debug)

## Problem

Issue #1827: GGUF+Silk end-to-end decode on locked Qwen2.5 0.5B Q4_K_M artifact produces gibberish on OpenCL (Intel GPU), even though Q4_K GEMV parity test passes. Command: `dotnet run -c Release --project samples/NivaraInference -- qwen --gguf "%USERPROFILE%\.ollama\models\blobs\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515" --silk --plain --text "What is the capital of France?"`

## Grounding (G1)

- Code-memory/code inspection: `src/Nivara.Extensions/Silk/SilkKernels.cs` GGUF helpers `read_q8_0/read_q5_0/read_q4_k/read_q6_k`; runner dispatch in `SilkQwenGpuRunner.cs`.
- CPU reference: `src/Nivara.Extensions/AI/GgufTensorDecoder.cs` (`DequantizeQ8_0`, `Q5_0`, `Q4_K`, `Q6_K`).
- Prime suspect: OpenCL plain `char` signedness is implementation-defined. `read_q8_0` uses `(int)((char)w[boff + 2u + within])` and `read_q6_k` uses `(float)((char)w[boff + 192u + g])`. If `char` is unsigned on Intel OpenCL compiler, signed Q8_0 quants / Q6_K scales are corrupted. Q8_0 is token_embd (tied LM head) in locked artifact -> corrupted LM head explains gibberish. Q4_K helper has no char cast (matches passing parity test).
- Q5_0/Q4_K helpers use bit math only.

## Root cause (confirmed)

1. **GGUF prefill used F32 LM head with null weight handle.** `SilkQwenGpuRunner` GGUF ctor sets `tokEmbTransposed = 0` when embedding is quantized (Q8_0 in locked artifact) and expects `RmsNormLmHeadQuant` via `tokEmbQuantBuf`. `ForwardCached` handled this, but `ForwardPrefillArgmax`/`Forward`/prefill paths called `RmsNormLmHead(... tokEmbTransposed ...)` unconditionally, producing garbage first-token logits and a poisoned KV cache. Fixed by making `RmsNormLmHead` dispatch to quantized LM head when `q4kWeights && tokEmbQuantBuf != 0`.
2. **OpenCL `char` signedness (defensive correctness fix).** `read_q8_0`/`read_q6_k` used `(char)` casts for signed GGUF bytes; OpenCL `char` signedness is implementation-defined. Replaced with explicit sign-extension. GPU-gated Q8_0/Q6_K parity tests pass after fix.

## Planned changes

1. **Fix OpenCL signedness** in `SilkKernels.cs` (done).
2. **Add GPU-gated parity tests** for Q5_0, Q6_K, Q8_0 GEMV kernels vs CPU `GgufTensorDecoder` reference (done).
3. **Fix GGUF prefill LM head dispatch** (done, root cause).
4. **Run targeted tests** and real OpenCL GGUF+Silk command on locked artifact (done).

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet build src/Nivara.Extensions/Nivara.Extensions.csproj -c Release`
- `dotnet build samples/NivaraInference/NivaraInference.csproj -c Release`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkQwenGgufQ4KPlumbing|FullyQualifiedName~Gguf"`
- GPU-gated parity tests (OpenCL available per user)
- Real command: `dotnet run -c Release --project samples/NivaraInference -- qwen --gguf "%USERPROFILE%\.ollama\models\blobs\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515" --silk --plain --text "What is the capital of France?"`

## Blast radius

- `src/Nivara.Extensions/Silk/SilkKernels.cs` (Q8_0/Q6_K dequant helper)
- `tests/Nivara.Tests/AutoDiff/SilkQwenGgufQ4KPlumbingTests.cs` (new GPU-gated tests)
- No public API changes.

## Planned commits

1. `docs: plan #1827 GGUF Silk gibberish debug`
2. `fix: sign-extend Q8_0/Q6_K bytes in GGUF Silk kernels (#1827)`
3. `test: add GPU-gated Q5_0/Q6_K/Q8_0 GEMV parity coverage (#1827)`
4. `docs: remove TODO.md — plan executed`

## GitHub issues log

- [x] #1827 — fixed (prefill LM head dispatch + Q8_0/Q6_K sign-extension); GPU parity + end-to-end verified

Reminder: as each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here.
