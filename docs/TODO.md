# TODO — #1827 Silk GGUF Q4_K_M: end-to-end decode gibberish (kernel/layout debug)

## Problem

Issue #1827: GGUF+Silk end-to-end decode on locked Qwen2.5 0.5B Q4_K_M artifact produces gibberish on OpenCL (Intel GPU), even though Q4_K GEMV parity test passes. Command: `dotnet run -c Release --project samples/NivaraInference -- qwen --gguf "%USERPROFILE%\.ollama\models\blobs\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515" --silk --plain --text "What is the capital of France?"`

## Grounding (G1)

- Code-memory/code inspection: `src/Nivara.Extensions/Silk/SilkKernels.cs` GGUF helpers `read_q8_0/read_q5_0/read_q4_k/read_q6_k`; runner dispatch in `SilkQwenGpuRunner.cs`.
- CPU reference: `src/Nivara.Extensions/AI/GgufTensorDecoder.cs` (`DequantizeQ8_0`, `Q5_0`, `Q4_K`, `Q6_K`).
- Prime suspect: OpenCL plain `char` signedness is implementation-defined. `read_q8_0` uses `(int)((char)w[boff + 2u + within])` and `read_q6_k` uses `(float)((char)w[boff + 192u + g])`. If `char` is unsigned on Intel OpenCL compiler, signed Q8_0 quants / Q6_K scales are corrupted. Q8_0 is token_embd (tied LM head) in locked artifact -> corrupted LM head explains gibberish. Q4_K helper has no char cast (matches passing parity test).
- Q5_0/Q4_K helpers use bit math only.

## Planned changes

1. **Fix OpenCL signedness** in `SilkKernels.cs`:
   - Q8_0: sign-extend byte explicitly (`int q = (int)w[idx]; q = (q & 0x80) != 0 ? q - 256 : q;`).
   - Q6_K: same for scale byte.
2. **Add GPU-gated parity tests** in `tests/Nivara.Tests/AutoDiff/SilkQwenGgufQ4KPlumbingTests.cs` for Q5_0, Q6_K, Q8_0 GEMV kernels vs CPU `GgufTensorDecoder` reference (skips when no OpenCL). Covers acceptance criterion.
3. **Run targeted tests** and real OpenCL GGUF+Silk command on locked artifact.
4. **If still broken**, bisect: compare first-token/prefill logits against CPU GGUF path; add/inspect parity for the failing type.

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

- [ ] #1827 — GGUF+Silk end-to-end gibberish on OpenCL (this task)

Reminder: as each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here.
