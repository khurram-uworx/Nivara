# TODO: Real non-Q4K GGUF Silk smoke witness (#2138)

## GitHub issues log

- [ ] #2138 — Add real non-Q4K GGUF Silk smoke witness for generalized GGUF raw path (this plan)

## Problem

Issue #2138 (follow-up to #2134/#2137): the generalized Silk GGUF raw-load API (`SilkQwenSession.OpenGguf`) supports decoder-recognized tensor types end-to-end, and #2137 added a synthetic F16 qwen2 GGUF witness (probe acceptance + reader map/decode). There is no real local non-Q4K GGUF Silk end-to-end smoke in CI/local test evidence (like the real Qwen Q4_K smoke used for the locked Q4_K_M artifact). A real non-Q4K GGUF witness would confirm the generalized raw path loads and generates on Silk, not just probe/reader.

## Grounding / constraints (G1)

- Scope: Silk-only, no silent fallback, unsupported types/names/metadata must keep failing loudly (per issue).
- Existing real Q4K smoke: `tests/Nivara.Tests/AutoDiff/SilkQwenGgufQ4KPlumbingTests.cs::Q4K_RealCheckpoint_Smoke_PrefillAndDecode_WhenArtifactPresent` (GPU-categorized, ignored when artifact/runtime unavailable) uses locked ollama blob `sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515` (Qwen2.5-0.5B-Instruct Q4_K_M, qwen2 architecture). #1843 regression test uses same artifact via `SilkQwenSession.OpenGgufQ4K`.
- Generalized API under test: `SilkQwenSession.OpenGguf(config, ggufPath, ...)` (`src/Nivara.Extensions/Silk/SilkQwenSession.cs`). Supported decoder types: F32/F16/BF16/Q8_0/Q5_0/Q4_0/Q4_K/Q6_K (`src/Nivara.Extensions/AI/GgufTensorDecoder.cs`). Native Silk quantized kernels for Q4_K/Q5_0/Q6_K/Q8_0; other supported types dequantized to F32 for execution (runner path).
- Witness family choice: Qwen/Qwen2.5-0.5B-Instruct-GGUF (same model family/architecture/vocab as locked Q4K smoke) provides real F16/Q8_0/Q4_0/Q5_0/Q6_K artifacts. Minimum per issue: at least one F16 and one Q8_0/Q4_0 representative.
- No new public API, no behavior change. Test/docs only.

## Blast radius

- New test file only: `tests/Nivara.Tests/AutoDiff/SilkQwenGgufRealSmokeTests.cs` (GPU category, ignored when artifact/runtime unavailable). No production code changes.
- Small docs note: `docs/QWEN.md` GGUF section (records witness source/path convention). No snippet/citation/pin impact.
- No existing tests modified. No package surface changes.

## Proposed changes

1. Add `SilkQwenGgufRealSmokeTests` (GPU) with real-smoke assertions that:
   - resolve a local witness path (env `NIVARA_TEST_QWEN25_GGUF_DIR`, then `D:\models\Qwen2.5-0.5B-Instruct-GGUF`, then HF cache snapshots for `models--Qwen--Qwen2.5-0.5B-Instruct-GGUF`).
   - ignore when artifact missing; probe `SilkRuntime` separately and ignore when OpenCL/Silk unavailable (real model failures must not be swallowed).
   - load config via `GgufQwenModelReader.LoadRawMapped` (internal), open via `SilkQwenSession.OpenGguf`, run `ForwardPrefillArgmax` + `ForwardCachedArgmax`, assert token ids in vocab range.
   - cover F16 and Q8_0/Q4_0 representatives (F16 dequant path; Q8_0 native quantized; Q4_0 quantized dequantized).
2. Record witness source/path convention in test summary and `docs/QWEN.md`.

## Verification

- `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release`
- Ask before running tests; targeted:
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkQwenGgufRealSmokeTests"`
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GgufModelProbeTests|FullyQualifiedName~GgufQwenModelReaderTests|FullyQualifiedName~GgufTensorDecoderTests|FullyQualifiedName~LocalSilkChatLoaderTests|FullyQualifiedName~SilkQwenGgufQ4KPlumbingTests"`
- Docs changed: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`

## Planned commits

1. `docs: plan #2138 real non-Q4K GGUF Silk smoke witness`
2. `test: add real non-Q4K GGUF Silk smoke witnesses`
3. `docs: remove TODO.md — plan executed` (after G2 reviews clear)

## Notes

- As each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record it in the GitHub issues log. Do not wait until the end.
- No push. No PR without human confirmation.
