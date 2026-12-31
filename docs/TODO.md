# TODO: Extend real non-Q4K GGUF Silk smokes to Q5_0/Q6_K (#2138 follow-up)

## GitHub issues log

- [ ] #2138 — existing PR #2144; extend real smoke witnesses to remaining native non-Q4K quant families

## Problem

PR #2144 added real local Silk end-to-end smoke witnesses for F16, Q8_0, and Q4_0 (Qwen2.5-0.5B-Instruct GGUF). Remaining decoder-supported non-Q4K types not yet real-smoke-witnessed: Q5_0, Q6_K (native quantized kernel paths distinct from Q8_0/Q4_0/F16), and F32/BF16 (no real Qwen2.5-0.5B-Instruct GGUF artifact in that HF repo; F16 already covers the dequantized-to-F32 raw path representative).

## Grounding / constraints (G1)

- Silk-only, no silent fallback, unsupported types/names/metadata still fail loudly.
- Existing tests/pattern: `tests/Nivara.Tests/AutoDiff/SilkQwenGgufRealSmokeTests.cs` (GPU category, ignore when artifact/runtime unavailable, runtime probed separately, opens via `SilkQwenSession.OpenGguf`, prefill+decode).
- Native Silk GGUF kernel paths (from `SilkQwenGpuRunner`): Q4_K/Q5_0/Q6_K/Q8_0 have native quantized GEMM/GEMV paths; Q4_0/F16/BF16/F32 are supported by decoder but not native-quantized in that same kernel set (dequantized/F32 path).
- Real artifacts available in same family (`Qwen/Qwen2.5-0.5B-Instruct-GGUF`): `qwen2.5-0.5b-instruct-q5_0.gguf`, `qwen2.5-0.5b-instruct-q6_k.gguf`. No F32/BF16 GGUF in that repo.
- No production code changes. No public API changes.

## Blast radius

- `tests/Nivara.Tests/AutoDiff/SilkQwenGgufRealSmokeTests.cs` only (add two test methods following existing pattern).
- Docs note in `docs/QWEN.md` may be updated to mention Q5_0/Q6_K coverage (small factual note).

## Proposed changes

1. Add `OpenGguf_RealQwen25Q5_0_PrefillAndDecode_WhenArtifactPresent` and `OpenGguf_RealQwen25Q6_K_PrefillAndDecode_WhenArtifactPresent` to `SilkQwenGgufRealSmokeTests`.
2. Update `docs/QWEN.md` witness note to include Q5_0/Q6_K representatives.

## Verification

- Ask before running tests.
- `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkQwenGgufRealSmokeTests"` (GPU; requires local artifacts + OpenCL)
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (docs changed)
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`

## Planned commits

1. `docs: plan #2138 Q5_0/Q6_K real smoke follow-up`
2. `test: add Q5_0 and Q6_K real GGUF Silk smoke witnesses`
3. `docs: remove TODO.md — plan executed` (after G2)

## Notes

- As each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record it in the GitHub issues log. Do not wait until the end.
- No push without human confirmation (user already asked to push/update PR when completed; I will confirm before pushing).
