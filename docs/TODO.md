# 2123 follow-ups: public probe surface + HF tensor audit

## GitHub issues log

- [ ] #2123 follow-up work on PR #2126 (no new issue created yet; scope requested by human).

## Problem

Two follow-ups requested on PR #2126:
1. Probe location/access for `NivaraChat -> Nivara.Samples -> Nivara.Extensions/Nivara` flow: A4 (rework to public-only APIs and move to Nivara.Samples) is not feasible because GGUF plumbing is internal to Extensions; proceed with A3 (make probe/spec public in Extensions). Also remove NivaraChat internals access (already done locally).
2. HF tensor-name/type audit: HF probe currently validates config/files/feature flags but not safetensors tensor names/dtypes. Add header-level safetensors tensor audit with same Llama/Qwen2 baseline gate.

Rope-scaling rejection remains as-is (settled).

## Grounding (G1)

- Code-memory/symbol check: `GgufReader/GgufTensorDecoder/GgufQwenModelReader` are internal in `Nivara.Extensions`; moving probe to `Nivara.Samples` would require public seams or InternalsVisibleTo for a sample project. User chose A3 when A4 too much.
- Dependency flow: NivaraChat references Nivara.Samples and Nivara.Extensions; constraint is no Extensions internals visible to NivaraChat. Making probe public satisfies normal dependency flow.
- SafeTensors public API exists: `SafeTensorsLoader.ReadDtypes(path)` / `SafeTensorsReader.ReadDtypes(path)` return tensor names+dtypes; can be used for HF audit without Extensions-internal safetensors access.
- Public API impact (A3): `LocalModelSourceKind`, `LocalLlamaModelSpec`, `GgufModelProbe` become public in `Nivara.Extensions`. Need PublicAPI.Unshipped updates and package validation check.

## Blast radius

- `src/Nivara.Extensions/AI/GgufModelProbe.cs` (visibility + HF tensor audit).
- `src/Nivara.Extensions/PublicAPI.Unshipped.txt` (new public API entries).
- `tests/Nivara.Tests/AutoDiff/GgufModelProbeTests.cs` (HF tensor audit cases).
- No runtime/loader/kernel behavior changes.

## Proposed changes

1. Make probe/spec public (A3).
   - Change `LocalModelSourceKind`, `LocalLlamaModelSpec`, `GgufModelProbe` to `public`.
   - Add PublicAPI.Unshipped entries.
   - Keep XML docs minimal/clear.

2. HF tensor-name/type audit.
   - Read safetensors dtypes via `SafeTensorsLoader.ReadDtypes(model.safetensors)`.
   - Validate tensor names map to supported Llama/Qwen2 baseline (same name rules as GGUF mapped set, but HF names already in HF format).
   - Validate dtypes are supported by loader/runtime path? At least reject unknown names; dtypes: allow common float/bf16/f16 and integer metadata? Keep conservative and explicit.
   - Fail loudly naming unsupported tensor name/capability.

## Verification

- Ask before running tests (iterative-work).
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GgufModelProbe|FullyQualifiedName~GgufQwenModelReaderTests|FullyQualifiedName~GgufReaderTests|FullyQualifiedName~GgufTensorDecoderTests"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Pack validation for Extensions if public API changes: `dotnet pack src/Nivara.Extensions/Nivara.Extensions.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci`

## Planned commits

1. `docs: plan #2123 follow-up probe API and HF audit`
2. `feat: make GGUF/HF model probe public`
3. `fix: audit HF safetensors tensor names in model probe` (or combined with tests)
4. `docs: remove TODO.md — plan executed` after G2 review
