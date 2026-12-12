# Plan: fp16 block-scale underflow in GGUF LoRA quantized export

Branch: `khurram/fp16-lora` (off `khurram/1787`)
Target PR: `khurram/1787`

## Problem

`GgufLoraAdapterIO` exports GGUF LoRA Q4_0/Q8_0 weights with a per-32-element fp16 block scale (`d`):

- Q4_0 (`ToQ4_0Bytes`, `src/Nivara.Extensions/AI/GgufLoraAdapterIO.cs`): `d = max / -8f`; stores `(Half)d`.
- Q8_0 (`ToQ8_0Bytes`): `d = amax / 127f`; stores `(Half)d`.
- Quantized values are computed from float `d` (`id = d != 0f ? 1f/d : 0f`), but the stored scale is fp16-rounded.

When a block is non-zero but `|d|` rounds to fp16 zero (fp16 min positive subnormal ~5.96e-8; round-to-zero below ~2.98e-8), export stores scale `0`. Decode (`ReadQ4_0`/`ReadQ8_0`) multiplies by the stored fp16 scale, so the whole block decodes as zeros. No exception/warning today. This is ggml-compatible behavior (per user report), but it silently drops tiny LoRA deltas (e.g. Q8_0 blocks with `amax < ~3.8e-6`; Q4_0 with `amax < ~2.4e-7`).

## Proposed changes

1. **Detect underflow during quantized export (ggml-compatible bytes, observable warning)**
   - In `ToQ4_0Bytes`/`ToQ8_0Bytes`, compute `var scaleHalf = (Half)d;` and detect `d != 0f && (float)scaleHalf == 0f` (non-zero block whose stored fp16 scale rounds to zero). All-zero blocks (`d == 0f`) are not warnings.
   - Keep stored bytes identical/ggml-compatible (still store fp16-zero scale / zeroed block). Do not "rescue" values.
   - Plumb an aggregate warning per affected tensor (not per block): tensor name (layer/target/a|b context via caller), dtype, `underflowBlocks/totalBlocks`, plus hint ("fp16 block scale underflow; ggml-compatible decode zeroes those blocks; prefer float32/float16/bf16 export or ensure per-block max is representable").

2. **Public API (minimal, compatible default)**
   - Add optional warning sink on export:
     - `Save(LoraAdapterArtifact artifact, string ggufPath, GgufLoraWeightDType weightDType, string? architecture = null, Action<string>? onWarning = null)`
   - Existing 3-arg overload continues to delegate (default null = no warning, same bytes).
   - Update `src/Nivara.Extensions/PublicAPI.Unshipped.txt` for the new signature.
   - Run pack/APICompat checks for both packages (AGENTS: intentional public API signature change handling).

3. **Docs**
   - `docs/LORA.md` GGUF section: document fp16 block-scale underflow (ggml-compatible silent zeroing) and the optional export warning; recommend float32/float16/bf16 or representable per-block max when fidelity matters.
   - XML docs on `GgufLoraAdapterIO.Save(...)` and/or `GgufLoraWeightDType` Q4_0/Q8_0 mentioning underflow-to-zero and optional warning callback.

4. **Tests** (`tests/Nivara.Tests/AutoDiff/GgufLoraAdapterIOTests.cs`)
   - Q8_0 export: non-zero values with fp16-underflowing per-block max (e.g. ~1e-6) triggers warning; saved block decodes to zeros (ggml-compatible). Warning includes tensor identity/dtype/block counts (key phrases).
   - Q4_0 export: analogous tiny-max case triggers warning + zeroed decode.
   - All-zero block does NOT warn.
   - Representable quantizable fixture produces no warning and round-trips as before.
   - No-warning/default path remains unchanged.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit/push)
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GgufLoraAdapterIOTests"`
- If docs change: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (and snippet gate as needed)
- Pack/APICompat: `dotnet pack src/Nivara/Nivara.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci` and same for `src/Nivara.Extensions/Nivara.Extensions.csproj` (after build)

## Blast radius

- `src/Nivara.Extensions/AI/GgufLoraAdapterIO.cs` — quantized export encode/write path only; import unchanged. Public `Save` signature gains optional param (source-compatible).
- `src/Nivara.Extensions/PublicAPI.Unshipped.txt` — update Save signature.
- `docs/LORA.md` — GGUF section doc note.
- `tests/Nivara.Tests/AutoDiff/GgufLoraAdapterIOTests.cs` — new tests.
- No core/Nivara package behavior change; no runtime decode behavior change.

## Planned commits

1. `docs: plan fp16 block-scale underflow warning in TODO.md`
2. `feat(gguf): warn on fp16 block-scale underflow during quantized LoRA export` (code + tests + docs + PublicAPI)
3. (only if needed) follow-up fix/test commit
4. `docs: remove TODO.md — plan executed` (after G2 reviews clear)

## GitHub issues log

- (none yet) — create immediately if deferred work/concern found during execution.
