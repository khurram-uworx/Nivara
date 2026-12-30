# TODO — #2134 GGUF chat Phase 2: broader GGUF mapping and tensor/type coverage (Silk)

## GitHub issues log

- [ ] (none yet — record any deferred/follow-up issue created during execution here)

## Problem

Issue #2134 (milestone 1.5.10): make more real-world GGUF models load for Silk chat by broadening GGUF mapping and supported tensor/type coverage, while keeping the capability gate explicit.

Current gaps (grounded in code):

1. **GGUF load path is Q4K-named/gated in API shape, but decoder+runner already handle more types.** `GgufTensorDecoder` supports `F32,F16,BF16,Q8_0,Q5_0,Q4_0,Q4_K,Q6_K`. `SilkQwenGpuRunner` raw-GGUF upload (`UploadQuantizedProjection` / embedding / LM head / norm upload) already handles that same set (native quant buf for Q4_K/Q5_0/Q6_K/Q8_0; dequant-to-F32 for F16/BF16/Q4_0/F32). `GgufModelProbe.ValidateTensorTypesAndNames` accepts any type `GgufTensorDecoder.GetTensorByteLength` accepts. But the Silk GGUF entry points are Q4K-specific in name/ctor message (`SilkQwenSession.OpenGgufQ4K`, GGUF ctor requires `SilkWeightQuantization.Q4K`, `FromGgufQ4K`, raw-tensor ctor error "requires ... Q4K"). `LocalSilkChatLoader.LoadGguf` hardcodes `OpenGgufQ4K`. A non-Q4K-but-decoder-supported GGUF is probe-accepted but the API/name/gating is misleadingly Q4K-only.
2. **No explicit witness test for a non-Q4K decoder-supported GGUF through probe + raw loader path.** Existing plumbing test is Q4K-only (`SilkQwenGgufQ4KPlumbingTests`).
3. **Mapping/config allowlists must remain explicit.** No new runtime semantics. Unsupported names/metadata/types must still fail loudly with exact capability.

## Grounding / constraints (G1)

- Silk-only. No CPU chat path, no silent fallback.
- No new runtime semantics beyond existing Silk Llama-family baseline.
- Do not weaken existing capability checks.
- Public API change risk: `SilkQwenSession.OpenGgufQ4K` is shipped (`PublicAPI.Shipped.txt`). Keep it as compat wrapper; add a general `OpenGguf` entry point (additive API) rather than rename/remove.
- Runtime-probe before trusting: confirm per-tensor upload behavior by reading runner code (done) — UploadQuantizedProjection already supports F32/F16/BF16/Q4_0/Q8_0/Q5_0/Q6_K/Q4_K.

## Blast radius

- `src/Nivara.Extensions/Silk/SilkQwenSession.cs` — add general `OpenGguf` + keep `OpenGgufQ4K` wrapper; generalize GGUF ctor error text to "GGUF raw tensor path" / accept Q4K mode for all decoder-supported GGUF tensor types (no behavior change for Q4K).
- `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs` — rename/generalize `FromGgufQ4K` to `FromGguf` (internal) or add wrapper; relax/clarify raw-ctor gate message (still requires Q4K mode selector but name/message reflects GGUF raw path). No kernel/dispatch semantic change.
- `src/Nivara.Extensions/AI/LocalSilkChatLoader.cs` — call generalized GGUF open path.
- `src/Nivara.Extensions/PublicAPI.Shipped.txt` / `PublicAPI.Unshipped.txt` — additive public API entry if added.
- `tests/Nivara.Tests/AutoDiff/GgufQwenModelReaderTests.cs` — add mapping/type-coverage witness tests (synthetic non-Q4K GGUF).
- `tests/Nivara.Tests/AutoDiff/GgufTensorDecoderTests.cs` — only if a new type is added (avoid unless witness requires).
- `tests/Nivara.Tests/AI/LocalSilkChatLoaderTests.cs` / probe tests — witness for accepted non-Q4K GGUF probe+loader path / loud unsupported diagnostics unchanged.
- Docs/plan: `docs/plan/GGUF-CHAT.md` tracker update when completing.

## Proposed changes

1. **Generalize Silk GGUF entry point (additive, compat-safe).**
   - Add `SilkQwenSession.OpenGguf(config, ggufPath, ...)` (public). Keep `OpenGgufQ4K(...)` as a thin wrapper calling `OpenGguf` (no break). Update XML docs to state it loads decoder-supported GGUF tensor types via the raw GGUF path.
   - Add internal `SilkQwenGpuRunner.FromGguf(...)`; keep `FromGgufQ4K` as internal wrapper if referenced, or rename internal usages.
   - Update GGUF ctor message from "requires Q4K quantization" to clarify "requires GGUF raw path (Q4K quantization mode)"; keep mode check the same (behavior unchanged).
   - Update `LocalSilkChatLoader.LoadGguf` to call `OpenGguf`.

2. **Witness-driven type-coverage test (non-Q4K, decoder-supported).**
   - Add synthetic GGUF fixture (F16 or Q8_0, qwen2 baseline names) proving: probe accepts; `GgufQwenModelReader.Load`/`LoadRawMapped` maps+decodes; loader's probe+tokenizer resolution path accepts the model spec (and rejects only on runtime/Silk availability as before). If Silk runtime is unavailable, keep GPU/runtime execution behind existing Gpu/category/ignore pattern; the probe+load mapping acceptance must be testable without GPU.
   - Add/extend test showing a real-supported non-Q4K type is accepted while an unsupported type still fails loudly with type+tensor name.

3. **Mapping/config coverage (only if witness demands, keep explicit).**
   - Confirm standard GGUF names already map. Only add alias/config mapping when a concrete supported-scope mismatch is demonstrated by a test; do not guess.
   - Keep unsupported-feature classifiers/messages intact.

4. **Docs/plan tracker update.**
   - Update `docs/plan/GGUF-CHAT.md` tracker row for #2134 (status/notes) in same PR/commit as work.

## Verification

- Ask before running tests.
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GgufModelProbeTests|FullyQualifiedName~GgufQwenModelReaderTests|FullyQualifiedName~GgufTensorDecoderTests|FullyQualifiedName~LocalSilkChatLoaderTests|FullyQualifiedName~SilkQwenGgufQ4KPlumbingTests"`
- If docs/plan changed: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Pack validation for both packages before push (AGENTS.md).

## Planned commits

1. `docs: plan #2134 GGUF mapping/type coverage`
2. `feat: generalize Silk GGUF load path for decoder-supported tensor types`
3. `test: cover non-Q4K GGUF type/mapping acceptance and loud unsupported diagnostics`
4. `docs: update GGUF chat plan tracker for #2134` (or fold into final docs commit)
5. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## Notes / decisions to escalate

- Public API: additive `OpenGguf` is safe; keeping `OpenGgufQ4K` avoids breaking shipped API. No rename/removal planned.
- No new tensor types added to decoder without a correctness witness; existing 8 decoder-supported types already cover the main gap.
