# Issue 2132 — sliding-window follow-ups (PR #2142)

## GitHub issues log

- [ ] (none yet — create immediately if deferred/follow-up work is discovered during execution)

## Problem

PR #2142 landed the first uniform sliding-window slice. G2/follow-up review found latent gaps:
1. `SilkLauncher.DecodeGqaAttentionOproj` overloads do not accept/pass `kvStart`; they call the old no-window decode overload. `SilkLoraDecodeOps` guards by only using this path when `kvStart==0`, but the launcher API is a footgun for direct callers when a window is active.
2. `SilkLoraDecodeOps.DecodeOproj` falls back to basic `GemmGemvAdd` when `kvStart!=0` (no-lora, no-flash, non-bf16 case) instead of the subgroup/quantized oproj variants used by the normal path.
3. No real on-disk GGUF smoke was run (no model present in env). Need an honest evidence note / runnable smoke command in PR update.

## Proposed changes

1. **Launcher Oproj window-awareness**
   - Add `kvStart` overloads/defaults to `SilkLauncher.DecodeGqaAttentionOproj` (both overloads) and pass through to `DecodeGqaAttention`.
   - For `kvStart!=0`, force split attention + oproj (never fused) because `decode_gqa_attention_oproj_fused` kernel has no window bound and is not the default path.
   - Keep existing signatures/behavior for `kvStart==0`.
2. **LoraDecodeOps subgroup parity when windowed**
   - In the `kvStart!=0` no-lora split fallback, use the same oproj kernel selection as the equivalent no-window branches (int4/int8/bf16/f32 subgroup variants), preserving correctness and avoiding perf regression.
3. **Evidence / smoke**
   - No real model available locally; do not fake. Re-run targeted tests after code changes. Update PR with what was tested and the remaining real-model smoke limitation.

## Blast radius

- `src/Nivara.Extensions/Silk/SilkLauncher.cs` (internal API overloads)
- `src/Nivara.Extensions/Silk/SilkLoraDecodeOps.cs` (internal decode path)
- Tests: existing Silk/loader/probe tests; add/adjust only if behavior needs pinning.

## Verification

- Ask before running `dotnet test`.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release`
- Targeted tests: `GgufModelProbeTests|LocalSilkChatLoaderTests|SilkQwenGgufQ4KPlumbingTests|GgufQwenModelReaderTests`
- Pack both packages (Extensions changed).

## Planned commits

1. `docs: plan issue 2132 follow-ups in TODO.md`
2. `fix: make Silk oproj decode paths sliding-window aware`
3. `docs: remove TODO.md — plan executed`
