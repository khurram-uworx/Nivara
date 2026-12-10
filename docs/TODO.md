# Plan: #1776 promote AttachLora to supported public API

## Problem

Issue #1776: `LoraAdapterIO`, `PeftLoraAdapterIO`, and `LoraCpuApplier` are promoted (Nivara.Extensions / `Nivara.AI`), but model-side adapter attachment is sample-owned: `LlamaForCausalLM<TModel,TWeight>.AttachLora(...)` in `samples/Nivara.Samples/LlamaForCausalLM.cs`. Samples (NivaraChat, NivaraFineTuning, tests) wire attach manually against the sample type. The documented consumption boundary (`docs/LORA.md`) calls this out as reference-model-owned/sample-local.

Goal: promote "just enough" attach/bind to a supported public API with idiomatic, neat surface, respecting layering (core dependency-free; Extensions holds external-dep/interop integrations). No new external dependency is needed for attach itself.

## Grounding / constraints (G1)

- Ground with microsoft-learn MCP before implementation (generic math / `IFloatingPointIeee754`, extension methods, `InternalsVisibleTo`/public API layering). Record findings below.
- Navigate with code-memory MCP (done during planning): `LlamaForCausalLM.AttachLora` (sample) mutates `LlamaDecoderBlock`/`LlamaCausalAttention` adapter slots (`QAdapter`/`KAdapter`/`VAdapter`/`OAdapter`/`GateAdapter`/`UpAdapter`/`DownAdapter`) which are internal types in core (`Nivara.AutoDiff.Nn`) but expose public slot properties; `LlamaForCausalLM` depends on core types only (`Module<T>`, `Embedding`, `RMSNorm`, `LoRALinear`, `ReverseGradTensor`, `GradientUtils`, `Int8Block32*`, `StateDictLoader` is only in loader section). Artifact overloads reference `Nivara.AI.LoraAdapterArtifact`/`LoraAdapterIO` (Extensions) — core cannot reference Extensions.
- .NET / API design: extension methods are idiomatic for adding capability without owning the type's dependency graph; keep core free of adapter-artifact dependency. Public means supported (AGENTS.md) — keep surface small.

### G1 grounding notes

- Extension methods: C# extension blocks/methods are the standard way to add methods to an existing type without modifying it or taking its dependencies; extension methods live in a static class in a namespace the caller imports. This fits artifact/string overloads living in `Nivara.AI` (Extensions) while the model lives in core. (Grounded by microsoft-learn MCP search / C# extension-method guidance.)
- `IFloatingPointIeee754<T>` is the correct generic constraint already used by the model and `LoRALinear`; no change.
- Layering: core project has no Extensions reference and must remain dependency-free; promoting the model type to core is consistent (it only uses core AutoDiff/Numerics). Artifact types stay in Extensions.
- Red flag/decision: moving public types from `Nivara.Samples` (sample assembly, not a shipped package) to `Nivara` (shipped package) is an additive public API change for Nivara and a source-breaking move for sample consumers — but this repo owns the samples and the issue explicitly asks to promote. No shim in samples (not a package). We will update all in-repo call sites.

## Blast radius

- **Moves (source-of-truth type location):** `LlamaForCausalLM<TModel,TWeight>`, `LlamaForCausalLM<T>` alias, `LlamaKVCache<T>`, `LlamaLoRATarget` from `samples/Nivara.Samples/LlamaForCausalLM.cs` to core `src/Nivara/AutoDiff/Nn/` (namespace `Nivara.AutoDiff.Nn`). Loader/config/tokenizer (`LlamaConfig`, `LLamaConfigLike`, `LlamaLoader`, `LlamaModelLoader`, `CausalLmLoader`) stay in samples (depend on tokenizer/IO/sample concerns).
- **New public Extensions API:** `LlamaLoraExtensions` in `src/Nivara.Extensions/AI/` (`namespace Nivara.AI`) providing artifact/string-target attach overloads as extension methods over the promoted core model.
- **Call sites (mechanical namespace/using updates, behavior preserved):** `samples/NivaraChat/Qwen/QwenMode.cs`, `samples/NivaraChat/SmolLM/SmollmMode.cs`, `samples/NivaraFineTuning/WorklogLoraSftTrainer.cs`, `samples/NivaraFineTuning/Program.cs`, `tests/Nivara.Tests/AutoDiff/LlamaCausalLMTests.cs`, `tests/Nivara.Tests/AutoDiff/LlamaCausalKVCacheTests.cs`, `tests/Nivara.Tests/AutoDiff/LlamaForCausalLMPrefillTests.cs`, `tests/Nivara.Tests/AutoDiff/LlamaInt8QuantizationTests.cs`, `tests/Nivara.Tests/FineTuning/WorklogLoraSftTrainerTests.cs`, `tests/Nivara.Tests/NivaraChat/LoraAdapterLoaderTests.cs`, `tests/Nivara.Tests/Gpu/SilkLlamaLoRATrainerParityTests.cs` (and any other references found by build).
- **Docs:** `docs/LORA.md` (consumption boundary / recipe / D3 / key files), `docs/QWEN.md` and `docs/SMOLLM.md` (model placement sentences), `AGENTS.md` map entry only if needed.
- **Public API baselines:** `src/Nivara/PublicAPI.Unshipped.txt` (new public model/cache/enum/attach/merge/count members), `src/Nivara.Extensions/PublicAPI.Unshipped.txt` (new extension methods). No suppressions/baseline bump expected.
- **Not changed:** `LlamaDecoderBlock`/`LlamaCausalAttention` remain internal; Silk attach (`SilkLoraAdapterLoader`) unchanged; `LoraCpuApplier` unchanged; no loader move; no NivaraInference `--adapter` (#1780, out of scope); no GGUF.

Risk: medium (public API promotion + type move). Mitigated by keeping signatures/behavior identical, targeted tests, and G2 review.

## Proposed changes

1. **Core model move (dependency-free, `Nivara.AutoDiff.Nn`)**
   - Add `src/Nivara/AutoDiff/Nn/LlamaLoRATarget.cs` with the `[Flags]` enum (values/names unchanged).
   - Add `src/Nivara/AutoDiff/Nn/LlamaKVCache.cs` with `LlamaKVCache<T>` (moved as-is; needed by `ForwardCached`/`ForwardPrefill` signature).
   - Add `src/Nivara/AutoDiff/Nn/LlamaForCausalLM.cs` containing `LlamaForCausalLM<TModel,TWeight> : Module<TModel>` and sealed alias `LlamaForCausalLM<T> : LlamaForCausalLM<T,T>`.
   - Keep flags-based `AttachLora(LlamaLoRATarget targets = Q|V, int rank = 8, TModel? alpha = null)` in core (no Extensions dependency). Keep `MergeAllAdapters()`.
   - `AdapterParameterCount(int rank = 8, LlamaLoRATarget targets = LlamaLoRATarget.Q | LlamaLoRATarget.V)` — drop unused `alpha` parameter (no callers pass it; only parameterless test exists).
   - String/artifact attach overloads move to Extensions (see below) because they depend on `LoraAdapterIO`/`LoraAdapterArtifact`.
   - Do NOT register adapters as modules (preserve current behavior; training uses returned list). Preserve overwrite-on-second-attach behavior (confirmed).

2. **Extensions artifact/string attach overloads (`Nivara.AI`)**
   - Add `src/Nivara.Extensions/AI/LlamaLoraExtensions.cs` (`public static class LlamaLoraExtensions`).
   - `AttachLora<TModel,TWeight>(this LlamaForCausalLM<TModel,TWeight> model, IReadOnlyList<string> targets, int rank, float alpha)` — normalizes via `LoraAdapterIO.NormalizeTargets`, maps canonical names to `LlamaLoRATarget` with same partial-FFN rejection (`gate,up,down` must be together unless `ffn`), then calls core flags overload.
   - `AttachLora<TModel,TWeight>(this LlamaForCausalLM<TModel,TWeight> model, LoraAdapterArtifact artifact)` — null/targets checks, delegates to flags overload using manifest rank/alpha/targets (same behavior as today).
   - Keep error messages consistent.

3. **Samples cleanup**
   - Remove moved types from `samples/Nivara.Samples/LlamaForCausalLM.cs`, leaving `LlamaConfig`, `LLamaConfigLike`, `LlamaLoader`, `LlamaModelLoader`, `CausalLmLoader` and loader helpers. Adjust usings.
   - Update in-repo call sites to import `Nivara.AutoDiff.Nn` / `Nivara.AI` as needed. No obsolete shim.

4. **Docs**
   - `docs/LORA.md`: update boundary/recipe/D3/key files to name `Nivara.AutoDiff.Nn.LlamaForCausalLM<TModel,TWeight>` (core) and `Nivara.AI` extension for artifact/string attach; keep `LoraCpuApplier` recipe. Keep claims honest (reference model, not generic framework).
   - `docs/QWEN.md` / `docs/SMOLLM.md`: adjust placement sentences that say sample-scoped for the model type.
   - `AGENTS.md` map entry only if needed.

5. **Public API tracking**
   - Add new public symbols to `src/Nivara/PublicAPI.Unshipped.txt` and `src/Nivara.Extensions/PublicAPI.Unshipped.txt`.

## Verification

- `dotnet build Nivara.slnx -c Release` — confirms move/visibility/call sites.
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~LlamaCausalLMTests|FullyQualifiedName~LoraAdapterLoaderTests|FullyQualifiedName~LoRALinearTests|FullyQualifiedName~WorklogLoraSftTrainerTests"`
- If docs changed: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` and check DocsCoveragePins.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before commit/push.
- Pack validation for both packages before pushing: `dotnet pack src/Nivara/Nivara.csproj -c Release -o artifacts/packages -p:PackageVersion=0.0.0-ci` and same for Extensions.

## Planned commits

1. `docs: plan #1776 AttachLora promotion in TODO.md`
2. `feat: promote LlamaForCausalLM and LoRA attach core API`
3. `docs: update LoRA consumption boundary for promoted AttachLora`
4. `test/docs: fix review findings (if any)` (only if needed)
5. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## Reminder

As each task executes, if you find deferred work or a concern (known limitations, follow-ups, refactors) that is outside the current plan, create a tracked issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number in the GitHub issues log in `docs/TODO.md`. Don't rely on memory or wait until the plan finishes — compaction can lose it.

## GitHub issues log

- (none yet)
