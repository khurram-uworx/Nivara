# Plan: #1778 LoRA .NET consumption boundary + end-to-end recipe

## Problem

Issue #1778 (milestone 1.5.7): promoted LoRA artifact APIs exist (`LoraAdapterIO.Load/Save/Validate/LoadAuto`, `PeftLoraAdapterIO.Load/Save`, `LoraCpuApplier.Apply/MergeAll` in `Nivara.Extensions/AI`; `LoRALinear<TModel,TWeight>` in core), but the end-to-end ".NET consumer" story is partly implicit and sample-owned.

- Model adapter attachment is sample-owned (`samples/Nivara.Samples/LlamaForCausalLM.cs::AttachLora`) while artifact I/O/apply/merge is promoted in Extensions.
- NivaraChat demonstrates the flow, but there is no single clear "supported consumption boundary" recipe for loading a PEFT `.safetensors` adapter (or canonical `.nva`) and running it in .NET.
- `docs/LORA.md` has PEFT/CPU-apply snippets but not a complete consumption recipe/boundary statement.

Non-goals (from issue): do not promote `LlamaForCausalLM` / `AttachLora` into a new public model framework in this issue. Do not add NivaraInference adapter CLI flags in this issue.

## Decisions / boundary (resolved before implementation)

- **No framework promotion.** `LlamaForCausalLM` and `AttachLora` remain reference-model surface in `samples/Nivara.Samples` (not moved to `src/Nivara` / `src/Nivara.Extensions`). This preserves the issue non-goal.
- **"Just enough" ergonomic improvement (additive, Nivara.Samples only).** Add overloads on `LlamaForCausalLM<TModel,TWeight>` so consumers don't hand-map canonical target strings to the sample enum:
  - `AttachLora(IReadOnlyList<string> targets, int rank, float alpha)` — normalizes/validates targets via `LoraAdapterIO.NormalizeTargets` (promoted, canonical), maps canonical names to `LlamaLoRATarget` (`gate|up|down|ffn` -> `FFN`, matching existing behavior), converts alpha with `TModel.CreateChecked(alpha)`, delegates to existing enum overload. Defensive: throw `ArgumentException` when a partial FFN selection is requested (e.g. only `gate`/`up`/`down` subset) because the reference model's FFN slot attaches gate+up+down as a unit; require all three or `ffn`.
  - `AttachLora(LoraAdapterArtifact artifact)` — convenience sugar; reads `artifact.Manifest.Targets/Rank/Alpha`, delegates to string overload. Attach-only (creates adapters; does NOT load weights). Apply remains `LoraCpuApplier.Apply(adapters, artifact)`.
  Rationale: idiomatic, no new deps, no new framework, removes duplicated glue in NivaraChat, makes the documented recipe clean.
- **No promotion to `Nivara` core or `Nivara.Extensions`.** Artifact I/O/apply is already correctly promoted in Extensions. `LoRALinear` is already in core. Nothing else is a dependency-free core concept worth promoting.
- **NivaraInference untouched.**

## Proposed changes

1. `samples/Nivara.Samples/LlamaForCausalLM.cs`
   - Add `AttachLora(IReadOnlyList<string> targets, int rank, float alpha)` overload (public, XML-doc'd as reference Llama-family attachment; canonical target names; rank/alpha from artifact).
   - Add `AttachLora(LoraAdapterArtifact artifact)` overload (public, XML-doc'd).
   - Add private static `ParseTargets(IReadOnlyList<string> targets)` helper that uses `LoraAdapterIO.NormalizeTargets` then maps to `LlamaLoRATarget` with the partial-FFN guard.
   - Keep existing enum overload unchanged.

2. `samples/NivaraChat/Qwen/QwenMode.cs` and `samples/NivaraChat/SmolLM/SmollmMode.cs`
   - Replace `ApplyCpuAdapterFromArtifact` glue (`ParseCpuTargets` + enum mapping) with: `var adapters = model.AttachLora(artifact); LoraCpuApplier.Apply(adapters, artifact);` (or equivalent). Remove now-unused `ParseCpuTargets`.

3. `docs/LORA.md`
   - Add "Supported .NET consumption boundary" section (explicit): supported/proven scope (Llama-family reference model `LlamaForCausalLM<TModel,TWeight>` in `Nivara.Samples`; Qwen2.5-0.5B / SmolLM-135M proven; canonical `lora_adapter` v1 `.nva` and HF PEFT `adapter_config.json`+`adapter_model.safetensors` supported subset). Not a general model framework; attachment is reference-model-owned; NivaraInference adapter CLI out of scope; unsupported PEFT features fail fast.
   - Add "End-to-end consumption recipe (CPU, reference model)" section with one documented path:
     - load: `LoraAdapterIO.LoadAuto(path)` (canonical .nva or PEFT dir/config) / explicit `PeftLoraAdapterIO.Load(dir)`
     - attach: `model.AttachLora(artifact)` (or string-target overload) on `LlamaForCausalLM<TModel,TWeight>`
     - apply: `LoraCpuApplier.Apply(adapters, artifact, expectedBaseModelId?, expectedTargets?)`
     - run (CPU): forward/generate on the model; merge (optional, one-way): `model.MergeAllAdapters()` or `LoraCpuApplier.MergeAll(adapters)`
     - Silk consumption note: runtime `--adapter` / `SilkLoraAdapterLoader` on supported Qwen/SmolLM runners; `--merge-adapter --silk` = CPU materialization then load merged weights into Silk (explicit, no silent fallback).
   - Update existing "CPU apply (imported artifact)" snippet to use the clean recipe (no manual slot-order guesswork in prose).
   - Keep claims consistent with existing release-certification/boundary language.

4. `samples/NivaraChat/README.md` (optional, small)
   - Add a short note pointing to `docs/LORA.md` consumption-boundary/recipe section for the programmatic .NET path.

5. Tests (NUnit, `tests/Nivara.Tests`)
   - Extend `tests/Nivara.Tests/AutoDiff/LlamaCausalLMTests.cs` (or add focused cases) for:
     - `AttachLora_StringTargets_Qv_MatchesEnum()` (string overload matches enum)
     - `AttachLora_Artifact_AttachesAndApplyRoundTrips()` (attach from artifact + apply preserves expected behavior / weights shape/count; follows existing test patterns)
     - `AttachLora_PartialFfnTarget_ThrowsArgumentException()` (defensive partial-FFN guard)
     - `AttachLora_UnknownTarget_ThrowsArgumentException()` (validated by NormalizeTargets)
   - Reuse existing real model/LoRALinear patterns; no unnecessary mocking.

## Verification steps

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (after changes).
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~LlamaCausalLMTests|FullyQualifiedName~LoraAdapterIOAutoLoadTests|FullyQualifiedName~PeftLoraAdapterIOTests|FullyQualifiedName~LoraAdapterLoaderTests"`
- Docs gate (because `docs/` changes): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- Build: `dotnet build Nivara.slnx -c Release` as needed.
- Review branch diff vs main and revise `DocsCoveragePins` only if citation/block counts actually changed (expect none: recipe uses `<!-- gate:skip -->` or no new `File.cs:NN` citations / follows existing style; confirm).

## Blast radius

- `samples/Nivara.Samples/LlamaForCausalLM.cs` — additive public overloads + private helper; existing enum overload unchanged. Callers: NivaraChat Qwen/SmolLM modes, NivaraFineTuning trainer/Program, many tests (code-memory edit context). No signature/behavior change to existing method.
- `samples/NivaraChat/Qwen/QwenMode.cs`, `samples/NivaraChat/SmolLM/SmollmMode.cs` — internal glue simplified; runtime behavior unchanged.
- `docs/LORA.md`, optionally `samples/NivaraChat/README.md` — documentation only.
- `tests/Nivara.Tests/AutoDiff/LlamaCausalLMTests.cs` — additive tests.
- No changes to `src/Nivara` or `src/Nivara.Extensions` public API; no package validation / PublicAPI / suppression impact expected. No NivaraInference changes.

## Planned commits

1. `docs: plan #1778 LoRA consumption recipe and boundary`
2. `feat: add canonical-target AttachLora overloads on reference model` (LlamaForCausalLM overloads + tests)
3. `refactor: use AttachLora artifact overload in NivaraChat adapter loading`
4. `docs: document LoRA .NET consumption boundary and end-to-end recipe`
5. (if needed) `test/docs: adjust coverage pins or fix review findings`
6. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## GitHub issues log

- (none yet) — create immediately if any deferred work/concern is discovered during execution.

## Reminder

As each task executes, if you find deferred work or a concern (known limitations, follow-ups, refactors) that is outside the current plan, create a tracked issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number in the GitHub issues log in `docs/TODO.md`. Don't rely on memory or wait until the plan finishes — compaction can lose it.
