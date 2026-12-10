# TODO: Issue #1775 — Consolidate LoRA target/slot mapping and validation

## Context
- Issue: #1775 (milestone 1.5.7) — follow-up to Batch 1 PEFT fidelity/safety (PR #1781, branch `khurram/1779`).
- Branch: `khurram/1775` (based on `khurram/1779` / Batch 1, because this is an isolated refactor "after Batch 1" touching the same PEFT/LoRA files).
- Scope: isolated refactor only. No fidelity/behavior changes.

## Problem
Canonical LoRA target vocabulary and PEFT module/projection mapping rules are duplicated across:
- `src/Nivara.Extensions/AI/PeftLoraAdapterIO.cs` (target normalization, PEFT proj/module names, tensor-key parsing, canonical order, shape validation)
- `src/Nivara.Extensions/AI/LoraAdapterIO.cs` (`KnownTargets`, `NormalizeTargets`/`ParseTargets`/validation; canonical targets include `ffn`)
- `src/Nivara.Extensions/Silk/SilkLoraAdapterLoader.cs` (target flag parsing + expected-slot validation over canonical artifact)

Vocabularies are related but not identical (canonical `q,k,v,o,gate,up,down,ffn` vs PEFT `q_proj..down_proj` module paths). Drift risks silent incompatibility or inconsistent errors.

## Blast radius (G1)
- Code changes (Extensions only, same assembly `Nivara.Extensions`):
  - `src/Nivara.Extensions/AI/LoraAdapterIO.cs` — delegate `ParseTargets`/`NormalizeTargets` to shared mapping; keep public signatures/messages.
  - `src/Nivara.Extensions/AI/PeftLoraAdapterIO.cs` — replace local target order/name/module/tensor-key mapping with shared mapping; keep validation/shape/transpose behavior and error key phrases.
  - `src/Nivara.Extensions/Silk/SilkLoraAdapterLoader.cs` — replace local canonical<->flag/name mapping switches with shared mapping; keep default/validation behavior and messages.
  - NEW `src/Nivara.Extensions/AI/LoraTargetMapping.cs` (internal) — single source of truth.
- Public API (must remain unchanged): `LoraAdapterIO.ParseTargets(string)`, `LoraAdapterIO.NormalizeTargets(IReadOnlyList<string>)`, `LoraAdapterIO.Load/LoadAuto/Save/Validate`, `PeftLoraAdapterIO.Load/Save`, `SilkLoraAdapterLoader.ParseTargets/BuildExpectedSlots/ValidateAndParse`, `PeftLoraWeightDType`, manifest/record types.
- Downstream callers (code-memory impact): LoraAdapterIO.NormalizeTargets called by LoraAdapterIO internal validation + Save/Load/Validate, `SilkLoraAdapterLoader.ParseTargets`, `PeftLoraAdapterIO.ValidateArtifactForExport`, and samples/tests (`samples/NivaraChat/{Qwen,SmolLM}/...ParseCpuTargets`, `samples/NivaraFineTuning/WorklogLoraSftTrainer.SaveAdapters`, `tests/.../LoraAdapterLoaderTests.ParseCpuTargets`, GPU parity tests). Samples/tests duplicate their own CPU-target parsing — OUT OF SCOPE (no behavior change, no touch).
- Risk: low-medium (refactor). Main risk is accidental message/exception-type drift or subtle target-order/ffn semantics change. Mitigated by keeping public entry points as delegates and preserving key phrases.

## Grounding (G1)
- Codebase (code-memory MCP): inspected symbols/relationships for `LoraAdapterIO`, `PeftLoraAdapterIO`, `SilkLoraAdapterLoader`, `SilkLlamaLoRATarget`, manifest/config types; ran `impact_analysis` on `LoraAdapterIO.NormalizeTargets` (depth 2) to confirm downstream surface.
- microsoft-learn MCP: not applicable to .NET Tensors/Vectors/new BCL APIs — this change is internal string/enum mapping consolidation with no new .NET API usage. No external API behavior to ground.
- Decisions/red flags: none requiring human decision. `ffn` remains accepted by canonical vocab and rejected for PEFT import/export as ambiguous (existing behavior/messages). Silk default-to-`Q|V` when parse result is `None` is preserved (currently unreachable given canonical normalization rejects empty, but code path remains). No public API break.

## Proposed changes

### 1. Add shared internal mapping (`src/Nivara.Extensions/AI/LoraTargetMapping.cs`)
Internal static class in `Nivara.AI` (same assembly, visible to Silk). Single source of truth for:
- Canonical vocab: `q,k,v,o,gate,up,down,ffn` (KnownCanonicalTargets).
- Canonical PEFT projection order: `q,k,v,o,gate,up,down` (no `ffn`) for deterministic layout.
- Canonical normalize/parse (exact LoraAdapterIO rules/messages): trim, strip last '.' segment, lowercase, validate against known set; `ArgumentException` key phrases preserved (`Unknown LoRA target '{name}'. Expected q,k,v,o,gate,up,down,ffn.`, empty-position/name errors).
- PEFT target mapping table (single table/record per target): canonical <-> peft proj name (`q_proj`) <-> module name (`self_attn.q_proj` / `mlp.gate_proj`), and proj/module-group -> canonical for tensor-key parsing.
- PEFT normalize helpers: `NormalizePeftTargetName(string target)` maps q/q_proj etc, rejects `ffn` as ambiguous (`InvalidOperationException` key phrase preserved) and unknown (`Unsupported PEFT LoRA target module ... Supported targets: q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj.` preserved). `NormalizePeftTargets(..., source)` keeps source-aware empty/unsupported messages and canonical-order dedup.
- `TryParsePeftTensorTarget(proj, moduleGroup, out canonical)` for `TryParseTensorKey` to consume (structure/layer parsing stays in PeftLoraAdapterIO).
- Silk helpers: canonical <-> `SilkLlamaLoRATarget` single-flag mapping and flag->canonical name, sourced from shared canonical names (no duplicated switch tables).

### 2. Delegate canonical IO (`LoraAdapterIO.cs`)
- `KnownTargets` removed/replaced by shared mapping.
- `ParseTargets`/`NormalizeTargets` delegate to `LoraTargetMapping` (public entry points preserved).
- Internal validation keeps using `NormalizeTargets` (no behavior change).

### 3. Delegate PEFT mapping (`PeftLoraAdapterIO.cs`)
- Remove `CanonicalTargetOrder`, local `NormalizeTargets(source)`, `NormalizeTargetName`, `ToPeftTargetName`, `ToPeftModuleName` mapping switches.
- Use shared mapping for target normalization, canonical order, export names/module names, and tensor-key proj/module resolution.
- Keep `ValidateConfig`/shape/transpose/slot-building/export-validation semantics and messages intact.

### 4. Delegate Silk mapping (`SilkLoraAdapterLoader.cs`)
- Keep `ParseTargets` delegating to `LoraAdapterIO.NormalizeTargets/ParseTargets` (public behavior unchanged).
- Replace `ParseNormalizedTargets` string switch + duplicate unknown-target message and `TargetName` switch with shared mapping.
- Preserve default `Q|V` when result is `None`.

## Verification steps
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit/push).
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~PeftLoraAdapterIOTests|FullyQualifiedName~LoraAdapterIOAutoLoadTests|FullyQualifiedName~SilkLoraAdapterLoaderTests|FullyQualifiedName~PeftLoraAdapterInteropTests|FullyQualifiedName~NivaraChat.LoraAdapterLoaderTests"`.
- Broader LoRA/adapter sanity if needed: `--filter "LoraAdapter|PeftLora"`.
- Confirm no public API signature/visibility changes (manual review; build passes).

## Planned commits
1. `docs: plan #1775 LoRA target mapping consolidation in TODO.md`
2. `refactor: centralize LoRA target mapping across PEFT/canonical/Silk` (shared mapping + delegates; tests unchanged)
3. (only if needed) follow-up fix/test commit from review findings
4. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## GitHub issues log
- [ ] #1775 — consolidate target/slot mapping and validation across PEFT/CPU/Silk (this plan)

Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not rely on memory or wait until the end of the plan.
