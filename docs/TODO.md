# Issue #1952 — Canonicalize/validate LoRA manifest target lists (duplicates/order)

## GitHub issues log

- (none yet)

> Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not rely on memory or wait until the end of the plan.

## Problem

Canonical LoRA adapter manifests (`.nva`, `lora_adapter` v1) normalize target names but do not canonicalize the target *list*:
- `LoraTargetMapping.NormalizeCanonicalTargets(["v","q","v"])` preserves duplicates and order.
- `LoraAdapterIO.Save` persists that list; `ValidateManifest/Load` accept it.
- `LoraMergedModelExporter` hashes/serializes `manifest.Targets` as provided (after name-only normalization), so `nivara.adapter.targets` and `nivara.adapter.content_sha256` drift for the same logical adapter across `.nva` / PEFT / GGUF paths.
- Interop normalizes differently: PEFT load dedupes + canonical PEFT order (`LoraTargetMapping.NormalizePeftTargets`); GGUF import dedupes but preserves first-seen order (not canonical order) while building slots in canonical order.

Discovered in #1942/#1951 (see issue #1952).

## Decision (canonical rule)

Manifest targets are a **distinct set in canonical order**.
- Canonical order = `LoraTargetMapping.PeftCanonicalOrder` (`q,k,v,o,gate,up,down`), then `ffn` last when present (only supported canonical manifest target outside PEFT order).
- **Duplicates are invalid** (error names the duplicate target).
- **Out-of-order-but-distinct** lists: `Save`/normalization canonicalizes to canonical order (produces canonical stored form); `Load`/`Validate` reject a persisted manifest whose targets are duplicated or not in canonical order (clear corruption/validation error naming the problem). This yields one canonical artifact form while keeping Save ergonomic.
- No silent preservation of duplicate target lists in newly saved canonical artifacts.

Public behavior change (intentional): `LoraAdapterIO.NormalizeTargets`/`ParseTargets` become true canonicalization (dedupe rejection + canonical ordering) — call out in PR.

## Blast radius

- `src/Nivara.Extensions/AI/LoraTargetMapping.cs` — add canonical-order/dedupe validation for canonical manifest targets (shared helper).
- `src/Nivara.Extensions/AI/LoraAdapterIO.cs` — `NormalizeTargets`/`ValidateManifest`/`ValidateHeader`/`Save`/`Validate` agree on canonical form; reject dupes/non-canonical persisted order.
- `src/Nivara.Extensions/AI/LoraMergedModelExporter.cs` — uses `LoraAdapterIO.NormalizeTargets` for provenance; becomes consistent automatically; confirm hash/targets use canonical form.
- `src/Nivara.Extensions/AI/PeftLoraAdapterIO.cs` — confirm save/export/validate agree (already canonical on load); ensure export path does not preserve non-canonical manifest order.
- `src/Nivara.Extensions/AI/GgufLoraAdapterIO.cs` — import must produce canonical-order distinct targets (not first-seen order); export/validate agree.
- `src/Nivara.Extensions/AI/LoraAdapterBundle.cs` — doc comment update (targets are canonical distinct ordered list).
- Tests: `tests/Nivara.Tests/AutoDiff/LoraAdapterIOAutoLoadTests.cs` (and/or new focused tests), `GgufLoraAdapterIOTests.cs`, `PeftLoraAdapterIOTests.cs`, `LoraMergedModelExporterTests.cs`, `LoraMergeTestKit.cs` as needed.
- Docs: `docs/LORA.md` (canonical target-list rule + provenance note).

Out of scope (keep policy unchanged): #1947 (declared targets vs missing per-layer slots), #1949 (partial-FFN coverage/attach/export policy boundaries). `LlamaForCausalLM.AttachLora` / merged exporter must still reject partial FFN.

## Proposed changes

1. **`LoraTargetMapping`**: add canonical manifest-target canonicalization that normalizes names, rejects unknown/empty, rejects duplicates (names duplicate), returns targets ordered by canonical manifest order (`PeftCanonicalOrder` index then `ffn`). Route `NormalizeCanonicalTargets` through the new rule (one path).
2. **`LoraAdapterIO.NormalizeTargets`**: delegate to canonicalization (distinct + canonical order). `Save` persists canonicalized result. `ValidateManifest`/`ValidateHeader` enforce canonical form; when manifest targets are duplicated or out of canonical order, throw clear corruption/validation error (`NivaraArtifactFormat.Corrupt` for persisted manifest validation paths, `ArgumentException`/`InvalidOperationException` per existing convention for caller-input paths).
3. **`Validate` (loaded artifact)**: compare canonicalized expected vs canonicalized actual (already does) and also reject non-canonical persisted actual manifest form via manifest validation.
4. **`LoraMergedModelExporter`**: no semantic change needed beyond central canonicalization; add/confirm regression.
5. **GGUF import**: replace `Distinct()` + name-normalize first-seen order with canonicalized distinct target set (canonical order). Keep slot building canonical.
6. **PEFT export**: use canonicalized manifest targets (not raw manifest order) when emitting `target_modules`/validation.
7. **Docs**: document rule in `docs/LORA.md`.

## Verification

- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~LoraAdapterIO|FullyQualifiedName~PeftLoraAdapterIO|FullyQualifiedName~GgufLoraAdapterIO|FullyQualifiedName~LoraMergedModelExporter|FullyQualifiedName~LoraMerge"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Docs snippet gate if docs touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- Confirm no unintended public API signature changes (behavior change only).

## Planned commits

1. `docs: plan #1952 LoRA manifest target canonicalization`
2. `fix(lora): canonicalize and validate manifest target lists`
3. `test(lora): cover duplicate/out-of-order targets and provenance parity`
4. (if needed) `docs: document canonical LoRA target list rule`
5. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)
