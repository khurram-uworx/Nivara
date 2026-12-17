# Issue #1873 — consistent partial-FFN handling for LoRA interop

## Problem

The partial-FFN policy is enforced one-sidedly:

- `LoraTargetMapping.NormalizePeftTargets` rejects partial FFN (`gate`/`up`/`down` selected without the full trio) on PEFT load.
- `LlamaLoraExtensions.ParseLoraTargets` rejects partial FFN for the reference model (`LlamaForCausalLM.AttachLora`), which is intentional because the reference model represents FFN LoRA as an atomic `gate+up+down` unit.
- `PeftLoraAdapterIO.ValidateArtifactForExport` / `Save` do **not** reject partial FFN, so Nivara can write a PEFT adapter that `PeftLoraAdapterIO.Load` then rejects (Save -> Load round-trip break).
- Canonical `.nva` (`LoraAdapterIO`), GGUF (`GgufLoraAdapterIO`), and Silk (`SilkLoraAdapterLoader`) already accept individual `gate`/`up`/`down` targets.

## Decision

Choose **Option B** (human-approved): keep PEFT import/export permissive for partial FFN and reject only at the reference-model attach/merged-export boundary.

Rationale (industry-aligned):

- Hugging Face PEFT `target_modules` is a module-name selector; any subset is valid (a `gate_proj`-only adapter is valid PEFT).
- llama.cpp has separate `FFN_GATE` / `FFN_UP` / `FFN_DOWN` LoRA target flags and its converter handles partial LoRA tensors.
- Interchange/serialization layers should preserve what the format allows; consumers enforce their own capability. vLLM validates adapter targets at the consumer/deployment boundary.
- The restriction belongs where the limitation actually exists: `LlamaForCausalLM` models FFN as one unit.

## Proposed changes

1. `src/Nivara.Extensions/AI/LoraTargetMapping.cs`
   - Remove the partial-FFN rejection block in `NormalizePeftTargets` (lines 62–68).
   - Keep `NormalizePeftTargetName` rejecting canonical `ffn` as ambiguous for PEFT, duplicate suppression, and `PeftCanonicalOrder` ordering unchanged.

2. `tests/Nivara.Tests/AutoDiff/PeftLoraAdapterIOTests.cs`
   - Replace `Load_RejectsPartialFfnTargetSelection` with `Load_AcceptsPartialFfnTargetSelection` (for example `gate_proj` only, assert manifest target `gate` and slot target `gate`).
   - Add `Save_Load_PartialFfn_RoundTrips`: canonical partial-FFN artifact -> `PeftLoraAdapterIO.Save` -> `PeftLoraAdapterIO.Load` preserves targets, slots, and A/B payloads.

3. `tests/Nivara.Tests/AutoDiff/LlamaCausalLMTests.cs`
   - Keep `AttachLora_PartialFfnTarget_ThrowsArgumentException` unchanged (existing attach rejection remains).
   - Add `AttachLora_PartialFfnArtifact_ThrowsArgumentException` using a saved canonical partial-FFN artifact, proving the consumer boundary rejects regardless of artifact origin.

4. `docs/LORA.md`
   - Replace the line 205 partial-FFN bullet with the Option B rule: PEFT/canonical/GGUF interop preserves any subset of `gate`/`up`/`down`; reference-model attach (`LlamaForCausalLM.AttachLora`) and merged-model export (`LoraMergedModelExporter`, same attach path) reject partial FFN because the reference model represents FFN LoRA as an atomic `gate+up+down` unit; partial-FFN adapters remain usable by paths supporting per-projection targets (e.g. Silk), or by supplying the full trio for reference attach.

No public API changes.

## Blast radius

- `LoraTargetMapping.NormalizePeftTargets`: PEFT load/validation only. Removing the rejection makes PEFT import accept target sets it previously rejected; all other validation (unknown targets, duplicate targets, `ffn` ambiguity, empty targets) is unchanged.
- `PeftLoraAdapterIO.Save`/`Load`: now round-trip partial-FFN artifacts. No change to shape/rank/slot validation.
- `LlamaLoraExtensions.ParseLoraTargets`: unchanged; reference-model attach and `LoraMergedModelExporter` keep rejecting partial FFN.
- `LoraAdapterIO`, `GgufLoraAdapterIO`, `SilkLoraAdapterLoader`: unchanged (already permissive).
- Tests touched: `PeftLoraAdapterIOTests`, `LlamaCausalLMTests`. Docs touched: `docs/LORA.md` (no fenced C# block changes expected; no new doc file/citation expected, so `DocsCoveragePins` should not move — re-check after the docs edit).

## Verification

- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~PeftLoraAdapterIOTests|FullyQualifiedName~LlamaCausalLMTests"`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (docs/LORA.md changed)
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`

## Planned commits

1. `docs: plan issue #1873 LoRA partial-FFN policy in TODO.md`
2. `fix: accept partial FFN targets in PEFT import/export`
3. `test: cover partial-FFN PEFT round-trip and attach rejection`
4. `docs: document partial-FFN interop and reference-model limitation`
5. `docs: remove TODO.md — plan executed`

## GitHub issues log

- [ ] #1947 — PEFT export can declare `target_modules` without matching per-layer slots (found while implementing #1873; same Save -> Load asymmetry class, out of scope here)

## Deferred work

- If implementation reveals out-of-scope work (for example PEFT Save not validating per-layer slot completeness), create a GitHub issue immediately and record it here.
