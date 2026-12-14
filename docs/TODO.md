# TODO: Issue #1788 — LoRA interop remaining gaps

## Problem

Issue: https://github.com/khurram-uworx/Nivara/issues/1788 (milestone 1.5.8)
Branch: `iceman/1788` (base: `iceman/1771`).

Follow-up to LoRA ecosystem alignment. Core PEFT/GGUF/SafeTensors/canonical `.nva` work is in place; five interop/application gaps remain.

## Grounding (G1)

- Code-memory MCP used: `sql_query` on `SymbolRecord`/`RelationshipRecord`, `find_related_code` for key symbols.
- Source-grounded (read): `LoraTargetMapping.cs`, `LlamaLoraExtensions.cs`, `LlamaForCausalLM.cs` (AttachLora/MergeAllAdapters/ExportToTensorDict), `LoraCpuApplier.cs`, `LoraAdapterIO.cs`, `PeftLoraAdapterIO.cs`, `GgufLoraAdapterIO.cs`, `SafeTensorsWriter.cs`, `samples/NivaraChat/Qwen/QwenMode.cs`, `samples/NivaraChat/SmolLM/SmollmMode.cs`, `docs/LORA.md`, `samples/NivaraChat/README.md`.
- No new .NET/Tensor/BFloat16 API assumptions needed; changes are in existing LoRA interop surface. `SafeTensorsWriter` already supports F32/F16/BF16/I32/I64 (verified in source).

## Blast radius

- `src/Nivara.Extensions/AI/LoraTargetMapping.cs` — PEFT target normalization (gap 1). Callers: `PeftLoraAdapterIO.NormalizeTargets` (import) and other mapping helpers.
- `src/Nivara.Extensions/AI/LlamaLoraExtensions.cs` — already rejects partial FFN (reference-model attach); may need message/consistency only.
- `src/Nivara.Extensions/AI/PeftLoraAdapterIO.cs` — PEFT import validation/provenance (gaps 1/4) and export scope metadata (gap 5 docs/contract only).
- `src/Nivara.Extensions/AI/LoraAdapterIO.cs` — canonical validation (gap 4 optional stricter provenance hook).
- `src/Nivara.Extensions/AI/LoraCpuApplier.cs` / new helper in Extensions — gap 3 promoted merge+export workflow.
- `src/Nivara/AutoDiff/Nn/LlamaForCausalLM.cs` — `ExportToTensorDict`/`MergeAllAdapters` are reused (no signature change planned).
- `samples/NivaraChat/*` — already implements CPU-materialized Silk merge (gap 2, documented); no native Silk merge planned.
- `samples/NivaraInference/*` — has similar materialization code (awareness; avoid scope creep).
- `docs/LORA.md`, `samples/NivaraChat/README.md` — contract/docs updates.
- Tests: `tests/Nivara.Tests/AutoDiff/PeftLoraAdapterIOTests.cs` (primary), plus any new tests for merge-export/provenance.

## Proposed changes (by gap)

### Gap 1 — Partial FFN PEFT adapter cannot be attached to reference model
- **Decision (proposed, needs human confirmation at G1):** Option B — reject partial FFN consistently at PEFT import/validation with a clear message, and document the rule. Rationale: `LlamaForCausalLM` represents FFN as one atomic unit (`LlamaLoRATarget.FFN` = gate+up+down; `AttachLora`/`MergeAllAdapters`/`AdapterParameterCount` all assume the trio). Accepting partial FFN at PEFT import creates a canonical artifact that fails later at the promoted attach path (`LlamaLoraExtensions.ParseLoraTargets`). Option A would require model-surface/API semantics change with wider blast radius.
- Implementation (if Option B confirmed):
  - In `LoraTargetMapping.NormalizePeftTargets` (or validation choke point), reject configs that select a strict subset of {gate,up,down}; allow all three or none (and keep existing rejection of ambiguous `ffn` name).
  - Keep `LlamaLoraExtensions.ParseLoraTargets` rejection (already present) as defense-in-depth.
  - Add/adjust tests: PEFT import rejects gate-only/up-only/down-only with clear message; gate+up+down accepted.
  - Update `docs/LORA.md` supported-subset note.

### Gap 2 — Silk merge is materialization-only
- **Decision (proposed):** keep as documented limitation (no native in-Silk merge/apply-then-merge). Rationale: current path is explicit, correct, and already documented; native path needs parity/evidence and runtime work beyond this issue's scope. 
- Implementation: confirm docs are explicit (already are in LORA.md + NivaraChat README); add/ tighten a one-line note in `docs/LORA.md` scope/limitations if needed. No behavior change.

### Gap 3 — No packaged merge + export merged base weights as SafeTensors
- **Decision (proposed):** add a promoted one-shot API in `Nivara.AI` (Extensions) that merges and exports merged base weights as SafeTensors, reusable by samples.
- Implementation:
  - Add `LoraMergedModelExporter` (static) in `src/Nivara.Extensions/AI/` with a focused method, e.g. `ExportMergedSafeTensors<TModel,TWeight>(LlamaForCausalLM<TModel,TWeight> model, IReadOnlyList<LoRALinear<TModel,TWeight>> adapters, Dictionary<string,(TWeight[] Data,int[] Shape)> template, string outputPath)` or an overload taking `LoraAdapterArtifact` (+ attach/apply). Must be explicit about template/dtype and validate.
  - Keep "load base model" composition at caller/sample layer (base loading is model/checkpoint-specific; sample loaders live in samples). Provide a sample-friendly flow: NivaraFineTuning or NivaraInference CLI subcommand/flag path is the natural place — but confirm minimal scope.
  - Add tests for export API (merge then SafeTensors contains merged weights; round-trip readable; preserves template keys/shapes).
  - Update docs with the promoted workflow.

### Gap 4 — PEFT provenance defaults are permissive
- **Decision (proposed):** keep default import permissive for real-world PEFT adapters missing `base_model_name_or_path` (do not hard-break), but make provenance contract explicit: add a validation/strict option and clear message/warning path; document that missing base model becomes `unknown` and callers should supply/validate expected base model.
- Implementation:
  - Add overload/option (e.g. `requireBaseModelNameOrPath` or `Validate(..., requireKnownBaseModelId: ...)` / load option) without breaking existing signature; default preserves current behavior.
  - In strict mode, reject missing/whitespace/`unknown` base model id with actionable message.
  - Ensure Save/export preserves base model id as today.
  - Tests: missing base_model_name_or_path still loads by default; strict mode rejects; explicit base model passes.
  - Update docs.

### Gap 5 — Interop scope hardcoded to Llama-family causal-LM conventions
- **Decision (proposed):** no code expansion; make scope contract explicit (docs + XML doc note where useful). Rationale: issue says "Fine for the declared scope; becomes a gap for broader... Needs an explicit scope contract / extension point when expanding."
- Implementation:
  - Tighten docs (`docs/LORA.md`) to state the hard scope (Llama-family causal-LM, task_type=CAUSAL_LM, key prefix `base_model.model.model.layers.*`, target vocab q/k/v/o/gate/up/down, GGUF llama-family names). Mention extension point needed for broader families.
  - Add/adjust XML doc remarks on `PeftLoraAdapterIO` / `GgufLoraAdapterIO` / `LoraTargetMapping` only if it clarifies contract (no behavior change).

## Verification

- Ask before running tests (AGENTS.md).
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~PeftLoraAdapterIOTests|FullyQualifiedName~LoraAdapterIO|FullyQualifiedName~LlamaLora|FullyQualifiedName~LoraCpuApplier"`
- Any new test classes added for merge export / provenance.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Docs snippet gate when docs change: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- `dotnet build Nivara.slnx -c Release` (and pack validation if public API changes).

## Planned commits

1. `docs: plan issue #1788 LoRA interop gaps`
2. `fix: reject partial FFN consistently for PEFT/reference LoRA interop` (gap 1) + tests
3. `feat: add merged SafeTensors export workflow for LoRA adapters` (gap 3) + tests
4. `fix: clarify PEFT LoRA provenance contract` (gap 4) + tests
5. `docs: document LoRA interop scope and Silk merge limitation` (gaps 2/5) (+ DocsCoveragePins review)
6. `docs: remove TODO.md — plan executed` (only after G2 passes)

## GitHub issues log

- [ ] (none yet) — create issues immediately if deferred work/concerns discovered during execution.

## G1 decision points (human confirmation required before implementation)

1. **Gap 1:** reject partial FFN at PEFT import/validation (Option B, recommended) vs support partial FFN in reference-model attach (Option A, larger model-surface change). 
2. **Gap 2:** keep Silk merge as documented CPU-materialization limitation (recommended) vs implement native in-Silk merge.
3. **Gap 3:** promoted API shape/scope ("merge+export given loaded model+template" in Extensions, plus sample flow) — confirm acceptable.
4. **Gap 4:** permissive default + strict option/warning/clear contract (recommended, non-breaking) vs hard-fail on missing base_model_name_or_path.

Implementation will proceed only after human clears these (or amends).
