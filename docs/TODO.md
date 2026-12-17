# Plan: LoraMergedModelExporter validate-before-mutate and template contract (#1871)

## Problem

`Nivara.AI.LoraMergedModelExporter.SaveMergedSafeTensors` can mutate a caller's model before
failing and can write an incomplete or silently wrong merged checkpoint.

- The supported `TWeight` check happens in `WriteSafeTensors` after attach/apply/merge, so an
  unsupported dtype throws only after the model has been permanently merged.
- `LlamaForCausalLM.ExportToTensorDict` skips model-owned keys missing from the template and
  trusts the template's shape. A shape with the right element count but the wrong dimensions is
  written without error.
- Template-only keys are cloned from the template. A shape-only/zero template can therefore write
  zeroed `lm_head.weight` or other extra keys into a checkpoint that loads successfully.
- The exporter does not expose or pass `expectedBaseModelId`/`expectedTargets`, although
  `LoraAdapterIO.Validate` and `LoraCpuApplier.Apply` already support both.
- Repeated export/merge is unsafe: `AttachLora` replaces adapter objects with new unmerged
  instances, so a second export merges the same delta again. `MergeAllAdapters` can also merge
  unrelated pre-existing adapters.
- `SafeTensorsWriter` has no metadata support and `SafeTensorsReader` skips `__metadata__`.
  Provenance metadata embedding is a follow-up unless a core SafeTensors API is added.

## Proposed changes

1. **Strict export template contract in `LlamaForCausalLM`**
   - Build the expected model-owned key set for the current model:
     - `model.embed_tokens.weight`
     - `model.norm.weight`
     - each layer's q/k/v/o, gate/up/down weights
     - each layer's input/post-attention norm weights
     - `q/k/v_proj.bias` only when `QkvBias` is true
   - Require every model-owned key in the template, with an exact shape match against the live
     model tensor. Throw a clear error listing missing or mismatched keys.
   - Reject template-only keys by default instead of cloning them. When a tied model sees
     `lm_head.weight` in the template, derive it from the embedding weights after validating its
     shape. This supports checkpoints that carry a tied head without copying a zero payload.
   - Ensure unexportable weights (null/non-contiguous parameter data) fail with the key name rather
     than being silently omitted.
   - Keep the existing public `ExportToTensorDict` signature; make its behavior strict because the
     silent-drop behavior is the defect.

2. **Validate before mutating in `LoraMergedModelExporter`**
   - Hoist the `float`/`Half`/`BFloat16` support check before loading/attaching.
   - Validate arguments, artifact provenance/targets, adapter/model compatibility, and the export
     template before `AttachLora`/`Apply`/`MergeAllAdapters`.
   - Add `expectedBaseModelId` and `expectedTargets` to both exporter overloads and pass them to
     validation/apply. Fail on mismatch before mutation.
   - Keep post-merge work limited to writing the output file; document the residual write-failure
     mutation window.

3. **Single-shot merge guard**
   - Reject a model that already has any attached or merged adapter before mutating it.
   - Make `AttachLora` refuse to overwrite an existing adapter slot instead of silently replacing
     it.
   - Test that repeated export throws and does not accumulate the adapter delta.

4. **Docs and tests**
   - Update `docs/LORA.md` with the exact template contract, single-shot/mutation semantics, and
     provenance arguments.
   - Add focused tests for unsupported dtype before mutation, missing/mismatched model-owned keys,
     template-only key rejection, tied `lm_head` derivation, provenance mismatch, repeated export,
     and pre-existing adapters.
   - Update `PublicAPI.Unshipped.txt` for new exporter parameters.
   - Update `DocsCoveragePins` only if the documentation scan/citation counts change.

## Verification

- Build: `dotnet build Nivara.slnx`.
- Targeted tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~LoraMergedModelExporterTests|FullyQualifiedName~LlamaCausalLMTests|FullyQualifiedName~SafeTensorsWriterTests|FullyQualifiedName~Docs"`.
- Formatting: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.
- Review branch diff and plan before deleting this file.

## Planned commits

1. `docs: plan LoraMergedModelExporter contract fix in TODO.md`
2. `fix: enforce merged-export template and provenance contracts`
3. `test: cover merged export validation and single-shot behavior`
4. `docs: document merged export template and provenance contract`
5. `docs: remove TODO.md — plan executed` (after G2 reviews)

## Blast radius

- Core: `src/Nivara/AutoDiff/Nn/LlamaForCausalLM.cs` (`ExportToTensorDict`, `AttachLora`, adapter
  state helpers).
- Extensions: `src/Nivara.Extensions/AI/LoraMergedModelExporter.cs`,
  `src/Nivara.Extensions/AI/LlamaLoraExtensions.cs` (guard/call-through).
- Public API: exporter overloads and `PublicAPI.Unshipped.txt`; `ExportToTensorDict` behavior is
  stricter but its signature is unchanged.
- Docs: `docs/LORA.md`, possible `DocsCoveragePins` updates.
- Tests: `tests/Nivara.Tests/AutoDiff/LoraMergedModelExporterTests.cs`,
  `tests/Nivara.Tests/AutoDiff/LlamaCausalLMTests.cs`, and related export/format tests.
- Downstream callers: sample `ExportToTensorDict` callers pass full base tensor dictionaries and
  should remain compatible; any caller relying on silent missing-key/pass-through behavior will
  now fail loudly.

## Implementation discoveries

- Template validation also rejects null template payloads and payload lengths that do not
  match the declared shape, and validates live model tensor shapes (q/k/v bias model tensors
  are `[1, out]` while the template key shape is `[out]`).
- Making `AttachLora` single-shot broke two existing fine-tuning tests that reused a model with
  attached adapters; those tests now load the same base state into a fresh model instance before
  re-running training/resume.
- Sample adapter paths that combined `--adapter` and `--merge-adapter` previously reattached and
  overwrote adapters. They now honor the documented "merge wins" behavior by skipping the runtime
  adapter attachment when a merge adapter is supplied.
- `expectedBaseModelId`/`expectedTargets` were added to both exporter overloads; SafeTensors
  provenance metadata (`__metadata__`) remains a follow-up because the core writer/reader do not
  expose metadata yet.
- `DocsCoveragePins` review: docs tests pass with no pin change required (no new documents,
  ADRs, citations, or gated code fences).

## Review status

- Branch-as-a-whole review: clear (source, samples, tests, PublicAPI, docs consistent).
- Against-plan review: all acceptance criteria covered; targeted tests and whitespace format
  gate pass. TODO can be removed.

## GitHub issues log

- [x] #1871 — implemented on branch `deepseek/1871`.
- [ ] Follow-up (not filed): SafeTensors header metadata for merged-export provenance.
