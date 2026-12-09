# Plan: Silk LoRA merge-adapter via CPU materialization (issue #1766)

## Problem
- GitHub issue: https://github.com/khurram-uworx/Nivara/issues/1766 (“Silk LoRA: support merge-adapter on Silk (4th mode, follow-up)”)
- Current behavior (intentional):
  - CPU + adapter (unmerged): supported (CPU path applies runtime adapters).
  - CPU + merge: supported via `--merge-adapter` on CPU (apply adapter then `MergeAllAdapters()` / `LoraCpuApplier.MergeAll`).
  - Silk + adapter: supported via `--adapter --silk` (load canonical `lora_adapter` artifact into Silk session/runner runtime LoRA buffers).
  - Silk + merge: **not supported**. NivaraChat Qwen/SmolLM reject `--merge-adapter --silk` with a clear `NotSupportedException` (no silent CPU fallback). Docs (`docs/LORA.md`, `samples/NivaraChat/README.md`) state the guardrail.
- Motivation (from issue): CLI/semantic symmetry for deployment workflows; possible small inference overhead reduction; interop already satisfied via `--adapter --silk`.
- Directions in issue: **D (recommended by me, agreed direction): CPU-materialize then load Silk** (load/apply+merge on CPU, then build/load Silk from merged weights). **C** (true GPU fold) is invasive/out of scope for this plan unless explicitly requested.

## Decision (this work)
- Implement **Direction D**: `--merge-adapter --silk` for supported Qwen/SmolLM flows in NivaraChat means:
  1. Load the adapter artifact (canonical `.nva` or PEFT dir via existing loaders).
  2. Materialize merged base weights by running the proven CPU merge path on a temporary CPU `LlamaForCausalLM<float,...>` (same pattern as today’s CPU `--merge-adapter`), using the same adapter parsing/attachment logic as `QwenMode.ApplyCpuAdapter` / `SmollmMode.ApplyCpuAdapter`.
  3. Build Silk sessions from the **merged** in-memory weight tensors (no runtime LoRA buffers loaded from the adapter bundle into Silk for this mode).
- This is **explicit** (user asked for `--merge-adapter --silk`), **no silent CPU fallback** at inference time (we materialize merged weights then run on Silk). Errors must remain clear for unsupported cases.
- Merge semantics: **one-way** (merged result is what runs). No unmerge in this plan.
- Scope (initial): Qwen and SmolLM Silk chat/plain/tools/ecommerce-extract flows as currently supported in NivaraChat (match existing `--silk` behavior). Any configs not representable by the CPU materialization path should error clearly.

## Blast radius (G1 expectation)
- **NivaraChat (samples)**: `samples/NivaraChat/Qwen/QwenMode.cs`, `samples/NivaraChat/SmolLM/SmollmMode.cs`, `samples/NivaraChat/README.md`, and help text in both modes.
- **Docs**: `docs/LORA.md` (guardrail/claim text + runbook notes), plus any other doc mentions of “`--merge-adapter --silk` is not supported”.
- **Core/Silk libraries**: likely **no API changes required** if we materialize in NivaraChat by constructing Silk sessions from merged CPU tensors (using existing `SilkQwenSession.Open`/`SilkSmolLMSession.Open` overloads that accept tensor dictionaries). Potentially no changes under `src/Nivara.Extensions/Silk` or `src/Nivara/AutoDiff`.
- **Tests**: may need updates/additions in test projects that assert the old “merge-adapter --silk not supported” behavior (grep shows references in tests/docs). Any new behavior should be covered by targeted tests where practical; full suite is heavy (ask before running).

Key symbols/files to navigate (via code-memory when exploring):
- `QwenMode` / `SmollmMode` parsing + Silk execution (`ExecuteSilk` / `RunSilk`), `ApplyCpuAdapter`, `ParseCpuTargets`.
- `LlamaLoader.Load<float,...>`, `LlamaForCausalLM.MergeAllAdapters`, `LoraAdapterIO.LoadAuto`, `LoraCpuApplier.Apply/MergeAll`.
- Silk session constructors/open methods: `SilkQwenSession.Open(...)`, `SilkSmolLMSession.Open(...)`.
- Docs: `docs/LORA.md` (“Silk inference supports --adapter; --merge-adapter --silk is not supported…”), `samples/NivaraChat/README.md` notes.

## Proposed changes (implementation sketch)

### 1) Qwen (NivaraChat): support `--merge-adapter --silk` via CPU materialization
In `samples/NivaraChat/Qwen/QwenMode.cs` (Silk path):
- Replace the current hard reject:
  - `if (!string.IsNullOrWhiteSpace(options.MergeAdapterPath)) throw new NotSupportedException("Silk Qwen inference does not yet support --merge-adapter; use --adapter on Silk, or use the CPU path for merge-adapter.");`
- With:
  - If `MergeAdapterPath` is set: load base tensors for the selected model dir as `float` compute path materialization (or the path consistent with CPU merge requirements). Concretely:
    - Read tensors via `SafeTensorsLoader.Read<float>(...)` (or follow existing CPU merge pattern: CPU path uses `TModel=float` in practice for merging in that code path — verify `ApplyCpuAdapter`/merge constraints). Today CPU merge does: loads model as `LlamaForCausalLM<float,TWeight>` then applies/merges; so materialization should produce merged *base weights in the same numeric form expected by Silk session Open*.
    - Build a temporary `LlamaForCausalLM<float, TWeight>` (matching how CPU path loads) via `LlamaLoader.Load<float,TWeight>(config, tensorsFloatAsWeightOrMapped, ...)`? Need to be careful about `TWeight` generic. Alternatively, mirror CPU flow: use the same loading approach as `Execute<float,TWeight>` does when not Silk? Or more directly: load `tensors` (the BF16 dict in Silk path) into a CPU model for merging? Review carefully:
      - Current Silk path loads BF16 tensors: `SafeTensorsLoader.Read<BFloat16>(...)`, converts to float tensors for Silk session (`Dictionary<string,(float[],int[])>` via dynamic/open). CPU merge in `Execute` (non-Silk) loads with `SafeTensorsLoader.Read<TWeight>(...)` then casts model to `LlamaForCausalLM<float,TWeight>` to apply/merge (see `Execute<TModel,TWeight>`). So for merge we need a CPU-merged representation.
    - Proposed concrete approach (prefer minimal, explicit):
      - For `--merge-adapter --silk`, in the Silk execution branch:
        - If `MergeAdapterPath` set:
          - Load the adapter artifact via `LoraAdapterIO.LoadAuto(options.MergeAdapterPath)`.
          - Load a CPU model instance suitable for merging: e.g. `var cpuModel = LlamaLoader.Load<float, BFloat16>(config, /* BF16 tensors */ tensorsBf16)` (same tensors dict as Silk path started from). Then call `ApplyCpuAdapter(cpuModel, artifactOrPath?)` but note `ApplyCpuAdapter` currently reloads from path; better to factor: load artifact once, call a helper that applies+merges given a loaded model + artifact (or reuse `LoraCpuApplier.Apply` + `MergeAll`). Also `ApplyCpuAdapter` does target parsing + `AttachLora` + apply.
          - Apply+merge: parse targets from artifact manifest, attach LoRA adapters to `cpuModel`, apply artifact, then `cpuModel.MergeAllAdapters()`.
          - Extract merged base weights back into the tensor form expected by `SilkQwenSession.Open`. Need to map `cpuModel` layers/embeddings/final norm back to the safetensors key dictionary format used by Silk (`"model.embed_tokens.weight"`, layer keys like `"model.layers.i.self_attn.q_proj.weight"`, etc., in the expected shapes/dtypes for Silk Open). This is the delicate part: Silk expects `Dictionary<string,(float[],int[])>` (or BF16 overload) in a specific layout. We must reconstruct that dict from the merged CPU module weights (convert to float arrays in the exact shapes/keys the loader expects).
        - Then open Silk session from the reconstructed merged tensor dict and proceed (no `session.LoadAdapterBundle(...)`).
      - If only `AdapterPath` (unmerged) set: keep current behavior (`session.LoadAdapterBundle(...)`).
- Also ensure `--adapter` and `--merge-adapter` are not both meaningfully combined in a confusing way? Current parsing allows both fields to be set independently; behavior should be clear (issue says “merge-adapter…” means merge path). Define precedence/message if both passed (probably error or prefer merge? but better follow existing CPU behavior: CPU path checks MergeAdapterPath separately; in current code it applies adapter if AdapterPath set, then if MergeAdapterPath set it applies again from MergeAdapterPath and merges — that seems odd; but we must preserve intent carefully). Review current Qwen CPU logic:
  - In `Execute<TModel,TWeight>`: if `AdapterPath` set → apply from AdapterPath. If `MergeAdapterPath` set → apply from MergeAdapterPath then MergeAll. So they can be different paths? Or same? Probably rare; but we should not change that behavior. For Silk, we need a clear rule: if `MergeAdapterPath` is set, do the D materialization (merge) path (ignoring runtime adapter load?). Or error if both set? Safer: if both `AdapterPath` and `MergeAdapterPath` are set, treat as before CPU logic intent? Or clarify in implementation. But the issue states “`--merge-adapter --silk` works…”. Let’s be explicit: if `MergeAdapterPath` is non-empty, perform merge-materialization flow (from that path). If only `AdapterPath` non-empty, perform runtime adapter load flow. If both non-empty, follow CPU’s current behavior? (apply AdapterPath then apply+merge MergeAdapterPath) — probably not intended; but easier to start by matching the dominant case: MergeAdapterPath means merge. I should check current help/docs: “--merge-adapter <path> Load adapter then merge into base weights (deployment path, CPU only)”. So MergeAdapterPath is the merge deployment path. AdapterPath is “apply adapter” (runtime/unmerged in CPU terms?). Yes. So for Silk merge support, MergeAdapterPath triggers D materialization.
- Update Qwen help text (`PrintHelp`) to remove “`--merge-adapter --silk` is not supported…” note and describe new behavior (CPU-materialize merged weights then run on Silk; explicit/materialized step; one-way merge; any unsupported cases error clearly).

### 2) SmolLM (NivaraChat): support `--merge-adapter --silk` via CPU materialization
Mirror the Qwen change in `samples/NivaraChat/SmolLM/SmollmMode.cs` (`RunSilk`): remove reject, do CPU materialization+merge into merged tensor dict, open `SilkSmolLMSession.Open(ToSilkConfig(config), mergedTensors)`, then run normally (no `LoadAdapterBundle` from the merge path). Update help text similarly.

### 3) Extract/reuse CPU materialization helper (optional but cleaner)
Consider adding a small helper (in NivaraChat or a shared sample helper) to:
- given `LlamaConfig`, base tensors (BF16/float as available), and adapter path/artifact: load CPU model, apply+merge, export merged weights back to the tensor dictionary format Silk expects. This avoids duplicating fragile key/shape mapping logic between Qwen/SmolLM. If time-consuming, inline first then refactor; but better to do carefully.

Exporting merged weights: need to iterate layers and pull weights from `cpuModel.layers[i].Attention.QProj.Weight.Tensor.Data`, `.KProj...`, `.VProj...`, `.OProj...`, `.GateProj.Weight...`, `.UpProj.Weight...`, `.DownProj.Weight...`, plus `cpuModel.Embed.Weight.Tensor.Data`, `cpuModel.finalNorm.Weight.Tensor.Data`, and any biases if present (Qwen may have qkv biases). Must produce the exact key names and shapes that Silk expects (same as in original safetensors dict). Also handle `tieWordEmbeddings` (embed reused as LM head in model, but Silk loads from `model.embed_tokens.weight`; ensure consistency). 

### 4) Docs updates
- `docs/LORA.md`: under “NivaraChat (Qwen/SmolLM, Silk)”, change “`--merge-adapter --silk` is not supported and errors clearly…” to describe supported behavior via CPU materialization (D), state it’s explicit/materialized (no silent inference-time fallback in the old sense, but materialization happens), one-way merge, caveats (extra load/memory/rebuild/upload), and list any unsupported cases if known.
- `samples/NivaraChat/README.md`: update the two note blocks that say `--merge-adapter --silk` is not supported to reflect new behavior.
- Any other mentions (search repo for the exact phrase) should be updated.

### 5) Tests
- Search for tests that assert the old NotSupportedException for `--merge-adapter --silk` (e.g. in `tests/` related to NivaraChat or string checks). Update/remove those assertions if behavior changes.
- Add/adjust targeted tests if feasible (unit-level tests around the materialization helper/export). Full GPU/integration tests may be expensive; prefer targeted unit tests for tensor export/mapping logic where possible.
- After implementation: run `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` and relevant targeted tests; ask before running long/full suites.

## Verification steps (planned)
1. `dotnet build Nivara.slnx -c Release` (or Debug as appropriate) to catch compile issues.
2. Run targeted tests related to LoRA/Silk/NivaraChat areas that are quick (ask before any `dotnet test` that is long). Examples: tests under `tests/Nivara.Tests/Silk/`, `tests/Nivara.Tests/Gpu/` only if asked; otherwise focus on non-GPU targeted tests impacted.
3. Manual sanity (if human wants): try `--qwen plain --silk --merge-adapter <path>` and `--smollm plain --silk --merge-adapter <path>` with known adapter/base (only if environment ready); otherwise rely on code review + targeted unit tests.
4. `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before committing/pushing.

## Planned commit list (logical units)
1. `docs: add TODO plan for Silk merge-adapter via CPU materialization (issue #1766)` (this file)
2. `feat(nivarachat): support --merge-adapter --silk via CPU materialization for Qwen`
3. `feat(nivarachat): support --merge-adapter --silk via CPU materialization for SmolLM`
4. `docs: update LORA and NivaraChat docs for Silk merge-adapter support (D)`
5. (if needed) `test: update/adjust tests asserting merge-adapter --silk unsupported`
6. `docs: remove TODO.md — plan executed` (after G2 reviews clear)

## GitHub issues log
- [ ] (none created yet) — capture any deferred work found during execution by creating issues via `gh issue create --repo khurram-uworx/Nivara` and recording numbers here.

## Notes / risks
- Exporting merged CPU weights back into the exact Silk tensor dict format is error-prone (key names, shapes, row/col layouts, biases, tie embeddings). Must verify against how `SilkQwenSession.Open`/`SilkSmolLMSession.Open` consume tensors and against original safetensors structure.
- CPU merge currently assumes certain target sets/validations via `LoraCpuApplier`/`LoraAdapterIO`; materialization should reuse the same validation/error behavior.
- Avoid silent fallback: if materialization is not possible for a case, throw a clear `NotSupportedException`/`InvalidOperationException` with actionable message.
- Keep changes minimal and consistent with existing code style.