# Plan: #1947 — PEFT export must reject declared targets missing slots

## GitHub issues log

- [ ] (none yet — create immediately if deferred work/concern is found during execution)

> Reminder (per iterative-work): as each task executes, if you find deferred work or a concern (known limitations, follow-ups, refactors) outside this plan, create a tracked issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number here. Do not rely on memory or wait until the plan finishes.

## Problem

Issue: https://github.com/khurram-uworx/Nivara/issues/1947 (open)

`PeftLoraAdapterIO.ValidateArtifactForExport` validates slot -> manifest target membership, but not the reverse: a manifest-declared target may have no slot for one or more layers. `Save` then writes `adapter_config.json` `target_modules` from manifest targets while writing tensors only from slots. `Load`/`BuildSlots` requires every declared target to have `lora_A`/`lora_B` for every contiguous layer, so the exported PEFT adapter is rejected on load (Save -> Load asymmetry).

Example (from issue): manifest targets `["q","v"]`, only `q` slots per layer => export succeeds; config declares `q_proj,v_proj`; safetensors missing `v_proj` tensors; `PeftLoraAdapterIO.Load` fails with missing lora_A/lora_B.

This is the same class of asymmetry fixed for partial FFN in #1873, but for missing per-layer slots.

## Grounding / evidence (G1)

- Code-memory navigation (`sql_query`, `get_edit_context`, `find_related_code`) confirmed symbol relationships:
  - `PeftLoraAdapterIO.Save(LoraAdapterArtifact,string,PeftLoraWeightDType)` (`src/Nivara.Extensions/AI/PeftLoraAdapterIO.cs:140-197`) calls `ValidateArtifactForExport` and writes `target_modules` from `artifact.Manifest.Targets` but tensors from `artifact.Slots` via `BuildExportTensors` (`:199-211`).
  - `PeftLoraAdapterIO.ValidateArtifactForExport` (`:439-470`) checks per-slot: declared-in-manifest, index, shape, A/B length; does NOT check manifest-target coverage, per-layer completeness, duplicates, or contiguous layers.
  - `PeftLoraAdapterIO.BuildSlots` (`:283-351`) enforces load invariant: contiguous layers starting at 0; for each layer × each declared target, requires lora_A and lora_B; rejects undeclared-target tensors and unexpected lora tensors.
- Existing partial-FFN behavior (#1873) is intentionally permissive for a *declared subset* when internally consistent (`PeftLoraAdapterIOTests.Load_AcceptsPartialFfnTargetSelection`, `Save_Load_PartialFfn_RoundTrips`). The bug is a declared target missing slots (incomplete grid), not partial selection.
- GGUF export is not affected: it derives/writes targets implicitly from slots (`GgufLoraAdapterIO.BuildTensorSpecs`/Save path) and load infers present targets from slots; no separate declared target list written like PEFT `target_modules`.
- Canonical `LoraAdapterIO.Save/Load/Validate/ValidateManifest` currently do not enforce target×layer completeness; sparse canonical artifacts can exist today. Tightening canonical validation is a broader contract decision; export-boundary enforcement satisfies the issue AC with minimal compatibility risk.
- microsoft-learn MCP grounding: not applicable (no new/unstable .NET BCL/Tensor API usage; pure internal artifact-validation logic). No API behavior assumptions to verify externally.

## Decision (needs no human escalation)

Enforce at PEFT export boundary (`PeftLoraAdapterIO.ValidateArtifactForExport`) only. Rationale: matches AC, prevents self-rejecting PEFT export, aligns with load invariant, avoids breaking canonical sparse artifacts that may exist. Canonical validation tightening is deferred (would be a behavior/contract change) — create issue only if discovered necessary during execution.

## Proposed changes

1. **`src/Nivara.Extensions/AI/PeftLoraAdapterIO.cs` — `ValidateArtifactForExport`**
   Add completeness validation after existing header/slot checks:

   - keep existing per-slot checks (index/layer/target-declared/shape/data length).
   - collect normalized declared targets and distinct layers from slots.
   - require contiguous layers starting at 0 (mirrors `BuildSlots` / Load invariant).
   - reject duplicate `(layer, target)` slots (defensive; makes "exactly one" explicit).
   - require complete coverage: for each layer in range and each declared target, a slot exists. Equivalently slot count must equal `layers.Count * targets.Count` and every (layer,target) pair is present.
   - on failure throw `InvalidOperationException` with clear message naming missing layer/target (e.g. "PEFT LoRA export requires a slot for every declared target in every layer. Missing slot for layer {layer} target '{target}'.").

   Sketch:

   ```csharp
   var layerSet = artifact.Slots.Select(s => s.Layer).Distinct().OrderBy(x => x).ToArray();
   if (layerSet[0] != 0 || layerSet[^1] != layerSet.Length - 1)
       throw new InvalidOperationException($"PEFT LoRA export requires contiguous layer indices starting at 0. Found [{string.Join(", ", layerSet)}].");

   var seen = new HashSet<(int Layer, string Target)>();
   foreach (var s in artifact.Slots)
   {
       var target = LoraAdapterIO.NormalizeTargets([s.Target]).Single();
       if (!seen.Add((s.Layer, target)))
           throw new InvalidOperationException($"PEFT LoRA export found duplicate slot for layer {s.Layer} target '{s.Target}'.");
   }

   foreach (var layer in layerSet)
   {
       foreach (var target in targets)
       {
           if (!seen.Contains((layer, target)))
               throw new InvalidOperationException(
                   $"PEFT LoRA export requires a slot for every declared target in every layer. Missing slot for layer {layer} target '{target}'.");
       }
   }
   ```

   (Exact shape may be adjusted during implementation to avoid double-normalization / keep messages crisp; semantics must match.)

2. **`tests/Nivara.Tests/AutoDiff/PeftLoraAdapterIOTests.cs`**
   Add regression tests:
   - `Save_DeclaredTargetMissingSlot_Throws` (or similarly named): manifest targets `["q","v"]`, slots only `q` for layer 0 -> `Save` throws `InvalidOperationException`; message contains `v` and indicates missing slot (and layer). Confirms no broken export produced (exception before write completion / directory content not a loadable broken adapter as applicable).
   - `Save_DeclaredTargetMissingOnOneLayer_Throws`: multi-layer (0,1), targets `["q","v"]`, missing `v` on layer 1 only -> throws, names layer 1 / v.
   - (optional but cheap) duplicate `(layer,target)` slot rejected at export boundary.

   Keep existing partial-FFN tests unchanged (they remain valid).

3. **Docs / pins review (user-requested)**
   - No docs/citations/ADR changes planned; review diff and confirm `DocsCoveragePins` revision not required. If any gated doc/count-impacting file changes, update pins by arithmetic per AGENTS.md.

## Blast radius

- **Code:** `src/Nivara.Extensions/AI/PeftLoraAdapterIO.cs` private `ValidateArtifactForExport` only. Sole caller is `PeftLoraAdapterIO.Save` (code-memory confirmed). No signature/public API changes.
- **Behavior change:** `Save` now rejects malformed canonical artifacts that declare targets without full per-layer slot coverage (previously could export an unloadable PEFT adapter). Valid, internally consistent artifacts unaffected.
- **Not affected:** `PeftLoraAdapterIO.Load`/`BuildSlots`; canonical `LoraAdapterIO.Load/Save/Validate`; GGUF export/import; model/runtime code.
- **Tests:** `tests/Nivara.Tests/AutoDiff/PeftLoraAdapterIOTests.cs` (new tests). Existing PeftLoraAdapterIO tests expected green.
- **Risk:** low. Tightens validation at export boundary to match existing load invariant.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit/push).
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~PeftLoraAdapterIOTests"`
- Broader LoRA IO confidence (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~LoraAdapterIO"`
- Build: `dotnet build Nivara.slnx -c Release` (or covered by test command).

## Planned commits

1. `docs: plan #1947 PEFT export target/slot completeness in TODO.md`
2. `fix: reject incomplete PEFT LoRA target slot coverage on export` (code + tests)

(If review finds a gap, add a fix commit then re-run G2. Do not bundle unrelated changes.)
