# TODO — #1597 Laya inference evidence: smoke classification, checkpoint procedure, mode mapping, release bundle layout

Status: **plan written; G1 grounding in progress; awaiting human clearance before implementation**.

## Problem

Issue [#1597](https://github.com/khurram-uworx/Nivara/issues/1597) (milestone 1.5.5, follow-up from #1588/#1569) reports that Laya inference evidence is split and not release-claim ready:

- Synthetic parity lives in `tests/Nivara.Tests/Gpu/SilkLayaNarrowParityTests.cs`.
- Checkpoint-gated native CPU↔Silk parity lives in `tests/Nivara.Tests/Gpu/SilkLayaNativeParityTests.cs::Forward_F16Storage_SilkMatchesCpuNative` and requires `samples/data/laya/*`.
- Trainer/guardrail tests are classified separately.
- `tests/Nivara.Tests/Gpu/LayaDecisionEngineSilkSmokeTests.cs` is referenced in `docs/SILK-PARITY-EVIDENCE.md` as needing classification/enumeration.
- There is no unified release-claim bundle or standardized checkpoint provenance/procedure for Laya inference.
- NivaraInference Laya mode mapping to evidence and the release artifact layout (`release/vCurrent` → `release/vX.Y.Z`) are not explicitly standardized for Laya.

## Grounding (G1)

- **Codebase/docs navigation (code-memory MCP + direct reads):**
  - `code-memory.find_related_code("LayaRetrievalDecisionHead.LayaDecisionEngine")` → `samples/NivaraChat/Helpers/LayaRetrievalDecisionHead.cs` class `NivaraChat.Helpers.LayaRetrievalDecisionHead.LayaDecisionEngine` (lines 202-354), no indexed relationships. Read confirms Silk path uses `GpuSeamFactories.Laya(...)` / `ILayaGpuSession`, CPU path uses `ModernBertEncoder<float,float>` + `LayaDecisionHead<float,float>`.
  - `code-memory.find_related_code("LayaDecisionEngineSilkSmokeTests")` → `tests/Nivara.Tests/Gpu/LayaDecisionEngineSilkSmokeTests.cs` (lines 7-39), no indexed relationships.
- **Evidence/docs read:** `docs/SILK-PARITY-EVIDENCE.md` (Laya row 73, NivaraInference row 113, option-matrix row 139, gap summary 182, canonical release-evidence template 48-66, release evidence plan 27-46); `docs/SILK-PARITY.md` (row 40 Laya inference, row 78 NivaraInference laya); `docs/DECISION-MODELS.md` (training parity section only; no inference release bundle procedure); `RELEASING.md` and `release/README.md` (release/vCurrent staging, release/vX.Y.Z immutable canonical evidence; Silk parity template reference).
- **Tests read:**
  - `SilkLayaNarrowParityTests` — 3 `[Category("Gpu")]` synthetic tests: BF16/FP16/activation-BF16 Silk vs F32 Silk, argmax equal, `maxAbs <= 1e-2f*scale`.
  - `SilkLayaNativeParityTests.Forward_F16Storage_SilkMatchesCpuNative` — `[Category("Gpu")]`, requires `samples/data/laya/model.safetensors`, `encoder/config.json`, `rl_agent_config.json`; ignores when missing/no OpenCL; CPU ref `ModernBertEncoder<float,Half>` + `LayaDecisionHead<float,Half>` vs `SilkLayaSession.Open(...,Half...)`; argmax equal, `maxScaled <= 1e-3`.
  - `LayaDecisionEngineSilkSmokeTests.ConstructSilk_DecideAndExtractFeatures_Run` — `[Category("Gpu")]`, ignores if `samples/data/laya/model.safetensors` absent or no OpenCL; constructs `NivaraChat.Helpers.LayaRetrievalDecisionHead.LayaDecisionEngine(ModelDir, useSilk: true)`, runs `ExtractFeatures` + `Decide`; asserts feature length > 0 and decision not null. **Classification:** end-to-end NivaraChat integration smoke over Silk-backed Laya decision engine; checkpoint-dependent; no numeric parity oracle.
- **NivaraInference mode mapping (grounded in `samples/NivaraInference/Program.cs`):** `SupportedModes["laya"] = ["", "benchmark", "train"]`; `SilkModes["laya"] = ["", "benchmark", "train"]`. Diagnostic `compare`/`compare_diag` are dispatch-handled F32-only paths (`mode is not ("compare" or "compare_diag")` gate; compare/compare_diag routed to `Laya.Compare*`), not listed in `SupportedModes` — same pattern as ModernBERT. `--synthetic-weights` supported for laya; `--precision native` = F16 storage/F32 compute.
- **microsoft-learn MCP:** not directly applicable for this repo-internal docs/evidence mapping issue; no external .NET API behavior change planned. Grounding relies on authoritative repo docs (`RELEASING.md`, `release/README.md`, SILK-PARITY docs) and code/tests.
- **Blast radius:** docs-only change. Primary: `docs/SILK-PARITY-EVIDENCE.md`. Secondary cross-references: `docs/SILK-PARITY.md`, `docs/DECISION-MODELS.md` (only if needed for clarity; avoid duplication). No production code, no test behavior changes, no public API changes. Release/process docs `RELEASING.md` and `release/README.md` are authoritative and should be referenced, not duplicated.

## Proposed changes

1. **Classify `LayaDecisionEngineSilkSmokeTests` in evidence table (`docs/SILK-PARITY-EVIDENCE.md` Laya row 73).**
   - Replace "enumerate test names/behavior in a follow-up pass if not yet listed" with explicit classification: test name, `[Category("Gpu")]`, checkpoint/OpenCL ignore behavior, required files, what it exercises (`LayaRetrievalDecisionHead.LayaDecisionEngine` Silk path: `ExtractFeatures`, `Decide`), assertions, and claim boundary (integration smoke; not CPU↔Silk numeric parity; not release certification).
   - Keep trainer tests and device-free guardrail classified separately.

2. **Standardize checkpoint provenance/procedure and repeatable capture checklist (Laya inference).**
   - Add a Laya-specific evidence/capture subsection in `docs/SILK-PARITY-EVIDENCE.md` (near Laya row or as a clearly labeled subheading under inference matrix/release evidence plan) that applies the canonical template without duplicating fields.
   - Include: required checkpoint files/paths (`samples/data/laya/model.safetensors`, `encoder/config.json`, `rl_agent_config.json`, tokenizer files required by `Gpt2BpeTokenizer.LoadFromTokenizerJson` for smoke/engine paths); acquisition/provenance (record source model id/version/revision, acquisition date, hash/size if captured; local-only, not committed); redaction (no credentials/tokens; do not commit checkpoints or generated private artifacts); synthetic vs checkpointed matrix; exact commands/filters; artifact layout; device/driver/SDK metadata; pass/fail/skip/ignore reporting.

3. **Clarify NivaraInference Laya mode mapping and define release artifact layout.**
   - Update `docs/SILK-PARITY-EVIDENCE.md` NivaraInference row 113 to map `default/benchmark/train` and note diagnostic `compare`/`compare_diag` (dispatch-handled, F32-only, not in `SupportedModes`) to existing evidence/human-run checklists. Make claim boundaries explicit.
   - Update row 139 (Laya/Silk option matrix RAG/adaptive) to explicitly classify `LayaDecisionEngineSilkSmokeTests` as NivaraChat integration smoke evidence and state its boundary.
   - Define Laya inference release artifact layout: `release/vCurrent/laya-inference/` during active work, promote to `release/vX.Y.Z/laya-inference/` before release; include raw TRX/log/json/txt, command list, metadata, and pass/fail summary per canonical template and `RELEASING.md`/`release/README.md`.

4. **Cross-reference/gap updates.**
   - Update `docs/SILK-PARITY-EVIDENCE.md` gap summary row 182 to include #1597 and describe residual gaps after this doc pass (no captured device/driver bundle, checkpointed tests local-only/ignored in CI, no CLI end-to-end mode-gated parity smoke, trainer tests remain training-adjacent evidence).
   - Update `docs/SILK-PARITY.md` Laya inference row 40 and NivaraInference laya row 78 gaps/follow-up refs to include #1597 where appropriate.
   - Add a short inference-evidence note/cross-link in `docs/DECISION-MODELS.md` only if it improves clarity without duplicating the evidence table; otherwise keep DECISION-MODELS focused and link out.

5. **Docs coverage/citations check.**
   - No new docs files planned; no ADR additions planned. Expect no DocsCoveragePins count changes. Before PR, verify with `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` and revise pins only if actually required.

## Verification

- `git diff --check`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (after formatting if needed)
- Ask before running tests. Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- Confirm no DocsCoveragePins changes needed; if required, update pins with arithmetic rationale in the same change.
- Review branch as a whole and against this plan before deleting `docs/TODO.md` (G2).

## Planned commits

1. `docs: plan #1597 Laya inference evidence mapping` (this file)
2. `docs: classify Laya Silk smoke and standardize Laya inference evidence bundle (#1597)`
3. `docs: remove TODO.md — plan executed` (only after G2 clears)

## Blast radius

- **Docs only:** `docs/SILK-PARITY-EVIDENCE.md`, possibly `docs/SILK-PARITY.md`, possibly `docs/DECISION-MODELS.md`.
- **No code/test/runtime changes.** No package/version/release artifact changes.
- **Risk:** stale/inaccurate evidence claims or duplicated contradictory guidance. Mitigation: ground every statement in existing tests/docs/code; keep canonical template authoritative; use "Supported (best-effort / documented limits)" / "TBD" / "not a release claim" language where evidence is missing.

## GitHub issues log

- [ ] #1597 — Laya inference: classify LayaDecisionEngineSilkSmokeTests, unify checkpoint evidence, and standardize release bundles (this work)
- [ ] (add any newly discovered deferred work here immediately when found)
