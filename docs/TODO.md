# TODO: Issue #1607 — Silk causal LM parity gates and release evidence (SmolLM, Qwen2.5, post-1589)

## Problem
Issue [#1607](https://github.com/khurram-uworx/Nivara/issues/1607) (post-#1589) requires:
- SmolLM/Qwen2.5 causal LM rows in `docs/SILK-PARITY.md` / `docs/SILK-PARITY-EVIDENCE.md` to gain **automated mode-gated parity gates** (or explicitly justified human-run evidence where automation is not feasible, with rationale) for claimed `NivaraInference` modes.
- Parity/behavior gates (or documented evidence with device/config metadata) for **INT8 decode opt-in** (`NIVARA_QUANT_INT8`) and **flash-decode on/off/kv-chunk**.
- Explicit, evidence-backed boundaries for **precision/native/distill-F32/fp16-rejection** where claimed.
- **Standardized real-checkpoint release-evidence bundles** (not ad-hoc smoke) using the canonical template in `docs/SILK-PARITY-EVIDENCE.md`, staged under `release/vCurrent/<area>/` then promoted before release.
- Update `docs/SILK-PARITY.md` and `docs/SILK-PARITY-EVIDENCE.md` in the same PR; **do not** upgrade any row to `Supported (release claim)` without complete evidence.

Current state (from repo scan): SILK-PARITY-EVIDENCE already documents gaps (SmolLM/Qwen CLI inventory rows list human-run checklists + component GPU tests; gaps call out missing mode-gated CLI parity, missing INT8/flash-decode parity gates, no standardized bundles). Existing GPU tests cover synthetic prefill/cached/BF16 and some real-checkpoint smokes (e.g. `Qwen/SilkQwenToolsWeatherLoopTests`, LoRA/loader tests), but not the full matrix this issue targets.

## Blast radius (G1)
**Docs (primary):**
- `docs/SILK-PARITY.md` — update SmolLM/Qwen rows and/or CLI inventory notes to reflect new gates/evidence and any status clarifications (no release-claim upgrade unless evidence complete).
- `docs/SILK-PARITY-EVIDENCE.md` — expand evidence map tables (SmolLM/Qwen sections), CLI inventory gate columns, gap summary entries tied to #1607; add/adjust “canonical release-claim evidence bundle” usage notes if needed.
- Possibly `docs/SMOLLM.md`, `docs/QWEN.md`, `docs/SILK.md` if boundaries (fp16 rejection, INT8 env, flash-decode knobs, native/distill rules) need sharper wording to match gates/docs contract (small, targeted edits). Check coupling notes in AGENTS.md.

**Tests (likely):**
- `tests/Nivara.Tests/SmolLM/*` (e.g. `SilkSmolLMParityTests.cs`, `SilkSmolLMBf16ParityTests.cs`, `SmolLMNativeCheckpointTests.cs`) — add GPU-gated tests for INT8 decode opt-in behavior and flash-decode on/off/kv-chunk parity/behavior where feasible (synthetic + documented constraints). Follow existing `[Category("Gpu")]`, `Assert.Ignore` when OpenCL missing patterns.
- `tests/Nivara.Tests/Qwen/*` (e.g. `SilkQwenParityTests.cs`, `SilkQwenKvCacheTests.cs`, `SilkQwenBf16ParityTests.cs`) — add gates for INT8/flash-decode configs as appropriate.
- `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` — may need adjustments only if new CLI parsing/validation rules are introduced (avoid scope creep; prefer documenting human-run evidence if CLI end-to-end automation is impractical).
- Any new test fixtures/data assumptions must be documented (synthetic preferred for CI-excluded GPU gates; real checkpoints remain local/ignored).

**Code (only if required):**
- `src/Nivara.Extensions/Silk/*` or `samples/NivaraInference/*` only if tests reveal bugs or if we must add minimal hooks to make behavior testable/configurable in a clean way. Prefer not to change production behavior unless necessary; document decisions.

**Release evidence artifacts (staging):**
- Create/refresh files under `release/vCurrent/` (e.g. `release/vCurrent/smollm-inference.*`, `release/vCurrent/qwen-inference.*`) per `docs/SILK-PARITY-EVIDENCE.md` template and `RELEASING.md` guidance when running human-captured evidence. Do not claim release until promoted to `release/vX.Y.Z/`.

**Out of scope (explicit):**
- Upgrading SmolLM/Qwen rows to `Supported (release claim)` in this PR unless a complete, captured evidence bundle exists and is reviewed — issue states “Do not upgrade any row… without complete evidence.” Default to keeping `Supported (best-effort / documented limits)` and improving evidence/gates/docs.
- Implementing new Silk features beyond what’s needed to satisfy testable parity/behavior gates already implied by existing docs.

## Proposed approach (high level)
1. **Inventory + align**: re-read SILK-PARITY / SILK-PARITY-EVIDENCE gap text for SmolLM/Qwen and map each issue bullet to concrete test/doc actions. Use code-memory SQL/symbols to locate exact test classes and Silk session/runner entrypoints for INT8 env and flash-decode options.
2. **Docs first (plan already committed)**: after G1 human clearance, proceed with small doc clarifications if they unblock unambiguous gate wording (keep changes minimal).
3. **Add/extend GPU-gated tests (synthetic-first)** where practical:
   - INT8 decode opt-in (`NIVARA_QUANT_INT8`): verify behavior is explicit (enable path), no silent fallback surprises, and basic parity/behavior checks consistent with existing test style (GPU-gated, `Assert.Ignore` when no OpenCL / prerequisites missing). Document device/config metadata requirements in test comments and in docs.
   - Flash-decode `on/off` and `kv-chunk` variations: add or extend tests that cover the documented combinations relevant to SmolLM/Qwen synthetic paths (argmax/logits parity or bounded behavior per existing patterns). Avoid exploding matrix blindly; pick the combinations named in docs/issue.
4. **Standardize evidence instructions**: ensure SILK-PARITY-EVIDENCE lists exact commands/filters, metadata fields, and staging paths for SmolLM/Qwen per canonical template. Add “human-run checklist” refinements if automation is not feasible for some modes.
5. **Update SILK-PARITY.md**: reflect new automated gates/human-run evidence mappings and keep status honest (no release-claim upgrade).
6. **Verification**: run `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`; run targeted tests for changed areas (ask before long runs); run docs snippet gates if any fenced C# added/touched per ADR-005. Confirm `DocsCoveragePins` still consistent if doc file/reference/citation counts changed.
7. **Branch review (G2)** then offer push + PR + test plan execution per iterative-work instructions.

## Planned commits (to be refined during execution)
- `docs: plan issue #1607 Silk causal LM parity evidence in TODO.md` (this file) — done in first commit after branch.
- `docs: clarify SmolLM/Qwen Silk parity/evidence gates for #1607` (SILK-PARITY + SILK-PARITY-EVIDENCE updates; possibly small SMOLLM/QWEN/SILK notes)
- `test(smolm): add/extend GPU-gated parity/behavior coverage for INT8/flash-decode (#1607)` (only if tests added/changed)
- `test(qwen): add/extend GPU-gated parity/behavior coverage for INT8/flash-decode (#1607)` (only if tests added/changed)
- `docs: remove TODO.md — plan executed for #1607` (after G2 passes)

(Actual commits may be split/combined to keep one logical change per commit.)

## Verification steps (checklist)
- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- [ ] If any `docs/*.md` added/removed: update `DocsCoveragePins` and related docs gate tests as per AGENTS.md (confirm counts).
- [ ] If any fenced ```csharp added/changed in docs: follow ADR-005 and ensure snippet gate passes (`Nivara.Tests.Docs` snippet-related tests).
- [ ] Targeted tests (examples, adjust as work evolves):
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkSmolLMParityTests|FullyQualifiedName~SilkSmolLMBf16ParityTests|FullyQualifiedName~SmolLMNativeCheckpointTests"`
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkQwenParityTests|FullyQualifiedName~SilkQwenKvCacheTests|FullyQualifiedName~SilkQwenBf16ParityTests|FullyQualifiedName~QwenNativeCheckpointTests"`
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (if docs changed)
- [ ] Ask human before running long/full filtered suites beyond targeted sets.

## GitHub issues log
- [ ] #1607 — Silk causal LM parity gates and release evidence: SmolLM, Qwen2.5 (post-1589) (this work). 

## Notes / decisions to confirm with human (G1)
- “Automated mode-gated parity for NivaraInference SmolLM/Qwen modes…”: in practice, what counts as “mode-gated parity test”? Existing repo patterns often mean GPU-gated tests that validate the same numerical/behavioral contracts for the configurations those CLI modes exercise (synthetic), plus documented human-run CLI checklists for real checkpoints. I need to confirm scope is aligned with SILK-PARITY-EVIDENCE language (avoid over-promising CLI end-to-end automation if not feasible).
- INT8 (`NIVARA_QUANT_INT8`) and flash-decode knobs: need to identify exact testable seams in Silk sessions/runners (SmolLM/Qwen) and write minimal, non-flaky GPU-gated tests. 
- Any doc edits must preserve “no undocumented release claim” and not bump rows to `Supported (release claim)`.