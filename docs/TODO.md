# TODO: Issue #1590 — Silk CLI/sample parity gates, Gpu-folder policy cleanup, and release evidence template

> **Reminder (iterative-work):** As each task executes, if you find deferred work or a concern, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the GitHub issues log below. Don't rely on memory or wait until the end of the plan — compaction during execution can lose important items.

## Problem

Issue: [#1590](https://github.com/khurram-uworx/Nivara/issues/1590) (open, enhancement, medium) — follow-up from #1569.

Three gaps block clear Silk parity/release evidence claims:

1. **CLI/sample end-to-end Silk parity gates/evidence** — `NivaraInference`, `NivaraFineTuning`, `NivaraChat`, `NivaraClassifier`, `NivaraIncident` have inventory rows in `docs/SILK-PARITY.md` / `docs/SILK-PARITY-EVIDENCE.md`, but mode-level automated parity smoke/gates or explicit human-run evidence checklists are incomplete.
2. **Device-free Gpu-folder policy ambiguity** — `tests/Nivara.Tests/Gpu/SilkApiConsistencyTests.cs`, `SilkKernelsCatalogTests.cs`, `SilkLayaHeadKernelRegistrationTests.cs` appear device-free and CI-eligible but live under `Gpu/` without `[Category("Gpu")]`. Decide move/recategorize/document exception.
3. **Release artifact metadata template** — Silk GPU parity/release evidence needs a standard metadata checklist (device, driver, OpenCL, SDK, commit, command, artifacts). Coordinate with #1571.

Acceptance criteria (issue): each gap has an explicit decision and tracked implementation; CI/category guidance remains unambiguous after cleanup; release-evidence template is referenced by SILK-PARITY-EVIDENCE and/or #1571 checklist.

## Grounding / current state

- CI default filter: `.github/workflows/ci.yml` — `Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu`. CD excludes only Performance/Gpu; ReleaseReadiness workflow runs only ReleaseReadiness (`tests/README.md`).
- `tests/README.md:12` states Gpu tests under `tests/Nivara.Tests/Gpu/*` are device/OpenCL/Silk and not run in CI/CD. `docs/SILK-PARITY-EVIDENCE.md:22-26` already records the Gap 2 ambiguity and gap rows 128-130 map to #1590.
- `SILK-PARITY-EVIDENCE.md:28-65` already contains a release-evidence plan and a per-claim “Release-claim evidence bundle template” added by #1589; row 130 says coordination with #1590/#1571 remains.
- #1571 (open, milestone 1.5.5) owns the broader Silk release checklist and release-notes support statement. #1590 must not absorb #1571, but must make the metadata template canonical and referenced.
- `git grep -L 'Category("Gpu")' -- tests/Nivara.Tests/Gpu/*.cs` returns 7 files: 5 device-free test fixtures + 2 fixture/helper classes without `[Test]` (`SilkBertBf16Fixtures.cs`, `SilkLayaHeadBf16Fixtures.cs`, used by Gpu tests, no category needed).

## Decisions (G1 — require human confirmation before implementation)

### D1 — Gap 2 policy for device-free Gpu-folder tests

**Proposed (recommended): Option A — move device-free CI-safe test fixtures out of `Gpu/`.**

- Move these device-free `[TestFixture]` classes from `tests/Nivara.Tests/Gpu/` to `tests/Nivara.Tests/Silk/`: `SilkApiConsistencyTests`, `SilkKernelsCatalogTests`, `SilkLayaHeadKernelRegistrationTests`, `SilkGemvGeometryTests`, `SilkPartialTrainingPolicyTests`.
- Update namespaces `Nivara.Tests.Gpu` -> `Nivara.Tests.Silk`; keep test names/assertions unchanged. Confirm no external type dependencies.
- Keep `SilkBertBf16Fixtures.cs` and `SilkLayaHeadBf16Fixtures.cs` in `Gpu/` (no `[Test]` methods; support fixtures used by Gpu tests).
- Update policy docs: `tests/README.md` and `docs/SILK-PARITY-EVIDENCE.md` folder/category rule to state: `tests/Nivara.Tests/Gpu/` is for device/OpenCL-dependent tests and they must carry `[Category("Gpu")]`; device-free CI-safe Silk contract/policy tests live outside `Gpu/` (e.g. `tests/Nivara.Tests/Silk/`).

Alternatives considered:
- **B — document exception in place**: keeps files in `Gpu/` without `[Category("Gpu")]`; simpler move but preserves the ambiguity that folder name implies Gpu category. Would require explicit exception list in docs and risks future drift.
- **C — add `[Category("Gpu")]`**: rejected for device-free CI-safe tests; would unnecessarily remove them from CI.

**DECISION NEEDED:** Confirm Option A, and confirm the two extra device-free tests (`SilkGemvGeometryTests`, `SilkPartialTrainingPolicyTests`) are in scope (issue names 3; I found 5).

### D2 — Gap 1 evidence/gate strategy per sample

**Proposed:** Provide explicit mode-level evidence/checklist coverage for all five samples in `docs/SILK-PARITY-EVIDENCE.md`, and add automated smoke/gates only where stable/cheap and already close to existing test patterns. Do **not** add slow CLI process-launch benchmarks to CI.

Per sample:

| Sample | Existing automated coverage (representative) | Proposed #1590 implementation | Residual follow-up |
|---|---|---|---|
| NivaraInference | Model-level GPU parity tests (BERT/ModernBERT/Laya/SmolLM/Qwen/vision) exist; no CLI mode-matrix end-to-end smoke. | Add explicit mode-level human-run evidence checklist table in SILK-PARITY-EVIDENCE (commands, expected signal, device/model prereqs, artifact metadata). Reference existing GPU tests per model row. | Consider lightweight in-process mode-dispatch smoke only if sample exposes testable seam; otherwise track as follow-up issue if release claim needed. |
| NivaraFineTuning | DistilBERT/LoRA trainer GPU tests exist; loader contracts CI-eligible. | Add explicit mode-level checklist for train/eval/predict/ft-lora/ft-eval (`--silk`), including OpenCL/fail-loud/no-CPU-fallback expectations and artifact metadata. | CLI end-to-end GPU-gated smoke for real checkpoints remains human-run / follow-up. |
| NivaraChat | Qwen KV-cache/tool-loop GPU tests, TinyShakespeare parity/trainer, LoRA loader/decode fusion tests; `NivaraChat/LoraAdapterLoaderTests`. | Add explicit mode-level checklist for RAG/rag-agent/rag-multiview/rag-learn/smollm/qwen/tinyshakespeare/Laya Silk paths, with prerequisites and evidence fields. | End-to-end Silk RAG/agent parity smoke is heavy; keep as explicit human-run checklist unless small seam exists. |
| NivaraClassifier | Sample README/code; no dedicated Silk parity gate in NUnit map. | Add explicit human-run checklist for train/predict/benchmark/onnx-compare, linear/conv, `--silk/--auto-silk`, device/driver metadata. Add note that no NUnit Silk parity gate exists yet. | If desired, add small GPU-gated smoke test for classifier Silk path in follow-up (may require sample refactor/test seam). |
| NivaraIncident | Incident GPU tests exist (`Incident/*Silk*Parity/CostGate*`); evidence is partial, not full CLI parity claim. | Add explicit checklist mapping `analyze --silk` / benchmark modes to existing Silk parity/cost-gate tests and required human-run benchmark metadata. Clarify CLI parity claim boundary. | Full CLI end-to-end parity claim remains bounded by evidence. |

**DECISION NEEDED:** Confirm this mix is acceptable for #1590 (explicit checklists + documented existing gates + tracked residuals), rather than attempting broad new CLI process automation.

### D3 — Gap 3 template canonicalization / #1571 coordination

**Proposed:** Keep `docs/SILK-PARITY-EVIDENCE.md` “Release-claim evidence bundle template” as the canonical per-claim metadata schema. Make it explicitly canonical, add a stable anchor/reference, and add cross-links from `docs/plan/SILK-CPU-PARITY.md` and/or `RELEASING.md` (small note) so #1571 can reference it without duplicating fields. Update gap row 130 to reflect #1590 implementation. Do not create #1571's full release checklist/support statement unless needed for linkage; if a new file is created, it should be a thin pointer/checklist stub clearly owned/coordinated with #1571.

**DECISION NEEDED:** Preferred linkage target for #1571: (a) add reference in `docs/plan/SILK-CPU-PARITY.md` SILK-PARITY-09 notes + `RELEASING.md` benchmark/evidence section, or (b) create `docs/SILK-RELEASE-CHECKLIST.md` stub now (may overlap #1571 scope).

## Proposed changes

### 1. Gap 2 — Gpu-folder policy cleanup

- `git mv` 5 device-free test files `tests/Nivara.Tests/Gpu/` -> `tests/Nivara.Tests/Silk/`.
- Update namespaces/usings in moved files.
- Verify moved tests have no device/OpenCL dependency (already confirmed by inspection).
- Update `tests/README.md` Gpu/Performance/category guidance.
- Update `docs/SILK-PARITY-EVIDENCE.md` “Folder/category consistency rule” and gap summary row 129.

### 2. Gap 3 — canonical release evidence template

- Edit `docs/SILK-PARITY-EVIDENCE.md` to mark template canonical, tighten required fields if missing (device, driver, OpenCL, SDK, commit, command, artifacts already present; verify completeness).
- Add references/links: from `docs/plan/SILK-CPU-PARITY.md` (#1571/SILK-PARITY-09), and optionally `RELEASING.md` “Benchmark artefact policy”/Silk note.
- Update gap row 130 and references as needed.

### 3. Gap 1 — CLI/sample parity evidence checklists

- Expand `docs/SILK-PARITY-EVIDENCE.md` “CLI / sample inventory evidence map” with explicit per-sample mode-level checklist tables (commands, prereqs, expected signal, evidence type, artifact metadata pointer).
- For each sample, cite existing automated tests/gates and clearly label residual gaps/follow-ups.
- Update gap row 128 with explicit decision and tracked implementation; create follow-up GitHub issues only for residual gaps that need separate execution.

### 4. Docs/pin review

- Review `DocsCoveragePins`/doc gates if any `docs/*.md` added/removed or citation counts change. No new doc expected unless D3 creates a stub; prefer editing existing docs.
- Run `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before committing.
- Ask before running `dotnet test`.

## Blast radius

| Area | Files/symbols | Risk | Mitigation |
|---|---|---|---|
| Test file moves/namespaces | `tests/Nivara.Tests/Gpu/SilkApiConsistencyTests.cs`, `SilkKernelsCatalogTests.cs`, `SilkLayaHeadKernelRegistrationTests.cs`, `SilkGemvGeometryTests.cs`, `SilkPartialTrainingPolicyTests.cs` -> `tests/Nivara.Tests/Silk/` | Low-medium: namespace changes, stale references, CI filter behavior | `git mv`; update namespaces; grep for old type names/paths; run targeted tests (ask first) and default-filter check. |
| Test policy docs | `tests/README.md`, `docs/SILK-PARITY-EVIDENCE.md` | Low: doc drift / wording ambiguity | Keep rules aligned with AGENTS/CI workflows; run Docs ReleaseReadiness gate if docs change. |
| Silk parity docs | `docs/SILK-PARITY-EVIDENCE.md`, `docs/SILK-PARITY.md` (if needed), `docs/plan/SILK-CPU-PARITY.md`, maybe `RELEASING.md` | Medium: overclaiming or conflicting template/checklist | Only document evidence/checklists; keep release-claim status unchanged unless backed. Cross-link, don't duplicate. |
| CI | `.github/workflows/ci.yml` not expected to change | Low | Default filter already excludes `Category=Gpu`; moved device-free tests remain CI-eligible by design. |
| Docs coverage pins | `tests/Nivara.Tests/Docs/*`, `DocsCoveragePins` | Low unless file/citation counts change | Check for doc additions/removals/citation count changes; update pins only with arithmetic justification. |

## Verification steps (ask before running tests)

1. `git status --short --branch` clean after each commit.
2. `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.
3. Targeted moved-test run (human-approved): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Silk.SilkApiConsistencyTests|FullyQualifiedName~Nivara.Tests.Silk.SilkKernelsCatalogTests|FullyQualifiedName~Nivara.Tests.Silk.SilkLayaHeadKernelRegistrationTests|FullyQualifiedName~Nivara.Tests.Silk.SilkGemvGeometryTests|FullyQualifiedName~Nivara.Tests.Silk.SilkPartialTrainingPolicyTests"`.
4. If docs changed, targeted docs gate (human-approved): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
5. Before PR: review branch diff, revise `DocsCoveragePins` if required. After PR: run PR test plan / CI-equivalent targeted checks as approved, fix issues, update PR description and add concluding comment.

## Planned commit list

1. `docs: plan issue 1590 in TODO.md` (this file) — plan-first/G1.
2. `test/docs: clarify device-free Silk test policy and move Gpu-folder exceptions` (Gap 2, after D1 confirmed).
3. `docs: canonicalize Silk release evidence metadata template` (Gap 3, after D3 confirmed).
4. `docs: add CLI/sample Silk parity evidence checklists` (Gap 1, after D2 confirmed).
5. `docs: remove TODO.md — plan executed` (only after G2 passes).

## GitHub issues log

- [ ] #1590 — Silk CLI/sample parity gates, Gpu-folder policy cleanup, and release evidence template (this plan)
- [ ] #1571 — Silk release checklist and release-notes support statement (coordinate; do not duplicate)
- [ ] (add any new follow-up issues discovered during execution immediately)
