# Plan: #1837 Silk parity — vision end-to-end evidence and GPU text classifier claim-boundary hardening

Issue: https://github.com/khurram-uworx/Nivara/issues/1837
Branch: `iceman/1837` (off `iceman/1836`, PR targets `iceman/1836`)
Milestone: 1.5.8

## Problem

Source-of-truth review (2026-12-13) found two claimed-but-limited Silk areas lacking release-grade parity evidence / with ambiguous claim boundaries:

1. **GPU text classifiers** (`src/Nivara.Extensions/Silk/GpuTextConvClassifier.cs`, `GpuTextLinearClassifier.cs`, `GpuTokenClassifier.cs`)
   - Public Silk APIs exist with CPU AutoDiff reference counterparts.
   - Matrix/doc status is best-effort/F32-only; no bf16/fp16; no end-to-end sample/CLI parity gate; no release-evidence bundle; tests are GPU-gated and ignored when OpenCL unavailable.
2. **Vision models (MobileNetV2/ResNet18)**
   - Silk runners/sessions exist (`SilkMobileNetV2*`, `SilkResNet18*`) and NivaraInference exposes CPU+Silk modes.
   - Matrix/docs note kernel-level evidence but no end-to-end model Torch parity gate / consolidated release artifact.

Related closed: #1589, #1590, #1591. Do not upgrade status to "Supported (release claim)" without concrete tests/gates/artifacts.

## Acceptance criteria (from issue)

- [ ] GPU text classifiers: define explicit parity claim boundary (F32-only, no narrow/bf16/fp16 unless implemented), and either add release-evidence/gate package or keep claim explicitly best-effort with no release-claim ambiguity.
- [ ] GPU text classifiers: add/record end-to-end sample/CLI parity smoke or document why not applicable, with artifact metadata when run.
- [ ] Vision (MobileNetV2/ResNet18): add reproducible end-to-end model parity gate/evidence (or an explicitly bounded alternative) beyond kernel-level checks.
- [ ] Device/driver/runtime metadata and artifact locations are standardized for captured evidence.
- [ ] `docs/SILK-PARITY.md` is updated in the same PR (rows/status/gaps/evidence links).
- [ ] `docs/SILK-PARITY-EVIDENCE.md` is updated in the same PR (test/gate mapping).
- [ ] Release evidence is staged under `release/vCurrent/` until release cut.

## Grounded current state (code-memory + docs)

- Classifiers: `GpuTextConvClassifier` (`src/Nivara.Extensions/Silk/GpuTextConvClassifier.cs`), `GpuTextLinearClassifier` (`src/Nivara.Extensions/Silk/GpuTextLinearClassifier.cs`), `GpuTokenClassifier` (`src/Nivara.Extensions/Silk/GpuTokenClassifier.cs`) — F32 only, no bf16/fp16/narrow storage. CPU refs: `TextClassifierModel<T>` (`src/Nivara/AutoDiff/Nn/TextClassifierModel.cs`), `ConvTextClassifierModel<T>` (`samples/Nivara.Samples/ConvTextClassifierModel.cs`), `TokenClassifierModel<T>` (`samples/Nivara.Samples/TokenClassifierModel.cs`). Deferred internal seams: `ITextClassifierGpuTrainer`/`ITextClassifierGpuPredictor` (`src/Nivara.Extensions/AI/GpuTrainingSeam.cs`, not implemented). NivaraClassifier sample wires `--silk` for linear/conv only (`samples/NivaraClassifier/Program.cs`); no token-classifier CLI.
- Classifier tests (GPU-gated, `[Category("Gpu")]`, ignore when OpenCL unavailable): `tests/Nivara.Tests/Gpu/GpuTextConvClassifierTests.cs`, `GpuTextLinearClassifierTests.cs`, `GpuTokenClassifierTests.cs`.
- Vision: `SilkMobileNetV2GpuRunner`/`SilkMobileNetV2Session`, `SilkResNet18GpuRunner`/`SilkResNet18Session` under `src/Nivara.Extensions/Silk/`; NivaraInference exposes CPU+Silk modes (`mobilenet_v2`, `resnet18` default/benchmark/compare/compare_diag/image) via `samples/NivaraInference/Program.cs` + `SupportMatrix.cs` + `InferenceCompare.VisionCompare/Diag`.
- Vision tests: `tests/Nivara.Tests/Gpu/SilkVisionTorchParityTests.cs` (shared kernel-level Torch parity, 15 tests, not end-to-end model gate); `tests/Nivara.Tests/Silk/SilkApiConsistencyTests.cs` (device-free contract). No end-to-end MobileNetV2/ResNet18 Silk-vs-Torch/model-level NUnit gate.
- Existing docs already mark both areas `Supported (best-effort / documented limits)` (not release claim) with gaps recorded (#1591/#1590/#1589/#1567/#1569 etc.). Evidence template and `release/vCurrent/` staging convention exist in `docs/SILK-PARITY-EVIDENCE.md`.

## Proposed changes (minimal, evidence-first)

### A. GPU text classifiers — harden boundary + record smoke/applicability
1. **Docs boundary hardening (`docs/SILK-PARITY.md`, row 47 + row 59; CLI/sample inventory NivaraClassifier rows):**
   - Make boundary explicit/unambiguous: F32-only; no bf16/fp16/native/narrow storage/loaders; no release-certified claim; component GPU-gated tests only; no end-to-end CPU↔Silk *parity* release gate.
   - State end-to-end sample/CLI parity smoke applicability: NivaraClassifier is a demo/sample (no real checkpoint/model-id parity contract, no CPU-vs-Silk numeric parity oracle in CLI). Silk sample smoke is human-run/demo-only but **not a parity gate**; component GPU tests are the parity evidence. Record human-run smoke command + required metadata; if run, record artifact. Keep status best-effort.
   - Add/update gap/follow-up references to include #1837.
2. **Evidence map (`docs/SILK-PARITY-EVIDENCE.md`):** update rows 123/136 and NivaraClassifier section (194-199) to include explicit "why no end-to-end CLI parity gate / why not applicable as release claim" rationale, human-run smoke command, required metadata fields, and artifact location. Add #1837 to references/gap summary.
3. **Release evidence staging:** add `release/vCurrent/gpu-text-classifiers.md` manifest (canonical metadata template fields) recording: claim boundary (F32-only/best-effort, no release claim), component test evidence (3 GPU-gated tests), NivaraClassifier human-run smoke command, and explicit "no device/driver artifact captured in this PR; no OpenCL run performed here" / fields to fill when captured. No fake numbers.

### B. Vision (MobileNetV2/ResNet18) — end-to-end model parity gate/evidence (bounded)
1. **Add GPU-gated real-checkpoint end-to-end model parity tests** (patterned after `SilkBertRealCheckpointParityTests` / `SilkModernBertRealCheckpointParityTests`):
   - New test: `tests/Nivara.Tests/Gpu/SilkVisionRealCheckpointParityTests.cs` (`[Category("Gpu")]`, `[TestFixture]`).
   - For each model (mobilenet_v2, resnet18): load real checkpoint from local `samples/data/<model>/` (confirm path/loader shape during G1). Run CPU reference path and Silk session path on same deterministic input/preprocessing, compare top-1 argmax and bounded logit tolerance.
   - `Assert.Ignore` when OpenCL unavailable or required checkpoint files missing. No CI claim.
   - This is a local-checkpoint, device-specific gate (not universal certification) — document that boundary.
2. **Docs (`docs/SILK-PARITY.md` rows 45/46; CLI/sample rows 166; gap summary #236):** record the new gate, keep status best-effort, state residual gaps (no consolidated device/driver release-evidence bundle captured in CI; local checkpoint required; no full benchmark/image matrix automation; narrow/bf16/fp16 claim boundaries remain as documented). Add #1837.
3. **Evidence map (`docs/SILK-PARITY-EVIDENCE.md` rows 121/122, CLI row 166, gap summary):** add test file/class/command/filter, prerequisites, claim boundary, and artifact path. Note "end-to-end model gate exists (local checkpoint, GPU-gated) but no captured device/driver artifact bundle in this PR".
4. **Release evidence staging:** add `release/vCurrent/vision-inference.md` manifest with canonical template fields, commands, and explicit "not captured in this PR / run locally on OpenCL device with checkpoints" placeholders.

### C. Cross-cutting
- Standardize device/driver/runtime metadata + artifact locations in both manifests using the canonical template from `docs/SILK-PARITY-EVIDENCE.md`.
- Update `docs/SILK-PARITY.md` and `docs/SILK-PARITY-EVIDENCE.md` references/gap rows to include #1837.
- Keep all statuses best-effort / no release claim.

## Decisions / red flags to escalate (G1)

- **Vision end-to-end gate shape:** real-checkpoint GPU-gated NUnit test (ignores when missing) vs human-run only. Plan prefers automated GPU-gated test patterned after existing BERT/ModernBERT real-checkpoint tests, because issue asks for "reproducible end-to-end model parity gate/evidence". Need to confirm checkpoint file layout + CPU/Silk comparison surface (InferenceCompare / runner APIs) during grounding.
- **Classifier "end-to-end sample/CLI parity smoke":** NivaraClassifier has no CPU-vs-Silk numeric parity oracle and no checkpoint contract. Treating it as a *parity* gate would be misleading. Plan proposes: document "not applicable as parity gate; sample smoke is human-run/demo-only" + provide command/metadata template + stage manifest. If you want an actual automated smoke command captured, I need an OpenCL-capable run environment (not assumed).
- **No device run in this session expected:** manifests will be staged with honest "not captured" metadata unless a local OpenCL device + checkpoints are available and you ask me to run.

## Blast radius

- Docs only (primary): `docs/SILK-PARITY.md`, `docs/SILK-PARITY-EVIDENCE.md`.
- Release staging artifacts (new, mutable): `release/vCurrent/gpu-text-classifiers.md`, `release/vCurrent/vision-inference.md`.
- Tests (new, GPU-gated only): `tests/Nivara.Tests/Gpu/SilkVisionRealCheckpointParityTests.cs` (only if grounding confirms feasible comparison surface).
- No production code changes expected. No public API changes. No package version changes.
- Existing tests unaffected except new GPU test excluded by default CI filter (`Category=Gpu`).
- DocsCoveragePins: no new `docs/*.md` file; citation count may change only if we add/remove `File.cs:NN` citations — must review before PR.

## Verification steps (ask before running tests)

1. `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (after changes).
2. Targeted docs gate (required when docs change): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
3. If vision GPU-gated test added: `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release` (compile check; test itself may require OpenCL+checkpoints, so only run if environment supports and human confirms).
4. Review DocsCoveragePins vs actual citation/doc counts.
5. `git diff --stat` / review branch as a whole + against this plan (G2).

## Planned commits

1. `docs: plan #1837 Silk parity evidence/boundary hardening in TODO.md`
2. `docs: harden GPU text classifier parity claim boundary and evidence map (#1837)` (docs + release/vCurrent manifest)
3. `test: add vision real-checkpoint Silk parity gate (#1837)` (only if feasible after grounding) + docs/evidence/manifest updates
4. `docs: revise docs coverage pins for #1837 citations` (only if needed)
5. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] #1837 — this task (vision end-to-end evidence + GPU text classifier claim-boundary hardening)
- (add discovered follow-ups here immediately when found)

## G1 grounding notes (to be completed before implementation)

- microsoft-learn grounding: confirm no BCL/.NET API assumptions beyond existing patterns; this work is docs/tests/evidence only.
- code-memory grounding: confirm vision checkpoint layout, `InferenceCompare.VisionCompare`/`VisionCompareDiag` signatures, `MobileNetV2`/`ResNet18` CPU load surfaces, Silk session Open/Forward shapes, and existing real-checkpoint parity test patterns.
- Blast radius confirmed above (docs + release manifests + 1 new GPU-gated test file max).
