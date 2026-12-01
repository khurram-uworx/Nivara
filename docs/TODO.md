# Plan: #1591 Silk GPU text classifier parity boundary and evidence

## Problem

Issue [#1591](https://github.com/khurram-uworx/Nivara/issues/1591) (follow-up from #1569) reports that GPU text classifiers (`GpuTextConvClassifier`, `GpuTextLinearClassifier`, `GpuTokenClassifier`) have TBD/limited parity boundary documentation. Existing GPU tests cover functional behavior but do not establish a release-claim CPU↔Silk parity boundary or training-adjacent parity criteria.

Issue references `docs/SILK-PARITY-EVIDENCE.md` and `docs/SILK-PARITY.md` rows 45 and 57. The actual classifier rows are:

- `docs/SILK-PARITY.md:46` — inference row "GPU text classifiers (inference/predict paths where claimed)" (TBD).
- `docs/SILK-PARITY.md:58` — training-adjacent row "GPU text classifier training/prediction (if claimed)" (Supported best-effort / documented limits).
- `docs/SILK-PARITY-EVIDENCE.md:60` — inference evidence row (TBD, follow-up currently listed as #1590).
- `docs/SILK-PARITY-EVIDENCE.md:72` — training-adjacent evidence row (best-effort, follow-up #1590).

## Grounding / facts gathered

Code-memory MCP (sql_query, symbol lookup, relationships) and direct reads established:

- **GPU classifiers** (all `public sealed class : IDisposable`, `Nivara.Silk`, f32-only per #1274, device-resident training, host mirrors refreshed on `Train` return):
  - `src/Nivara.Extensions/Silk/GpuTextConvClassifier.cs:22` — conv (3 branches k=3/5/7, FC1/ReLU/FC2), `Train` returns `IReadOnlyList<SilkTrainEpoch>`, CPU-layout import/export, `Predict`, `ForwardBatch`/`Forward`, `ExportCpuLayout`.
  - `src/Nivara.Extensions/Silk/GpuTextLinearClassifier.cs:20` — linear (embedding mean-pool, FC1/ReLU/FC2), same contract shape.
  - `src/Nivara.Extensions/Silk/GpuTokenClassifier.cs:16` — token-level/per-token logits (no mean-pool), entity/NER use in NivaraChat. Same f32-only contract shape; no dedicated GPU parity test file.
- **CPU/reference models**:
  - `src/Nivara/AutoDiff/Nn/TextClassifierModel.cs:10` (`TextClassifierModel<T>`, core AutoDiff) — reference for linear.
  - `samples/Nivara.Samples/ConvTextClassifierModel.cs:6` — reference for conv.
  - `samples/Nivara.Samples/TokenClassifierModel.cs:6` — reference for token; has CPU AutoDiff test `tests/Nivara.Tests/AutoDiff/TokenClassifierModelTests.cs` but no GPU↔CPU parity test.
- **Internal seams**: `src/Nivara.Extensions/AI/GpuTrainingSeam.cs` defines `ITextClassifierGpuTrainer` and `ITextClassifierGpuPredictor` (internal, `IDisposable`, DeviceName/Description only). Code-memory relationships show no classifier implements them; they are deferred/compat-suppressed. Not part of the active public classifier parity claim.
- **Existing GPU tests** (`[Category("Gpu")]`, OpenCL-gated, `Assert.Ignore` when unavailable):
  - `tests/Nivara.Tests/Gpu/GpuTextConvClassifierTests.cs` — forward batch parity vs `ConvTextClassifierModel<float>` (`ForwardEps=2e-4`); gradients vs reverse AutoDiff (`GradEps=5e-4`, tolerance deliberate: different summation order); CPU-layout shape/export checks; training smoke (loss decreases on separable data, finite mirrors, probe classification); dispose guards.
  - `tests/Nivara.Tests/Gpu/GpuTextLinearClassifierTests.cs` — forward parity vs `TextClassifierModel<float>` (`2e-4`), argmax equality; grad parity (`5e-4`); CPU-layout round-trip exact; training smoke (loss halves); predict batch-invariance; dispose guards.
  - **Missing**: no `GpuTokenClassifierTests.cs` / no GPU↔CPU parity, grad parity, training smoke, or dispose guard test for `GpuTokenClassifier`.
- **Docs state**:
  - `docs/SILK.md:771-813` documents conv/linear forward/backward/Adam, parity tests/tolerances, f32-only decision (#1274); mentions `GpuTokenClassifier` as f32-only but does not give it parity/evidence treatment.
  - `docs/SILK-PARITY.md` rows 46/58 and `docs/SILK-PARITY-EVIDENCE.md` rows 60/72 are TBD/limited as above; evidence rows cite follow-up #1590.
  - `docs/AUTODIFF.md` documents conv/token classifier models and Silk training path.

## Blast radius

- **Docs only by default**: `docs/SILK-PARITY.md`, `docs/SILK-PARITY-EVIDENCE.md`, `docs/SILK.md` (and possibly `docs/AUTODIFF.md` only if claim boundary needs clarification). Doc citation/pin counts may move (`DocsCoveragePins`).
- **Tests (proposed, material gap)**: add `tests/Nivara.Tests/Gpu/GpuTokenClassifierTests.cs` modeled on linear/conv tests, `[Category("Gpu")]`, OpenCL-gated. No production code change expected.
- **No production API/behavior change planned**. Public API surface already exists in `PublicAPI.Unshipped.txt`; no new public members planned.
- **Downstream**: doc gates (`DocsCoverageTests`, doc snippet gate, ADR index unaffected). GPU tests excluded from CI/CD/RR by `[Category("Gpu")]`.
- **Risk**: low. Main risk is inaccurate parity claim or missing a real gap. Mitigation: keep status best-effort/documented limits unless release evidence bundle exists; record device/driver assumptions; track gaps.

## Proposed changes

1. **Define parity boundary (docs, explicit)**
   - Inference/predict parity (best-effort / documented limits, not release claim): for conv and linear, forward logits within stated tolerance vs CPU AutoDiff reference on identical weights; argmax equality where tested; batch-invariance/predict behavior as tested; CPU-layout import/export round-trip as tested. For token, same intended boundary but evidence gap until tests added/tracked.
   - Training-adjacent parity (best-effort / documented limits): `Train(...)` device forward/backward/Adam produces loss decrease on separable smoke data; gradients within stated tolerance vs reverse AutoDiff reference on identical weights/batch; host mirrors refreshed after `Train`; dispose guards. Not equivalent to non-LoRA trainer workflow release claims; no real-checkpoint/release-certified claim.
   - Explicit non-claims: f32 only (#1274); no bf16/fp16 partials; no release certification without device/driver/artifact evidence bundle; no blanket hardware/driver claim; internal `ITextClassifierGpuTrainer`/`ITextClassifierGpuPredictor` seams are deferred and not part of public classifier parity claim.
   - Device/driver assumptions: OpenCL-capable GPU, driver/runtime recorded for any release claim; tests `Assert.Ignore` when OpenCL/device unavailable; GPU tests `[Category("Gpu")]`, excluded from CI/CD/RR.

2. **Enumerate existing tests and gaps**
   - Existing: `GpuTextConvClassifierTests` (forward parity 2e-4, grad parity 5e-4, layout shape/export, training smoke, dispose), `GpuTextLinearClassifierTests` (forward parity 2e-4 + argmax, grad parity 5e-4, CPU-layout round-trip exact, training smoke, batch-invariance predict, dispose).
   - Gaps to track/address: `GpuTokenClassifier` has no GPU parity/smoke/dispose test file; no release-evidence bundle/device metadata; no end-to-end sample/CLI parity gate; no CPU↔Silk classifier parity boundary previously stated. Decide: add `GpuTokenClassifierTests` (preferred, material gap) or create tracking issue if blocked.

3. **Add `GpuTokenClassifierTests` (if feasible)**
   - New file `tests/Nivara.Tests/Gpu/GpuTokenClassifierTests.cs`, `[Category("Gpu")]`.
   - Mirror linear test structure where API matches: device-gated construction, seed both CPU `TokenClassifierModel<float>` and `GpuTokenClassifier` with same weights, forward parity (tolerance), grad parity vs reverse AutoDiff, CPU-layout round-trip/export, training smoke, predict/dispose guards as applicable.
   - Must `Assert.Ignore` when no OpenCL GPU. Do not run in CI/CD.
   - Confirm actual `GpuTokenClassifier`/`TokenClassifierModel` API before coding (G1/runtime probe discipline).

4. **Update docs**
   - `docs/SILK-PARITY.md`: update row 46/58 with explicit boundary, evidence pointers, status (best-effort / documented limits, not release claim), gaps/follow-up (#1591 and any new gaps). Keep honest — no release claim without evidence.
   - `docs/SILK-PARITY-EVIDENCE.md`: update rows 60/72 with test file/class/pattern, category, CI/CD/RR policy, hardware/driver assumptions, evidence/artifact, gaps/follow-up. Add `GpuTokenClassifierTests` if added. Update gap summary/follow-up table to reflect #1591 status.
   - `docs/SILK.md`: extend classifier section to include `GpuTokenClassifier` parity/evidence status (or explicitly state gap) and clarify training-adjacent boundary/non-claims. Keep f32-only #1274 rationale.
   - Check `docs/AUTODIFF.md` only if it overclaims classifier parity; otherwise leave alone.

5. **Docs coverage / citations**
   - If doc lines/files/citations move, revise `DocsCoveragePins` in the same change after reviewing branch diff. Run `DocsCoverageTests` and doc snippet gate before PR.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before committing/pushing).
- Targeted docs tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (ask before running; includes snippet gate and DocsCoveragePins).
- If `GpuTokenClassifierTests` added: build tests project; ask before running GPU tests. GPU test execution requires OpenCL hardware and is excluded from CI; local run only if available (`--filter "FullyQualifiedName~GpuTokenClassifierTests"` or `Category=Gpu` subset) — confirm with human.
- Review branch as a whole and against TODO before deleting TODO (G2).

## Planned commits

1. `docs: plan #1591 Silk GPU text classifier parity boundary in TODO.md` (this file)
2. `test: add GpuTokenClassifier GPU parity smoke tests` (if feasible after G1) — or track gap with issue
3. `docs: define Silk GPU text classifier parity boundary and evidence` (SILK-PARITY.md, SILK-PARITY-EVIDENCE.md, SILK.md, pins as needed)
4. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] #1591 — Silk GPU text classifier parity boundary and evidence (this task)
- [ ] Follow-up refs in docs currently mention #1590 for classifier gap rows; reconcile with #1591 during doc update.

## G1 grounding gate (pending)

Before implementation: ground the plan via microsoft-learn MCP and code-memory; confirm `GpuTokenClassifier` API/CPU reference behavior and any .NET/OpenCL/testing claims; identify any decision/red flag and escalate to human. Do not implement until G1 is cleared.
