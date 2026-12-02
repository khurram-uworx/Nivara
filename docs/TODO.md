# TODO: ModernBERT inference CPU↔Silk reference parity gate and release evidence (#1595)

## Problem

Issue [#1595](https://github.com/khurram-uworx/Nivara/issues/1595) (follow-up from #1588 / #1569) identifies ModernBERT inference evidence gaps in `docs/SILK-PARITY-EVIDENCE.md` / `docs/SILK-PARITY.md`:

- `Gpu/SilkModernBertNarrowParityTests` compares **Silk BF16/FP16 vs Silk F32** on tiny synthetic weights (argmax + bounded scaled diff) — it is **not** a CPU↔Silk reference oracle parity gate.
- `Gpu/SilkModernBertHeadTrainerTests` is **head-training parity** (separate) and must not be conflated with encoder inference release claims.
- No mapped evidence for NivaraInference ModernBERT modes (`default` / `benchmark` / `train-head`) as automated GPU-gated checks or documented human-run evidence.
- No real-checkpoint inference parity evidence bundle with standardized metadata (GPU/driver/OpenCL, commands, artifacts).

The ModernBERT inference matrix row is `TBD` in `docs/SILK-PARITY.md` and must not be promoted to a release claim without evidence.

## Planned work

### 1) Decide and implement CPU↔Silk reference parity gate (if required)

**Decision (G1, needs human clearance):** Add an automated GPU-gated **real-checkpoint CPU↔Silk reference parity** test for ModernBERT encoder inference, following the #1598 BERT-family pattern. Rationale: SILK-PARITY marks ModernBERT parity required (1.6 target); #1598 established the real-checkpoint CPU↔Silk gate pattern; `samples/data/modernbert` exists locally; `ModernBert.CompareGpu` already provides an in-process CPU-vs-Silk compare path but not an NUnit gate.

**Proposed test:** `tests/Nivara.Tests/Gpu/SilkModernBertRealCheckpointParityTests.cs`

- `[TestFixture] [Category("Gpu")]`
- `Assert.Ignore` when no OpenCL or required checkpoint files missing under `samples/data/modernbert` (`config.json`, `model.safetensors`).
- CPU reference: `ModernBertEncoder<float, float>.LoadWeights(...)` / `ModernBertEncoder<float>.LoadWeights(...)` (confirm exact signature) on real checkpoint tensors via `SafeTensorsLoader`.
- Silk: `SilkModernBertSession.Open(config, tensors)` (F32 baseline) or `GpuSeamFactories.ModernBert` seam; compare `Forward(ids, validLength)` hidden output.
- Input: deterministic fixed token ids (no tokenizer dependency) with valid length < seq length, or reuse compare fixture shape; keep it small and stable. Compare full hidden (or valid+padding reported separately) with scaled residual bound `max(|cpu-silk|/(1+|cpu|)) <= 1e-3` (aligned with `GateRelTol` in `samples/NivaraInference/ModernBert.cs` and #1598). Also assert no non-finite values.
- **Not a blanket release claim** — device/driver/checkpoint-specific; tolerances are summation-order bounds.

**Alternative considered:** synthetic CPU↔Silk parity like SmolLM/Qwen synthetic tests. Rejected as primary gate because issue explicitly asks for real-checkpoint inference parity evidence; synthetic Silk-narrow-vs-Silk-F32 already exists.

### 2) Map NivaraInference ModernBERT modes to evidence

Modes (`samples/NivaraInference/Program.cs`): `default`, `benchmark`, `train-head` (Silk supported). `compare`/`compare_diag` are diagnostic paths.

| Mode | Proposed mapping | Gate type |
|---|---|---|
| `default` | Real-checkpoint CPU↔Silk parity test covers encoder forward contract; CLI smoke documented as human-run checklist | Automated GPU-gated component + human-run checklist |
| `benchmark` | Human-run checklist only (benchmarks human-run per AGENTS/release policy) | Human-run checklist |
| `train-head` | `SilkModernBertHeadTrainerTests` already covers head-training parity/smoke; document as training-adjacent, not encoder inference release claim | Automated GPU-gated training-adjacent + human-run checklist |

Document explicit non-claims: no CLI end-to-end mode-gated parity smoke; train-head evidence is not encoder inference parity; BF16/FP16/native real-checkpoint parity not evidence-bundled.

### 3) Record real-checkpoint inference parity evidence bundle

Add `release/vCurrent/modernbert-inference/README.md` with canonical template metadata (date, commit SHA, branch, OS, .NET SDK, GPU/driver/OpenCL, checkpoint provenance, config, commands, artifacts, pass/fail, limits). Include TRX/log from local run if executed. Staging only — not a release claim. Promote to `release/vX.Y.Z/modernbert-inference/` before release claim.

### 4) Update docs and parity matrix

- `docs/SILK-PARITY-EVIDENCE.md`: update ModernBERT inference row (currently line ~72) and CLI row (~112); add gap-summary entry; add #1595 ref. Map new test, tolerances, hardware/checkpoint assumptions, CI policy, evidence artifact path, and residual gaps.
- `docs/SILK-PARITY.md`: update ModernBERT inference matrix row (line ~39) and NivaraInference modernbert CLI row (line ~77) with evidence refs / #1595 follow-up as appropriate; keep status honest (TBD / best-effort until release bundle complete).
- `docs/MODERNBERT.md`: only if needed for accuracy/cross-link; avoid overclaim.

### 5) Docs coverage / pins review

- Run Docs coverage tests before PR. If widened-scope document reference count moves, update `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` with reasoned arithmetic (same pattern as #1598/+1).
- Do not bump pins without a reason.

## Blast radius

| Area | Files/symbols | Risk | Notes |
|---|---|---|---|
| New GPU test | `tests/Nivara.Tests/Gpu/SilkModernBertRealCheckpointParityTests.cs` | Low | `[Category("Gpu")]`, ignored when prereqs missing; no CI impact |
| Parity docs | `docs/SILK-PARITY-EVIDENCE.md`, `docs/SILK-PARITY.md` | Low/Medium | Evidence wording must stay honest; doc gates sensitive to refs/pins |
| Release staging | `release/vCurrent/modernbert-inference/*` | Low | Staging only; not release claim |
| Docs pins | `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` | Low | Only if reference count changes; must include arithmetic reason |
| Possible sample compare path | none planned | None | Reuse existing CompareGpu/encoder APIs; no sample behavior change intended |

## Grounding / G1 notes

- **Microsoft Learn grounding:** Not directly required for .NET tensor API changes (no new tensor API usage planned beyond existing patterns). If implementation touches `TensorPrimitives`, `Half/BFloat16`, or other unstable APIs, verify via microsoft-learn MCP + compile probe before use.
- **Code-memory navigation:** Used to locate `ModernBertEncoder`, `SilkModernBertSession`, `SilkModernBertGpuRunner`, `ModernBert.CompareGpu`, and existing parity tests.
- **Existing patterns:** `SilkBertRealCheckpointParityTests` (#1598), `SilkLayaNativeParityTests`, `SilkModernBertNarrowParityTests`, `ModernBert.CompareGpu` (`GateRelTol=1e-3`).
- **Runtime/probe check:** Confirm `ModernBertEncoder<float>.LoadWeights` / `ModernBertConfig.FromJson` / `SafeTensorsLoader.Read` signatures by compile; confirm `SilkModernBertSession.Open(...).Forward` return shape before coding test.

## Decisions / red flags (G1 - human clearance required)

1. **CPU↔Silk reference parity gate required?** I recommend **yes**: add automated GPU-gated real-checkpoint CPU↔Silk parity test. Issue asks to decide; this is the main decision. Please confirm.
2. **Tolerance/scope for real-checkpoint gate:** propose `max(|cpu-silk|/(1+|cpu|)) <= 1e-3` over full hidden output (and non-finite check), aligned with ModernBert `GateRelTol` and #1598. Device/driver-sensitive; not a universal certification. Confirm acceptable.
3. **Checkpoint/input strategy:** use deterministic fixed token ids against `samples/data/modernbert/model.safetensors` + `config.json`; no tokenizer dependency in test. Confirm acceptable (vs. compare_meta/input_ids fixture reuse).
4. **Evidence bundle:** I can stage `release/vCurrent/modernbert-inference/README.md`; real TRX/log requires running GPU-gated test (needs explicit test-run confirmation). If no local OpenCL+checkpoint run is possible in this session, README will be staged as checklist/template with honest "not captured" fields — I will not fabricate metadata.

## Verification

- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- [ ] `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release`
- [ ] Ask before running tests. Then:
  - [ ] `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkModernBertRealCheckpointParityTests"` (GPU-gated; may ignore if no OpenCL/checkpoint)
  - [ ] `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
  - [ ] Default filtered suite before push/PR if requested/appropriate: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu"`
- [ ] Review DocsCoveragePins after doc changes.
- [ ] G2: review branch as a whole + review against this TODO before deleting TODO.

## Planned commits

1. `docs: plan #1595 ModernBERT CPU↔Silk parity evidence` (this file)
2. `test(gpu): add ModernBERT real-checkpoint CPU↔Silk parity gate` (new NUnit test)
3. `docs: map ModernBERT inference CPU↔Silk parity evidence and mode checklist (#1595)` (SILK-PARITY docs, release staging, pins if needed)
4. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] None yet. Create issues immediately if deferred work/red flags are discovered during execution.
