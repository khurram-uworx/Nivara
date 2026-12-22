# Plan: #2008 — Capture EmbeddingGemma2 DeviceResident real-checkpoint parity/perf evidence

## GitHub issues log

- [ ] #2008 — capture post-#1858 EmbeddingGemma2 DeviceResident real-checkpoint parity/perf evidence and refresh staging manifest (this plan)
- [ ] #2006 — consume captured baseline/perf numbers for fused gather+scale probe follow-up (no code change here; post numbers as issue comment)

> Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a tracked issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number here. Do not rely on memory or wait until the end.

## Problem

#1858 / PR #2007 switched EmbeddingGemma2 Silk default to `DeviceResident` (full device-side: embedding lookup + embed scale + final L2 normalization on device; embedding table uploaded at init). `HostResident` remains explicit memory-saving hybrid. Synthetic GPU parity passed locally, but real-checkpoint/device evidence was not refreshed. `release/vCurrent/silk-parity-evidences/embeddinggemma2-inference.md` still records pre-#1858 hybrid-path numbers and explicitly says "fresh device-resident evidence capture is still required".

## Scope / non-goals

- In scope: run/collect evidence named by #2008, refresh the staging manifest with post-#1858 DeviceResident capture, record numbers for #2006 consumption.
- Out of scope: #2006 fused gather+scale kernel/probe implementation (separate issue). No runtime/kernel code changes unless evidence exposes a real defect (then diagnose first per skill).
- No release cut / no promotion to versioned `release/vX.Y.Z/`.

## Proposed changes

1. **Automated evidence (agent-runnable, targeted, sequential, logs persisted)**
   - Real-checkpoint CPU<->Silk parity (default DeviceResident):
     `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkEmbeddingGemma2RealCheckpointParityTests" --logger "trx;LogFileName=embeddinggemma2-realcheckpoint.trx" --results-directory TestResults > TestResults/embeddinggemma2-realcheckpoint.txt 2>&1`
   - Synthetic parity (both modes):
     `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkEmbeddingGemma2ParityTests" --logger "trx;LogFileName=embeddinggemma2-synthetic.trx" --results-directory TestResults > TestResults/embeddinggemma2-synthetic.txt 2>&1`
   - CLI smoke (checkpoint-gated):
     `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkCliParitySmokeTests.EmbeddingGemma2_RealCheckpoint_Silk_Default_Smoke|FullyQualifiedName~SilkCliParitySmokeTests.EmbeddingGemma2_RealCheckpoint_Silk_Benchmark_Smoke" --logger "trx;LogFileName=embeddinggemma2-cli-smoke.trx" --results-directory TestResults > TestResults/embeddinggemma2-cli-smoke.txt 2>&1`
   - Confirm real-checkpoint parity still passes with device-side L2 normalization (kernel uses float accumulation; CPU reference uses double accumulation) within existing tolerance — evidenced by test pass/failure and test's own tolerance.

2. **Human-run perf/end-to-end capture (benchmarks / perf numbers)**
   - Required by #2008:
     - `dotnet run --project samples/NivaraInference -c Release -- embeddinggemma2`
     - `dotnet run --project samples/NivaraInference -c Release -- embeddinggemma2 --silk`
     - `dotnet run --project samples/NivaraInference -c Release -- embeddinggemma2 benchmark`
     - `dotnet run --project samples/NivaraInference -c Release -- embeddinggemma2 --silk benchmark`
   - Run sequentially on the same machine; capture output under `release/vCurrent/` (staging). Record device/driver/OS/.NET/commit/init time/memory-pressure observations.
   - Per AGENTS.md these are human-run unless explicit approval is given to the agent. (G1 decision point.)

3. **Refresh staging manifest**
   - Update `release/vCurrent/silk-parity-evidences/embeddinggemma2-inference.md`:
     - keep status/boundary accurate (DeviceResident default, HostResident explicit opt-in)
     - add/replace canonical metadata with post-#1858 DeviceResident capture (date/device/OS/.NET/commit, checkpoint SHA256/revision, parity result, perf result, init/memory footprint)
     - keep pre-#1858 numbers as historical context if useful, clearly labeled
     - record limits (device/checkpoint-specific, not release claim)

4. **Docs / hygiene**
   - Review DocsCoveragePins if required (doc changed; no new docs/citations expected, but confirm).
   - Run `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before committing.
   - Manifest is under `release/` (excluded from widened doc-reference/citation scan per AGENTS.md).

## Blast radius

- Files touched (expected): `docs/TODO.md` (plan, deleted before conclude), `release/vCurrent/silk-parity-evidences/embeddinggemma2-inference.md` (staging evidence refresh). No generated TestResults logs committed.
- No runtime/source code changes expected. No public API changes. No package/build changes.
- Risk: low (evidence/docs only). Main risk is inaccurate evidence capture or over-claiming; mitigated by explicit claim boundary and "staging / not a release claim" status.
- Tests: existing GPU-gated tests named above; no new tests expected unless a defect is found.

## Verification steps

- [ ] Automated targeted tests run (3 commands above), logs captured.
- [ ] Human-run perf/end-to-end commands captured (or explicitly deferred/agent-approved with reason).
- [ ] Manifest refreshed with actual numbers/metadata; no over-claiming.
- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` passes.
- [ ] DocsCoveragePins reviewed (no change expected).
- [ ] Branch review (G2) clean; TODO removed only after both reviews clear.

## Planned commits

1. `docs: plan #2008 EmbeddingGemma2 DeviceResident evidence capture in TODO.md`
2. `docs: refresh EmbeddingGemma2 post-1858 DeviceResident parity evidence` (manifest + any small doc alignment needed; only after evidence collected)
3. `docs: remove TODO.md — plan executed` (only after G2 passes)

## G1 grounding notes (to complete after commit)

- Code-memory/code inspection: confirm default path is `DeviceResident` and L2 norm float accumulation vs CPU double accumulation (inspected: `SilkEmbeddingGemma2TextRunner.cs` L87-147, `SilkKernels.cs` l2_normalize L8055-8080). Confirm named tests exist.
- Microsoft-learn: not API-behavior-critical here (evidence capture/doc refresh), but confirm no relevant .NET/OpenCL claim depends on unstable assumptions.
- Decision/red flag to escalate: benchmark/perf commands are human-run per AGENTS.md unless explicit approval given; #2008 asks for perf numbers. Need human choice (run manually / approve agent-run / defer perf numbers).
