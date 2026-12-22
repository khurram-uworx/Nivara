# Plan: #2008 follow-up — fill remaining EmbeddingGemma2 evidence gaps

## GitHub issues log

- [ ] #2008 — remaining evidence gaps: dedicated DeviceResident init/memory-footprint measurement + optional DeviceResident-vs-HostResident perf comparison (this plan)

> Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a tracked issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number here. Do not rely on memory or wait until the end.

## Problem

PR #2013 captured automated parity/smoke and end-to-end/benchmark numbers for post-#1858 DeviceResident EmbeddingGemma2, but two #2008 gaps remain:
- "Measure/report device-resident init/memory footprint on the target shared-memory iGPU..." was only partially reported (expected ~768 MB table size; no OOM observed). Init time and memory pressure were not measured precisely.
- "Optionally compare DeviceResident vs HostResident perf on the same machine..." not done.

## Proposed changes

1. **One-off temp harness (not committed)** under opencode temp dir to measure both residencies using existing public API (`SilkEmbeddingGemma2Session.Open(modelDir, maxSeqLen, revision, EmbeddingGemma2EmbeddingTableResidency.*)`).
   - Measure: `Open` wall-clock for DeviceResident and HostResident (sequential, separate process runs or separate measurements).
   - Measure: process working set / GC total memory before/after Open and after one warm forward (best-effort, shared-memory iGPU caveat).
   - Run same benchmark profile as NivaraInference (3 iters x 4 SearchDocument sentences, max_seq_len 512) for both residencies on same machine, sequentially.
   - Harness is throwaway; delete after capturing numbers.

2. **Refresh staging manifest** (`release/vCurrent/silk-parity-evidences/embeddinggemma2-inference.md`) with measured init/memory/HostResident comparison numbers; keep claims bounded.

3. **Update PR #2013** body/comment with new numbers (and note the remaining-gap closure).

4. **Post numbers to #2006** as follow-up comment only if materially useful (the DeviceResident-vs-HostResident split is relevant context).

## Blast radius

- Files expected: `docs/TODO.md` (deleted after G2), `release/vCurrent/silk-parity-evidences/embeddinggemma2-inference.md` (manifest update).
- Temp harness only in opencode temp dir; not committed.
- No runtime/source/public API changes.
- Risk: low. Measurement noise possible; report as device/run-specific.

## Verification steps

- [ ] Harness runs and produces numbers (human-approved run; benchmark-like measurement, sequential).
- [ ] Manifest updated with actual measured values.
- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` passes.
- [ ] PR #2013 updated with numbers.

## Planned commits

1. `docs: plan #2008 remaining evidence gaps in TODO.md`
2. `docs: record EmbeddingGemma2 init and residency perf comparison evidence`
3. `docs: remove TODO.md — plan executed` (after G2)

## G1 grounding notes

- Code-memory: confirmed `SilkEmbeddingGemma2Session.Open` overload accepts `EmbeddingGemma2EmbeddingTableResidency` (`src/Nivara.Extensions/Silk/SilkEmbeddingGemma2Session.cs`); default is DeviceResident. `EmbeddingGemma2Embedder.CreateSilk/CreateGenerator` also accepts residency.
- No existing probe mode for this measurement (`Nivara.SimdProbe`/`Nivara.PerformanceTests` have no EmbeddingGemma2 session init/residency mode). One-off temp harness is justified.
- Benchmark/perf measurement requires explicit human approval per AGENTS.md (same as previous step). User already gave "run benchmarks" approval for previous capture; I will confirm before running this comparison.
- No .NET/Tensor API behavior changes; microsoft-learn grounding not API-critical.
