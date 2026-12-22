# Plan: #2006 — Probe fused gather+scale kernel for EmbeddingGemma2 DeviceResident path

## GitHub issues log

- [ ] (none yet — record issues here immediately when discovered during execution)

## Problem

Issue #2006 (khurram-uworx/Nivara): `SilkEmbeddingGemma2TextRunner.ForwardPooledDevice` (`src/Nivara.Extensions/Silk/SilkEmbeddingGemma2TextRunner.cs:88-92`, DeviceResident branch) does embedding lookup + embed scale as two device passes:

1. `SilkLauncher.Gather(rt, d.EmbedTokensTable, d.InputIds, d.X, rows * hidden, hidden);` — reads embedding table, writes `X (rows*hidden)`.
2. `SilkLauncher.Scale(rt, d.X, d.X, scale, rows * hidden);` — reads/writes `X` in place (`scale = sqrt(hidden)`).

On shared-memory iGPU targets memory bandwidth is the bottleneck; this is an extra pass over `X` plus an extra kernel launch per forward. Proposal: probe a fused `gather_rows_scale` kernel (gather + multiply by scalar in one pass) for the EmbeddingGemma2 DeviceResident path. Keep existing primitives for other callers.

Baseline (issue comments, post-#1858/#2008, Intel(R) Graphics / Windows 10.0.26300 / .NET 11.0.101, `google/embeddinggemma-2` local snapshot, 3 iters x 4 SearchDocument sentences, separate processes):
- CPU 4206.6 ms/sentence; Silk DeviceResident 593.4 / 553.3 ms/sentence; HostResident 513.5 ms/sentence.
- DeviceResident Open ~3.0s slower and ~541 MB larger working-set/private delta vs HostResident (consistent with ~768 MB f32 embedding-table upload). Single-run, device/run-specific.
- Real-checkpoint parity PASS (cosine 1.000000, 4 sentences; scaled residual <= 1e-3). Synthetic parity PASS for DeviceResident and HostResident.

Shape of interest: vocab 262144, hidden 768, small seqLen (1..512). `X` is `rows*hidden` f32 (tiny: 4*768*4 = 12 KB); the embedding table is ~768 MB f32. The saved bandwidth over `X` is therefore tiny; plausible win is 1 fewer kernel launch / dispatch overhead.

## Blast radius

- **New (probe-only, no src product change for the measurement):** `tests/Nivara.GpuProbe/OpenCl/GatherScaleProbe.cs` (new), `tests/Nivara.GpuProbe/Program.cs` (wire `gather-scale` mode + help text) — probe project only.
- **If beneficial (product change):** `src/Nivara.Extensions/Silk/SilkKernels.cs` (add `GatherRowsScale` const + kernel source + `All` registration), `src/Nivara.Extensions/Silk/SilkLauncher.cs` (add `GatherScale` typed dispatch), `src/Nivara.Extensions/Silk/SilkEmbeddingGemma2TextRunner.cs` (swap the two calls in DeviceResident branch only, line ~90-91). No other callers change.
- **Tests affected:** existing `tests/Nivara.Tests/Gpu/SilkEmbeddingGemma2ParityTests.cs` must stay green (covers DeviceResident + HostResident parity vs CPU reference; GPU-gated). No new NUnit test required for a perf-only probe; parity tests are the correctness guard if product path changes.
- **Docs/ADR:** no public API, no ADR. `docs/SILK.md` / `docs/SILK-PARITY.md` do not claim gather/scale kernel details; no doc change expected. `DocsCoveragePins` unaffected (no docs/citation changes).

## Proposed changes

1. **Self-contained GpuProbe mode `gather-scale` (probe first, no src/ change).**
   - New `tests/Nivara.GpuProbe/OpenCl/GatherScaleProbe.cs` using `Silk.NET.OpenCL` (same pattern as `SilkLeg`): in-process OpenCL C compile, Intel/AMD GPU preferred, no CPU fallback.
   - Two kernel bodies modeled exactly on product semantics:
     - `gather_rows` (unfused): `row = idx/hidden; col = idx-row*hidden; y[idx] = table[(uint)ids[row]*hidden + col];`
     - `scale` (unfused, in-place): `y[idx] = x[idx] * s;`
     - `gather_rows_scale` (fused): `row = idx/hidden; col = idx-row*hidden; y[idx] = table[(uint)ids[row]*hidden + col] * s;`
   - Shape: `vocab=262144`, `hidden=768`, `s=sqrt(hidden)`. Sweep `seqLen/rows` over `{1,4,8,16,32,64,128,256,512}`. Deterministic ids/rng in-range. Allocate table (262144*768 f32, ~768 MB) once; ids + out buffers per shape as needed.
   - Correctness gate before timing: fused output == unfused output (bit-exact / 0 ULP) for a sample seqLen.
   - Timing: split build/alloc from steady state. 1 warmup + 25 synchronized dispatches per variant per seqLen, report median [min–max] (µs, kernel-only / dispatch-synchronized) for unfused (gather+scale, two enqueues) vs fused (one enqueue). Report ratio.
   - Wire mode in `Program.cs` switch + usage line. No README change required (probe README already documents mode pattern; keep change minimal).

2. **Run the probe (human-approved) and record measurement.**
   - Command: `dotnet run -c Release --project tests/Nivara.GpuProbe -- gather-scale`
   - Record result in this plan / PR notes. If no OpenCL GPU available, record that and keep probe for target machine.

3. **Decide based on measurement.**
   - If beneficial (clear, consistent win on target shape): add product fused kernel + launcher and use it in the DeviceResident path; keep existing `Gather`/`Scale` primitives. Run parity tests.
   - If not beneficial / within noise: record measurement and close #2006 with evidence (no product change). Keep the probe mode (reusable) or note decision.

4. **If beneficial (contingent): product fusion.**
   - `SilkKernels.cs`: add `public const string GatherRowsScale = "gather_rows_scale";` + add to `All` list; add kernel source `__kernel void gather_rows_scale(__global const float* table, __global const int* ids, __global float* y, const float s, const uint n, const uint hidden) { ... y[idx] = table[(uint)ids[row]*hidden + col] * s; }` (same indexing as `gather_rows`).
   - `SilkLauncher.cs`: add `GatherScale(SilkRuntime runtime, nint table, nint ids, nint y, float s, int n, int hidden)` dispatching `SilkKernels.GatherRowsScale` (sets table/ids/y/s/n/hidden, Linear dispatch).
   - `SilkEmbeddingGemma2TextRunner.cs`: replace the two DeviceResident lines with a single `SilkLauncher.GatherScale(rt, d.EmbedTokensTable, d.InputIds, d.X, scale, rows * hidden, hidden);`. Leave HostResident path and `ScaleInPlaceDevice`/layer-scalar `Scale` usage unchanged.
   - Verify parity tests (`SilkEmbeddingGemma2ParityTests`) still green.

## Verification

- `dotnet build tests/Nivara.GpuProbe/Nivara.GpuProbe.csproj -c Release` (probe compiles).
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before commits.
- Human-approved probe run: `dotnet run -c Release --project tests/Nivara.GpuProbe -- gather-scale` (records measurement; target iGPU).
- If product change made: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkEmbeddingGemma2ParityTests"` (GPU-gated; skips cleanly if no OpenCL GPU).
- If product change made: `dotnet build Nivara.slnx -c Release`.
- `DocsCoveragePins` review: no docs/citations changed, so no pin revision expected (confirm before G2).

## Planned commits

1. `docs: plan #2006 gather+scale fusion probe in TODO.md`
2. `test: add gather-scale GpuProbe mode for EmbeddingGemma2 shape` (probe only)
3. (contingent) `perf: fuse gather+scale in EmbeddingGemma2 DeviceResident path` (only if probe shows benefit) — or `docs: record #2006 gather+scale probe measurement` if not beneficial / probe-only outcome
4. `docs: remove TODO.md — plan executed` (after G2 clears)

## Reminder

As each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the GitHub issues log above. Don't rely on memory or wait until the end of the plan.
