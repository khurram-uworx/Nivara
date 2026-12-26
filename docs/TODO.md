# NivaraIncident CLBlast showcase and BLAS seam stress

Make NivaraIncident the first sample that actually submits CLBlast work, make host-span BLAS dispatch observable, and correct the Incident README so it no longer cites numbers the artefacts do not contain. The comparison table is a side effect of that stress, not the goal. ADRs are design-time choices: if a field result contradicts one, stop and ask before following it or replacing it.

## GitHub issues log

- (none yet)

As each task executes, if deferred work or a concern appears outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not hold it in memory.

## Problem

- `UseClBlast` opens a device session and nothing in a sample submits a GEMM on it. The only GEMM in NivaraIncident is `streamix` online learning: `Linear<float>(1, 1)` over batches of 128. That shape does not assess a BLAS seam. OpenBLAS can see it only because `GradKernels.MatMul` lands in `TensorsHelper.MultiplyCore`. CLBlast cannot see it at all.
- ADR-013 forbids a hidden upload/download adapter behind `IGemmProvider`. The planned response is an explicit device Linear step, not a fake provider. If implementing that step shows the seam is unusable, stop and ask rather than silently adding the adapter.
- A caller cannot prove the host provider ran. Equal times are ambiguous.
- The Incident README is stale: `.NET 10` in Requirements, `QueryFrame.Filter` (the method is `Where`), a broken CLI table, timing cells that do not match `release/v1.5.8/nivaraincident.txt` or the 1M pair, a missing Prev artefact, and gap rows (#307, ternary, memory budget) that describe history.

## Non-goals

- Do not implement CLBlast as `IGemmProvider`. Do not hide an upload inside `MultiplyCore`.
- Do not rewrite Filter, Sort, RollingMean, Rank, or hash-group as GEMM. Those analyses are a CPU-versus-Silk question.
- Do not add device Adam.
- Do not add `--clblast` to any sample other than NivaraIncident.
- Do not run the incident or Polars benchmarks. New timing cells stay `not measured`.
- Do not copy `docs/BLAS.md` shape timings into the Incident README as if they were this sample.
- Do not restore a Requirements section. Runtime requirements live in the repo README.

## Proposed changes

### 1. Host dispatch record

Add a public snapshot the sample can read after a pass.

- New public type `Nivara.BlasDispatchStats` (or `Nivara.Diagnostics` if that is the existing home — check before adding a root-namespace type) with `GemmCalls`, `GemvCalls`, and last `(M, N, K)`.
- Increment it inside `TensorsHelper.MultiplyCore` only on the branch that actually calls `GemmProviders.Current` / `GemvProviders.Current`, and inside the provider methods if a call can bypass `MultiplyCore` via `OpenBlasHostBlas.Gemm`. Both paths must count, or the sample will lie.
- `NivaraBlas.UseManaged` and a new `ResetDispatchStats()` clear the counters so `--compare` passes do not leak.
- A unit test registers a fake provider, runs one float GEMM with `aRows > 1`, and asserts the count. No OpenBLAS DLL.

### 2. Explicit device Linear step

Add `ClBlastLinearStep` (name flexible) next to `ClBlastDeviceBlas` in Extensions. Float only.

- Weights and the weight-gradient buffer stay on the device for the run.
- Each mini-batch is an explicit `CopyToDevice`.
- One forward GEMM and the two backward GEMMs use the same layouts as `Linear<float>`: forward is `MatMulTransposedB` (`[batch, in] · [out, in]^T`), input grad is `grad · weight`, weight grad is `grad^T · input`.
- Gradients are downloaded only for the host `Adam` step, then weights are uploaded again. The copy is at the step boundary and the type's docs say so.
- Submit count and last `DeviceBlasStatus` are readable. A non-success status fails the run.
- This is not "preferably CLBlast" in `docs/BLAS.md`. Operands do not stay on device across the optimizer.

If the raw `Gemm` leading-dimension rules make this helper easy to get wrong, tighten the helper, not `IGemmProvider`. If the helper cannot be written without a hidden host round-trip inside `MultiplyCore`, stop and ask.

### 3. Sample knob

`--clblast` exists only in NivaraIncident.

- Valid on `streamix` and on `analyze --benchmark --compare`.
- Rejected on `generate`, `replay`, `bench-stream`, `bench-kernels`, and on `analyze` without `--compare`.
- Rejected together with `--openblas` on a single pass.
- `--threads` and `--openblas-threads` stay OpenBLAS-only.
- Fail loud when `UseClBlast` returns null. Print `LastDiagnostic`. No CPU fallback labeled as CLBlast.
- `--compare` runs four sequential passes: managed, OpenBLAS, CLBlast, Silk. `UseManaged()` and session dispose run between passes.
- Online model becomes `Linear<float>(64, 64)` at batch 128. Document the shape. Do not claim a win.
- `analyze` without `--compare` is unchanged: CPU, or Silk when `--silk` is set.
- Silk timer splits scan/sort/collect from the kernel submit for the Silk-backed analyses. The profitability reason says `forced (--gpu-force)` only when that flag was passed. The printed CPU milliseconds are labeled as the cost-model estimate when that is what they are.

### 4. README

- Delete the Requirements section. Do not replace it.
- `Where`, not `Filter`, everywhere the API is named.
- Repair the CLI table. Document `--iterations` (default 5), `--scenario all`, `--clblast`, `--compare`. Benchmark commands use `-c Release`.
- Drop the bit-identical claim. Managed is the default and the fallback when registration returns null.
- Architecture trees include `StreamixScenarios.cs`, `SilkProfitability.cs`, `GpuOffload.cs`, and all six modes.
- Rewrite the ternary gap: `ColumnExpressions.Conditional` exists; `?:` cannot be overloaded. Keep the key-only `GroupBy` gap and the missing `&` / `&&` gap.
- Rewrite #307 and #308 to the current `docs/STREAMING.md` contract: segmented streaming exists; boundary ops still yield one frame; `StreamingBufferManager` is still not wired; `BudgetEnforcement.Enforced` exists.
- Replace Nivara-only and 1M cells from `release/v1.5.8/nivaraincident.txt` and the 1M pair. Drop Prev and the ratios. `release/v1.5.5/` is not in the tree. Label the timed work as the incident window (6,666,665 rows at scale 1; 666,665 on the 1M generate).
- Reporting convention: the CLI is one warmup plus N timed passes. The Polars script is one shot. Do not call the Polars column a 5-iteration median.
- Drop the unsourced "replay, 1000 chunks" row.
- New side-by-side table, two row groups, form `x ms (~yx)` against managed only where both sides were measured on that row:
  - Analytics: managed and Silk. OpenBLAS and CLBlast are not cells. A sentence says those passes recorded zero GEMM submits.
  - Online GEMM: managed, OpenBLAS, CLBlast. Silk is not a cell. Cells stay `not measured` until a human Release capture. Command writes `release/vCurrent/`.

### 5. Docs and tests that move with the code

- `IncidentCliArgumentTests`: reject `analyze --clblast` without `--compare`; reject `streamix --clblast --openblas`. Neither test opens a DLL.
- `SilkParityContractGateTests` keeps `fails loudly if no OpenCL device`, `` `--threads <N>` ``, `` `--openblas-threads <N>` ``, `only valid with `--openblas``. Add a `--clblast` token in `Program.cs` and the README.
- `docs/SILK-PARITY.md` Incident row: `--clblast` is a streamix device-GEMM knob, not a Silk analytics backend. No new `File.cs:NN` citation, so the doc pins do not move. If a citation is added anyway, update `DocsCoveragePins` in the same commit.
- CHANGELOG Unreleased: the new public types and the sample knob. No compatibility alias.
- `PublicAPI.Unshipped.txt` for every new public symbol.

## Blast radius

- `src/Nivara/Tensors/TensorsHelper.cs` — dispatch counter on the provider branch only. Callers of `MultiplyCore` are every dense float/double GEMM with `aRows > 1`. A counter must not change numeric results.
- `src/Nivara/ProviderRegistration.cs`, `GemmProvider.cs`, `GemvProvider.cs` — read site for the counter. Internal. Downstream is Extensions registration and `MultiplyCore`.
- `src/Nivara.Extensions/Blas/NivaraBlas.cs`, `ClBlastDeviceBlas.cs`, new helper — public Extensions surface. Package validation will fail until `PublicAPI.Unshipped.txt` lists the new symbols. No core OpenCL types.
- `samples/Nivara.Samples/Incident/StreamixScenarios.cs` — online model shape changes from `Linear(1, 1)` to `Linear(64, 64)`. That changes the training workload, not the analytics queries. Callers are `Program.cs` only.
- `samples/NivaraIncident/Program.cs` and `README.md` — CLI contract. Pinned by `IncidentCliArgumentTests` and `SilkParityContractGateTests`.
- `docs/SILK-PARITY.md` — prose row only, unless a citation is added.
- Tests: `tests/Nivara.Tests/Blas/`, `tests/Nivara.Tests/Samples/IncidentCliArgumentTests.cs`, `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs`.

## Verification

Ask before any `dotnet test`. Targeted, not the full suite, unless the human asks.

- `dotnet build Nivara.slnx -c Release` after the library change and after the sample change.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before the PR.
- Targeted: host dispatch test, CLBlast helper test (skip without the DLL), `IncidentCliArgumentTests`, `SilkParityContractGateTests` Incident token test.
- Do not run `analyze --benchmark` or the Polars script.

## Planned commits

1. `docs: plan CLBlast sample stress in TODO.md` (this file)
2. Host dispatch record and its test.
3. `ClBlastLinearStep` and its test.
4. NivaraIncident `--clblast` / `--compare` and the widened online model.
5. README corrections and the unmeasured comparison table.
6. SILK-PARITY row, CHANGELOG, PublicAPI, contract-test tokens.

Additive fix commits are allowed. Do not bundle an unrelated edit into one of these.

## Field-vs-ADR rule

If implementation shows a better seam than ADR-013, or shows `MultiplyCore` does not see the widened Linear calls, or shows the device helper cannot be explicit, stop and ask. Do not resolve that by assumption and do not silently add a host-span CLBlast adapter.
