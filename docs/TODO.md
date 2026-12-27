# NivaraIncident color showcase — plan

The Nivara vs Polars section mixes one end-to-end comparison with acceleration colors that do not run that work. Missing cells are left `not measured` even though the commands exist. One sentence describes a CLBlast path the sample no longer runs.

## GitHub issues log

Create a tracked issue at discovery time (`gh issue create --repo khurram-uworx/Nivara`) and record it here. Do not hold deferred work in memory.

- (none yet)

## Problem

`samples/NivaraIncident/README.md` section `Performance: Nivara vs Polars` leads with commands, then a managed-versus-Polars table, then a "Knob comparison" whose OpenBLAS and CLBlast cells are "not a cell". Silk end-to-end and the online GEMM colors have no 1M artefact. The CLBlast paragraph says gradients are downloaded for host Adam and uploaded again. `TrainDeviceBatch` calls `ClBlastLinearStep.AdamStep`, which updates the resident weight and does not upload it again.

This sample is the showcase of every Nivara color on one dataset. A cell is a timing only when that color runs that workload.

## Requirements

- Two tables, then the reproduce commands, then a Drill-down. Not one wide table. Not "Knob comparison".
- Analytics table columns: Polars (one shot), Managed (median), Silk (median).
- Online table columns: Managed, OpenBLAS, CLBlast, Silk. Not a Polars comparison. `--compare` times one epoch, batch 128, OpenBLAS at 1 row-block and 1 OpenBLAS thread.
- Fill a cell only from an artefact in this session. `n/a` stays `n/a`. Do not copy the retired 10M Silk example, the kernel microbench, or `docs/BLAS.md` shape timings.
- Same-session recapture of Managed and Polars so the new Silk column is not paired with the v1.5.9 files. Those files stay as the previous capture in the footer.
- No ratio. Polars is one shot. Online is one `Stopwatch`, not a five-iteration median.
- Correct the CLBlast paragraph to match `AdamStep`.
- Banner the analytics `--compare` OpenBLAS and CLBlast passes: the wall time is managed, the submit count is the result. Keep the four passes.
- Do not edit `ClBlastLinearStep`. Do not add a fenced csharp block. Do not add a `docs/*.md` link or backtick. Preserve the Silk-parity README tokens.
- Human asked for the readings and, after the plan is executed, for push and a PR. Benchmarks run sequentially, Release, redirected to `release/vCurrent/`.

## Design

### README section

Replace `## Performance: Nivara vs Polars`. Keep the heading.

Results first.

Analytics, end to end, scenario A, incident window (record the returned and read counts from the new artefact, not from memory):

| Analysis | Polars (one shot, ms) | Managed (median, ms) | Silk (median, ms) |
|---|---:|---:|---:|
| Degradation Ordering | from artefact | from artefact | from artefact, or not measured if Silk failed |
| Deployment Correlation | from artefact | from artefact | n/a — no kernel |
| Saturation Ordering | from artefact | from artefact | from artefact, or not measured if Silk failed |
| Regional Partitioning | from artefact | from artefact | n/a — no kernel |
| Grouped Aggregation | from artefact | from artefact | from artefact, or not measured if Silk failed |
| Typed LINQ grouped aggregation | n/a — no Polars counterpart | from artefact | n/a — no kernel |
| Grouped MultiStat | n/a — Silk demo | n/a — not this analysis | from artefact, or not measured if Silk failed |

Online colors, same dataset, not Polars:

| Workload | Managed | OpenBLAS | CLBlast | Silk |
|---|---|---|---|---|
| `Linear(64, 64)` bias off, batch 128, 1 epoch | from artefact | from artefact | from artefact | n/a — no GEMM kernel |

Reproduce second. One command block, in table order: generate scale 1, `analyze --benchmark`, Polars `benchmark.py`, `analyze --benchmark --silk`, `streamix --compare`. State that captures write under `release/vCurrent/` and are promoted before a release. Point the bottom Release Benchmark section at that block instead of repeating a shorter list.

Drill-down third. One short subsection per color: what it is for, what this sample runs, and the next push. The next-push list is not this change:

1. Give Polars the same warmup-plus-median protocol, then a ratio is allowed.
2. Skip the gradient download `TrainDeviceBatch` ignores, if a capture shows the copy matters.
3. Device-side loss, so activations stay resident. Only after a measurement says the copy dominates.
4. `RollingMin` only if an incident question needs it.
5. OpenBLAS 16/1 is a different config. Do not promote it here until this shape is measured.

Fix the broken `| Metric | Value | Notes |` header in `## Performance`. That sentence is prose. Leave the 10M Nivara-only table. It is a different basis.

### CompareAnalyses banners

Before the OpenBLAS pass and before the CLBlast pass, print that analytics do not call GEMM, the timings below are the managed path, do not record them as that color, and the submit count is the result. Do not skip the passes.

### CLBlast paragraph

Weights stay on the device. `AdamStep` updates them and does not upload them again. Each batch uploads activations and downloads predictions. Backward also downloads gradients the caller ignores. Weights are copied back only at the end. This is not the resident column in `docs/BLAS.md`. Keep that backtick so the document-reference pin does not move.

### Readings

Prerequisites, in this worktree:

- `samples/data/benchmark-1m` is absent. Generate scale 1 with the current binary. Do not time the generate.
- `lib/libopenblas.dll` and `lib/clblast.dll` are absent here and present at `E:\khurram-uworx\Nivara\lib\`. Copy those two files into this worktree's `lib\` before the online leg. Gitignored. Do not download. Do not commit.

Order, one leg at a time, Release, redirected, next leg only after the previous finishes. Do not poll. Do not run legs in parallel. Do not run `analyze --benchmark --compare` for the table.

1. Generate.
2. Managed → `release/vCurrent/nivaraincident-1m-nivara.txt`.
3. Silk → `release/vCurrent/nivaraincident-silk.txt`. If OpenCL is missing, the artefact is the failure text and the Silk cells stay `not measured`.
4. Polars → `release/vCurrent/nivaraincident-1m-polars.txt`. Still one shot.
5. `streamix --compare` → `release/vCurrent/nivaraincident-online-compare.txt`. The runner has no leg for this file. If a DLL will not load, the artefact is the failure text and those cells stay `not measured`.

Fill the README only from those files. Record convention, window row count, and that the v1.5.9 files are a previous session.

## Decision gates

Cleared by the human before this file was written:

- Two tables, not one wide table.
- This change is the scaffold plus the missing readings, not the speed pushes listed in the drill-down.
- Branch `khurram/polars`, then push and open a PR when the plan is executed.
- Readings are approved. Run them. Do not record a runnable leg as deferred.

No new gate. If a capture fails because a device or DLL is missing, record that in the artefact and leave the cell `not measured`. Do not invent a fallback number.

## ADR and roadmap alignment

- ADR-013: device GEMM is CLBlast, not a hidden host adapter, and not a Silk kernel. The online Silk cell stays `n/a`.
- `docs/ACCELERATION.md`: Managed is the default. OpenBLAS and CLBlast are explicit. Silk is the OpenCL backend. The tables follow that split.
- `docs/BLAS.md`: resident is upload-once. This sample is not that column. Do not copy its shape timings.
- `docs/SILK-PARITY.md` NivaraIncident row: Silk is partial by analysis. This change does not add a kernel, so that row stays unless a claim sentence changes.

## Scope decision

Kept to the cleared plan. Not in this change: Polars protocol alignment, skipping the unused gradient download, device-side loss, RollingMin, OpenBLAS 16/1, editing `ClBlastLinearStep` remarks.

## Blast radius

- `samples/NivaraIncident/Program.cs` — `CompareAnalyses` banners only. Downstream: the `analyze --benchmark --compare` console text. No test asserts that text. `SilkParityContractGateTests.NivaraIncident_KnobContract_SourceTokensPresent` asserts Program.cs tokens that this change does not touch.
- `samples/NivaraIncident/README.md` — the Performance section, the CLBlast paragraph, and the Release Benchmark command list. Must keep: `fails loudly if no OpenCL device`, `` `--threads <N>` ``, `` `--openblas-threads <N>` ``, `only valid with `--openblas``, `--clblast`.
- `release/vCurrent/` — new or overwritten capture files. Not release evidence until promoted.
- `docs/TODO.md` — this plan. Excluded from the doc scan. Removed at G2.
- `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` — only if a `docs/*.md` link or backtick is added or removed. The plan keeps the existing `docs/BLAS.md` backtick and the two `docs/STREAMING.md` backticks. Re-count at G2 rather than guessing.
- Not touched: `ClBlastLinearStep`, `StreamixScenarios`, analysis kernels, Polars `benchmark.py`.

## Implementation tasks

1. Commit this plan.
2. Ground it (G1). Stop only if grounding surfaces a new decision.
3. Add the two banners in `CompareAnalyses`. Build the sample. Commit.
4. Copy the two DLLs. Generate the dataset. Run the four capture legs sequentially into `release/vCurrent/`.
5. Rewrite the README section from those artefacts. Fix the broken metric header. Point Release Benchmark at the new command block. Correct the CLBlast paragraph. Commit the README and the artefacts together so the citation and the file land in one change.
6. G2: review the branch, re-count document references, update `DocsCoveragePins` only if the count moved.
7. Delete this file when both reviews clear.
8. Push `khurram/polars` and open the PR. Run the PR test plan. Fix failures. Conclude the PR in the style of recent showcase PRs.

## Verification

- `dotnet build samples/NivaraIncident/NivaraIncident.csproj -c Release` after the banner change. Ask is already granted for the benchmark legs; a targeted test of `NivaraIncident_KnobContract_SourceTokensPresent` and `FullyQualifiedName~Nivara.Tests.Docs` is the doc/README guard and will be run when the README lands, under the human's instruction to test the branch.
- Do not start the full `dotnet test` suite unprompted. The PR test plan is the later, granted run.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before push.

## Planned commits

1. `docs: plan the NivaraIncident color showcase in TODO.md`
2. `Label analytics compare passes that do not run GEMM`
3. `Record the incident color captures and rewrite the comparison section`
4. Pin update, only if the reference count moved.
5. `docs: remove TODO.md — plan executed`

## Follow-ups

The drill-down list. File them only after the human confirms, per the closing instruction. Do not file them during execution unless a new concern appears that the plan did not already queue.

## Grounding

Recorded after the plan commit, before the banner change.

- Code: `CompareAnalyses` is a local function in `samples/NivaraIncident/Program.cs` (not an indexed symbol). Read at the OpenBLAS and CLBlast passes. No test asserts that console text. `TrainDeviceBatch` calls `ClBlastLinearStep.AdamStep`; the class remark on `Backward` still describes a host optimizer. That file stays untouched.
- Docs: [Stopwatch class](https://learn.microsoft.com/dotnet/api/system.diagnostics.stopwatch?view=net-11.0). Elapsed time is read after `Stop`. `ElapsedMilliseconds` rounds down to a whole millisecond; the sample already prints `Elapsed.TotalMilliseconds` and `Elapsed.TotalSeconds`. This change does not alter that read.
- No new decision. The cleared plan stands.

## Assumptions register

- The main-checkout DLLs at `E:\khurram-uworx\Nivara\lib\` are the gitignored OpenBLAS 0.3.34 and CLBlast 1.7.0 the docs name. Copy, do not re-fetch.
- This machine may lack an OpenCL device. A loud Silk failure is a result, not a reason to borrow another capture.
- `python` is `C:\Program Files\Python312\python.exe`. Polars may still need `pip install -r requirements.txt` before that leg.
