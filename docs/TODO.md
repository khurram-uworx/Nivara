# Incident README BLAS dedup

The BLAS shape table in `samples/NivaraIncident/README.md` repeats the SimdProbe record. `docs/BLAS.md` does not hold those numbers; it already points at `tests/Nivara.SimdProbe/BLAS.md`. The same README also has a CPU / Silk / BLAS comparison whose Silk columns restate the Silk availability table and whose BLAS column is `n/a` or `not captured`.

Human confirmed branch `khurram/docs` and the scope "table + empty comparison", and asked to implement, then push and open a PR once sorted.

## GitHub issues log

None. The third SimdProbe README copy stays out of scope by the human's choice; it is a suggestion, not a filed issue.

## Execution note

The conversation attachment still said `--blas` / `--blas-threads`. Current `main` (after the OpenBLAS flag rename) uses `--openblas` / `--openblas-threads`. The edit followed the tree, not the attachment. Knob-contract tokens in the CLI table were not touched.

`DocumentReferenceCount()` moved 830 → 831 and no other pin moved. `ExpectedDocumentReferenceCount` was updated in the same commit. Coverage and `NivaraIncident_KnobContract_SourceTokensPresent` passed in Release. Whitespace format verify passed.

## Problem

Readers of the Incident sample can treat a copied probe table as an Incident measurement. The copied rows are the Haswell / OpenBLAS 0.3.34 / .NET 11 SimdProbe `blas` capture (including `square-256` 12.76 / 0.69 / 18.56x). A third copy remains in `tests/Nivara.SimdProbe/README.md` and is out of scope.

The comparison section (about lines 367–378) restates Silk kernel timings already in the Silk "Availability and status" table (10k 32.5 / 38.4, 100k 236.3 / 247.9, 1M 1533.2 / 1474.6, rolling 0.40–0.65 vs 5.39–7.75). Nothing outside this README links to that heading.

## Proposed changes

One reader-facing file: `samples/NivaraIncident/README.md`.

Keep the `## BLAS (OpenBLAS) acceleration` contract: streamix-only, `Linear`/`Adam`, process-wide registration, managed path remains the default, `lib/libopenblas.dll` required, policy that `--blas` registers even when managed is faster.

Replace `### Availability and status` and the shape table with a pointer, not a restatement:

- CLI knobs match NivaraInference (`--blas`, `--threads`, `--blas-threads`, default 1).
- Usage link: `[BLAS usage and constraints](../../docs/BLAS.md)` so the widened reference scan sees `docs/BLAS.md` once (link text does not also contain that path).
- Shape timings: `[the SimdProbe record](../../tests/Nivara.SimdProbe/BLAS.md)`. That relative path is not a `docs/…md` reference and is not a bare `` `BLAS.md` `` / `](BLAS.md` token, so it should not move the pin.
- Say the probe record is shape-dependent (larger square/tall GEMM wins; small-batch GEMM does not) without reprinting rows.
- Do not claim a measured streamix result. Batch size 128 was never timed here. Opt-in is because there is no Incident measurement, not because batch 128 was shown to lose.

Delete `## CPU / Silk / BLAS comparison` (intro and five-row table). Do not replace it with another table.

Tighten the reporting-convention sentence that says Silk/BLAS rows use the pass counts stated next to them. After this edit this file has Silk captures and no BLAS capture. Point BLAS numbers at the probe link above.

Do not touch the CLI options table. `SilkParityContractGateTests.NivaraIncident_KnobContract_SourceTokensPresent` requires `` `--threads <N>` ``, `` `--blas-threads <N>` ``, and `only valid with `--blas`` in this README. Those strings live in that table.

If the markdown-reference pin moves, update `DocsCoveragePins.ExpectedDocumentReferenceCount` in the same commit as the README, extending the arithmetic comment. Do not bump citation, document, or code-citation pins unless a scan says they moved. `docs/TODO.md` is scan-excluded and does not move `ExpectedDocumentCount`.

## Grounding (G1)

No Tensor, TensorPrimitives, Half, or BFloat16 surface. Microsoft Learn search for `System.Numerics.Tensors TensorPrimitives` confirms those APIs exist and are unused here. Code-memory impact of `NivaraIncident_KnobContract_SourceTokensPresent` shows no downstream dependents; the method itself reads `samples/NivaraIncident/README.md` and `Program.cs`. Blast radius is the README plus, if the reference count moves, `tests/Nivara.Tests/Docs/DocsCoveragePins.cs`.

No decision left open. The human already cleared this plan's substance ("table + empty comparison") and said to implement it.

## Blast radius

- `samples/NivaraIncident/README.md` — the only reader-facing edit.
- `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` — only if `DocumentReferenceCount()` moves. Adding one `docs/BLAS.md` link from a scanned README is expected to add 1.
- `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` — reads the README for knob tokens that this edit must not remove. No code change.
- Unchanged on purpose: `docs/BLAS.md`, `tests/Nivara.SimdProbe/BLAS.md`, `tests/Nivara.SimdProbe/README.md`, Silk availability table, 2026-12-22 measured example, Nivara-only and Polars tables.

## Verification

Ask is already granted for the planned checks:

1. After the README edit, run `DocsCoverageTests.Coverage_IsAccountedForAcrossTheRepositoryAndWidenedScope` (Release). If the reference pin moved, update it in the same commit and re-run.
2. Run `SilkParityContractGateTests.NivaraIncident_KnobContract_SourceTokensPresent` (Release).
3. `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` if any `.cs` pin file changed.

No full suite. No snippet gate: this edit adds no fenced csharp block and no `docs/*.md` reader doc.

## Planned commits

1. `docs: plan incident BLAS dedup in TODO.md` — this file.
2. `docs: stop repeating BLAS probe numbers in the Incident README` — README, and the pin (landed; 830 + 1).
3. `docs: record the openblas flag-name correction in TODO.md` — this note.
4. `docs: remove TODO.md — plan executed` — after both G2 reviews clear.

## Out of scope

- Third copy of the shape table in `tests/Nivara.SimdProbe/README.md`.
- Measuring streamix `--blas` at batch 128. That row was `not captured` and stays uncaptured.
