# Rename the OpenBLAS probe record

`tests/Nivara.SimdProbe/BLAS.md` is the historical CPU OpenBLAS A/B. Its name collides with the production doc `docs/BLAS.md`. Rename it to `tests/Nivara.SimdProbe/OPENBLAS.md`, matching `tests/Nivara.GpuProbe/CLBLAST.md`, and retarget every inbound link. Do not leave a stub. Do not edit the probe body's measurements.

## GitHub issues log

None. Two failures found while verifying this branch are fixed here, because the human asked to fix all of them. They are not follow-ups.

- `IncidentSurface_HasNoUnregisteredMembers` fails on main (CI run 51929602913, #2076). `DatasetGenerator.RecordsPerScale` is a new public const and was never registered, so the holder row fails with it.
- `Coverage_IsFullyAccountedForAcrossTheWholeRepository` is `ReleaseReadiness`, so that CI run did not execute it. `docs/BLAS.md` gained one ungated fence in #2076 (4 fences at `f1932641`, 5 at `bd3b5d2e`). The pin stayed at 148/267.

## Problem

Readers following "BLAS.md" can land on either the usage doc or the probe record. The probe file is already titled "OpenBLAS CPU probe" and only records the OpenBLAS harness. The sibling GPU probe record is already named for the library (`CLBLAST.md`), not for the seam (`BLAS`).

## Proposed changes

1. `git mv tests/Nivara.SimdProbe/BLAS.md tests/Nivara.SimdProbe/OPENBLAS.md`. Leave the body unchanged. It does not name its own filename.
2. Retarget only the probe path. Leave every `docs/BLAS.md` link alone.

| File | What to change |
|---|---|
| `tests/Nivara.SimdProbe/README.md` | sibling link `[BLAS.md](BLAS.md)` → `[OPENBLAS.md](OPENBLAS.md)` |
| `docs/BLAS.md` | two links to `../tests/Nivara.SimdProbe/BLAS.md` |
| `docs/ACCELERATION.md` | two links to the same path |
| `tests/Nivara.GpuProbe/CLBLAST.md` | one link |
| `samples/NivaraIncident/README.md` | one link |
| `tests/Nivara.PerformanceTests/README.md` | backticked path |
| `src/Nivara.Extensions/Blas/OpenBlasInterop.cs` | `<c>tests/Nivara.SimdProbe/BLAS.md</c>` in the XML summary |

Do not touch `DocsCoveragePins` unless the post-rename Docs fixture shows a count moved. Expected: no pin movement.

- `ExpectedDocumentCount` scans top-level `docs/*.md` and root markdown. A `tests/` rename is outside that scan.
- `ExpectedDocumentReferenceCount` counts `docs/...md` paths and bare markdown names after `` ` `` or `](`. The SimdProbe README sibling link stays one reference; only the target string changes. Slash-paths under `tests/` are not counted (see the pin comment: "the SimdProbe path is not a docs reference").
- Trap: a stale `[BLAS.md](BLAS.md)` in the SimdProbe README still resolves, because a missing sibling falls through to `docs/BLAS.md`. A repo search for the old path is the check, not the pin.

## Blast radius

- Files: the seven link sites above, plus the renamed markdown file. No production code path, public API, or kernel changes.
- Downstream: documentation readers and the XML summary on `OpenBlasInterop`. `DocReferenceExtractor` scans markdown and C# for `docs/*.md` and bare `.md` names; it does not count `tests/.../BLAS.md` slash-paths, so a missed slash-path update stays green. The sibling link is the only counted reference that must be retargeted for the gate to keep pointing at the probe file.
- Tests: `Nivara.Tests.Docs` (reference resolution and the six pins). No new tests. No `File.cs:NN` citations are added or removed.

## Verification

1. After the rename commit, search the tree for `tests/Nivara.SimdProbe/BLAS.md`, `SimdProbe/BLAS.md`, and `](BLAS.md)`. The only remaining `BLAS.md` hits should be `docs/BLAS.md` and historical pin-arithmetic comments that describe a past increment.
2. Ask before `dotnet test`. The planned check, once cleared, is Release and filtered to the Docs fixture: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
3. If that run shows a pin moved, update `DocsCoveragePins` in its own commit and extend the arithmetic comment. A drop needs a reason. Do not bump a pin that did not move.

## Planned commits

1. `docs: plan the OpenBLAS probe rename in TODO.md` (this file).
2. `docs: rename the SimdProbe OpenBLAS record to OPENBLAS.md` (the `git mv` and the seven link updates).
3. Only if verification requires it: `docs: reconcile coverage pins after the OpenBLAS rename`.
4. `docs: remove TODO.md — plan executed` after both G2 reviews clear.

## Grounding (G1)

Cleared. No plan amendment.

Microsoft Learn ([recommended XML tags](https://learn.microsoft.com/dotnet/csharp/language-reference/xmldoc/recommended-tags#generate-links-and-references)): `<see cref>` / `<seealso cref>` are compiler-checked code-element references. `<see href>` is a web URL. A repo-relative markdown path is neither. The existing `OpenBlasInterop` summary already uses `<c>`, which is the right tag. The edit changes only the path string inside that tag. Do not convert it to `cref` or `href`.

Code-memory found the slash-path in `docs/ACCELERATION.md`, `docs/BLAS.md`, `samples/NivaraIncident/README.md`, `tests/Nivara.GpuProbe/CLBLAST.md`, `tests/Nivara.PerformanceTests/README.md`, and the sibling link in `tests/Nivara.SimdProbe/README.md`. `DocReferenceExtractor` is the gate; its regex does not count `tests/...md` slash-paths. Blast radius is unchanged: the renamed file plus those seven link sites. No callers, public API, or kernels.
