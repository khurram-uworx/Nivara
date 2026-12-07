# TODO: #1691 NPZ interop (P5 optional)

> Reminder (iterative-work): as each task executes, if you find deferred work or a concern (known limitations, follow-ups, refactors) that is outside the current plan, create a tracked issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number in the GitHub issues log below. Don't rely on memory or wait until the plan finishes — compaction can lose it.

## Problem

Issue #1691 (IO P5 optional, depends on closed #1689): add optional NPZ (`.npz`) import/export for numeric Nivara frames/tensors as interop (not canonical). Nivara has no NPZ support today (`code-memory` symbol search: no `Npz`/`Npy` symbols). NPZ is a practical NumPy interchange path but lacks standard frame schema/null semantics, so we need a documented null-mask/manifest convention.

Constraints from issue/plan (`docs/plan/IO.md` §6, P5): BCL-only (`System.IO.Compression.ZipArchive`); no third-party deps; no weakening of `.nvz`/model-artifact semantics; preserve Nivara null semantics in round-trip via documented convention; unsupported/lossy cases documented and fail clearly when unsafe.

## Placement (decided)

Core `src/Nivara/IO/` (namespace `Nivara.IO`) — **not** `Nivara.Extensions.IO`.

Evidence:
- Issue states "BCL-only (`System.IO.Compression.ZipArchive`); no third-party deps" and lists `src/Nivara/IO/`.
- AGENTS: core dependency-free; third-party deps in `Nivara.Extensions`. `ZipArchive` is in-box BCL (no new PackageReference; `src/Nivara/Nivara.csproj` unchanged).
- IO plan amendment (#1690): BCL-only frame format lives in core. NVZ precedent: `src/Nivara/IO/NivaraFrameNvzExtensions.cs`, `NivaraNvzReader/Writer`, `NvzFormat.cs`, `NvzLazySource.cs`.
- Extensions IO (`NivaraFrameIOExtensions.cs`) owns third-party-backed formats (Parquet/Arrow/Csv).

## Proposed changes

### Format (interop convention)

- Container: standard `.npz` zip (`ZipArchive`). One `.npy` entry per column named `<columnName>.npy`.
- Manifest: `__schema__.json` (UTF-8 JSON, BCL `System.Text.Json`) with `format="nivara-npz"`, `version=1`, ordered `columns[]` (`name`, `typeCode`, `nullable`, `npyEntry`, `nullMaskEntry?`). Column order is semantic.
- Null mask sidecar: `<columnName>.__nullmask__.npy` containing a 1D bool/uint8 mask where `1 = null` (Nivara canonical in-memory meaning, explicitly documented in manifest as `nullMaskSemantic="nivara_true_means_null"` to avoid Arrow/NPZ polarity confusion). Present only when nullable AND contains nulls; absent => no nulls (writer must not emit all-valid mask). On read, mask length must equal row count.
- NPY: support v1.0/v2.0 read; write v1.0 (or v2.0 only if header needs it; prefer v1.0). Little-endian descrs only (`<` for multi-byte, `|` for 1-byte/bool); reject big-endian (`>`) and `fortran_order=True`. 1D shape `(n,)` for frame columns.
- Supported type codes (numeric-first, per issue): map to Nivara scalars / NPY descrs
  - `bool` <-> `|b1` (CLR `bool`)
  - `int8`/`uint8` <-> `|i1`/`|u1`
  - `int16`/`uint16` <-> `<i2`/`<u2`
  - `int32`/`uint32` <-> `<i4`/`<u4`
  - `int64`/`uint64` <-> `<i8`/`<u8`
  - `float16` <-> `<f2` (`Half`)
  - `float32` <-> `<f4`
  - `float64` <-> `<f8`
  - (defer non-numeric string/decimal/datetime/guid/char unless trivial & safe; fail clearly with `UnsupportedTypeException`)
- Unsupported/lossy (clear error): big-endian, fortran order, non-1D arrays for frame columns, object/string/unicode/complex/void dtypes, size/length mismatch, duplicate/missing manifest entries, unknown required manifest fields/version.

### Files

- `src/Nivara/IO/NpyFormat.cs` (internal static) — NPY magic/header read/write, descr<->type mapping, shape/order validation, read/write raw element payload.
- `src/Nivara/IO/NpzFormat.cs` (internal static/models) — `__schema__.json` model/validation, entry naming, zip entry read/write helpers, manifest constants.
- `src/Nivara/IO/NivaraNpzWriter.cs` (internal static) — build manifest + write npy entries + null-mask sidecars to `ZipArchive`.
- `src/Nivara/IO/NivaraNpzReader.cs` (internal static) — read/validate manifest, read entries, reconstruct typed `NivaraColumn<T>`s, assemble `NivaraFrame`.
- `src/Nivara/IO/NivaraFrameNpzExtensions.cs` (public static) — `SaveNpz`/`SaveNpzAsync`/`SaveNpzToStream`/`SaveNpzToStreamAsync`/`LoadNpz`/`LoadNpzAsync`/`LoadNpzFromStream`/`LoadNpzFromStreamAsync`.
- (maybe) `src/Nivara/IO/NpzOptions.cs` only if needed; prefer no new options type unless required (keep small). Default: no options.
- `tests/Nivara.Tests/IO/NpzRoundTripTests.cs` — round-trip/corruption/unsupported tests.
- `docs/AGENT-CODE-EXAMPLES.md` — add NPZ example if public API added.
- `src/Nivara/PublicAPI.Unshipped.txt` (and/or Shipped as required by analyzer) — new public API entries.

### API sketch

```csharp
namespace Nivara.IO;

public static class NivaraFrameNpzExtensions
{
    public static void SaveNpz(this NivaraFrame frame, string filePath) { ... }
    public static Task SaveNpzAsync(this NivaraFrame frame, string filePath, CancellationToken cancellationToken = default) { ... }
    public static void SaveNpzToStream(this NivaraFrame frame, Stream stream) { ... }
    public static Task SaveNpzToStreamAsync(this NivaraFrame frame, Stream stream, CancellationToken cancellationToken = default) { ... }

    public static NivaraFrame LoadNpz(string filePath) { ... }
    public static Task<NivaraFrame> LoadNpzAsync(string filePath, CancellationToken cancellationToken = default) { ... }
    public static NivaraFrame LoadNpzFromStream(Stream stream) { ... }
    public static Task<NivaraFrame> LoadNpzFromStreamAsync(Stream stream, CancellationToken cancellationToken = default) { ... }
}
```

(Names align with Save/Load pattern used by NVZ; format-specific suffix `Npz`.)

## Verification

- `dotnet build Nivara.slnx -c Release` (after each logical step) — ask before running.
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Npz"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before push/PR.
- If docs changed, docs gate for changed area: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (ask before running) and/or snippet gate as appropriate.
- Review PublicAPI files / DocsCoveragePins if public API or docs citations/counts changed.

## Planned commits

1. `docs: plan NPZ interop (#1691) in TODO.md`
2. `feat(io): add NPZ frame round-trip support` (core NPY/NPZ format + reader/writer + public extensions + PublicAPI)
3. `test(io): cover NPZ round-trip, null masks, and invalid inputs`
4. `docs: add NPZ interop usage example` (and any coverage-pin updates if needed)
5. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

(Commits may be split/merged if logical units differ during implementation; one logical change per commit.)

## Blast radius

- New files only under `src/Nivara/IO/` (core) and `tests/Nivara.Tests/IO/` plus small doc/public-api updates.
- No changes to existing NVZ/JSON/Parquet/Arrow behavior, no storage/column/execution changes.
- Public API surface grows by 8 methods on a new static extension class (`NivaraFrameNpzExtensions`) in `Nivara.IO` — requires `PublicAPI.Unshipped.txt` update in core and may affect DocsCoveragePins counts (new `docs/AGENT-CODE-EXAMPLES.md` citation / fenced block, new src symbol anchors/citations? no, examples cite API names not symbol anchors; but doc snippet gate will compile the new block).
- Dependencies: none added (ZipArchive is in-box BCL).
- Risk: NPY header parsing strictness/compatibility (mitigated by constrained subset + clear errors + tests); null-mask polarity confusion (mitigated by explicit manifest semantic field + tests).

## GitHub issues log

- [ ] (none yet)
