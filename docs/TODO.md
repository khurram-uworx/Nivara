# TODO: SafeTensorsWriter deterministic order, tests, docs (issue #1726, branch khurram/1726)

## Problem
- Issue #1726 (follow-up from partial #1692 / khurram/1692b): `SafeTensorsWriter` (`src/Nivara/IO/SafeTensorsWriter.cs`) iterates the input `IDictionary` in enumeration order; dictionary order is not a stable contract for file layout. Deterministic order must be documented and enforced.
- No writer tests exist (reader tests exist under `tests/Nivara.Tests/AutoDiff/SafeTensorsLoader*Tests.cs`). Need round-trip tests for all supported dtypes and invalid-input tests (duplicate names already guarded in `WriteCore` but uncovered, plus name/shape/data/arg validation).
- Docs missing writer usage (`docs/SAFETENSORS.md` has no writer section; `AGENTS.md` maps SafeTensorsReader/Loader but not Writer).

## Grounding (G1) / decisions to confirm
- **Order contract (decision):** sort tensor entries by name using `StringComparer.Ordinal` before writing header/data. This is deterministic regardless of input `IDictionary` implementation and produces canonical, reproducible files. Document in XML docs and `docs/SAFETENSORS.md`. (Issue suggested "caller-provided order preserved, or sort by name"; choosing ordinal sort for stability/canonicalization.)
- **API expansion:** keep existing 5 sync overloads (`IDictionary<string,(T[] Data,int[] Shape)>`) — no new public types/overloads in this slice. "May want clearer/flexible entry model / async later" noted as follow-up if needed (create issue only if discovered necessary during execution). Public API surface remains the same 5 methods already in `PublicAPI.Unshipped.txt`.
- **Endianness/format:** SafeTensors is little-endian; existing byte conversion uses `Buffer.BlockCopy`/`MemoryMarshal.AsBytes` which matches LE targets (all supported .NET targets). Confirmed by existing reader/writer symmetry; no behavior change.
- **BFloat16/Half:** types used only as data carriers (`MemoryMarshal.AsBytes`); no suspect member calls. Grounded against existing reader usage.
- **Microsoft Learn grounding:** confirmed `System.Buffers.Binary.BinaryPrimitives` LE write, `FileStream` usage, and `System.Text.Json.JsonSerializer.Serialize` are standard stable .NET APIs used as-is; no preview API behavior relied on beyond already-used BFloat16/Half which the reader already depends on.

## Blast radius
- **Files/symbols touched:** `src/Nivara/IO/SafeTensorsWriter.cs` (`WriteCore` ordering + doc comments; maybe small helper), `tests/Nivara.Tests/AutoDiff/SafeTensorsWriterTests.cs` (new), `docs/SAFETENSORS.md` (writer section), `AGENTS.md` (where-to-look map entry for writer). No public API signature change (`PublicAPI.Unshipped.txt` unchanged).
- **Downstream:** none (code-memory impact: no external callers; only self-references inside `SafeTensorsWriter`). Reader/loader unaffected. Existing SafeTensors reader tests unaffected.
- **Risk:** low. Writer is new/unshipped on this branch; only behavior change is deterministic ordering of emitted entries.

## Proposed changes
1. **Enforce deterministic order** in `WriteCore<TData>`: materialize entries, sort by `Name` with `StringComparer.Ordinal`, then pass to `WriteInternal`. Keep duplicate-name validation. Add XML doc note on Write methods / class that order is ordinal-by-name.
2. **Add `SafeTensorsWriterTests`** (`tests/Nivara.Tests/AutoDiff/SafeTensorsWriterTests.cs`):
   - Round-trip per dtype (F32/I32/I64/F16/BF16): write -> `SafeTensorsReader.Read<T>`/`Read` asserts data+shape (and bits where meaningful), `ReadDtypes` asserts dtype.
   - Mixed-order input produces deterministic (ordinal-sorted) header/data layout (verify by reading back and by comparing bytes for two differently-ordered inputs with same content).
   - Invalid inputs: duplicate name throws `ArgumentException`; null/whitespace name; null shape; null data; negative dimension; shape/data length mismatch; null path; null tensors arg.
   - Edge: empty tensor set writes valid safetensors readable back as empty map.
3. **Docs**: add a "Writing SafeTensors" section to `docs/SAFETENSORS.md` with a small usage example and the deterministic-order contract. Add `SafeTensorsWriter.cs` to `AGENTS.md` IO map line.

## Verification steps
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet build Nivara.slnx -c Release`
- Ask human before running tests; then targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SafeTensors"`
- Review branch changes and revise DocsCoveragePins if required (docs changed -> check doc/snippet/citation pins).
- G2: branch review as a whole + against this TODO before deleting TODO.

## Planned commits
1. `docs: plan SafeTensorsWriter follow-up in TODO.md` (this file)
2. `fix(io): write SafeTensors tensors in deterministic ordinal name order`
3. `test(io): add SafeTensorsWriter round-trip and validation coverage`
4. `docs(io): document SafeTensorsWriter usage and deterministic order`
5. (if needed) pin/docs fixup commit
6. `docs: remove TODO.md — plan executed` (only after G2 clear)

## GitHub issues log

- [ ] #1726 — SafeTensorsWriter: deterministic order, API expansion, and tests/docs (this work)
