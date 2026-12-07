# TODO: SafeTensors Reader/Writer refactor (issue #1692, branch khurram/1692b)

## Problem
- Issue #1692: add SafeTensors writer (symmetric to reader) plus shared validation/helpers for tensor bundles; keep interop behavior and API compatibility considerations.
- Current state (on khurram/1692): `SafeTensorsLoader` lives in `src/Nivara/AI/SafeTensorsLoader.cs` (core, `Nivara.AI`) after promotion.
- User direction: **SafeTensors Reader/Writer should live in `Nivara.IO`** beside other Reader/Writers (`NivaraNvzReader/Writer`, `NivaraNpzReader/Writer`); **`SafeTensorsLoader` in `Nivara.AI`** remains a thin helper layer for model loaders.

## Proposed changes (high level)
1. **Move/introduce format I/O in `Nivara.IO`** (`namespace Nivara.IO`):
   - Add `SafeTensorsReader` (public) with existing read behavior (path/bytes, generic + F32, `ReadDtypes`, memory-mapped file path). Move parsing/mmap/widening logic from current `SafeTensorsLoader`.
   - Add `SafeTensorsWriter` (public) for `.safetensors` (header JSON + raw data). Define a clear input model and deterministic tensor write order (decide: preserve insertion order vs sort by name; document + test). Implement validation (unique names, non-empty names, shape/length consistency, supported dtypes) with clear errors.
   - Add shared validation helpers in `Nivara.IO` as needed (reusable for reader/writer and future artifact work).
2. **Keep `SafeTensorsLoader` as thin helper in `Nivara.AI`**:
   - Refactor to delegate to `Nivara.IO.SafeTensorsReader/Writer` (and/or provide model-oriented conveniences). Preserve existing `Nivara.AI.SafeTensorsLoader` public surface where practical (or document break if we choose clean break — see open questions).
3. **Public API files**: move/adjust `PublicAPI.Unshipped.txt` entries (core `Nivara`) so format I/O types live under `Nivara.IO`; adjust `Nivara.AI` entries for the helper.
4. **Consumers**: update any in-repo call sites if API names change (e.g. `SafeTensorsLoader` → helper still present? or renamed). Also `Nivara.Extensions/AI` code (`BertModel`, `EmbeddingGemma2CpuSession`) currently uses `SafeTensorsLoader` in `Nivara.AI` — decide whether helper remains `SafeTensorsLoader` (delegating) to minimize churn.
5. **Docs**: update `docs/SAFETENSORS.md`, `AGENTS.md` “Where to look”, and note placement change vs old #1692 text.
6. **Tests**: cover reader/writer round-trip, dtype/shape/name cases, invalid inputs (duplicates, mismatched lengths, unsupported dtypes), and ensure existing `SafeTensorsLoader*Tests` still behave (via helper or updated expectations).

## Blast radius (G1)
- **Files/symbols touched**: new files under `src/Nivara/IO/` (`SafeTensorsReader.cs`, `SafeTensorsWriter.cs`, validation helpers), refactor `src/Nivara/AI/SafeTensorsLoader.cs`, edits to `src/Nivara/PublicAPI.Unshipped.txt`, possibly `docs/SAFETENSORS.md`, `AGENTS.md`, tests under `tests/Nivara.Tests/AutoDiff/*SafeTensors*` and any benchmarks.
- **Downstream**: `Nivara.AI` helper consumers (`Nivara.Extensions/AI/BertModel.cs`, `EmbeddingGemma2CpuSession.cs`), tests, perf benchmark `SafeTensorsLoadBenchmark.cs`. Core `Nivara` assembly gains IO types in `Nivara.IO` namespace for SafeTensors.

## Verification steps (plan)
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Build: `dotnet build Nivara.slnx -c Release`
- Targeted tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SafeTensorsLoader"` (and any new SafeTensors writer tests)
- Ask human before running longer test suites

## Planned commits (iterative)
1. `docs: plan SafeTensors Reader/Writer in Nivara.IO (TODO)`
2. Refactor: extract SafeTensors format I/O to `Nivara.IO` (`SafeTensorsReader`/helpers), keep `Nivara.AI.SafeTensorsLoader` as thin wrapper; adjust PublicAPI.
3. Add `SafeTensorsWriter` in `Nivara.IO` + validation helpers + tests.
4. Docs updates (`docs/SAFETENSORS.md`, `AGENTS.md`) as needed.

## Open questions (to resolve during G1/implementation)
- Clean break vs `[Obsolete]` shim for any renamed public API? (Default: prefer minimal churn; keep `SafeTensorsLoader` in `Nivara.AI` as thin wrapper/delegator.)
- Sync-only first (match current) or add async now?
- Writer tensor order: preserve input order vs sort by name (pick + document + test).
- Exact input model for `SafeTensorsWriter.Write(...)` (dictionaries of arrays + shapes + dtype tags; must be memory-conscious).

## Assessment / follow-ups (add to TODO / consider issues)
- `MappedFileReader<TResult>` (in `Nivara.IO.SafeTensorsReader`): designed for memory-mapped, zero-copy reads of a single contiguous file buffer (SafeTensors layout). **Nvz/Npz are different:** Nvz reads a manifest + block streams (optionally buffered); Npz uses `ZipArchive` over streams. A direct “mapped file reader” API is not an obvious fit for their structured container formats. If we later want memory-mapped optimizations for Nvz/Npz, it would require format-specific design (e.g. memory-map payload sections), not a drop-in reuse of this delegate.
- `MappedFileWriter`? Not introduced here (SafeTensors writing is header+contiguous payload; can be done via streams/FileStream). A generic mapped writer is generally more complex/error-prone than needed for these formats today.
- If you want, create follow-up GitHub issues to evaluate: (a) whether any Nvz/Npz hot paths benefit from memory mapping, and (b) whether a shared low-level “file-backed span reader” abstraction is worth it (likely no for Npz/Zip; maybe narrow cases for Nvz). Record outcomes in issues rather than expanding scope in #1692.

## GitHub issues log
- #1692 — IO P2: SafeTensors writer and tensor payload primitives (this work)

## Notes
- Branch: `khurram/1692b` off `khurram/1692`. PR target: `khurram/1692`.
