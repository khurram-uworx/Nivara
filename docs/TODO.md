# TODO — #1812 GGUF base-model reader infrastructure

## Problem / goal

Issue #1812: factor reusable GGUF v3 container parsing (header/metadata/tensor directory/alignment/data offsets) for base-model loading without regressing LoRA GGUF support. Base-model Q4_K_M loading (#1813+) needs to parse 1D/2D tensors and tensor types beyond the LoRA subset.

## Planned changes

1. **Plan + grounding (G1)**
   - Confirm GGUF container symbols/relationships via code-memory (`GgufLoraAdapterIO.ReadCore/ReadTensors/ReadMetadataValue/GetAlignment`).
   - Grounding: no new .NET/Tensor API; GGUF format behavior already evidenced by existing LoRA reader/tests and locked Task 1 artifact. Microsoft-learn not applicable.
   - Blast radius: `src/Nivara.Extensions/AI/GgufLoraAdapterIO.cs` (internal refactor), new internal reader type, new tests. No public API change.

2. **Add generic GGUF container reader**
   - New internal `GgufReader` (or similar) in `src/Nivara.Extensions/AI/` exposing container parse primitives:
     - header (magic/version/tensorCount/kvCount) with clear errors
     - metadata KV reading (reuse existing value parsing semantics)
     - tensor directory parsing (name, nDims, dims, type, offset) — generic (no LoRA 2D-only restriction)
     - alignment/dataStart computation
     - raw tensor byte read primitive (bounds-checked seek/read)
   - Keep `GgufValueType`, `GgufTensorInfo`, `GgmlType` usable by both paths (shared).

3. **Refactor `GgufLoraAdapterIO.ReadCore/ReadTensors` to use generic reader**
   - Container parsing delegated to generic reader.
   - LoRA-specific constraints remain in LoRA path: adapter metadata validation, 2D-only LoRA tensors, supported LoRA tensor decode types, LoRA name/slot mapping, NVA round-trip.
   - No behavior change intended for LoRA load/save.

4. **Tests**
   - Existing GGUF LoRA tests stay green (no edits unless required by unavoidable message drift).
   - Add focused base-model container parsing tests (GGUF v3): header/metadata/tensor dir/alignment/dataStart; 1D tensor entry parseable; bad magic/version/truncation errors include context.
   - Run targeted GGUF tests.

5. **G2 review + cleanup**
   - Review branch vs TODO and as a whole.
   - DocsCoveragePins revision not expected (no top-level docs change) but confirm.
   - Remove TODO after G2 clears.

## Blast radius

- `src/Nivara.Extensions/AI/GgufLoraAdapterIO.cs` — refactor to delegate container parsing.
- New internal file under `src/Nivara.Extensions/AI/` for generic reader/types (if split).
- New test file under `tests/Nivara.Tests/AutoDiff/` or nearby.
- No public API, no src/Nivara core changes.

## Verification

- `dotnet build Nivara.slnx -c Release` (or targeted projects) if needed.
- Targeted tests (ask/confirm as needed): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GgufLoraAdapterIOTests|FullyQualifiedName~GgufLoraAdapterReferenceInteropTests|FullyQualifiedName~GgufReader"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before push.

## Planned commits

1. `docs: plan #1812 GGUF base-model reader infrastructure`
2. `refactor: extract generic GGUF container reader` (code + LoRA delegation)
3. `test: cover GGUF base-model container parsing` (if split; else combined with refactor)
4. `docs: remove TODO.md — plan executed`

## GitHub issues log

- [ ] #1812 — GGUF base-model reader infrastructure (this task)
- [ ] #1813 — will consume generic reader for Q4_K/Q5_0/Q6_K/Q8_0 decode + Qwen mapping (next)
