# Plan: #2043 follow-ups (same branch/PR #2048)

## GitHub issues log

- (none yet)

## Problem

PR #2048 delivered the prefill probe and adopted a bitwise-safe INT8 SIMD path, but left gaps:
- INT4 prefill SIMD remains near-neutral (~0.99x captured) because nibble unpack/dequant dominates; probe has a dequant-row+TP tail candidate but no unpack-focused candidate.
- Probe ergonomics are slow for human-run CPU sweeps (fixed 7 rounds * fixed iters, all shapes) — caused "gazillion runs" friction.
- Benchmark record is partial (stopped after 3 shape groups).

## Proposed changes

1. **Probe ergonomics (`tests/Nivara.SimdProbe/Int8Int4PrefillMatmulProbe.cs`, `Program.cs`, `README.md`)**
   - Add `--quick` (fewer rounds/iters) and optional `--shapes <csv>`/`--max-shapes <n>` filter so human runs are fast by default when requested.
   - Keep default behavior unchanged unless flags passed; document flags.

2. **INT4 unpack-focused candidate (probe + maybe kernel only if bitwise+faster)**
   - Add an INT4 candidate that keeps flat k-order/no-FMA but reduces unpack overhead (branchless nibble decode into contiguous temp row, then same separate TP multiply/add tail). Verify bitwise.
   - Only adopt into `Int4Block32Kernels` if human-approved benchmark shows measurable win and bitwise equality.

3. **Benchmark record**
   - Re-run quick/full enough benchmark with `--quick` (human approved already for running benchmarks) and update README/PR with captured numbers.

## Blast radius

- `tests/Nivara.SimdProbe/Int8Int4PrefillMatmulProbe.cs`, `tests/Nivara.SimdProbe/Program.cs`, `tests/Nivara.SimdProbe/README.md`
- maybe `src/Nivara/AutoDiff/Nn/Int4Block32Kernels.cs` (only if proven win + bitwise)
- Existing parity tests: `Int8Block32KernelsTests`, `Int4Block32KernelsTests` (must stay green).

## Verification

- `dotnet build tests/Nivara.SimdProbe/Nivara.SimdProbe.csproj -c Release`
- `dotnet run -c Release --project tests/Nivara.SimdProbe -- int8-int4-prefill --correctness`
- targeted tests (ask before running): INT8/INT4 kernel tests
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`

## Planned commits

1. `docs: plan #2043 follow-ups in TODO.md`
2. `test: add quick/filter options to int8-int4 prefill probe`
3. `test: add INT4 branchless-unpack prefill probe candidate` (+ kernel swap only if proven)
4. `docs: record #2043 follow-up benchmark evidence`
5. `docs: remove TODO.md — plan executed`
