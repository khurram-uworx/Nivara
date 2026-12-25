# Plan: Close the CLBlast probe gaps on PR 2055

## GitHub issues log

- [ ] #2022 — CLBlast auto-tuner cache and cold start (addressed here, do not open a duplicate)
- [ ] #2023 — CLBlast DLL discovery, diagnostics, and fp64 contract (addressed here, do not open a duplicate)

The sampled-large-shape gap is the rest of #2021, not a new issue.

## Problem

PR 2055 left three gaps:

1. square-512, tall-1024x64, hidden-4096, and vocab GEMV are checked at 256 samples. A wrong corner can still pass.
2. #2022: first-call cost is large and moved between processes. The issue names `CLBlastCache`. The 1.7.0 C header has no such type. It has `CLBlastClearCache` (in-memory compiled-kernel cache) and `CLBlastFillCache(device)`.
3. #2023: discovery, missing-DLL / no-GPU / no-fp64 behavior, and where a future backend would live, are only partly written down.

## Proposed changes

Probe and research doc only. No public type. No `src/` product backend.

### 1. Full reference for every Nivara-shaped case

Replace the `8_000_000` MAC cutoff. Every Nivara-shaped GEMM/GEMV computes a full expected buffer before the timed calls.

Float GEMM uses `TensorPrimitives.Dot` per output, which matches the transposed-B storage (`b[col * k, k]`) and is the same accumulation `MultiplyCore` uses. Rows may run in `Parallel.For`. The non-transposed discriminant for large shapes stays a labeled sample: a full wrong-layout reference is not required once the right-layout check is full, and the small-t case plus the synthetic guard still execute the full discriminant.

Double stays on the existing scalar reference. Those shapes are small.

Print `full` for every Nivara-shaped correctness line. Delete the sampled helpers if nothing calls them.

### 2. #2022 cache finding, measured in the probe

Declare `CLBlastClearCache`. After the smoke sgemm steady samples, clear the in-memory cache and time one more sgemm. Print that sample as `after CLBlastClearCache`.

Do not call `CLBlastFillCache` on the default path. The header says it pre-initializes every kernel. That would make every probe run pay for kernels this mode never uses.

Do not delete the Intel OpenCL driver cache.

Document the finding from the header plus this measurement:

- There is no cache-path argument in the 1.7.0 C API. `CLBlastCache` does not exist.
- `CLBlastClearCache` only drops the in-process compiled-kernel cache.
- A later process in the same session was already warm (first sgemm cold 59.5 ms, versus 6720 ms in the previous process). That survival is outside CLBlast's in-memory cache.
- Recommended default for a future backend: none. Do not invent a Nivara cache directory. An explicit `CLBlastFillCache` warmup is opt-in, not the default.

### 3. #2023 contract, written down

Add a contract section to `docs/research/CLBLAST.md`:

- Discovery order, matching the probe: repo-root `lib/clblast.dll` relative to the executable, then the working directory, then beside the executable.
- Missing DLL or no OpenCL GPU: exit 2 and a message that names what was missing. Not a numeric failure.
- fp64: `CLBlastNoDoublePrecision` (-2044) is SKIP, not FAIL. A pass on Intel Graphics does not mean every device has fp64.
- Future placement: no public entry point in this change. A later backend is an Extensions implementation of the device-buffer seam, not `Nivara.Silk` and not `IGemmProvider`. No public name until that implementation exists.

Print the discovery order and the fp64 skip rule once in the probe header so a log without the doc still states the contract.

## Verification

1. `dotnet build tests/Nivara.GpuProbe/Nivara.GpuProbe.csproj -c Release`
2. `dotnet run -c Release --project tests/Nivara.GpuProbe -- clblast --rounds 5` — exit 0, every Nivara-shaped line says `full`, and the ClearCache line is present.
3. Update the measured table in `docs/research/CLBLAST.md` from that run. Keep the previous table as the sampled-era record, or replace it and say it was superseded, in one edit.
4. Docs filter if the doc edit adds a citation or a docs link. Otherwise leave `DocsCoveragePins` alone.

## Planned commits

1. `docs: plan CLBlast probe gap closure in TODO.md`
2. `Prove every Nivara-shaped CLBlast case in full`
3. `Measure CLBlastClearCache and record the discovery contract`
4. `docs: remove TODO.md — plan executed`

## Blast radius

`tests/Nivara.GpuProbe/OpenCl/ClBlastProbe.cs` and `docs/research/CLBLAST.md`. README only if the sampled sentence is now false. No public API. `Program.Main` remains the only caller.

## Resolutions (user directed this gap closure on copilot/2021)

- Full proof, not a new issue.
- #2022 and #2023 are closed by probe evidence and the research contract, not by a product backend.
- ADR-013 already places any future CLBlast code on the device-buffer seam. This change does not name a public type.
