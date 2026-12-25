# Plan: Probe CLBlast with Nivara-shaped GEMM/GEMV cases (issue #2021)

## GitHub issues log

- [ ] #2022 — CLBlast tuner cache / cold-start evaluation (already open; out of scope here, do not duplicate)
- [ ] #2023 — CLBlast DLL discovery, diagnostics, and fp64 contract (already open; out of scope here, do not duplicate)

No new issues yet. Create one immediately if execution finds deferred work, and record the number here. Do not hold follow-ups in memory.

## Problem

PR 2019 added `tests/Nivara.GpuProbe/OpenCl/ClBlastProbe.cs` (`clblast` mode). It proves raw P/Invoke S/D GEMM and S/D GEMV on small fixed shapes, all `bTransposed: false`.

That is not the managed/OpenBLAS call shape:

- `OpenBlasGemmProvider.CallSgemm` / `CallDgemm` pass `transB = Trans` and `ldb = k` when `bTransposed` is true. `GradKernels.MatMulTransposedB` and `TensorsHelper.MultiplyCore` (aRows > 1) use that flag.
- `TensorsHelper.MultiplyCore` with `bTransposed && aRows == 1` calls `IGemvProvider.Gemv(x, weights, y, n: bCols, k: aCols)`. Weights are row-major `[out, in]`. `BlasProbe` vocab is `K=768, N=30522` (in=768, out=30522).
- The probe's `RunBlasShapes` claims those BlasProbe shapes but runs GEMM with `bTransposed: false` and vocab GEMV as `n=768, k=30522` — the swapped orientation.

A wrong transpose or leading dimension must fail the probe, not print a quiet pass.

## Probe lifecycle

Step 0: an existing mode covers this. `tests/Nivara.GpuProbe` `clblast` already calls CLBlast S/D GEMM and S/D GEMV, and `RunGemmCase` already accepts `bTransposed` but no caller passes `true`. Extend that mode. Do not add a temp harness or a new project.

## Proposed changes

Probe-only. No `src/` integration. CLBlast stays off the host-span `IGemmProvider` / `IGemvProvider` seam (ADR-013).

### 1. Keep the small NoTrans smoke cases

Leave `RunSgemm` / `RunDgemm` / `RunSgemv` / `RunDgemv` as they are. They are the 2026-12-23 table in `docs/research/CLBLAST.md`. Do not retune those shapes in this change.

### 2. Replace the mislabeled BlasProbe-shape section

`RunBlasShapes` becomes the Nivara-shaped section. It must use the OpenBLAS call convention, not a similarly named but different layout.

GEMM, float, `bTransposed: true`, B stored `[n, k]`, `ldb = k`, A `NoTrans` `lda = k`, C `ldc = n`, alpha 1, beta 0:

| Name | m | k | n | Size | Verify |
|---|---:|---:|---:|---|---|
| small-t 64x128x96 | 64 | 128 | 96 | small | full + layout discriminant |
| batched-8x768 | 8 | 768 | 768 | medium | full (about 4.7e6 MACs) |
| square-256 | 256 | 256 | 256 | medium | sampled |
| square-512 | 512 | 512 | 512 | large | sampled |
| tall-1024x64 | 1024 | 1024 | 64 | large | sampled |

GEMV, float, RowMajor NoTrans, A `[n, k]`, `lda = k`, `xInc = 1`, `yInc = 1`. `n` is outputs (`bCols`), `k` is inputs (`aCols`):

| Name | n (out) | k (in) | Size | Verify |
|---|---:|---:|---|---|
| hidden-768 | 768 | 768 | medium | full |
| hidden-4096 | 4096 | 4096 | large | sampled |
| vocab-30522x768 | 30522 | 768 | large | sampled |

Also one small double transposed-B GEMM (`m=32, k=64, n=48`) so the fp64 skip path is exercised on the new convention. `CLBlastNoDoublePrecision` (-2044) stays SKIP, not FAIL. Do not treat a skip as a pass-without-note.

B for transposed GEMM is length `n * k`, filled by the existing generator. The CPU reference already indexes `b[col * k + p]` when `bTransposed` is true. Do not allocate `k * n` and pretend it is transposed.

### 3. Layout mismatch is a hard failure

For `small-t`, also compute the NoTrans reference (B interpreted as `[k, n]`). Fail, with a message that says layout mismatch, when the CLBlast result is within the float tolerance of that wrong reference, or closer to it than to the transposed reference. A caller that ignores `bTransposed` must not pass.

Status other than success, and other than the known unsupported fp64/fp16 codes, remains a thrown failure (exit 1 via the existing catch only for those unsupported codes). Do not catch a bad leading dimension and skip it.

Sampled large checks keep the existing 256-element sample, but the sample must use the transposed-B index. Print `full` or `sampled` so a sampled pass is not reported as a full proof. Full verification threshold for the Nivara-shaped section: `m * k * n <= 8_000_000` (covers batched-8x768; square-256 and larger stay sampled). The old small cases keep their current `2_000_000` cutoff.

### 4. Cold vs steady-state, and constraints

Keep one untimed-from-the-caller's-perspective cold call (it is timed and printed) before the `--rounds` steady samples. Label the median line `steady` so cold and steady are not just two unlabeled numbers.

Print the call convention once, before the Nivara-shaped section:

- Layout RowMajor (101). Transpose No=111, Yes=112.
- GEMM: A NoTrans lda=k; B Trans ldb=k when bTransposed, else ldb=n; C ldc=n; alpha=1 beta=0.
- GEMV: NoTrans, A `[n, k]` lda=k, incX=incY=1, alpha=1 beta=0. This is `MultiplyCore`'s single-row path, not `A^T`.
- Timed region starts at the CLBlast call and ends at `clFinish`. Buffer upload is outside the sample.
- fp64 is device-gated. Skip is not a layout pass.

Do not add tuner-cache or DLL-discovery work (#2022, #2023).

### 5. Document the run

After a Release `clblast` run on the local OpenCL GPU, update:

- `docs/research/CLBLAST.md` — new coverage table and a measured pass/fail + cold/steady table. Keep the 2026-12-23 small-case table. Prose paths only. No new `File.cs` symbol citations, so `DocsCoveragePins` citation counts do not move. No new `docs/*.md` file, so the document pin stays 62. Do not add a new `docs/*.md` link unless the pin is updated in the same commit.
- `tests/Nivara.GpuProbe/README.md` — the `clblast` bullet must say the mode covers transposed-B GEMM and the MultiplyCore GEMV orientation, not only NoTrans smoke shapes.

`docs/TODO.md` is scan-excluded. Adding it does not move pins.

## Verification

1. `dotnet build tests/Nivara.GpuProbe/Nivara.GpuProbe.csproj -c Release`
2. `dotnet run -c Release --project tests/Nivara.GpuProbe -- clblast --rounds 5` — required by the issue (results on at least one OpenCL GPU). Exit 0 with SKIP notes is success when the only skips are fp64. Exit 1 is a real failure to fix, not a doc edit.
3. At G2, if any scanned doc citation or reference count changed, update `DocsCoveragePins` in the same commit as that doc edit and say why. A pin that did not need to move is left alone.

No NUnit fixture covers this probe. Do not add a unit test that needs a GPU. The probe's own PASS/FAIL line is the gate.

## Planned commits

1. `docs: plan CLBlast Nivara-shaped probe cases in TODO.md`
2. `Extend clblast probe with transposed-B GEMM and Nivara GEMV shapes`
3. `Record CLBlast Nivara-shaped probe results` (README + `docs/research/CLBLAST.md`, after the run)
4. `docs: remove TODO.md — plan executed` (only after both G2 reviews clear)

## Blast radius

- `tests/Nivara.GpuProbe/OpenCl/ClBlastProbe.cs` — only caller is `Program.Main` mode `clblast`. No other symbol references the probe class.
- `tests/Nivara.GpuProbe/README.md` — reader-facing probe note, not in the docs citation scan.
- `docs/research/CLBLAST.md` — research record. In the document scan. Citation pins move only if a citation is added.
- No `src/` type, no public API, no package validation, no Silk kernel.

Downstream of the conventions being mirrored (read-only, not edited): `OpenBlasGemmProvider.CallSgemm`, `OpenBlasGemvProvider.Gemv`, `TensorsHelper.MultiplyCore`, `GradKernels.MatMulTransposedB`, `BlasProbe.GemmShapes` / `GemvShapes`.

## Cleared (G1)

Human cleared the plan with two amendments:

1. Timing is OpenBLAS versus CLBlast on the Nivara-shaped cases, not CLBlast alone. OpenBLAS is `NivaraBlas.EnterBlas(threadCount: 1, openBlasThreads: 1)` then internal `GradKernels.MatMulTransposedB`. `Nivara.GpuProbe` is added to core `InternalsVisibleTo` for that call (same friend pattern as `Nivara.SimdProbe`). One host call, not the hybrid row-parallel wrapper. CLBlast time still excludes upload and includes `clFinish`. Print both cold and steady, and the steady ratio. If the OpenBLAS DLL is missing, that column is UNAVAILABLE and CLBlast correctness still runs. An OpenBLAS numeric miss fails the probe.
2. Retarget the mislabeled section. Run the Release `clblast` probe on this GPU.

.NET 11 is shipped. `System.Numerics.Tensors` 11.0.0 has `Multiply` and no `MatrixMultiply` / `MatMul` / `Gemm` string in the assembly. The CPU reference stays the explicit loop. Do not call a BCL GEMM API that is not in that package.
