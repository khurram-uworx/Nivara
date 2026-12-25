# Benchmark evidence for #1986, #1987, #1988

Sequential capture of the missing v1.5.8 inference rows, after the Laya rc=1 blocker is diagnosed and the Silk device-line interpolation bug is fixed. Staging artefacts go to `release/vCurrent/`. This is not a release cut: do not write `release/v1.5.9/` and do not touch `release/v1.5.8/`.

The human named the branch (`khurram/benchmarks`) and instructed: implement this plan, push, and open the PR when the work is sorted. That instruction overrides the skill default of "never push / ask before PR". Targeted tests and the PR test plan are also pre-approved. The full `dotnet test` suite is still not launched unprompted.

## GitHub issues log

- [ ] #1986 — capture missing inference rows (distilbert_sst / modernbert / laya / smollm / qwen) into `release/vCurrent/` and refresh docs from those artefacts
- [ ] #1987 — fine-tuning Silk capture prints a placeholder device string; fix interpolation and rerun
- [x] #1988 — reproduced rc=1 on both commands as `Model file not found: samples\data\laya\model.safetensors` (BLAS registration succeeded). After `hf download convaiinnovations/laya ...`, both gates exited 0 on AC power (BatteryStatus=2). Silk device line: `Intel(R) Graphics | OpenCL driver 32.0.101.8991 | Intel(R) Corporation`. BLAS native medians were ~120–180 s/question; that is the capture, not a second rc=1.
- [ ] Capture — `release/run-benchmarks.cmd`'s `dotnet run` restore fails on this machine with MSB4181 and no logged NuGet error, then leaves `project.assets.json` without a `net11.0` target. Reproduced with cwd at the repo root. A direct `dotnet run` outside the runner succeeds. The evidence capture therefore invokes the already-built Release DLLs (`dotnet <dll> <args>`), which is `dotnet run -c Release --no-restore --no-build` and cannot re-enter that restore. Arguments otherwise match the runner. Do not commit the failed-attempt artefacts. Follow-up: runner restore failure is a suggestion for the human, not an issue until they OK it.

Follow-ups discovered during execution are listed here. Per the human's closing instruction, suggestions are shared at the end and filed only after an explicit OK — do not open speculative follow-up issues during the run.

## Problem

v1.5.8 inference evidence is mixed-provenance.

- `inference-cpu` is fresh but stops at MiniLM / DistilBERT; `distilbert_sst` was skipped for missing weights. No ModernBERT, Laya, SmolLM, or Qwen Nivara rows.
- `inference-silk` and `inference-blas` were carried from v1.5.7 because both legs failed at the Laya command (rc=1). The failure path deleted the partial captures, so there is no stderr. The carried files contain MiniLM / DistilBERT only.
- `release/v1.5.8/nivarafinetuning.txt` prints `Device: trainer.DeviceDescription` because the format string is missing braces. `SilkRuntime.DeviceDescription` already returns `name | OpenCL driver {version|unavailable} | vendor`.

Same-session rule: CPU / BLAS / Silk / PyTorch numbers that will be compared must come from one capture after the fixes. Do not ratio against v1.5.8 or v1.5.5. Previous numbers become `(carried)` or `—`.

## Root-cause notes (pre-diagnosis)

Both failing runner commands default to native precision (`Program.cs` sets `precision = "native"` for Laya when `--precision` is omitted):

- `laya --silk benchmark` loads `SafeTensorsLoader.Read<Half>` and opens `GpuSeamFactories.LayaFp16`.
- `laya benchmark --blas --threads 2 --blas-threads 1` registers OpenBLAS first, then takes `Laya.Run<float, Half>`.

`RunBenchmark` / `RunBenchmarkGpu` return 0 on success, so rc=1 is an earlier return or an unhandled exception. The mixed F32 `temperature [3]` tensor is a documented narrow (`ConvertF32` → `CreateChecked`); do not treat that as the bug without stderr. This machine's last recorded OpenCL driver is Intel `32.0.101.8991`, which is F16-kernel sensitive. Silk and BLAS may be two different rc=1s. Diagnose from a short Release repro; do not guess the fix, and do not switch the canonical command to `--precision f32`.

The interpolation bug is also on the capture paths this run will print: `Laya.Narrow.cs` (native Silk benchmark) and `Qwen.cs` `RunBenchmarkSilk`. Fix every literal `session.DeviceDescription` / `trainer.DeviceDescription` in the same commit so the new artefacts are auditable.

Runner gaps:

- `inference-cpu` has no `laya benchmark`.
- `pytorch-refs` has no distilbert_sst script. `samples/NivaraInference/Python/distilbert_sst_benchmark.py` exists and is local-files-only.
- Vision PyTorch refs stay carried. No slowdown ratio. Human did not opt in.

`qwen --silk --plain benchmark` hits the same method as `qwen --silk benchmark`. Leave the duplicate; the artefact must match the canonical runner.

## Proposed changes

1. Short Release repros of the two Laya commands, output under the session temp dir, not `release/vCurrent/`. Fix the actual cause:
   - Missing weights: `hf download convaiinnovations/laya ...` as documented in `samples/NivaraInference/README.md`. No CLI change unless the message is not actionable.
   - OpenBLAS registration failure: record the blocker if `lib/libopenblas.dll` is absent. Do not fabricate a BLAS row. Fix code only if the DLL is present and registration still fails.
   - Silk F16 program-build failure: fix the kernel (portable scalar loads; no `vload4` over `ushort*`) and add a targeted test.
   - Any other exception: fix that site and pin it with a regression test.
2. Brace the device-description format strings. No new OpenCL API.
3. Add `laya benchmark` to the CPU leg and `python distilbert_sst_benchmark.py` to `pytorch-refs` (`pytorch-distilbert-sst.txt`). Smoke-check `release/run-benchmarks.cmd --help` (exit 2).
4. Preflight weights (laya, distilbert_sst, modernbert, smollm, qwen, minilm, distilbert, mobilenet_v2, resnet18), OpenCL, OpenBLAS, and `python`/torch. Download missing distilbert_sst / laya weights with the documented `hf download` commands. A missing file currently returns 1 and fails the leg. Do not hand-edit a `SKIPPED` line into an artefact.
5. Only after both Laya commands exit 0, one background sequential runner, no timeout, no polling:

```powershell
cmd /c release\run-benchmarks.cmd Current --legs inference-cpu,inference-silk,inference-blas,pytorch-refs,finetuning
```

Do not run `core`, `incident`, the 1M legs, or `embeddinggemma2`.

6. Refresh docs only from the new artefacts: `docs/DISTELBERT.md`, `docs/MODERNBERT.md`, `docs/LAYA.md`, `docs/SMOLLM.md`, `docs/QWEN.md`, `docs/VISION.md` (CPU rows only), `samples/NivaraInference/README.md` (summary only), `samples/NivaraFineTuning/README.md`. Run `python release/check-benchmark-rules.py`. EmbeddingGemma2 docs stay on the v1.5.8 fresh row.
7. Review the branch, revise `DocsCoveragePins` if a citation or document count moved, delete this file only after both G2 reviews clear, then push and open the PR. Test the PR test plan and fix what it finds. Conclude the PR in the style of recent concluded PRs (see #1898 / #1899 if recent ones are thin).

## Blast radius

- Sample print sites: `samples/NivaraFineTuning/Program.cs`, `samples/NivaraInference/Laya.cs`, `Laya.Narrow.cs`, `Laya.Train.cs`, `Qwen.cs`, `ModernBert.Narrow.cs`. Callers are the CLI dispatch in `Program.cs`. No public package surface.
- Laya fix: unknown until the repro. Likely `samples/NivaraInference` dispatch/load, `src/Nivara.Extensions/Silk/` session or kernel open, or an environment prerequisite. Downstream: `release/run-benchmarks.cmd` Silk and BLAS legs, `docs/LAYA.md`. If a public Silk kernel or loader contract changes, package validation and `PublicAPI.*.txt` come into scope — stop and ask before a public break.
- Runner: `release/run-benchmarks.cmd` only. No test currently pins the command list (searched). Help-path exit 2 is the parse gate.
- Docs: the files listed above, plus `DocsCoveragePins` if citations or top-level `docs/*.md` counts move. `docs/TODO.md` is scan-excluded.
- Artefacts: `release/vCurrent/` only.

## Verification

- Runner smoke: `cmd /c release\run-benchmarks.cmd --help` exits 2.
- Laya repro exits 0 on both commands before the long run.
- Targeted tests for whatever the Laya fix touches, plus `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before each code commit. Ask is already granted for the PR test plan; do not launch the unfiltered suite.
- After docs change: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- `python release/check-benchmark-rules.py` before the docs commit.
- Long run is human-approved by the message that left plan mode. Background, no timeout, sequential, no polling.

## Planned commits

1. `docs: plan benchmark capture for #1986 #1987 #1988`
2. Laya rc=1 fix (message names the actual cause) + regression test if it is a code defect
3. `Fix Silk device-description interpolation in benchmark captures`
4. `Add missing Laya CPU and distilbert_sst PyTorch commands to the benchmark runner`
5. `Record vCurrent inference and fine-tuning benchmark artefacts` (only real output)
6. `Refresh benchmark docs from the vCurrent capture`
7. Any review-fix commits, then `docs: remove TODO.md — plan executed`

Code commits land before the long run so a failed capture does not mix with uncommitted fixes.
