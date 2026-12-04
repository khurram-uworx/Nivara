# TODO — #1496 Silk fused-vs-split decode attention data (maxWG >= 1024 iGPU)

Issue: https://github.com/khurram-uworx/Nivara/issues/1496
Branch: `khurram/1496` (off `khurram/1635`, PR targets `khurram/1635`)
Milestone: 1.5.6 | Label: performance

> Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a tracked issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number in the GitHub issues log below. Do not rely on memory or wait until the end of the plan.

## Problem

Follow-up to #1467 / PR #1495. On the captured Intel Iris Xe iGPU (maxWG 512), the fused decode attention+O-proj path (`decode_gqa_attention_oproj_fused`) is ineligible for SmolLM (needs maxWG >= 576) and Qwen (needs maxWG >= 896), so the `--silk-kernels` #1467 section only reports split-path numbers. There is no measured fused-vs-split comparison on a device where fused is available.

The issue asks for a fused-vs-split sweep on a maxWG >= 1024 iGPU and a decision: confirm the capability gate is correct, or add a kvLen-gated heuristic if fused loses at large kvLen.

## Machine suitability (confirmed before plan)

- Device: Intel(R) Graphics (LENOVO 21SX0066GP, `PCI\VEN_8086&DEV_7DD1`, OpenCL 3.0 NEO, driver 32.0.101.8826)
- Max work-group size: **1024** (>= 1024 prerequisite met)
- Max compute units: 128; local memory: 65536 bytes
- Fused eligibility (`numHeads * AttentionGroupSize(64)`): SmolLM 9*64=576 <= 1024 ✅; Qwen 14*64=896 <= 1024 ✅
- Local-memory gate also passes (needed ~20 KB < 64 KB). A/C power plugged.

## Grounding (G1) — code-navigation facts (to be confirmed via microsoft-learn MCP before implementation)

Key symbols (code-memory MCP):
- `Nivara.Silk.SilkRuntime.CanFuseDecodeOproj(int,int)` — `src/Nivara.Extensions/Silk/SilkRuntime.cs:239-252` (gate: maxWG >= numHeads*AttentionGroupSize && local-mem check). `EnsureFusedDecodeOprojLocalMemory` at `:259-277`.
- `Nivara.Silk.SilkLauncher.DecodeGqaAttentionOproj(...)` (default) — `src/Nivara.Extensions/Silk/SilkLauncher.cs:745-759` (dispatch: fused if CanFuseDecodeOproj else split attention + GemmGemvAdd).
- `Nivara.Silk.SilkLauncher.DecodeGqaAttentionOproj(...)` (flash-decode overload) — `src/Nivara.Extensions/Silk/SilkLauncher.cs:768-789` (flash-decode Off delegates to default; On forces flash-decode split+reduce + GEMV, never fused).
- `Nivara.Silk.SilkLauncher.DecodeGqaAttentionOprojFused(...)` — `src/Nivara.Extensions/Silk/SilkLauncher.cs:794-817`.
- `Nivara.Silk.SilkKernels.DecodeGqaAttentionOprojFused` — `src/Nivara.Extensions/Silk/SilkKernels.cs:193`; `AttentionGroupSize=64` (`:54`); `MaxHeadDim=64` (`:72`).
- Perf sweep: `SilkKernelsGate.MeasureDecodeAttentionKvLen` — `tests/Nivara.PerformanceTests/SilkKernelsGate.cs:1875-1995` (wired to `--silk-kernels`, `tests/Nivara.PerformanceTests/Program.cs:1110`). Measures kvLen 128/512/2048/8192, SmolLM (9,3,64,576) + Qwen (14,2,64,896), 5 warmups / 10 interleaved rounds, reports fused vs split ms/tok/s + maxAbsDiff parity.
- Parity test: `Nivara.Tests.Gpu.SilkDecodeAttentionParityTests.DecodeGqaAttentionOprojFused_MatchesCpu_AcrossKvLens` — `tests/Nivara.Tests/Gpu/SilkDecodeAttentionParityTests.cs:82-155` (skips when device cannot fuse; kvLen {1,2,64,512,1024,4096}).
- Doc rule: `docs/SILK.md:440-475` §13d "Decode attention selection rule (#1467, #1497)" — capability-gated fused by default; flash-decode explicit; no silent kvLen auto-switch.

Blast radius (expected): **no production code change** if fused wins/ties. Possible (only if fused loses at large kvLen >= 2048): `src/Nivara.Extensions/Silk/SilkLauncher.cs` (selection in DecodeGqaAttentionOproj), `docs/SILK.md` §13d, and a new/adjusted parity/selection-boundary test under `tests/Nivara.Tests/Gpu/`. Perf harness already exists; no harness code change expected. Recording artefact under `release/vCurrent/` (mutable staging).

## Proposed changes

1. **Capture the sweep (evidence).** Run (human-approved / backgrounded, output captured) the canonical command:
   - `dotnet run -c Release --project tests\Nivara.PerformanceTests -- --silk-kernels`
   - Capture full output to `release/vCurrent/silk-kernels-<device>.txt` (e.g. `silk-kernels-intel-7dd1-maxwg1024.txt`) and record the #1467 section.
2. **Evaluate decision rule from measured data.**
   - If fused wins or ties across all kvLens (128/512/2048/8192) for both SmolLM and Qwen: **confirm** current `CanFuseDecodeOproj` capability gate is correct; no selection-code change.
   - If fused loses at large kvLen (>= 2048): add a kvLen-gated heuristic to `SilkLauncher.DecodeGqaAttentionOproj` (capability gate first, then kvLen threshold), document in `docs/SILK.md` §13d, and add a parity/selection-boundary test.
3. **Record evidence in docs.** Update `docs/SILK.md` §13d with the measured outcome (device, maxWG, fused-vs-split result summary, decision = confirmed / heuristic). Keep wording factual/measured.
4. **Verify parity on this capable device.** Run the existing fused parity test (`DecodeGqaAttentionOprojFused_MatchesCpu_AcrossKvLens`) on this maxWG-1024 machine (it should no longer skip). Ask before running tests.
5. **Branch review / DocsCoveragePins.** Review branch as a whole + against this plan (G2). Revise `DocsCoveragePins` only if citation counts / cited-doc counts actually change (doc edit may add no new `file:line` citations; confirm).

## Verification steps

- [ ] Confirm machine capability (done above; maxWG=1024).
- [ ] Run `--silk-kernels` sweep (Release) and capture artefact under `release/vCurrent/`.
- [ ] Read/confirm the `=== decode attention + O-proj by kvLen (#1467) ===` section shows fused+split for SmolLM/Qwen and parity maxAbsDiff.
- [ ] (Ask before running) `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkDecodeAttentionParityTests"` on this capable device.
- [ ] (Ask before running) targeted tests if any code change is made.
- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before committing code/doc changes.
- [ ] If docs changed: run Docs namespace tests (`FullyQualifiedName~Nivara.Tests.Docs`) and confirm DocsCoveragePins still accurate.
- [ ] G2: review branch as a whole + against this TODO before deleting TODO.

## Planned commits

1. `docs: plan #1496 fused-vs-split decode attention sweep in TODO.md` (this file)
2. `perf: record #1496 fused-vs-split decode attention sweep on maxWG 1024 iGPU` (artefact under release/vCurrent + SILK.md §13d evidence note; plus any selection-rule code change ONLY if data requires it — split into separate commit if so)
3. `docs: remove TODO.md — plan executed` (only after G2 clears)

(If the data forces a heuristic code change, split commit 2 into: code+test commit, then evidence/docs commit.)

## GitHub issues log

- (none yet)
