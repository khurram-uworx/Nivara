# Plan: #2024 — SilkRuntime.Dispose native AV (CL.Finish) on Intel Iris Xe 31.0.101.5333

## GitHub issues log

- [ ] #2024 — SilkRuntime.Dispose native AV (`CL.Finish`) on Intel Iris Xe 31.0.101.5333 during GPU tests (this plan)

## Problem

Issue #2024 reports a process-fatal native access violation (`0xC0000005`) during `SilkRuntime.Dispose()` on Intel(R) Iris(R) Xe Graphics (driver 31.0.101.5333, 2024-02-21, Windows 11 Pro 10.0.26200, .NET 11.0.101):

- Stack: `Silk.NET.OpenCL.CL.Finish(IntPtr)` -> `Nivara.Silk.SilkRuntime.Dispose()`
- Affected tests (crash on Dispose; no parity/training assertion failure observed before crash):
  - `Nivara.Tests.Gpu.SilkDistilBertTrainerTests.TrainableLayerCount_ClampsNegativeAndOversized`
  - `Nivara.Tests.Gpu.SilkLlamaLoRATrainerParityTests.ForwardAndTrainStep_SyntheticWeights_Int8Quantized_LossFinite`
  - `Nivara.Tests.Gpu.SilkLlamaLoRATrainerParityTests.RealCheckpoint_Qwen05B_LoraQv_ForwardLossParitySmoke`
  - `Nivara.Tests.Gpu.SilkLlamaLoRATrainerParityTests.RealCheckpoint_SmolLM135M_LoraQv_ForwardLossParitySmoke`
- Same suites passed on Intel(R) Graphics driver 32.0.101.8991 (Windows 10.0.26300).

The crash site is `src/Nivara.Extensions/Silk/SilkRuntime.cs:748` (`cl.Finish(queue)`), added by commit `21b90aec` (#1150) to fix the opposite driver failure: on Intel Arc 140T, `clReleaseCommandQueue` AV'd when a queue was never flushed. The #1150 fix drains before release with `cl.Finish(queue)` and commented "no-op on an empty in-order queue and is the standard pre-release step".

The two drivers impose conflicting requirements:
- Arc 140T (#1150): ReleaseCommandQueue AVs on never-flushed queue -> needs drain/flush before release.
- Iris Xe 31.0.101.5333 (#2024): `clFinish` AVs natively -> cannot call Finish.

Because the #2024 failure is a native AV, managed `try/catch` cannot catch it.

## Grounding (G1)

- Code-memory symbols (sql/get_edit_context): `SilkRuntime` (`src/Nivara.Extensions/Silk/SilkRuntime.cs:30-834`), ctor `132-215`, `Finish()` `630-635`, `Release(nint)` `677-682`, `Dispose()` `723-758`. Trainer disposes release owned buffers via `runtime.Release()` only (`SilkDistilBertTrainer.Dispose` `661-672`, `SilkLlamaLoRATrainer.Dispose` `945-955`); they do not dispose runtime. No indexed relationship edges for `SilkRuntime.Dispose()`.
- Test disposal order is safe: `using (runtime) using (trainer)` / `using var runtime; using var silk;` => trainer disposed before runtime.
- Queue is used even in the "trivial" clamp test (`Make()` constructs trainer, which uploads weights via blocking `EnqueueWriteBuffer`), so this is not limited to never-used queues.
- #1150 root cause as recorded: "access-violate on clReleaseCommandQueue for a queue that was never flushed" (commit 21b90aec comment). The missing condition was "flushed", not "finished/waited".
- Microsoft Learn / OpenCL semantics grounding to confirm before implementation: `clFlush` issues previously queued commands to device (flushes command-queue) vs `clFinish` blocks until all previously queued commands complete; both ensure commands have been issued. Need to confirm which satisfies "never flushed" queue-release hazard on OpenCL and whether Flush is the safer pre-release step.

## Proposed changes

### Decision (needs human confirmation before implementation)

Preferred fix: replace `cl.Finish(queue)` in `Dispose()` with a best-effort `cl.Flush(queue)`.

Rationale:
- Directly addresses #1150's stated root cause ("never flushed") by flushing the queue before release.
- Avoids `clFinish`, which AVs natively on Iris Xe 31.0.101.5333 (#2024) and is stronger than required for the release-safety goal.
- `clFlush` is non-blocking and should not deadlock; return status should be ignored in Dispose (best-effort drain/flush; release still attempted).

Risk / assumption (must be called out):
- Assumes #1150's Arc 140T driver required "flushed" (Flush sufficient), not "completed" (Finish required). This cannot be verified in this environment. If Arc required Finish specifically, this regresses #1150.
- Native AV cannot be caught by managed try/catch, so keeping Finish is not safe on the affected Iris Xe driver.

Alternative considered (if human prefers): env-gated drain mode (`NIVARA_SILK_DISPOSE_DRAIN=flush|finish|none`, default `flush`) to preserve an escape hatch. This adds a small API-surface-adjacent behavior knob (env var) but reduces regression risk.

**Ask human:** accept `Flush`-only default in Dispose (preferred, minimal), or add env-gated drain mode?

### Code changes (after decision)

1. `src/Nivara.Extensions/Silk/SilkRuntime.cs` `Dispose()`:
   - Replace `cl.Finish(queue)` with best-effort `cl.Flush(queue)`.
   - Update comment to record both #1150 (needs flush before release on some drivers) and #2024 (Finish AVs natively on Iris Xe 31.0.101.5333) so the next change does not reintroduce either failure.
   - Keep release order: kernels/program/event -> flush queue -> release queue -> release context.
   - Do not throw from Dispose on flush failure (best-effort).

2. No change to public `SilkRuntime.Finish()` (explicit synchronization API; callers that need completion still call it).

3. Tests (GPU-gated, but also verify compilation in normal build):
   - Add a small regression test in `tests/Nivara.Tests/Gpu/` (or existing Silk runtime tests if present) that constructs and disposes `SilkRuntime` without running kernels / after minimal use, and asserts no exception (managed path). Note: this cannot prove absence of native AV on affected driver, but it pins the #1150/#2024 disposal shape and runs on GPU-capable environments.
   - Do not add flaky timing assertions.

## Blast radius

- Files/components: `src/Nivara.Extensions/Silk/SilkRuntime.cs` only (Dispose path). Public `Finish()` unchanged.
- Downstream callers: every Silk runner/session/trainer that disposes `SilkRuntime` (many; see grep for `runtime.Dispose()` / `new SilkRuntime()` in `src/Nivara.Extensions/Silk/` and tests). Behavior change is limited to disposal drain semantics (Flush vs Finish) — no data-path/kernel-dispatch change.
- Risk: driver-specific regressions (#1150 Arc vs #2024 Iris Xe). No CI coverage for affected GPUs (CI excludes GPU category / lacks these devices).
- Tests covering area: GPU tests under `tests/Nivara.Tests/Gpu/*Silk*` (Category=Gpu, not in default filtered CI run). Existing `SilkDistilBertTrainerTests.TrainableLayerCount_ClampsNegativeAndOversized` is the named repro for #1150/#2024 shape.

## Verification steps

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before committing).
- Ask human before running tests.
- Targeted build: `dotnet build src/Nivara.Extensions/Nivara.Extensions.csproj -c Release`.
- Targeted tests (if human confirms): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkRuntime|FullyQualifiedName~SilkDistilBertTrainerTests.TrainableLayerCount_ClampsNegativeAndOversized"` (GPU tests may skip on machines without OpenCL GPU; that is expected).
- Full filtered suite not run unless human asks (AGENTS.md rule).

## Planned commits

1. `docs: plan #2024 SilkRuntime dispose drain in TODO.md`
2. `fix(silk): flush queue before release in SilkRuntime.Dispose` (code + comment + any regression test) — only after human confirms drain decision
3. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## Notes

- Native AV is process-fatal; cannot be asserted in managed tests on affected driver.
- Do not use `#`-style list numbering in PR/issue comments. Use `-`/`1.`/`Step ...`.
- User requested push + PR after implementation; still follow confirmation/skill gates for test runs and for the G1 decision.

## Reminder

As each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the GitHub issues log — don't rely on memory or wait until the end of the plan.
