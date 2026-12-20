# Issue 1903 follow-ups — SilkSpaceOps gaps (PR #1989)

## GitHub issues log

- (none yet)

## Problem

PR #1989 delivered SilkSpaceOps (Gram+distances/RBF/batched MMD, knn/membership with CPU heap,
fallback for n>4096). Follow-up gaps to close on the same branch:

1. Record benchmark evidence (human-run authorized) for n=512/1024,d=128/384/768.
2. Wire Silk opt-in into remaining SpaceOps samples (`SpaceOpsAIFunctions`, `RagSpaceOpsTools`,
   `NivaraVdm --space-ops-tools`).
3. Expose public low-level building blocks (Gram/distances/RBF) — API decision required.
4. GPU top-k selection kernel for k-NN/membership.
5. `n > 4096` GPU distance path without materializing full n*n matrix.

## Benchmark evidence (gap 1)

Command (run, authorized): `dotnet run -c Release --project tests/Nivara.PerformanceTests -- --spaceops-silk`
Output: `release/vCurrent/spaceops-silk-bench.txt` (Intel(R) Graphics, .NET 11.0.1, X64).

Results (median ms, cpu/silk ratio):
- knn n=512  d=128 cpu=59.473  silk=9.003  ratio=6.61x
- mmd n=512  d=128 cpu=42.687  silk=14.639 ratio=2.92x
- knn n=512  d=384 cpu=20.015  silk=5.409  ratio=3.70x
- mmd n=512  d=384 cpu=49.104  silk=15.139 ratio=3.24x
- knn n=512  d=768 cpu=40.446  silk=6.638  ratio=6.09x
- mmd n=512  d=768 cpu=67.948  silk=16.011 ratio=4.24x
- knn n=1024 d=128 cpu=28.813  silk=20.273 ratio=1.42x
- mmd n=1024 d=128 cpu=138.257 silk=48.809 ratio=2.83x
- knn n=1024 d=384 cpu=85.867  silk=19.837 ratio=4.33x
- mmd n=1024 d=384 cpu=205.420 silk=53.452 ratio=3.84x
- knn n=1024 d=768 cpu=171.469 silk=24.010 ratio=7.14x
- mmd n=1024 d=768 cpu=285.347 silk=57.118 ratio=5.00x

Observation: Silk wins across all measured #1903 shapes (1.42x-7.14x). Smallest win is knn n=1024,d=128
(1.42x) — still positive but closest to overhead-dominated; no measured shape where CPU wins.

## Proposed changes

Gap 2 (samples):
- `SpaceOpsAIFunctions.CreateAll(SilkRuntime? runtime = null)` (optional; default CPU). When runtime
  provided, knn/membership/mmd tools call `SilkSpaceOps`; nearest/choice/leave-one-out remain CPU.
- `RagSpaceOpsTools.CreateAll(..., SilkRuntime? runtime = null)` and overload: use SilkSpaceOps for
  membership/outlier/shift when runtime provided.
- `NivaraVdm --space-ops-tools --silk` wires runtime into `CreateAll`.
- Update sample README/SPACEOPS docs note as needed.

Gap 3 (public low-level blocks) — DECISION NEEDED:
- Option A: expose `Gram(...)`, `PairwiseSquaredEuclideanDistances(...)`, `PairwiseCosineDistances(...)`,
  `RbfKernelFromGram(...)` as public static methods on `SilkSpaceOps`.
- Option B: keep internal (minimal API) and expose only higher-level ops.
- Also confirm return types (float[] gram row-major? double[] distances?) and null/validation behavior.

Gap 4 (GPU top-k) — DECISION/RISK:
- New OpenCL kernel(s) + SilkLauncher methods + SilkKernels source entries. Needs parity with CPU
  bounded max-heap result. More surface/risk; may not pay off given current wins already good.
- Alternative: keep CPU heap (current), document as intentional.

Gap 5 (n>4096 GPU) — DECISION/RISK:
- Chunked distance computation (process rows in blocks) to avoid n*n allocation while still using
  GPU Gram for blocks. Requires design that preserves exact selection semantics.
- Alternative: keep CPU fallback (current, bounded, correct).

## Verification

- `dotnet build Nivara.slnx -c Release`
- targeted tests (ask before running): `dotnet test ... --filter "FullyQualifiedName~SpaceOps|FullyQualifiedName~Silk"`
- docs tests after docs change
- format verify

## Blast radius

- Gap 2: samples + sample tests only; no package public API change.
- Gap 3: Nivara.Extensions public API (PublicAPI.Unshipped) if chosen.
- Gap 4/5: Silk kernels/launcher/runtime surface (internal) + new tests; higher risk.

## Planned commits

1. docs: plan SpaceOps Silk follow-ups in TODO.md
2. docs: record SpaceOps Silk benchmark evidence
3. sample: wire SilkSpaceOps into SpaceOpsAIFunctions and RagSpaceOpsTools
4. feat/docs/tests for gap 3/4/5 as approved
5. docs: remove TODO.md — plan executed

## Reminder

As each task executes, if you find deferred work or a concern outside this plan, create a GitHub
issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the
GitHub issues log above.
