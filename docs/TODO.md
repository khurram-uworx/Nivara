# Issue 1903 follow-ups — SilkSpaceOps gaps (PR #1989)

## GitHub issues log

- (none yet)

## Decisions (G1, user-confirmed)

- "go with all" gaps 1-5.
- Library must not silently fall back CPU/GPU; offer knobs and document recommended shapes. No fallback for n>4096 in SilkSpaceOps (remove CPU fallback).
- Gap 3: expose low-level building blocks on SilkSpaceOps (Gram + distances from gram + RBF from gram).
- Gap 4: add GPU top-k selection kernel (per-row k-th from gram) so knn/membership selection runs on GPU.
- Gap 5: remove n>4096 CPU fallback; support large n on GPU (chunked Gram / bounded memory where practical) with docs guidance.

## Benchmark evidence (gap 1)

Command (run, authorized): `dotnet run -c Release --project tests/Nivara.PerformanceTests -- --spaceops-silk`
Output: `release/vCurrent/spaceops-silk-bench.txt` (Intel(R) Graphics, .NET 11.0.1, X64).

Results (median ms, cpu/silk ratio): Silk wins all measured shapes (1.42x-7.14x).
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

Observation: smallest margin knn n=1024,d=128 (1.42x). No measured shape where CPU wins. Docs should guide shape selection.

## Planned commits

1. docs: plan SpaceOps Silk follow-ups in TODO.md (done)
2. feat: SilkSpaceOps no-fallback + public Gram/distance/RBF building blocks + frame overloads
3. feat: GPU top-k kernel for knn/membership (SilkKernels/SilkLauncher/SilkSpaceOps)
4. sample: wire SilkSpaceOps into SpaceOpsAIFunctions, RagSpaceOpsTools, NivaraVdm --space-ops-tools
5. docs: record benchmark evidence + shape guidance (SPACEOPS/SILK) + DocsCoveragePins if needed
6. docs: remove TODO.md — plan executed

## Verification

- `dotnet build Nivara.slnx -c Release`
- targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkSpaceOps|FullyQualifiedName~SpaceOps|FullyQualifiedName~Silk"`
- docs tests after docs change (ask before full suite)
- format verify
- pack both packages

## Reminder

Create GitHub issues immediately for deferred/out-of-scope follow-ups and log here.
