# TODO: Close INT4 parity gaps on PR #2040 (issue #2037)

## GitHub issues log

- (none)

## Problem

PR #2040 completed INT4<->INT8 kernel/launcher wiring for #2037, but GPU tests were skipped (no OpenCL in prior env) and some new INT4 kernels lack dedicated parity tests (`GemmNtResidualInt4`, `Conv2dBackwardInputInt4`, `GemmEpilogueInt4`/bias/relu/add dispatcher). Need to validate on real GPU and close coverage gaps on the same branch.

## Plan

1. Run targeted Silk INT4/LoRA parity tests on real GPU; fix any failures (layout/dispatch/numeric).
2. Add dedicated GPU parity tests for `GemmNtResidualInt4`, `Conv2dBackwardInputInt4`, and `GemmEpilogueInt4` (bias/relu/add) mirroring INT8 patterns.
3. Run targeted tests again; fix issues.
4. Update docs only if needed (no doc/citation count change expected). Run format/build.
5. Review branch against TODO (G2), remove TODO, push update, update PR comment with real GPU test results.

## Verification

- `dotnet build Nivara.slnx -c Release`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkGemmGemvLoraTests|FullyQualifiedName~SilkLoraDecodeFusionParityTests|FullyQualifiedName~SilkInt4KernelParityTests|FullyQualifiedName~SilkInt4ConstructionParityTests"`

## Blast radius

- `tests/Nivara.Tests/Gpu/SilkInt4KernelParityTests.cs` (new tests / fixes)
- Possible fixes in `src/Nivara.Extensions/Silk/SilkKernels.cs` / `SilkLauncher.cs` / `SilkLoraDecodeOps.cs` only if GPU run exposes a defect.
