# Drop MicroGpt Silk support (CPU-only faithful Karpathy sample)

## GitHub issues log

- [ ] #1995 — Drop Silk support from MicroGpt; keep MicroGpt as the faithful Karpathy .NET runtime/native-only (CPU/AutoDiff) implementation. (NivaraGpt retains Silk GPT support.)

## Problem

Issue #1995 documents MicroGpt's current `--silk` path as a real but architecture-bridged implementation (BatchedTransformer/TinyShakespeare trainer/session bridge, batched/epoch semantics) rather than a faithful Karpathy per-position MicroGpt path. The requested direction (this task) is to drop Silk support from MicroGpt altogether: Silk GPT support exists in NivaraGpt, and MicroGpt should remain the faithful Karpathy .NET runtime/native-only reference.

Direction note: #1995's original body proposes making MicroGpt Silk faithful; this plan intentionally takes the opposite, explicit product decision. Issue hygiene (close/repurpose/comment) to be handled as part of PR/issue follow-up.

## Proposed changes

1. **`samples/MicroGpt/Program.cs`**
   - Remove Silk-only usings (`Nivara.Samples.Chat.Transformer`, `Nivara.Silk`, `Nivara.AutoDiff.Serialization`); keep `Nivara.Samples` (`SampleArgs`).
   - Remove Silk-only args/state (`epochs`, `batchSize`, `useSilk`, `--epochs/--batch-size/--silk`) and their validation/help text.
   - Remove `useSilk` validation block and the `RunSilk(...)` dispatch.
   - Remove dead CPU-reject options that only point to Silk (`--save/--load`) and their rejects; keep `--dump-weights` (CPU-only, supported).
   - Delete `RunSilk`, `GenerateSilk`, `SampleFromLogits`.
   - Make help/header describe the faithful Karpathy CPU-only reference (no Silk).

2. **`samples/MicroGpt/MicroGpt.csproj`**
   - Remove `Nivara.Extensions` ProjectReference (no longer used). Keep `Nivara` and `Nivara.Samples`.

3. **`samples/MicroGpt/README.md`**
   - Remove `--silk/--epochs/--batch-size/--save/--load` surface; document CPU-only `--steps` flow.
   - State explicitly: MicroGpt is the faithful Karpathy per-position .NET/AutoDiff runtime reference (CPU-only by design); Silk GPT path lives in NivaraGpt.

4. **Tests / contract gates**
   - `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs`: rework `NivaraGpt_MicroGpt_SilkParityContract_SourceTokensPresent` so NivaraGpt still asserts native Silk contract, while MicroGpt asserts CPU-only/no-Silk contract (no `--silk` tokens, no Silk runner/trainer/Extensions refs; README has no `--silk`). Rename test accordingly.
   - `tests/Nivara.Tests/Gpu/SilkGptSampleParitySmokeTests.cs`: keep shared-bridge infra coverage but remove/rename MicroGpt-sample-branded smoke (`MicroGptStyleSilkPath...`) / update class summary so it does not claim MicroGpt sample Silk support. Do not regress NivaraGpt/shared TinyShakespeare bridge coverage.

5. **Docs (source of truth)**
   - `docs/SILK-PARITY.md`: mark MicroGpt row as CPU-only / Not supported (by design) for `--silk` with rationale (faithful Karpathy per-position CPU/AutoDiff reference; Silk GPT support lives in NivaraGpt). Update NivaraGpt/MicroGpt residual bullet to NivaraGpt-only (or split) without claiming MicroGpt Silk.
   - `docs/SILK-PARITY-EVIDENCE.md`: split NivaraGpt/MicroGpt section so MicroGpt is CPU-only/no-Silk-claim (intentional exception) and NivaraGpt evidence remains.
   - `tests/Nivara.Tests/Docs/DocsCoveragePins.cs`: update only if citation/reference counts actually change; extend arithmetic comment, do not bump blindly.

## Blast radius

- **Code:** only `samples/MicroGpt/*` (Program.cs, csproj, README). No `src/` library changes. No shared Silk infra changes (`SilkTinyShakespeare*`, `SilkNivaraGpt*`, `BatchedTransformer`, `NivaraChat`).
- **Tests:** `SilkParityContractGateTests` (CI-safe, default filter) and `SilkGptSampleParitySmokeTests` ([Category("Gpu")], manual/gated). No other tests reference MicroGpt silk behavior.
- **Docs:** `docs/SILK-PARITY.md`, `docs/SILK-PARITY-EVIDENCE.md` (+ possible DocsCoveragePins arithmetic if counts move).
- **Risk:** small CLI surface break for MicroGpt `--silk/--save/--load/--epochs/--batch-size` (intentional). NivaraGpt and shared Silk runtime unaffected.

## Verification

- `dotnet build samples/MicroGpt/MicroGpt.csproj -c Release`
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkParityContractGateTests|FullyQualifiedName~SilkGptSampleParitySmokeTests"` (confirm contract gate passes; GPU smoke may skip without OpenCL)
- Docs gate (docs changed): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Manual sanity: `dotnet run --project samples/MicroGpt -c Release -- --steps 20 --samples 2` works; `--silk` is rejected as unknown option.

## Planned commits

1. `docs: plan dropping MicroGpt Silk support in TODO.md` (this file)
2. `Remove Silk path from MicroGpt sample` (Program.cs + csproj + README)
3. `Update MicroGpt Silk parity contracts and docs` (tests + SILK-PARITY docs + pins if needed)
4. `docs: remove TODO.md — plan executed` (after G2 reviews clear)

## Reminder

As each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the GitHub issues log above. Do not rely on memory or wait until plan end.
