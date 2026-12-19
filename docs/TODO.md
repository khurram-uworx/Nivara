# #1866 — NivaraClassifier CPU/Silk parity contract, gate and knob alignment

## GitHub issues log

- [ ] #1978 — created during execution: consolidate duplicated sample CLI process helpers (`ClassifierCliArgumentTests`, `SilkCliParitySmokeTests`, `GpuClassifierCliParityTests`) into one shared utility.
- [ ] #1973 — pending, out of scope: true INT8 compute kernels, real-device BF16/FP16/INT8 evidence rerun and release promotion. Documented boundary only; do not close or partially implement.
- [ ] #1859 — closed; delivered the CLI parity oracle, precision/quant knobs, native `.ntcw` bundle and narrow runtime building blocks. Baseline for this work.
- [ ] #1977 — merged; explicit `--silk` only (no `--auto-silk`), no silent CPU fallback. Baseline for this work.

As each task executes, if we find deferred work or a concern outside this plan, create a GitHub issue immediately with `gh issue create --repo khurram-uworx/Nivara` and record its number here. Do not rely on memory or wait until the plan finishes.

## Problem

Issue #1866 is open but its gap text is stale: PR #1972 (#1859) already shipped the NivaraClassifier CLI CPU↔Silk numeric oracle, `--precision f32|bf16|fp16`, `--quantization none|int8-block32`, narrow BF16/F16 runtime kernels, and the versioned `.ntcw` native weight bundle. PR #1977 made `--silk` explicit. What genuinely remains:

1. **No checkpoint/model-id parity contract.** `RunParity` uses seeded random weights; no artifact or hash is recorded in human/JSON output. `docs/SILK-PARITY-EVIDENCE.md` still records "no checkpoint/model-id parity contract" (#1837).
2. **The parity "gate" is source-token-only.** `SilkParityContractGateTests.NivaraClassifier_ParityCommandContract_SourceTokensPresent` and `NivaraClassifier_KnobContract_SourceTokensPresent` grep files; `ClassifierCliArgumentTests` pins only two guards. Nothing executes the CLI oracle and asserts its JSON result.
3. **Knob/description drift.** `docs/SILK-PARITY.md` marks classifier precision/quant `N/A` in the cross-sample knob matrix and its rows 43/51/99/116 plus `docs/SILK-PARITY-EVIDENCE.md` still claim "F32 only / quant N/A / native N/A / BF16-FP16 not implemented", contradicting the README and source.

## Proposed changes (decisions confirmed with the human)

- **Scope:** residual contract + gate + alignment. Keep the existing oracle; do not rework its comparison semantics.
- **Artifacts:** add `--checkpoint <Nivara JSON model>` to `parity`, keep seeded weights as default, emit `modelId` + SHA-256 + `source` in human and JSON output.
- **Knobs:** keep actual names/values (`f32|bf16|fp16`, `none|int8-block32`); document them as explicit sample-specific exceptions in the cross-sample contract. No aliases or renames.
- **Gate:** new `[Category("Gpu")]` NUnit fixture that spawns the real CLI parity command and asserts JSON/exit code; `Assert.Ignore` without OpenCL. CI-safe guard/contract tests stay device-free.
- **#1973 boundary:** conv BF16/F16 runtime is documented as wired; INT8 compute stays explicitly unsupported and is left to #1973. No device/driver evidence capture or release-claim promotion.

### Files and shape

- `samples/NivaraClassifier/Program.cs` — `Options.CheckpointPath`, `--checkpoint` parsing/guards, `RunParity` checkpoint branch (load model + tokenizer, derive CPU ref and GPU weights from the artifact, take shape from artifact), SHA-256/`modelId`/`source` fields, accurate native-format line.
- `tests/Nivara.Tests/Samples/ClassifierCliArgumentTests.cs` — CI-safe guard cases for parity/precision/quant/checkpoint rejections (exit 2 + message).
- `tests/Nivara.Tests/Gpu/GpuClassifierCliParityTests.cs` (new) — GPU-gated CLI oracle gate across modes/precisions, INT8 loud failure, checkpoint case, measured per-dtype tolerances.
- `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` — extend CI-safe tokens for new guards and JSON fields.
- `docs/SILK-PARITY.md`, `docs/SILK-PARITY-EVIDENCE.md`, `samples/NivaraClassifier/README.md` — one authoritative contract (commands/modes/knobs/dtypes/artifacts), reconciled rows and residuals, new gate/evidence entry.

### Blast radius

- Narrow: one sample CLI (`NivaraClassifier`), three test files, three docs. No core library or GPU kernel changes.
- Downstream: `SilkParityContractGateTests` (doc/README/source tokens), `ClassifierCliArgumentTests` (CLI help/guards), docs snippet/citation pins. No public API change, so no `PublicAPI.*.txt` or package validation impact.
- Tests covering the area: `SilkParityContractGateTests`, `ClassifierCliArgumentTests`, `Gpu/GpuText*ClassifierTests`, new `GpuClassifierCliParityTests`.

## Verification steps

- `dotnet build Nivara.slnx -c Release`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- CI-safe targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkParityContractGateTests|FullyQualifiedName~ClassifierCliArgumentTests"`
- GPU local: `dotnet test ... -c Release --filter "FullyQualifiedName~GpuClassifierCliParityTests"` (`[Category("Gpu")]`, ignored without OpenCL)
- Docs snippet gate: `EveryGatedBlock_CompilesWithoutErrors` if any fenced C# changes (avoid adding fences).
- Review `DocsCoveragePins` after doc edits; adjust only the arithmetic if counts legitimately move.
- Full suite only with human approval, with `Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu`.

## Planned commits

1. `docs: plan #1866 classifier parity contract in TODO.md`
2. `docs: reconcile classifier Silk parity contract with CLI and source`
3. `feat(cli): add checkpoint model-id to classifier parity oracle`
4. `test: pin classifier parity guards and checkpoint contract`
5. `test(gpu): add automated classifier CLI parity gate`
6. `docs: record classifier parity gate and checkpoint evidence`
7. Fix commits as G2 review finds; `docs: remove TODO.md — plan executed` only after both reviews clear.
