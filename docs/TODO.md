# TODO — #1860 Vision (MobileNetV2/ResNet18) CPU↔Silk parity + model Torch gates

## GitHub issues log

- [ ] #1860 — parent issue: CPU↔Silk numeric model-level parity gate for MobileNetV2/ResNet18, model-level Torch reference gate, aligned sample compare surface + release evidence bundle.

## Problem

Vision models are the last family in `docs/SILK-PARITY-EVIDENCE.md` without a numeric model-level oracle:

- `Gpu/SilkVisionTorchParityTests`: shared kernel-level Torch parity only (15 tests).
- `Gpu/SilkVisionRealCheckpointEndToEndTests`: real-checkpoint Silk load/forward, finite/deterministic logits, expected class count; explicitly **not** CPU↔Silk numeric parity (CPU models sample-only, not test-referenced) and not a model Torch gate.
- `samples/NivaraInference/Program.cs` `RunMobileNetV2SilkCompare`/`RunResNet18SilkCompare` and `InferenceCompare.RunCompare` print logits but never compare them, and always return exit 0.
- Torch compare scripts exist (`samples/NivaraInference/Python/mobilenet_compare.py`, `resnet18_compare.py`) but write to inconsistent, gitignored paths; no committed Torch reference fixture.

Environment: local `samples/data/{mobilenet_v2,resnet18}/model.safetensors` and tracked `samples/data/compare_input.bin` exist; OpenCL device available per prior evidence; Python 3.12 + Torch 2.13.0+cpu + safetensors 0.8.0 installed. Note the driver-sensitive F16 kernel warning in AGENTS.md: debug real `SilkRuntime` build failures rather than assuming "no OpenCL GPU".

## Proposed changes

1. Move the CPU vision reference models (`samples/NivaraInference/MobileNetV2.cs`, `ResNet18.cs`) into `samples/Nivara.Samples/` (namespace `Nivara.Samples`; keep `internal` and rely on the existing `InternalsVisibleTo` for `NivaraInference` and `Nivara.Tests`). Add a shared tensor-conversion helper for F32→BFloat16/Half vision weights; update `using`s in `samples/NivaraInference/Program.cs` and `InferenceCompare.cs` without changing behavior.
2. Add `tests/Nivara.Tests/Gpu/SilkVisionRealCheckpointParityTests.cs` `[Category("Gpu")]`: real-checkpoint F32 CPU (`MobileNetV2`/`ResNet18`) vs `SilkMobileNetV2Session`/`SilkResNet18Session` logits parity on the shared `samples/data/compare_input.bin`. Assert length, finite, scaled residual `max |silk−cpu|/(1+|cpu|) <= measured bound`, argmax agreement; print maxAbs/maxRel/argmax and checkpoint SHA256. Ignore cleanly when OpenCL/checkpoint/input missing.
3. Narrow (BF16/FP16) bounded parity tests for the same models using the existing native Silk narrow runner constructors and the shared conversion helper; CPU reference stays F32 and the tolerance is a separately measured, documented weight-quantization/summation-order bound. F16 program builds must be diagnosed with `tests/Nivara.GpuProbe -- silk-runtime` if they fail.
4. Add reproducible Torch logits generator (extend existing Python compare scripts with an explicit output path) and commit `samples/data/torch-comparison/vision_mobilenet_v2_logits.bin` / `vision_resnet18_logits.bin` from the real checkpoints + `compare_input.bin`. Record Torch version, checkpoint SHA256, input SHA256, command in docs. Add GPU-gated tests for CPU↔Torch and Silk↔Torch against those fixtures, with explicit checkpoint-hash mismatch reporting.
5. Upgrade the existing NivaraInference `--silk compare` modes into a numeric oracle: run CPU reference + Silk on the same input, print maxAbs/maxRel/argmax/precision/tolerance/`GATE: PASS|FAIL`, report Torch fixture parity when present, and return non-zero on failure. Add validated `--tolerance <x>` (positive float; default per precision), align CPU compare logits path to `samples/data/<model>/compare_logits_cs.bin`, update help/README.
6. CI-safe contract gates: extend `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` (source tokens for vision oracle/tolerance/exit-code/docs) and `InferenceCliArgumentTests.cs` (tolerance parsing/rejects, compare reaches model load) without changing `SupportedModes`/`SilkModes` or the README support matrix.
7. Docs/evidence: update `docs/SILK-PARITY.md` + `docs/SILK-PARITY-EVIDENCE.md` vision rows, `docs/VISION.md`, `samples/NivaraInference/README.md`, and `release/vCurrent/silk-parity-evidences/vision-inference.md` (test table, oracle command, measured tolerance contracts, provenance, captured metadata). Keep top-level docs count/citations stable; run `DocsCoveragePins` review before deleting this plan.

## Verification

- Build: `dotnet build Nivara.slnx -c Release`.
- Local GPU (Release, targeted): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkVisionRealCheckpointParityTests|FullyQualifiedName~SilkVisionRealCheckpointEndToEndTests"`; capture TRX/log under `release/vCurrent/silk-parity-evidences/vision-inference/`.
- CLI oracle smoke: `dotnet run --project samples/NivaraInference -c Release -- mobilenet_v2 --silk compare`; same for `resnet18`, and narrow variants; expect GATE PASS and exit 0.
- CI-safe: targeted `SilkParityContractGateTests`, `InferenceCliArgumentTests` filters; `Nivara.Tests.Docs` namespace (docs changed).
- Formatting: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.
- No full suite unless explicitly requested.

## Planned commits

1. `docs: plan #1860 vision CPU/Silk parity in TODO.md`
2. `refactor: share CPU vision reference models with tests`
3. `test(gpu): add real-checkpoint CPU↔Silk vision logits parity gate`
4. `test(gpu): add narrow BF16/FP16 vision Silk parity gates`
5. `test(gpu): add model-level Torch logits fixtures and gates`
6. `feat(cli): make vision --silk compare a numeric parity oracle`
7. `test: pin vision parity CLI contract in CI-safe gates`
8. `docs: record vision parity gates, tolerances and evidence`
9. `docs: remove TODO.md — plan executed`

## Blast radius

- `samples/Nivara.Samples` gains two internal vision model types + a tensor conversion helper: already referenced by `Nivara.Tests` and `NivaraInference` (IVT). No public package API changes (no `PublicAPI.txt`/package validation impact).
- `samples/NivaraInference` compare paths change to fail loudly and gain a `--tolerance` flag; mode tables and support matrix stay unchanged, but CLI tests and README help must follow.
- New GPU-category tests are excluded from CI/CD; CI-safe source-token/CLI-argument tests cover the CLI contract.
- Docs rows and staging evidence change; top-level doc count and symbol citation counts must be re-verified via `DocsCoveragePins`.

## Deferred work / issues log policy

If a limitation or follow-up is discovered during execution (e.g. driver-specific F16 failures, checkpoint provenance gaps), create a GitHub issue immediately with `gh issue create --repo khurram-uworx/Nivara` and add it to the GitHub issues log above; do not hold it in memory.
