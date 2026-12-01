# Plan: Issue #1589 — Silk inference parity evidence for SmolLM, Qwen, MobileNetV2, ResNet18

## Problem

Issue [#1589](https://github.com/khurram-uworx/Nivara/issues/1589) (follow-up from #1569) reports evidence gaps in `docs/SILK-PARITY-EVIDENCE.md` and `docs/SILK-PARITY.md` for four inference matrix rows:

- **SmolLM (causal LM)**: row is TBD; no dedicated SmolLM inference parity evidence map for claimed modes (default/generate/benchmark/profile), KV-cache, quant/flash-decode, and precision/native paths.
- **Qwen2.5 (causal LM)**: row is TBD; missing full mode/precision/quant/flash-decode evidence map; existing GPU tests/probes not tied to release-evidence bundle.
- **Vision: MobileNetV2, ResNet18**: rows are best-effort but lack row-level evidence split, fixture provenance, and device metadata; release artifact capture missing.

Acceptance criteria:
- Rows have explicit evidence/gap status; no undocumented release claim.
- Material missing tests/evidence tracked or implemented.
- Release artifact metadata template applied for any release-claim evidence.

## Grounding / sources

- Issue: `gh issue view 1589 --repo khurram-uworx/Nivara`
- Docs: `docs/SILK-PARITY.md`, `docs/SILK-PARITY-EVIDENCE.md`, `docs/SMOLLM.md`, `docs/QWEN.md`, `docs/VISION.md`, `docs/SILK.md`, `docs/LORA.md`, `AGENTS.md`, `RELEASING.md`
- Code-memory MCP symbol navigation: `SilkSmolLMSession`, `SilkSmolLMGpuRunner`, `SilkQwenSession`, `SilkQwenGpuRunner`, `SilkMobileNetV2Session`, `SilkMobileNetV2GpuRunner`, `SilkResNet18Session`, `SilkResNet18GpuRunner`.
- Existing tests/probes (read/grep):
  - SmolLM: `tests/Nivara.Tests/SmolLM/SilkSmolLMParityTests.cs` (`[Category("Gpu")]`, 3 tests; 3rd also `[Category("Performance")]`), `tests/Nivara.Tests/SmolLM/SilkSmolLMBf16ParityTests.cs` (`[Gpu]`), `tests/Nivara.Tests/SmolLM/SmolLMSyntheticSmokeTests.cs` (`[TestFixture]`, no Gpu category), `tests/Nivara.Tests/Inference/SmolLMNativeCheckpointTests.cs`.
  - Qwen: `tests/Nivara.Tests/Qwen/SilkQwenParityTests.cs` (`[Gpu]`, 3 tests; 3rd Performance), `tests/Nivara.Tests/Qwen/SilkQwenKvCacheTests.cs` (`[Gpu]`), `tests/Nivara.Tests/Qwen/SilkQwenBf16ParityTests.cs` (`[Gpu]`, 2 tests), `tests/Nivara.Tests/Qwen/SilkQwenToolsWeatherLoopTests.cs` (`[Gpu]`, real checkpoint, skips if missing), `tests/Nivara.Tests/Qwen/QwenSyntheticSmokeTests.cs` (no Gpu category), plus CPU/fixture tests (`QwenToolCallParserTests`, `QwenChatTemplateTests`, `QwenToolsWeatherLoopTests`, `QwenToolsNivaraLoopTests`, `QwenDistillStudentParityTests`, `Inference/QwenNativeCheckpointTests`, `AutoDiff/QwenInstructParityTests`).
  - LoRA/shared: `tests/Nivara.Tests/Gpu/SilkLlamaLoRATrainerParityTests.cs` (`[Gpu]`, synthetic + 2 `[Explicit, Category("Gpu")]` real-checkpoint smokes), `tests/Nivara.Tests/Gpu/SilkLoraDecodeFusionParityTests.cs` (`[Gpu]`, 10 tests incl BF16/INT8/gate-up-down/QKV+RoPE), `tests/Nivara.Tests/Gpu/SilkGemmGemvLoraTests.cs` (`[Gpu]`, 6 tests), `tests/Nivara.Tests/Silk/SilkLoraAdapterLoaderTests.cs` (default CI).
  - Vision: `tests/Nivara.Tests/Gpu/SilkVisionTorchParityTests.cs` (`[Gpu]`, 15 kernel-level tests vs PyTorch fixtures in `samples/data/torch-comparison/`, generated per header by `samples/NivaraTorch/gen_reference.py`).
  - Probes: `tests/Nivara.PerformanceTests/QwenDecodeAttentionProbe.cs` (console, human-run); other Silk probes listed in `SILK-PARITY-EVIDENCE.md`.
- CLI surface: `samples/NivaraInference/Program.cs` (`SupportedModes`, `SilkModes`, precision/native/flash-decode/synthetic flags). SmolLM modes default/benchmark/generate/profile/ab; Silk excludes ab. Qwen modes default/tools/benchmark/profile/distill; plain prompt option; `--no-kv-cache` tools path only; distill requires F32 widened; fp16 rejected for qwen; native/bf16 rules per docs.

## Proposed changes

1. **Update `docs/SILK-PARITY-EVIDENCE.md` (primary)**
   - Expand **SmolLM (causal LM)** row (currently line ~55) into an explicit evidence map: claimed modes (default/generate/benchmark/profile; ab non-Silk by design), KV-cache, quant/INT8 opt-in, flash-decode, precision/native paths (f32/bf16/native, fp16 rejection), synthetic-weights support. Map existing tests/probes to each area with file, category, CI policy, hardware/checkpoint assumptions, and evidence/gap status. Explicitly state what is not a release claim.
   - Expand **Qwen2.5 (causal LM)** row (currently ~56) with explicit mode matrix (default/tools/benchmark/profile/distill/plain; no-kv-cache tools path), KV-cache, quant/INT8 opt-in, flash-decode, precision/native paths (f32/bf16/native, fp16 rejection, distill F32 requirement), tool-loop, distill fixtures. Map `SilkQwenParityTests`, `SilkQwenKvCacheTests`, `SilkQwenBf16ParityTests`, `SilkQwenToolsWeatherLoopTests`, relevant CPU/fixture tests, LoRA tests, `QwenDecodeAttentionProbe`. Mark real-checkpoint/tool-loop acceptance as device/checkpoint-specific, not release-certified bundle.
   - Split **Vision MobileNetV2** and **ResNet18** rows (currently ~58-59) with model-specific evidence. Make clear `SilkVisionTorchParityTests` is shared kernel-level Torch parity (conv2d/bn/relu/relu6/maxpool/adaptiveavgpool) generated from `samples/NivaraTorch/gen_reference.py` into `samples/data/torch-comparison/`; it is not a MobileNetV2/ResNet18 end-to-end model parity gate. Document fixture provenance, regen, device metadata requirements, and model-level evidence/gaps (VISION compare claim, NivaraInference benchmark/image commands, absence of model-level Torch fixture gate).
   - Add **release-evidence artifact metadata template** for Qwen/SmolLM/vision (and reusable generally): command/filter, commit SHA, date, OS, .NET SDK (`global.json`), GPU device/driver/OpenCL, checkpoint/model provenance or “synthetic only”, warmup/iters, raw output paths, pass/fail/skips. State human-run rule (AGENTS.md), no polling, stage in `release/vCurrent/`, promote to `release/vX.Y.Z/`.
   - Update gap summary table to reflect what #1589 closes (doc/evidence mapping) and what remains tracked (missing automated gates / release bundles / model-level vision parity etc.). Add follow-up issue refs for any material gap not already tracked.

2. **Update `docs/SILK-PARITY.md` for consistency**
   - Keep SmolLM/Qwen as **TBD** and MobileNetV2/ResNet18 as **Supported (best-effort / documented limits)** unless evidence becomes complete. Refresh evidence/gap notes and #1589 references. No undocumented release claim.
   - Update CLI inventory rows for smollm/qwen/mobilenet_v2/resnet18 with evidence pointers to the expanded SILK-PARITY-EVIDENCE rows.

3. **Track material missing tests/evidence**
   - If any gap lacks a focused issue, create it during execution (`gh issue create --repo khurram-uworx/Nivara`) and record in GitHub issues log. Do not overclaim by marking TBD rows Supported.

4. **DocsCoveragePins / doc gates (if required)**
   - No new `docs/*.md` file planned; pin for document count should remain unchanged. Citation counts may change if we add/remove `File.cs:NN` citations; update `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` in the same commit as any citation-count-moving edit, extending the arithmetic comment. Treat any drop as reduced coverage requiring a reason.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (covers snippet gate, citation gates, pins, ADR index; expect ~66 tests snapshot - re-measure). Ask before running longer suites.
- Manual spot check: issue #1589 acceptance criteria mapped in docs; no row upgraded to release claim without bundle; vision rows split; fixture provenance and release metadata template present.
- `git diff --check`

## Planned commits

1. `docs: plan issue 1589 Silk parity evidence in TODO.md`
2. `docs: expand SILK parity evidence for SmolLM Qwen and vision rows (#1589)` (main evidence map + SILK-PARITY consistency + metadata template; includes DocsCoveragePins update if citation counts move)
3. `docs: remove TODO.md — plan executed (#1589)` (only after G2 review clears)

## Blast radius

- **Docs only**: `docs/SILK-PARITY-EVIDENCE.md`, `docs/SILK-PARITY.md`, possibly `docs/TODO.md` lifecycle. No production code, no test behavior changes expected.
- **Possible test pin impact**: `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` if citation counts change; Docs namespace tests sensitive to citations/snippet gates/ADR index.
- **Risk**: adding file:line citations in docs moves DocsCoveragePins.ExpectedCitationCount/ExpectedCitedDocumentCount; must update in same commit. Adding fenced C# blocks requires gate metadata per ADR-005 (avoid adding snippets). Claims must remain honest (no release-claim upgrade).

## GitHub issues log

- [ ] #1589 — Silk inference parity evidence for TBD causal LM and vision rows (SmolLM, Qwen, MobileNetV2, ResNet18) (this plan)

<!-- Reminder: as each task executes, if you find deferred work or a concern, create a GitHub issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number here. Do not rely on memory or wait until the end of the plan. -->
