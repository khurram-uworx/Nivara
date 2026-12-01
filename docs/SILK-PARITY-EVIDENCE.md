# Silk parity test & evidence map

This document is the **test, gate, and release-evidence map** for Silk CPU/parity claims tracked in [SILK-PARITY.md](SILK-PARITY.md). It implements [#1569](https://github.com/khurram-uworx/Nivara/issues/1569).

**Scope rule:** this map covers all inference/training matrix rows in `SILK-PARITY.md` and the CLI/sample inventory surfaces that feed release claims. A row marked **Supported (release claim)** must have complete evidence pointers (automated gate or explicitly justified human-run evidence, category, CI policy, hardware assumptions, artifact/doc location). Rows marked **Supported (best-effort / documented limits)** or **TBD** must explicitly list gaps; they are **not** release claims until evidence is complete and the matrix status is updated.

**Current release-claim status:** as of this map, `SILK-PARITY.md` contains no rows marked `Supported (release claim)`. All mapped rows are `Supported (best-effort / documented limits)`, `TBD`, or `Not supported (by design)`. Every targeted-for-release-claim row therefore has gaps recorded below.

## CI / category / execution guidance

This section makes CI/category guidance unambiguous for contributors and agents. It aligns with [AGENTS.md](../AGENTS.md) and [tests/README.md](../tests/README.md).

| Gate / suite | Category / location | CI | CD | Release Readiness workflow | Local / release use | Notes |
|---|---|---|---|---|---|---|
| Default NUnit tests | `Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu` | Runs (`ci.yml`) | Runs (CD excludes Performance/Gpu; ReleaseReadiness included by CD filter) | Not the target of this workflow | Default local verification | Use `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu"` |
| GPU/OpenCL Silk tests | `[Category("Gpu")]`, typically under `tests/Nivara.Tests/Gpu/`; some Silk GPU tests also live under `tests/Nivara.Tests/Qwen/` and `tests/Nivara.Tests/Incident/` | Excluded | Excluded | Excluded | Run locally on suitable hardware: `--filter "Category=Gpu"` | Tests must `Assert.Ignore`/skip cleanly when OpenCL/device/model data unavailable. Real-checkpoint smokes may be `[Explicit, Category("Gpu")]`. |
| NUnit performance tests | `[Category("Performance")]` | Excluded | Excluded | Excluded | Run explicitly when needed | Any test taking >2s or asserting wall-clock/allocations must be categorized Performance (AGENTS.md). |
| Release readiness docs/gates | `[Category("ReleaseReadiness")]` (Docs namespace) | Excluded | Included in CD (CD excludes only Performance/Gpu) | Runs only `Category=ReleaseReadiness` | Run before release/readiness checks | Doc/snippet/citation/ADR gates live here. |
| Console perf/probe harnesses | `tests/Nivara.PerformanceTests` (`dotnet run -c Release`), sample benchmarks | Not run | Not run | Not run | Human-run release evidence unless explicitly approved | Do not poll; capture output to files/TRX/JSON. Stage in `release/vCurrent/`, promote to `release/vX.Y.Z/`. |

### Folder/category consistency rule

- Tests under `tests/Nivara.Tests/Gpu/` should normally carry `[Category("Gpu")]`. GPU/OpenCL/device-dependent tests must not run in CI/CD.
- **Known ambiguity (gap):** `tests/Nivara.Tests/Gpu/SilkApiConsistencyTests.cs`, `tests/Nivara.Tests/Gpu/SilkKernelsCatalogTests.cs`, and `tests/Nivara.Tests/Gpu/SilkLayaHeadKernelRegistrationTests.cs` appear device-free (reflection/source-string checks; no OpenCL runtime dependency observed during #1569 audit) but live in the Gpu folder and do not carry `[Category("Gpu")]`. They are currently CI-eligible by filter. This is documented here as a policy ambiguity; follow-up issue should decide whether to move them to a non-Gpu test location or explicitly document the exception. Do not add `[Category("Gpu")]` to device-free CI-safe tests without confirming intent.
- Helper/fixture classes without `[Test]` methods (e.g. `SilkBertBf16Fixtures.cs`, `SilkLayaHeadBf16Fixtures.cs`) are not test gates by themselves; map them as support code.

## Release evidence plan (Silk)

This plan defines how Silk parity evidence is captured for rows that become `Supported (release claim)`. It complements [#1571](https://github.com/khurram-uworx/Nivara/issues/1571) (release checklist/support statement) and does not replace it.

### Evidence types

| Evidence type | Where it lives | Required metadata | Run policy |
|---|---|---|---|
| NUnit GPU parity/correctness tests | `tests/Nivara.Tests/Gpu`, `tests/Nivara.Tests/Qwen`, selected `tests/Nivara.Tests/Incident` | Test filter/command, commit SHA, date, OS, .NET SDK, GPU device, OpenCL driver/runtime version, pass/fail, skipped/explicit tests called out | Local/hardware-run; never CI/CD by default. Capture long output to TRX/log. |
| NUnit non-GPU contract tests | `tests/Nivara.Tests/Silk`, `tests/Nivara.Tests/Transformer`, other default-CI tests | Normal CI/TRX evidence | CI-eligible where categorized appropriately. |
| Console perf/probe benchmarks | `tests/Nivara.PerformanceTests` (`--json`), sample benchmark commands in docs/samples | Command, commit SHA, date, OS, .NET SDK, CPU/GPU device, driver, warmup/iters, raw output files, summary | Human-run only unless explicitly approved by human (AGENTS.md). Agent must not poll. |
| Release artifact bundle | `release/vCurrent/` during staging; promote to `release/vX.Y.Z/` before release | `run-summary.txt`/status metadata as per `RELEASING.md`, raw outputs, device info | `release/vX.Y.Z/` immutable after release. |

### Capture rules

- **Human-run benchmark rule:** benchmarks are human-run unless explicitly approved. If approved, run outside foreground harness with output captured under `release/<version>/`; do not poll or sleep-wait.
- **Staging:** use `release/vCurrent/` for active work; promote to `release/vX.Y.Z/` before release. `cmd /c release\run-benchmarks.cmd Current` targets staging where applicable.
- **Minimum metadata for a release-claim evidence bundle:** date, commit SHA, branch/tag, OS, .NET SDK (`global.json`), GPU name/driver/OpenCL version (or CPU-only where applicable), commands executed, warmup/iterations, artifact paths, and pass/fail summary.
- **Publication targets:** publish/refresh claims in [SILK.md](SILK.md), [ACCELERATION.md](ACCELERATION.md), [QWEN.md](QWEN.md), [DISTELBERT.md](DISTELBERT.md), [LORA.md](LORA.md), [HALF-F16.md](HALF-F16.md), [DECISION-MODELS.md](DECISION-MODELS.md), and sample READMEs only when backed by evidence. Update `SILK-PARITY.md` row status/evidence in the same change.
- **No overclaim:** device-specific evidence is not universal certification. Release-claim rows must state hardware/driver assumptions.

## Inference matrix test & evidence map

| Matrix row (SILK-PARITY) | Status | Test project / location | Test file/class / pattern | Category | CI/CD/RR policy | Hardware / driver assumptions | Evidence / artifact | Gaps / follow-up |
|---|---|---|---|---|---|---|---|---|
| BERT-family encoder (MiniLM / DistilBERT / DistilBERT+SST-2) | TBD | `tests/Nivara.Tests` | `Gpu/SilkBertNarrowParityTests`, `Gpu/SilkBertBf16ParityTests`, `Gpu/SilkBertBf16SmokeTests`, `Gpu/SilkAttentionTorchParityTests`, `Gpu/SilkElementaryTorchParityTests`, `Gpu/SilkBackward*` (kernel-level), `Gpu/SilkDistilBertTrainer*` (training-adjacent) | `Gpu` | Excluded from CI/CD/RR; local hardware only | OpenCL-capable GPU; device/driver recorded for release claim; some fixtures require Torch-generated reference data files present | Code/tests/docs currently cited in `SILK-PARITY.md`; no consolidated release-evidence bundle | **Gap:** no row-level release-claim evidence map before #1569; missing explicit end-to-end CPU↔Silk parity gate enumeration per MiniLM/DistilBERT/SST mode; missing release artifact/device metadata. Follow-up: #1569 gap issue required. |
| ModernBERT | TBD | `tests/Nivara.Tests` | `Gpu/SilkModernBertNarrowParityTests`, `Gpu/SilkModernBertHeadTrainerTests` (head-training parity) | `Gpu` | Excluded from CI/CD/RR | OpenCL GPU; driver-dependent numerics as stated in tests | Test files exist; `docs/MODERNBERT.md`, `docs/SILK.md` | **Gap:** inference-mode parity/gate enumeration incomplete for default/benchmark/train-head CLI surfaces; no release-evidence bundle. Follow-up issue required. |
| Laya (decision head) | TBD | `tests/Nivara.Tests` | `Gpu/SilkLayaNarrowParityTests`, `Gpu/SilkLayaNativeParityTests`, `Gpu/SilkLayaHeadTrainer*`, `Gpu/LayaDecisionEngineSilkSmokeTests`, `Gpu/SilkLayaHeadKernelRegistrationTests` (device-free catalog/registration check) | Mostly `Gpu`; `SilkLayaHeadKernelRegistrationTests` has no Category (see ambiguity) | GPU tests excluded; registration test currently CI-eligible by filter | OpenCL GPU for GPU tests; Laya checkpoint required for native parity/smoke | Existing tests + `docs/DECISION-MODELS.md` | **Gap:** inference parity evidence not enumerated as release-claim gate; checkpoint/device assumptions not captured as release artifact. Follow-up issue required. |
| SmolLM (causal LM) | TBD | `tests/Nivara.Tests` | LoRA-related: `Gpu/SilkLlamaLoRATrainerParityTests` (training, synthetic + explicit real-checkpoint smoke), `Gpu/SilkLoraDecodeFusionParityTests`, `Gpu/SilkGemmGemvLoraTests`, `Silk/SilkLoraAdapterLoaderTests` (non-GPU contract). No dedicated SmolLM inference parity test class found by #1569 audit. | Mixed: `Gpu`, `Explicit+Gpu`, default-CI for loader tests | GPU excluded; loader tests CI-eligible | OpenCL GPU; real-checkpoint smokes require local SmolLM/Qwen checkpoints under `samples/data` | `docs/SMOLLM.md`, `docs/LORA.md`, `docs/SILK.md` | **Gap:** no dedicated SmolLM inference parity test (default/generate/benchmark/profile/KV-cache/quant/flash-decode) enumerated; release-evidence capture missing. Follow-up issue required. |
| Qwen2.5 (causal LM) | TBD | `tests/Nivara.Tests` | `Qwen/SilkQwenKvCacheTests` (`[Category("Gpu")]`), `Qwen/SilkQwenToolsWeatherLoopTests` (`[Category("Gpu")]`), LoRA decode/fusion/trainer tests listed above; console probes in `tests/Nivara.PerformanceTests/QwenDecodeAttentionProbe.cs`, `Silk*Probe.cs` | `Gpu` for NUnit; probes are console/manual | GPU excluded; probes human-run | OpenCL GPU; Qwen model files required for tool-loop acceptance test; device/driver affects perf | `docs/QWEN.md`, `docs/SILK.md`, `docs/ACCELERATION.md` | **Gap:** parity matrix lacks full Qwen mode/precision/quant/flash-decode evidence map; tool-loop/KV-cache tests exist but are not release-claim evidence bundles; probes not tied to release artifact plan. Follow-up issue required. |
| TinyShakespeare (causal LM) | Supported (best-effort / documented limits) | `tests/Nivara.Tests` | `Gpu/SilkTinyShakespeareParityTests`, `Gpu/SilkTinyShakespeareTrainerTests`, `Transformer/BatchedTransformerSilkWeightsTests` (CPU, non-GPU) | `Gpu` for parity/trainer; default-CI for weights shape test | GPU excluded; weights test CI-eligible | OpenCL GPU for GPU tests | `docs/SILK.md` §13g, test files cited in matrix | **Gap:** evidence map existed only as matrix prose before #1569; release artifact/device metadata not standardized. Add device metadata when claiming beyond best-effort. |
| Vision: MobileNetV2 | Supported (best-effort / documented limits) | `tests/Nivara.Tests` | `Gpu/SilkVisionTorchParityTests` (vision Torch parity fixtures; covers vision kernels/models as implemented), `Gpu/SilkApiConsistencyTests` (API surface, device-free) | `Gpu` for Torch parity; `SilkApiConsistencyTests` uncategorized/device-free (ambiguity) | GPU excluded except device-free API test currently CI-eligible | OpenCL GPU; Torch fixture files required for Torch parity | `docs/VISION.md`, `docs/SILK.md` §13b | **Gap:** need explicit MobileNetV2-vs-ResNet18 row-level evidence split, fixture provenance, and release artifact capture. Follow-up issue required. |
| Vision: ResNet18 | Supported (best-effort / documented limits) | `tests/Nivara.Tests` | `Gpu/SilkVisionTorchParityTests`, `Gpu/SilkApiConsistencyTests` | Same as MobileNetV2 | Same | Same | `docs/VISION.md`, `docs/SILK.md` §13b | **Gap:** same as MobileNetV2; row-level evidence split/release artifact capture missing. Follow-up issue required. |
| GPU text classifiers (inference/predict paths where claimed) | TBD | `tests/Nivara.Tests` | `Gpu/GpuTextConvClassifierTests`, `Gpu/GpuTextLinearClassifierTests` | `Gpu` | Excluded from CI/CD/RR | OpenCL GPU | Code/tests exist; matrix status TBD | **Gap:** no parity-boundary statement for CPU↔Silk classifier behavior; evidence not mapped as release-claim criteria; training-adjacent boundary with #1568 row 57. Follow-up issue required. |
| Causal LM LoRA adapter decode/inference (Qwen2.5-0.5B, SmolLM-135M) | Supported (best-effort / documented limits) | `tests/Nivara.Tests` | `Gpu/SilkLoraDecodeFusionParityTests`, `Gpu/SilkGemmGemvLoraTests`, `Silk/SilkLoraAdapterLoaderTests`, `NivaraChat/LoraAdapterLoaderTests` (if present; confirm in repo), training-adjacent `Gpu/SilkLlamaLoRATrainerParityTests` | `Gpu` for GPU tests; default-CI for loader tests | GPU excluded; loader tests CI-eligible | OpenCL GPU for GPU tests; local checkpoints for explicit real-checkpoint smoke only | `docs/LORA.md`, `docs/SILK.md`, `docs/QWEN.md`, `docs/SMOLLM.md` | **Gap:** release-certified real-checkpoint parity not claimed; evidence bundle/device metadata not standardized; merge-on-Silk unsupported by design must remain explicit. Track under #1566/#1569 gap issues. |

## Training matrix test & evidence map

| Matrix row (SILK-PARITY) | Status | Test project / location | Test file/class / pattern | Category | CI/CD/RR policy | Hardware / driver assumptions | Evidence / artifact | Gaps / follow-up |
|---|---|---|---|---|---|---|---|---|
| DistilBERT fine-tuning (SST-2 / trainer flows) | Supported (best-effort / documented limits) | `tests/Nivara.Tests` | `Gpu/SilkDistilBertTrainerTests` (F32 parity), `Gpu/SilkDistilBertTrainerBf16ParityTests`, `Gpu/SilkDistilBertTrainerBf16SmokeTests`, `Gpu/SilkDistilBertTrainerTrueBf16SmokeTests` | `Gpu` | Excluded from CI/CD/RR | OpenCL GPU; BF16/true-BF16 device behavior varies | `docs/SILK.md` §13e, `docs/DISTELBERT.md`, sample `NivaraFineTuning` | **Gap:** release-evidence capture/device metadata not standardized; CI never runs GPU gates by design. |
| Laya head training | Supported (best-effort / documented limits) | `tests/Nivara.Tests` | `Gpu/SilkLayaHeadTrainerTests`, `Gpu/SilkLayaHeadTrainerBf16ParityTests`, `Gpu/SilkLayaHeadTrainerBf16SmokeTests`, `Gpu/SilkLayaHeadTrainerSmokeTests` | `Gpu` | Excluded | OpenCL GPU | `docs/DECISION-MODELS.md`, `docs/SILK.md`, sample code refs in matrix | **Gap:** release-evidence bundle/device metadata missing. |
| ModernBERT head training | Supported (best-effort / documented limits) | `tests/Nivara.Tests` | `Gpu/SilkModernBertHeadTrainerTests` | `Gpu` | Excluded | OpenCL GPU; numeric tolerance documented in test (erf/kernel differences) | `docs/MODERNBERT.md`, matrix row cites tests | **Gap:** release-evidence bundle/device metadata missing. |
| TinyShakespeare training | Supported (best-effort / documented limits) | `tests/Nivara.Tests` | `Gpu/SilkTinyShakespeareTrainerTests` | `Gpu` | Excluded | OpenCL GPU | `docs/SILK.md` §13g | **Gap:** release-evidence bundle/device metadata missing. |
| Causal LM LoRA (Qwen2.5-0.5B, SmolLM-135M) | Supported (best-effort / documented limits) | `tests/Nivara.Tests` | `Gpu/SilkLlamaLoRATrainerParityTests` (synthetic parity + `[Explicit, Category("Gpu")]` real-checkpoint smokes), `Gpu/SilkLoraDecodeFusionParityTests`, `Gpu/SilkGemmGemvLoraTests`, `Silk/SilkLoraAdapterLoaderTests` | `Gpu`, `Explicit+Gpu`, default-CI for loader | GPU excluded; explicit real-checkpoint smokes not run by default | OpenCL GPU; real checkpoints local-only; CPU backward/step too slow for 0.5B-class in explicit smoke (documented in test) | `docs/LORA.md` release certification boundary | **Gap:** real-checkpoint release-certified parity intentionally not claimed; need device-specific evidence capture checklist. Follow-up: #1566/#1569. |
| GPU text classifier training/prediction (if claimed) | Supported (best-effort / documented limits) | `tests/Nivara.Tests` | `Gpu/GpuTextConvClassifierTests`, `Gpu/GpuTextLinearClassifierTests` (cover forward/grad/train/predict/dispose behavior; not full CPU↔Silk training parity claim) | `Gpu` | Excluded | OpenCL GPU | Code + tests | **Gap:** parity boundary not equivalent to trainer workflows; no dedicated training-parity claim evidence. Follow-up issue required. |

## CLI / sample inventory evidence map (high-level)

CLI/sample rows in `SILK-PARITY.md` § "CLI/sample coverage inventory (#1563)" remain the detailed inventory. This section maps them to evidence/gate expectations for #1569.

| Sample / surface | Evidence present | Categories / policy | Gaps / follow-up |
|---|---|---|---|
| `samples/NivaraInference` (MiniLM, DistilBERT, DistilBERT-SST, ModernBERT, Laya, SmolLM, Qwen, vision, typesafe, smollm ab) | Code/docs/readme; some GPU tests cover underlying runners/sessions but not CLI mode matrix end-to-end | GPU NUnit tests excluded; console benchmarks human-run | Mode-level parity tests and release-evidence capture missing for most claimed modes. Existing #1567/#1568/#1569 refs in inventory should be converted to concrete follow-up issues where needed. |
| `samples/NivaraFineTuning` (train/eval/predict, ft-lora, ft-eval) | Trainer tests cover DistilBERT and LoRA trainer paths; CLI dispatch evidence is code/readme based | GPU excluded; loader contract tests CI-eligible | CLI-mode end-to-end GPU-gated smoke/parity evidence not fully enumerated; ft-lora/ft-eval real-checkpoint evidence bounded. |
| `samples/NivaraChat` (RAG, smollm, qwen, tinyshakespeare, Laya paths) | Qwen KV-cache/tool-loop GPU tests; TinyShakespeare parity/trainer tests; LoRA loader/decode fusion tests | GPU excluded | End-to-end Silk RAG/agent parity tests missing; Laya/Silk option matrix evidence incomplete. |
| `samples/NivaraClassifier` | Sample README/code; no dedicated Silk parity gate in NUnit map | N/A currently | Enumerate automated tests/gates or document human-run evidence only. |
| `samples/NivaraIncident` | Incident GPU tests exist in `tests/Nivara.Tests/Incident/*Silk*` (`Gpu`, some also `Performance`) | Excluded from CI/CD | Evidence is partial (grouped/rolling kernels), not full sample CLI parity claim; map specific tests to sample claim. |
| `samples/NivaraGpt`, `samples/MicroGpt` | Source/README indicate no Silk path | Not supported by design for Silk parity claim | No parity test required; keep out of release claims unless product changes. |

## Console/perf probes and human-run evidence

These are **not** CI gates. They are evidence probes/benchmarks to be run by humans (or explicitly approved runs) and captured as release artifacts.

| Probe / harness | Location | Purpose | Category/policy | Gap |
|---|---|---|---|---|
| Nivara.PerformanceTests Silk/Qwen/Laya probes | `tests/Nivara.PerformanceTests/SilkGemmProbe.cs`, `SilkEncoderProfileProbe.cs`, `SilkDistilBertTrainingProfileProbe.cs`, `SilkLayaForwardProbe.cs`, `SilkLayaHeadProfileProbe.cs`, `QwenDecodeAttentionProbe.cs`, `LayaForwardProbe.cs` | Kernel/model profiling and A/B evidence | Console harness; human-run; capture JSON/TXT/logs | Not mapped to SILK-PARITY rows with required metadata template; release artifact capture checklist missing. |
| Qwen benchmark artifacts (json/txt conventions) | `tests/Nivara.PerformanceTests/qwen-*.json` (local artifacts) and docs/QWEN commands | Qwen perf comparison | Human-run; `release/vCurrent/` staging | Need explicit "evidence bundle" checklist in release flow. |
| Sample benchmarks | `samples/NivaraInference`, `samples/NivaraFineTuning`, `samples/NivaraIncident` benchmark modes | End-to-end sample evidence | Human-run unless explicitly approved | Commands/results/device metadata not centrally indexed for Silk parity release claims. |

## Gap summary / follow-up issues

Issue #1569 acceptance criterion requires follow-up issues for every material missing test/evidence item that blocks a release claim. Create/update issues before closing #1569.

| Gap | Blocks release claim? | Suggested follow-up |
|---|---|---|
| No normalized row->test/gate/evidence map before this doc | Yes (auditability) | Addressed by this doc; keep updated. |
| BERT-family inference row evidence/TBD | Yes, for release claim | Create issue: enumerate CPU↔Silk parity tests/gates, device matrix, release evidence bundle. |
| ModernBERT inference row evidence/TBD | Yes | Create issue: inference/benchmark/train-head parity evidence enumeration and artifact capture. |
| Laya inference row evidence/TBD | Yes | Create issue: decision-head inference parity evidence, checkpoints, device metadata. |
| SmolLM inference row evidence/TBD | Yes | Create issue: SmolLM mode/precision/quant/flash-decode/KV-cache parity evidence. |
| Qwen2.5 inference row evidence/TBD | Yes | Create issue: Qwen mode/precision/quant/flash-decode/tool-loop/profile/distill parity evidence; human-run benchmark artifact plan. |
| GPU text classifiers parity boundary/evidence TBD | Yes | Create issue: define classifier parity boundary, add/record tests and release criteria. |
| Vision row-level evidence split (MobileNetV2/ResNet18) and artifact capture | Partial | Create issue: split Torch parity evidence by model, document fixture provenance/device metadata. |
| CLI/sample end-to-end parity evidence for NivaraInference/FineTuning/Chat/Classifier/Incident | Partial/Yes depending on claim | Create issue(s): mode-level automated smoke/gate or explicit human-run evidence checklist per sample. |
| Device-free tests in `tests/Nivara.Tests/Gpu/` without `[Category("Gpu")]` | Policy/CI clarity | Create issue: move or document device-free CI-safe tests (`SilkApiConsistencyTests`, `SilkKernelsCatalogTests`, `SilkLayaHeadKernelRegistrationTests`). |
| Release evidence artifact metadata/template for Silk GPU runs | Yes for release claims | Create issue or fold into #1571 with explicit cross-link; include device/driver/command/artifact checklist. |
| Real-checkpoint LoRA release certification beyond recorded evidence | Explicitly not claimed today | Keep bounded per #1566/#1569; create evidence-capture issue only when certification is targeted. |

## References

- [SILK-PARITY.md](SILK-PARITY.md)
- [plan/SILK-CPU-PARITY.md](plan/SILK-CPU-PARITY.md)
- [SILK.md](SILK.md), [ACCELERATION.md](ACCELERATION.md)
- [LORA.md](LORA.md), [QWEN.md](QWEN.md), [DISTELBERT.md](DISTELBERT.md), [HALF-F16.md](HALF-F16.md), [DECISION-MODELS.md](DECISION-MODELS.md)
- [tests/README.md](../tests/README.md), [AGENTS.md](../AGENTS.md), [RELEASING.md](../RELEASING.md)
- GitHub issues: [#1569](https://github.com/khurram-uworx/Nivara/issues/1569), [#1571](https://github.com/khurram-uworx/Nivara/issues/1571), [#1566](https://github.com/khurram-uworx/Nivara/issues/1566), [#1567](https://github.com/khurram-uworx/Nivara/issues/1567), [#1568](https://github.com/khurram-uworx/Nivara/issues/1568), [#1563](https://github.com/khurram-uworx/Nivara/issues/1563), [#1556](https://github.com/khurram-uworx/Nivara/issues/1556)
