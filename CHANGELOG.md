# Changelog

All notable changes to Nivara are documented here. Released versions are published to NuGet via the tag-triggered CD workflow (`v*` tags on `main`).

## [Unreleased]

### Changed

- **VDM batch search count:** a client batch adds one internal terminal-search count per item after validation and before the store call. An empty list and a validation failure add nothing. Refusal reuse on `GetDecisionAsync` is unchanged.

- **VDM batch text embeddings:** identical ordinal state texts in one `DecideNearestOutcomeBatchAsync` call share one embedding. A repeated text still gets its own decision, and cancellation is checked before that decision. Case-different texts are embedded separately. A throw or cancellation is not cached.

- **VDM batch size contract:** `DecideNearestOutcomeBatchAsync` accepts an empty list and returns an empty result. It does not embed, search, or consume a `Random`, and it does not observe cancellation. A null list still throws. There is no 128-item cap. Invalid arguments are still rejected before any decision, including when the token is already canceled. The result is still one in-memory list in input order. `VdmRanking.MaxCandidates` stays 512. A longer batch is ranked in caller-owned slices.

- **Incident fair fight**: request analyses read only the columns they use. Grouped and regional aggregation copy spans instead of boxing each cell. Rank partitions sort with the pre-captured key comparer. `ExecutionDiagnostics.PhaseLine` records scan and operation times. The Polars script uses the same warmup-plus-median convention. The four heavy analyses are still over 1000 ms.

### Breaking

- **Local chat tokenizer API**: `ILocalChatTokenizer` is the chat-tokenizer abstraction (`Gpt2BpeTokenizer` implements it). `LocalSilkChatBundle.Tokenizer` is now `ILocalChatTokenizer`. `LocalChatTemplateResolver.Resolve(...)` and `LayaPromptBuilder.BuildSequence(...)` take `ILocalChatTokenizer` instead of `Gpt2BpeTokenizer`. Existing `Gpt2BpeTokenizer` callers can pass the same instance; custom chat-tokenizer implementations should implement `ILocalChatTokenizer`. Baseline compat suppression covers the intentional `LayaPromptBuilder.BuildSequence` signature break.

- **Sample CLI**: `--blas` is no longer a flag. OpenBLAS is `--openblas`. The OpenBLAS pool is `--openblas-threads`. `--threads` remains the Nivara row-block count and is valid only with `--openblas`. `NivaraInference` and `NivaraIncident` reject an unrecognized token that starts with `-` (`Unknown option '...'`). It is not dropped and not read as a mode. No alias.

### Added

- **Embedded GGUF llama/SentencePiece tokenizer (Silk chat, witness-driven)**: `GgufModelProbe` recognizes supported `tokenizer.ggml.model=llama` metadata (`tokens` + `scores` + `token_type`, no merges, valid ids/lengths). `GgufTokenizerBuilder` reconstructs a SentencePiece model from GGUF metadata and loads it via `Microsoft.ML.Tokenizers.LlamaTokenizer`, enabling single-file GGUF `--chat` for supported-architecture models without `--tokenizer` when Silk is available. Ambiguous/incomplete metadata fails loudly; HF-dir and GGUF+`--tokenizer` flows remain unchanged.

- **VDM heterogeneous nearest-outcome batches:** `NearestOutcomeVectorBatchItem` and `NearestOutcomeTextBatchItem` let one `OutcomeStore.DecideNearestOutcomeBatchAsync` call vary the option list, `k`, `minSupport`, `goal`, and epsilon policy per item. `VdmNearestOutcomeBatchItem` lets `VdmDecisionClient.DecideNearestOutcomeBatchAsync` decide named questions with different option sets in one call. `VdmNearestOutcomeVectorBatchItem` does the same from precomputed query vectors and does not embed. A shared `Random` advances in input order. The same seed on two items does not continue one sequence. Duplicate question ids are allowed. Neither batch runs a configured head. There is no 32-question cap and no item cap. An empty list returns an empty result.

- **VDM decision-log audit context:** `OutcomeDecisionLog` keeps its shipped constructor and copies `K`, `MinSupport`, `DistanceMetric`, `ReadAfterWrite`, and `UnsupportedValue`. A new overload attaches a caller-supplied string metadata map. `VdmActionMetadata.ToLog` copies the same knobs when they were captured and still leaves caller metadata null. `ToJson` and `ToJsonLines` write a fixed PascalCase projection. `ToFrame` is one row per log. Null knobs mean not captured. Rewards stay in the outcome store. No IPS/SNIPS/ESS and no new connector.

- **VDM ranking cap and paired scores:** `VdmRanking.MaxCandidates` is the public 512 cap. `CandidateScore` pairs a candidate id with a finite, non-negative per-row score. `RankCandidates` accepts that list and uses the same order, raw score, rank weight, and semantics as the span overload. A null row is rejected. This is not a choice-head probability map, and there is still no streaming ranking path.
- **VDM candidate ranking lists:** `VdmRanking.RankCandidates` accepts `IReadOnlyList<double>` and `IReadOnlyList<float>` in addition to `ReadOnlySpan<double>`. The list overloads delegate to the span overload, so order, raw score, rank weight, and semantics match. The 512-candidate cap stays. There is no streaming ranking path and no overload for a choice-head probability map.
- **NivaraVdm `--decision-log`**: opt-in sample mode that runs `DecideNearestOutcomeBatchAsync` with epsilon-greedy metadata, prints `OutcomeDecisionLog` rows, and ranks a fixed tie with `VdmRanking.RankCandidates`. `--embedder hash` is the deterministic path. The mode exits before the trained head and the endpoint. No public API change.
- **Parquet column projection**: `ParquetReadOptions.Columns` decodes only the named fields. Null or empty still reads every column. A missing name throws. Scan opens the file with a 1 MB sequential buffer.

- **VDM MEAI action policy**: `VdmDecisionOptions` can opt into epsilon-greedy sampling, an unsupported-value prior, metadata filters, exact match, and a decision trace. A non-null epsilon requires `Random` or `RandomSeed`; the client does not use `Random.Shared`, and `Random` is not read from additional properties. The MEAI selected value stays the evidence answer. A sampled action is attached as `VdmActionMetadata` (`nivara.vdm.action`) and can be logged with `ToLog`. Refusal stays `UnansweredDecisionAnswer`. `DecideNearestOutcomeBatchAsync` maps state texts through that same answer path and does not run a configured head. An empty list returns an empty result. There is no item cap. `VdmChoiceContext.NearestDecisionOptions` is the policy a nearest-outcome head should forward. `Clone` copies the VDM knobs, shares the `Random` instance, and copies the filter dictionary. No off-policy estimator.

- **VDM choice-head composition**: `VdmCompositeChoiceHead` walks ordered `IVdmChoiceHead` steps. `null` tries the next head. Abstention stays final unless that step sets `FallThroughOnAbstention`. An exhausted chain returns `null`, so the client nearest-outcome fallback is unchanged. `VdmNearestOutcomeChoiceHead` puts outcome evidence in that order and reports `Source = nearest_outcome` when it answers. Insufficient evidence returns `null` so a later head can run. If no later head answers, that refusal is reused and the store is not searched again. `VdmChoiceDecision.ReportedSource` is a public initializer. Set it to `nearest_outcome` to report that source from a custom head. Any other value is reported as `head`. `VdmChoiceContext` exposes the resolved `NearestK`, `MinSupport`, and `Goal`. Single-head abstention remains final. Both existing `VdmDecisionClient` constructors are unchanged.
- **Silk VDM heads**: `SilkVdmLinearChoiceHead` and `SilkVdmCosineAbstentionChoiceHead` borrow a caller-owned `SilkRuntime` and do not fall back to CPU. F32 only. The linear head trains with device GEMM and Adam; the cosine head normalizes and dots on device. Temperature and abstention stay on the host. NivaraVdm `--silk` selects both heads and Silk SpaceOps. Without `--silk`, heads stay CPU even when the reader is Silk. This is a showcase, not a speed claim.
- **VDM weight seed**: `VdmLinearChoiceHead` has a public constructor that takes `weightSeed` plus the existing learning rate, `includeNone`, temperature, and abstention threshold. The same seed reproduces the initial Kaiming uniform weights on the same runtime. Bias stays zero. The shipped constructor is unchanged and still draws weights from `Random.Shared`. A positional integer third argument is the seed, not the learning rate.
- **VDM refusal metadata**: `VdmDecisionMetadata` reports `AbstentionReason` (`natural_none`, `threshold`, `missing_evidence`, `insufficient_evidence`) and copies `AbstentionThreshold` from the head decision. Head refusals keep the observed top confidence. Nearest-outcome refusals still report confidence 0. The shipped five-argument constructor and five-argument `Deconstruct` remain. `VdmChoiceDecision` carries the same threshold: linear `Predict` copies the head threshold, cosine `Score` copies the call argument, and a custom head can set the field. The shipped six-argument constructor remains. Cosine `DecideAsync` still passes no threshold, so that client path stays null. A geometric margin is not this field.
- **VDM head mini-batch training**: `VdmLinearChoiceHead.Train(examples, epochs, batchSize)` takes one Adam step per contiguous mini-batch. `batchSize` of 1 is the existing per-example trajectory. A larger batch does not shuffle and does not reproduce those weights. `Train(examples, epochs)` is unchanged.
- **Host BLAS dispatch record**: `BlasDispatch.Snapshot` / `Reset` count host-span GEMM and GEMV calls that actually reached a provider, including `OpenBlasHostBlas` calls that bypass `MultiplyCore`. `UseManaged` clears the record. CLBlast does not increment it.
- **CLBlast linear step**: `ClBlastLinearStep` keeps float weights on a `ClBlastDeviceBlas` session, uploads each batch, and runs the three GEMMs of `Linear<float>` with bias off. `AdamStep` updates those weights on the device from the gradient `Backward` left there. Moments stay resident. This is not an `IGemmProvider`.
- **NivaraIncident `--clblast`**: first sample showcase. `streamix --clblast` trains `Linear(64, 64)` bias off through that step and fails loud if the DLL or GPU is missing. `--compare` runs managed, OpenBLAS, CLBlast, and Silk as separate passes. Analytics queries are not GEMM; a zero submit count is the result.
- **Incident dataset size**: `DatasetGenerator.Generate` scale 1 writes 1,000,000 records, not 10,000,000. Release and sample benchmark commands use `samples/data/benchmark-1m`. The old 10,000,000-record generate is not a capture. Larger estimates scale linearly from the 1,000,000-record figures.

### Changed

- **VDM option and finite checks**: linear choice heads reject null, empty, whitespace, and ordinal-duplicate labels, and at most one `none`/`no_match` alias. Labels are not trimmed. Cosine heads reject empty, whitespace, and duplicate labels; caller-supplied none aliases stay rejected. Non-finite embeddings and computed logits throw before probability, training, or calibration math. A non-finite calibration negative log-likelihood throws instead of being returned. The temperature-1 fallback is unchanged when that baseline is finite. A top probability equal to the abstention threshold does not abstain. The CPU linear head rejects a non-finite or non-positive learning rate at construction, matching Silk. `DecideAsync` names `context` when the state embedding is non-finite; a head that does not apply still returns null.

- **Eager Nvz and Parquet assembly**: a read of two or more row groups keeps groups longer than 10,000 rows as chunks instead of copying every decoded element into one array. Groups that sum to 10,000 or fewer may still be one column. `TryGetSpan` returns false on that chunked column until something materialises it. Indexers still work. `ReadChunk` still returns one group. Public `NivaraFrame.Concat` is unchanged. Parquet extract copies each chunk span and does not materialise the source.

- **VDM temperature fit**: `VdmLinearChoiceHead` and `VdmCosineAbstentionChoiceHead` share one deterministic inverse-temperature solve on `[exp(-5), exp(5)]`. The fitted negative log-likelihood is no worse than temperature `1`. The fitted temperature can differ from the old 201-point grid. Signatures are unchanged.

## [1.5.9] - 2026-12-25

### Breaking

- **BLAS choice API**: `UseOpenBlas` returns `OpenBlasHostBlas` or `null`. Disposing it restores the previous host-span registration. The session exposes host-span `Gemm` / `Gemv`; dimension order matches the CLBlast short calls (`m, n, k` and `outputs, inputs`). Those calls use the session's provider, not whichever host registration is current. `UseClBlast` returns `ClBlastDeviceBlas` or `null` and does not register a host provider. `NivaraBlas.LastDiagnostic` names the choice (`OpenBLAS:` or `CLBlast:`). `UseBlas`, `EnterBlas`, and `BlasOptions` are gone. No compatibility alias. `OpenBlasOptions` remains.
- **SpaceOps result shapes**: `KnnOutlierScores` returns `KnnOutlierScoresResult` (`Scores` holds the previous `IReadOnlyList<double>`). `LeaveOneOutCentroidDistances` returns `LeaveOneOutCentroidDistancesResult` (`Distances` holds the previous list). Frame callers that want a frame use `KnnOutlierScoresFrame` / `LeaveOneOutCentroidDistancesFrame`. `PopulationShiftResult.Test` is renamed to `Semantics`.

### Added

- **CLBlast device session (ADR-013)**: `NivaraBlas.UseClBlast` opens a resident OpenCL GEMM/GEMV session (`ClBlastDeviceBlas`). It does not register `IGemmProvider` or `IGemvProvider`. Short `Gemm` / `Gemv` take dimensions; the request types remain for non-zero offsets. Steady-state calls do not upload. Missing DLL, bad image, no GPU, and missing fp64 (`-2044`) are explicit results. Cache default is none. The 2026-12-25 probe comparison does not show a resident benefit over both host-span OpenBLAS and managed. A later process-first cold run, and a GEMV-as-GEMM line, do not change that. Core exposes the device-buffer request/status types; Extensions owns the CLBlast implementation.
- **OpenBLAS host session**: `OpenBlasHostBlas.Gemm` and `Gemv` multiply caller-owned float/double spans. Alpha is 1 and beta is 0. A non-positive dimension throws `ArgumentOutOfRangeException`; a short span throws `ArgumentException`; a call after dispose throws `ObjectDisposedException`. This is not a device adapter.
- **INT4 block-32**: CPU `Int4Block32Weight` plus Llama `QuantizeWeightsToInt4` and fused decode dispatch. Silk INT4 GEMM/GEMV, subgroup RMSNorm GEMV, RoPE launch, and real-checkpoint SmolLM/Qwen parity gates. INT4 LoRA prefill selects the block count and SmolLM fused LoRA GEMV receives `int4Weights`.
- **INT8 block-32 parity surface**: CPU dequantize for quantizer parity, Silk INT8 quantizer helpers aligned with INT4, and INT8 block-32 classifier weight-bundle/runtime kernels.
- **LoRA provenance and Silk merge**: `LoraAdapterProvenance.ComputeContentSha256` / `TryVerifyMerged` for merged-export metadata. Qwen/SmolLM `--merge-adapter --silk` merges into Silk runtime buffers (`MergeLoadedAdapter`) instead of materializing the whole model on CPU. INT8/INT4 quantized base weights are rejected for that merge.
- **SpaceOps / VDM**: `SpaceOpsDecisionClient`, corpus-bound MEAI tools, Silk GPU distance and MMD (`SilkSpaceOps`) with top-k and a no-fallback path. VDM held-out abstention-threshold selection and calibration diagnostics (`VdmCalibrationDiagnostics`, `VdmReliabilityBin`, `VdmThresholdSelection`).
- **Samples**: NivaraGpt `--silk` uses the native Silk model path and fails loudly when OpenCL is unavailable. MicroGpt stays CPU-only. NivaraIncident analyze exposes Silk policy and min-periods knobs.
- **EmbeddingGemma2 Silk**: the default path is device-resident, including embedding lookup, embed scale, and final L2 normalization. `HostResident` remains an explicit opt-in.

### Changed

- **Chunked column arithmetic (#2078)**: vectorizable arithmetic and comparison on a chunked operand run the existing numeric kernel on each chunk span and do not materialise the operand. The result is a flat column and matches the materialise-then-flat values and null mask, including a null-bearing operand and a comparison that is false at null. Indexers and tensor views still materialise.

- **LoRA adapter manifest targets (#1952)**: `LoraAdapterIO.NormalizeTargets`/`ParseTargets` now canonicalize LoRA manifest target lists as a distinct set in canonical order (`q,k,v,o,gate,up,down`, then `ffn` when present). Duplicates and out-of-canonical-order target lists are rejected by Save/Validate/Load; merged-export provenance (`nivara.adapter.targets`, `nivara.adapter.content_sha256`) is now stable across `.nva`/PEFT/GGUF representations of the same logical adapter.
- **Narrow quantized prefill**: SmolLM/Qwen Silk prefill uses native INT8/INT4 weights. BF16+INT8/INT4 modes use the F32 fused prefill kernels and read the widened F32 copy. Prefill no longer treats checkpoint floats as the INT4 matmul input.

### Fixed

- **BF16 INT8 Silk upload**: Qwen and SmolLM layer uploads quantize already-transposed BF16 weights once, matching the float INT8 pack. They no longer pass that span to `QuantizeFromBf16`, which expects checkpoint layout and transposes again. Packed INT8 buffers are allocated by byte length.
- **INT4/INT8 CPU matmul**: block-32 accumulation matches the Silk prefill kernel. INT4 GEMM/LM-head indexing, RoPE pair-column launch, and kernel name registration were corrected. A non-existent INT4 subgroup kernel name was removed from the name list.
- **SilkRuntime.Dispose**: queue drain is best-effort, with an env-gated drain mode, so a stuck finish does not take down the process on dispose.
- **Incident Silk**: degradation null-mask schema matches the CPU reference.
- **LoRA merged provenance**: verification requires the full merged provenance metadata block.

### Performance

- **INT4 prefill**: branchless unpack path adopted. An INT8 SIMD prefill candidate was measured and reverted; it is not a speedup.
- **EmbeddingGemma2**: device-resident path fuses gather and scale.
- **Release evidence**: v1.5.9 did not rerun the canonical benchmark legs. `release/v1.5.9/` carries the v1.5.8 artefacts (Silk/BLAS still the v1.5.7 chain) plus supplementary captures promoted from `release/vCurrent/`. No new cross-session ratios.

## [1.5.8] - 2026-12-19

### Breaking

- **NivaraClassifier CLI**: removed implicit auto-Silk selection; GPU execution is explicit `--silk` opt-in only. `benchmark --silk` fails loudly when no OpenCL device is available, and unknown CLI options return a non-zero exit code.
- **NivaraClassifier parity/CLI contract**: classifier flags are scoped to the commands that own them; parity/compare command contract and checkpoint/tolerance guards are stricter (invalid tolerance/shape/model-id/checkpoint cases fail loudly).
- **NivaraFineTuning quantization CLI**: unified fine-tuning quantization surface to `--quantization` (legacy knobs removed from the CLI contract).
- **NivaraChat / sample CLI knobs**: `typesafe` command renamed to `decision`; SmolLM/Qwen paths expose explicit `--flash-decode` / `--precision` / quantization knobs and reject invalid or ambiguous knob combinations; Ollama chat/decision client wiring moved to OllamaSharp/MEAI-compatible paths where applicable.
- **Quantization knob contract**: shared quantization resolver normalized across samples; ambient quantization env fallback removed from library API and ambiguous GGUF quantization is rejected.

### Added

- **Silk GGUF Qwen decode/prefill path**: GGUF container/metadata reader infrastructure, Q4_K_M tensor decode and Qwen2 tensor-name mapping, CPU GGUF inference path (`qwen --gguf`), native GGUF quantized weight storage/session plumbing, Q4_K/Q5_0/Q6_K/Q8_0 decode GEMV and fused QKV+RoPE kernels, native quantized prefill GEMM, mixed-artifact cached decode path, decode profiling/diagnostics, and attention/O-proj/MLP decode optimizations with parity/benchmark evidence.
- **SpaceOps (vector-space decision ops)**: vector primitives plus nearest/membership, population-shift RBF MMD, counterfactual choice-logit comparison, flat row-major/frame overloads and result frames, per-population null replacement for population-shift frames, Leave-One-Out centroid distances (including frame adapter and `CancellationToken` overloads), MEAI `AIFunction` wrappers/tools (schema/validation hardened), and NivaraChat `--rag-space` / `tools-space` local SpaceOps tool loop.
- **VDM decision-model support**: `VdmDecisionClient` MEAI in-process decision adapter (choice/binary/score/abstention paths), endpoint/wire-protocol alignment, per-call nearest-outcome options, cosine-abstention choice head, temperature calibration and abstention-threshold controls, batch decisions/ranking helper/outcome decision log, shared head seam with selection/fallback/refusal behavior, and NivaraVdm sample/tool-smoke integration.
- **Silk/classifier parity & native support**: classifier CPU/Silk numeric parity command with JSON evidence output and knobs; native BF16/FP16/INT8 block32 classifier weight-bundle/ingest/runtime/training paths (including conv classifier runtime kernels); automated classifier CLI parity gate and release evidence capture.
- **Silk/vision parity & evidence**: real-checkpoint CPU↔Silk vision logits parity gates, narrow BF16/FP16 vision Silk parity, model-level Torch logits fixtures, CPU-only vision Torch oracle with `--json` output, and vision compare/parity contract gates.
- **SmolLM/Qwen Silk parity & evidence**: real-checkpoint SmolLM/Qwen CPU-Silk parity gates, canonical SmolLM/Qwen mode-config parity matrix, expanded CLI smoke matrix, deterministic `--emit-token-ids` parity smoke path, and staged Silk parity evidence bundles.
- **LoRA/PEFT interop hardening**: strict PEFT base-model provenance option, partial-FFN PEFT import/export policy with explicit rejection where unsupported, merged-export template/provenance contract, merged LoRA SafeTensors export workflow and merge/export parity coverage, SafeTensors header metadata, merged LoRA provenance metadata embedding, GGUF LoRA dedupe/slot-completeness/unsupported-dtype validation fixes, and LoRA interop documentation.
- **NivaraInference/Chat UX**: NivaraChat support-matrix command and CLI discovery/validation hardening; SmolLM/Qwen flash-decode/precision knobs in NivaraChat; opt-in Silk quantization flag for NivaraChat SmolLM/Qwen; classifier/vision/inference matrix/contract docs and evidence refreshed.

### Changed

- **Quantization contract**: `QuantizationKnob`/resolver centralized; samples use the shared resolver and explicit CLI validation; no ambient env fallback in the library API.
- **Silk/benchmark evidence workflow**: Silk CLI parity smoke made performance-categorized/gated with evidence-capture script and manifest metadata; release benchmark runner records partial runs as `PASS_PARTIAL` without writing a misleading full-success `status.txt`.
- **Documentation**: refreshed Silk parity contract/matrix docs, classifier/vision/EmbeddingGemma2/Qwen GGUF docs, SpaceOps docs/examples, VDM decision docs, and LoRA interop/consumption guidance; removed executed plan TODO files.

### Fixed

- Fixed GGUF Qwen Silk gibberish paths by using the quantized LM head in the GGUF prefill path and sign-extending Q8_0/Q6_K bytes in GGUF Silk kernels (#1827); fixed GGUF+Silk CLI wiring and GGUF runner argmax scratch initialization (#1816).
- Fixed GGUF decode path correctness/perf integration issues: device argmax routing, mixed Q5/Q8 GGUF QKV rope dispatch/parity guards, and GGUF Q4K end-to-end selection/guard behavior.
- Fixed classifier/Silk narrow-parity issues: register narrow classifier gather kernels, infer checkpoint bias shapes from element count, use scalar F16 weight loads for Intel NEO OpenCL compatibility, and fail cleanly on corrupt parity checkpoints.
- Fixed SpaceOps correctness/ergonomics: enforce flat-shape validation centrally, return structured outlier/centroid results, identify population in all-null embedding-dimension errors, and keep MMD/LOO behavior aligned with tests/probes.
- Fixed VDM/decision behavior: randomize greedy tie action selection in `OutcomeStore`, honor minimize goal in nearest-outcome distribution, and align VDM endpoint with SystemOne wire protocol.
- Fixed LoRA/adapter handling: reject incomplete PEFT/ canonical/GGUF adapter slot coverage, reject unknown PEFT base-model sentinel in strict mode, and make GGUF LoRA unsupported-dtype/format errors actionable.
- Fixed NivaraChat/CLI behavior: reject ambiguous/missing quantization and wrong-knob combinations loudly; keep `NivaraChat` on MEAI.OpenAI for OpenAI-compatible chat while using OllamaSharp for Ollama decision/client paths where required.

### Performance

- GGUF Qwen decode/prefill perf work: native quantized prefill GEMM, fused QKV+RoPE GEMV kernels, decode attention/O-proj split and Q5_0/Q8_0 subgroup GEMV paths, MLP gate/up+down split profiling/hoists, and subgroup/broadcast probe follow-ups with recorded evidence.
- SpaceOps: use `TensorPrimitives.Dot` for MMD quadratic path and record A/B baseline.

## [1.5.7] - 2026-12-12

### Breaking

- **LoRA SFT adapter API replaced (#1693)**: removed public `Nivara.Silk.LoraSftAdapterBundle` / `LoraSftAdapterEntry` and `SilkLoraAdapterLoader.ValidateAndParse(LoraSftAdapterBundle, ...)` from `Nivara.Extensions`. Use the canonical `Nivara.AI.LoraAdapterBundle` / `LoraAdapterIO` / `LoraAdapterArtifact` API for LoRA adapter load/save/validation.
- **Column/series factory API cleanup**: replaced builder/factory types with non-generic static siblings following the `Task`/`Task<T>` pattern. `NivaraColumn.Create<T>(...)` / `NivaraSeries.Create<T>(...)` are the canonical, type-inferable entry points; `NivaraColumnFactory.CreateFromNullable<T>` folded into `NivaraColumn`; `NivaraColumnBuilder`/`NivaraSeriesBuilder` removed. Call sites and collection-builder attributes updated; APICompat suppressions record the intentional break.
- **Checkpoint serialization format replaced (#1693, IO P3)**: `ModelSerializer` JSON+base64 checkpoint/state-dict serialization replaced with the canonical Nivara binary artifact envelope (`nivara-artifact-v1`, kind=checkpoint, version=1) with raw tensor blocks and CRC32C checksums. `StateDictToJson`/`JsonToStateDict` replaced by `StateDictToBytes`/`StateDictFromBytes`. Legacy JSON checkpoint compatibility is not retained.
- **`LoraAdapterSerializer` retired (#1757)**: legacy LoRA adapter serializer removed; use the canonical `LoraAdapterIO` / `LoraAdapterArtifact` path.

### Added

- **Canonical LoRA adapter artifact IO and CPU applier (#1693)**: canonical `LoraAdapterArtifact`/`LoraAdapterIO` load/save/validation, merged-model artifact and dtype alias support, and migration of LoRA consumers to the canonical adapter path.
- **PEFT LoRA adapter interop (#1763)**: import/export PEFT LoRA adapters for Llama-family models with config validation/export fidelity, mapping coverage, and documented interop workflow.
- **GGUF LoRA adapter interop (#1777, #1787)**: GGUF LoRA adapter import/export, `LoadAuto` routing/format detection (including quantized adapters), Q4_0/Q8_0 LoRA tensor support with gguf-py reference fixtures, and fp16 block-scale underflow warning during quantized export.
- **LoRA consumption recipe and boundary (#1778, #1776, #1775)**: canonical-target `AttachLora` overloads and promoted `LlamaForCausalLM`/LoRA attach public API; consolidated LoRA target mapping across PEFT, canonical, and Silk; documented .NET consumption boundary and end-to-end recipe.
- **NivaraInference adapter CLI parity (#1780/#1801 follow-up)**: `--adapter` and `--merge-adapter` CLI flags for SmolLM/Qwen, adapter CLI validation, and rejection of missing adapter paths before model load.
- **NivaraChat LoRA adapter showcase (#1764, #1765/#1767, #1766, #1768, #1769)**: Qwen worklog LoRA showcase with MEAI tool dispatch, committed worklog LoRA adapter artifact, PEFT auto-load/path resolution and Silk-only ecommerce extraction showcase, Silk merge-adapter via CPU materialization for Qwen/SmolLM, greedy Silk argmax decode, and incremental Silk Qwen chat token streaming.
- **INT4 decode and quantization (#1501, silk-int4, #416, #1684)**: INT4 block-32 quantizer/enum, SmolLM INT4 decode path and probe, staged-norm/fused QKV+RoPE INT4 kernels, Qwen INT4 wiring, fused INT4 decode kernels/launchers wired into runners, CPU INT8 quantized Llama decode parity (including BF16-stored path), and Silk trainer INT8 quantization knob surfaced in `ft-lora` CLI/report.
- **EmbeddingGemma2 embedder (#1696, #1702, #1703, #1711-#1714, #1736)**: EmbeddingGemma2 text config/tokenizer/profile, CPU reference runner, MEAI embedder, Silk hybrid OpenCL runner with CPU-glue reduction (device PLE slice/norm, per-head RMSNorm, layer scalar/elementwise products, masked mean-pool), real-checkpoint CPU vs Silk parity gate/evidence, NivaraInference CLI/matrix/release wiring, and RAG/MultiView embedder-agnostic selection.
- **NivaraVdm sample (#1697, #1698, #1700)**: Venn-style decision model sample with embedder head and outcome store, Silk-only MiniLM path with pooled CLS forward and timing baseline, plus warmup/iters benchmark runs.
- **Frame/column IO formats (#1691, NVZ, SafeTensors writer, #1725)**: NVZ frame format writer/reader/lazy scan with `NIVARA` magic header, NPZ frame round-trip support, minimal `SafeTensorsWriter` (F32 plus I32/I64/F16/BF16 overloads) with deterministic ordinal-name order, and nvz/npz read-baseline probe.
- **VectorData embedding-frame adapter (#1694)**: `VectorData` embedding-frame upsert adapter with row validation before upsert and integration/usage docs.
- **Query/column capabilities (#1300, #1301, #1302)**: `TryGetReadOnlyTensorSpan` expanded for materialized chunked columns; operator-level fusion rule for select/filter/project/sort with expression AST rewriter and equivalence/plan-rewrite coverage; generic-math dispatch collapsed for aggregation, sort comparer, and window frame paths.
- **Samples/CLI hardening (#1704, #924, #1719)**: `SampleArgs` typed explicit parsing helpers adopted across samples; NivaraChat fails loudly on wrong knobs with argument-validation coverage and knob matrix; typesafe `nivara` in-process Laya honors `--precision`.
- **Benchmark/release tooling (#1615, #354)**: leg-aware benchmark runner profiles/recovery plus benchmark compose tool/manifest and required/waiver carry-forward policy; perf gate treats stable-row ops/s misses as warn.

### Changed

- **SafeTensors/IO layout**: moved SafeTensors format I/O to `Nivara.IO` and kept AI helper as thin `Nivara.AI.SafeTensorsLoader`; promoted/extended SafeTensors writer; documented usage and deterministic ordering.
- **LoRA/fine-tuning workflow**: NivaraChat/NivaraInference adapter flows migrated to canonical artifacts; worklog SFT next-token label alignment fixed (#1749); Silk eval loss-only prompt-masked CE path added (#1755); ft-eval run-of-record scripts/provenance and LoRA run-of-record numbers refreshed (#1675).
- **NivaraChat/RAG samples**: RAG/MultiView made embedder-agnostic via `IEmbeddingGenerator` with cache identity/selection coverage; shared causal-LM generator and per-component backend reporting retained while adapter/precision paths hardened.
- **Documentation**: refreshed LoRA/IO/EmbeddingGemma/VDM/SILK/DECISION-MODELS docs, added NPZ/NVZ/SafeTensors/VectorData/LoRA consumption docs, and retired stale plan/TODO artifacts.

### Fixed

- Parquet nullable value-type null round-trip preserves nulls (#1695).
- `LoraAdapterIO.LoadAuto` rejects unsupported formats clearly and routes quantized GGUF adapters correctly.
- Missing adapter path rejected before model load in NivaraInference (#1780) and adapter CLI validation/merge-adapter guard fixes applied.
- NivaraChat wrong-knob handling now fails loudly (#924); typesafe `nivara` in-process Laya honors precision (#1719); VDM fails loudly when requested embedder weights are missing.
- Silk/Qwen/SmolLM adapter+decode fixes: ignore non-zero PEFT `lora_dropout` for inference, Qwen ecommerce-extract `--merge-adapter` guard fix, stale Qwen placeholder parity fixtures skipped, and INT4/LoRA kernel/guard correctness fixes.
- XML doc cref/param/malformed-comment warnings burned down and suppressions removed (#1531, #1532, #1533).
- Perf gate soft-gates stable-row ops/s misses to reduce noisy false failures (#354).

## [1.5.6] - 2026-12-05

### Breaking

- **Checkpoint format replaced (ADR-012, #1561)**: `ModelSerializer`/`TrainingLoop` checkpoints now use the versioned `nivara-training-v1` mixed-training schema (parameter role/dtype metadata, optional trainable-mixed native payloads, optimizer state). Legacy checkpoint format compatibility is intentionally removed; older checkpoint files must be regenerated.

### Added

- **Native training mixed precision (Tier A, ADR-012 / #1557-#1565)**: trainable mixed parameter contract and enumeration for mixed native modules, optimizer master-weight sync for trainable mixed parameters, mixed trainable-native backward routing, versioned mixed-training checkpoint format with restore, `DataParallelTrainer` mixed-parameter handling, BFloat16 Adam/AdamW kernels, and BFloat16 `TypeConverter` parity. Proving-ground coverage includes Worklog LoRA SFT training/checkpoint resume and native-training smoke tests/docs.
- **NivaraInference narrow/compare CLI coverage**: native Silk narrow benchmark/compare for supported BERT-family models, compare/compare_diag mode exposure where implemented, ModernBERT Silk narrow compare, and Laya CPU narrow compare (#1646, #1649, #1651, #1652).
- **NivaraInference matrix output**: matrix generator and embedded CPU/Silk support matrix in `samples/NivaraInference/README.md` and CLI help.
- **NivaraFineTuning precision controls**: precision knob for LoRA modes with CLI precision guard tests and documented precision matrix/knobs (#1682).

### Changed

- **NivaraInference training showcases honor inference precision**: training showcase paths now follow the selected inference precision contract (native/bf16/fp16) instead of ignoring the switch (#1644/#1645).
- **Silk decode attention default**: prefer split decode attention+oproj by default after the fused-vs-split sweep on the maxWG 1024 iGPU path (#1496).
- **Nivara.Samples refactoring**: promoted shared helpers/utilities (BenchStats, NivaraChat helpers, Qwen utilities, minimal inference helpers, `RunToolsSilk`) into `Nivara.Samples` and removed CLI project references from `Nivara.Tests` (#1618-#1620, #1625, #1635, #1636, #1637).
- **NivaraChat/RagEval evaluation hardening**: deterministic/fail-loud judge with JSON response format, provenance header validation, query strata and per-stratum reporting, learned retrieval weight export/loading, fold-aware eval plumbing, and headline-vs-regression strata reporting (#1622-#1624, #1630, #1631).
- **Fine-tuning eval harness**: worklog case-success metric, report summary/per-case output and provenance, and eval harness documentation (#1672-#1674).
- **Documentation**: refreshed native-training guidance (AUTODIFF/model docs/fine-tuning sample), BLAS/ILGPU/SILK/DistilBERT/Laya/ROADMAP doc updates, and stale plan-doc cleanup.

### Fixed

- Reject or natively route unsupported Silk narrow benchmark/compare cases instead of silently falling through (#1646).
- SmolLM real-weights profile mode made explicit with profile-rejection coverage; vision Silk narrow dtype loading made explicit; SmolLM Silk observability aligned and dead parameter removed (#1647).
- `NivaraIncident` worklog eval percent formatting made culture-invariant (#1680).
- Native Qwen checkpoint tests skip cleanly when the checkpoint is absent (#1637).

## [1.5.5] - 2026-12-02

### Added

- **Public API compatibility gate** (#1165, ADR-011): `Microsoft.CodeAnalysis.PublicApiAnalyzers`
  with `PublicAPI.Shipped.txt`/`PublicAPI.Unshipped.txt` baselines for `Nivara` and
  `Nivara.Extensions`, alongside existing package validation. Public API additions/removals/changes
  now require explicit baseline updates.
- **Packaging hygiene** (#1164, #1176): CS1591 enforced for `src` projects with XML docs shipped
  in packages, package metadata/validation enabled in CI/CD, `global.json` SDK pin, centralized
  package versions via CPM, and `src` lock files with locked-mode restore.
- **Silk flash-decode** (#1497): KV-split decode attention (`decode_gqa_attention_splitkv_partial`
  / `reduce`) with `SilkFlashDecodeMode`, SmolLM/Qwen runner+session plumbing, and NivaraInference
  `--flash-decode on|off` / `--flash-decode-kv-chunk N`. Default remains split decode; `On` fails
  loudly on impossible/unsound configs.
- **Silk chunked Llama LoRA CE** (#1457): chunked LM-head projection + prompt-masked
  cross-entropy in `SilkLlamaLoRATrainer` avoids persistent full `[seq, vocab]` device
  logits/dLogits buffers (Qwen ~152k vocab). Two-pass vocab-chunk CE with configurable
  `ChunkVocab` (default 8192) and chunk-boundary parity tests.
- **Silk Lora decode/projection fusions**: fused base+LoRA GEMV for decode projections (#1546);
  LoRA-aware decode MLP/O-proj fusion re-enabled with unsupported int8 guard (#1545); bf16/int8
  LoRA-aware decode composition (#1553); LoRA-composed Q/K GemmBiasRope prefill path with
  F16/Bf16Act kernels/dispatch (#1548).
- **Silk kernel fusions**: flash-style CausalGqa backward without materializing probs (#1458);
  fused GemmSwiGlu forward/backward for SmolLM/Qwen prefill and trainer (#1459); fused RMSNorm
  residual forward/backward in prefill and LoRA trainer (#1460); fused matmul epilogues
  (BF16 tiled GemmAdd residual) for SmolLM/Qwen prefill (#1463); fused LoRA scale+add and
  B-GEMM scaled-accumulate epilogues (#1462); fused RoPE into decode QKV GEMV and prefill QKV
  bias+RoPE, including GemmBiasRope row4 epilogues (#1461, #1542).
- **Vision narrow precision on Silk** (#1349): native bf16/fp16 conv2d kernels/launchers and
  vision runner paths wired into NivaraInference (`--silk --precision fp16/bf16` for supported
  vision models), with measured benchmarks recorded in docs.
- **Laya joint representation learning** (#1260): opt-in joint representation mode in the Laya
  act path, joint act-gradient propagation through Silk Laya head trainer, and joint optimizer
  weighting helpers for adaptive training.
- **SilkModernBertHeadTrainer** parity/smoke evidence and tests (#1581), with GeluExact backward
  parity aligned (#1583).
- **Silk inference API consistency** (#1567): TinyShakespeare session BF16 overloads and disposal
  guard; Silk vision session wrappers for MobileNetV2 and ResNet18 with documented runtime ownership.
- **Perf harness workflow** (#1574): schema version and stable scenario IDs in
  `Nivara.PerformanceTests` JSON, `release/perf_diff.py` for release-to-release comparison, and
  documented comparison workflow.
- **Release/benchmark tooling**: leg-aware benchmark runner with recovery (`--only-missing`,
  `--legs`, `--skip`/`--allow-missing`), smoke check, CRLF/batch hardening, capture metadata and
  cross-machine comparison rules, OpenCL driver metadata exposure, consolidated `release/regen_perf_table.py`,
  benchmark/docs refresh task templates, and changelog-review gate before tagging (#1506-#1515, #1507, #1508, #1510-#1514).

### Changed

- **Breaking:** Internalized the query-planning model (#1165, ADR-011). `IQueryOperation<T>`,
  `IQueryOperation`, `IQuerySource`, and `QueryPlan` are no longer public; `QueryFrame.ToQueryPlan()`
  is now internal. The supported query contract remains `NivaraFrame`/`QueryFrame` and public
  diagnostics/query APIs that do not expose planning types.
- **Breaking:** `ColumnExpression.ResultType` no longer exposes a public or protected setter (#1165).
  Trusted internal subclasses use a private protected setter; `ColumnExpression` remains a public
  expression value type for the QueryFrame DSL, not a supported external subclassing seam.
- **Breaking:** Internalized query execution/planning helper types not required by in-repo consumers
  (#1529): `ExecutionEngine`, `IExecutionStrategy`, `QueryDiagnostics`, and `QueryPlanAnalyzer` are
  no longer public. `ExecutionProgress` remains public.
- **Packaging/deps**: removed `NU5104` prerelease-dependency suppression (#1509) and moved to
  `Parquet.Net` 6.1.0 release. Package validation baseline remains `1.5.4`.
- **Silk SmolLM/Qwen decode/prefill**: RoPE fused into QKV path (#1461, #1542) — cached decode
  uses fused `rms_norm_gemv_*_rope` kernels/launchers (f32, bf16, int8, subgroup variants) when no
  LoRA fallback is active; prefill/full forward fuses Q/K bias+RoPE into `gemm_row4_bias_rope*`
  epilogues when alignment/LoRA conditions hold, with fallback to `RotaryQkBias`.
- **Documentation**: consolidated Silk/Silk-parity docs and evidence maps; added LoRA certification
  boundary; clarified Silk precision/parity claims; added CLI/sample CPU vs Silk coverage inventory;
  refreshed v1.5.4 release docs; moved release retrospectives to `release/vX.Y.Z/RELEASE-REVIEW.md`.
- **Release process**: RELEASING requires changelog review against `git log <previous-tag>..HEAD`,
  benchmark runner smoke check, and explicit handling of partial/incomplete benchmark runs.

### Fixed

- `GpuTokenClassifier` embedding gather layout corrected and training smoke made deterministic (#1591).
- `SilkModernBertHeadTrainer` uses `Silk GeluBackward` for GeluExact backward parity (#1583).
- `SilkLlamaLoRATrainer` / CausalGqa backward no longer materializes the full probs matrix (flash-style backward, #1458).
- SmolLM CPU fp16 (Half) generation rejected up front with a clear message (#1350); Silk fp16 rejection reasons clarified for SmolLM/Qwen.
- Restored binary-compatible overloads for Laya joint API (#1260 follow-up) and baseline ctor/Open overloads for package validation (#1497 follow-up).
- Base int8 kernels compiled outside subgroup guard (#1548 follow-up); SmolLM `hiddenDim` initialized in runner constructor (#1459 follow-up).
- Release benchmark runner: clean failed-leg artefacts for `--only-missing` recovery, fail loudly on missing/failed legs, and write `status.txt` only on full success (#1512).

## [1.5.4] - 2026-11-25

### Added

- LoRA / SLM fine-tuning showcase: minimal `LoRALinear<T>` module with gradient check,
  mixed-dtype `LoRALinear<TModel, TWeight>` for a frozen Llama base, adapter injection
  into `LlamaForCausalLM` (q/v/k/o/ffn targets) with merge, adapter-only save/load
  (`LoraAdapterSerializer`), generic Llama-family CPU SFT trainer, Silk (OpenCL) iGPU
  causal-LM LoRA training with CPU/Silk parity, LoRA adapter bundles in Silk Qwen/SmolLM
  inference, and `ft-eval`/`ft-lora` CLI plus reports.
- Autodiff freeze mechanism for base weights (`RequiresGrad = false` propagation).
- `Nivara.Samples` helpers: SmolLM/Qwen causal-LM loading and chat templates promoted
  out of the sample projects.
- Silk quantized decode: INT8 block-32 decode weights with in-kernel dequant for the
  Qwen and SmolLM runners (gated by `NIVARA_SILK_INT8`).
- Silk decode performance: subgroup reductions for decode GEMV, K-split decode GEMV,
  vload4 weight-load vectorization, normed-x staging in local memory, Option B two-dispatch
  MLP decode fusion, decode MLP decomposition for multi-WG occupancy, QK rotary fusion, and
  host/pipeline overhead reductions (buffer reuse, RoPE table pre-sizing).
- Silk long-kvLen decode attention shape and O-projection fusion measurement.
- NivaraInference: Laya decision-head CPU training path; `--silk --precision fp16`
  exposure; opt-in `--blas` for NivaraIncident (parity with `--silk`).
- NivaraFineTuning: BF16 training on CPU and Silk.
- Nivara.SimdProbe: `--blas` A/B (managed vs OpenBLAS GEMM/GEMV).
- Documentation: consolidated LoRA guide (`docs/LORA.md`), generic Silk trainer design note,
  and SILK.md sections for decode attention, host/pipeline overhead, fused MLP block bytes,
  and INT8 block-32 format.

### Changed

- Silk decode measurement/reporting: achieved GB/s guidance for decode GEMV, BF16 decode
  GEMV GB/s, `gemm_gemv_add` O-projection GB/s, multi-slot `rms_norm_gemv` GB/s, prefill
  GEMM GB/s and GFLOP/s, and fused MLP block GB/s with a documented bytes-moved model.
- NivaraChat: adaptive-eval parity now states compared components; per-component backend
  reporting matrix; shared causal-LM generator across Qwen/SmolLM/Batched clients.
- NivaraInference: Qwen synthetic CPU/Silk benchmark reporting aligned; SmolLM CPU/Silk
  diagnostics and synthetic parity fallback.
- Documentation: retired NIVARACHAT-SILK-GAPS.md and the stale NivaraInference Silk gaps
  umbrella plan; corrected stale `--silk --precision fp16` rejection claims; aligned
  `--silk`/`--blas`/CPU reporting in NivaraIncident; removed vision Silk BF16 runner
  shims that only widened to float.
- `SilkDistilBertTrainer` `Backward`/`AdamUpdateAll`/`ExportGradients` promoted to public;
  `ZeroGradients` added to `SilkLayaHeadTrainer`; TinyShakespeare Silk CLI help updated.

### Fixed

- Silk runtime lifetime across head training (avoid dispose crash); deferred Silk
  head-training probe until after index builds.
- Gather row counts in the Silk TinyShakespeare runner; `maxBatch`/`maxSeqLen` OOM guard
  enforced in `SilkTinyShakespeareTrainer`; `trainableLayerCount` (partial/frozen training).
- Context-window growth in the non-cached path and cache-overflow handling.
- Silk subgroup follow-ups: force-fallback hook and docs.
- Mixed-dtype LoRA adapter round-trip coverage; SFT prompt-masking cross-entropy loss.

## [1.5.3] - 2026-11-20

### Added

- Silk/OpenCL token-level classifier (`GpuTokenClassifier`) and entity training paths in
  NivaraChat (`EntityTextModel`, `EntityTrainer` with `useSilk`), plus retrieval training
  with pairwise loss on Silk (`SilkRetrievalTrainer`).
- Silk head training for ModernBERT (`SilkModernBertHeadTrainer`, `SilkModernBertHeadWeights`)
  and a new `modernbert train-head` mode in NivaraInference (CPU and `--silk`, F32).
- TinyShakespeare transformer mode in NivaraChat with KV-cache decode, `--top-p` sampling,
  `--kv-cache`, and a Silk/OpenCL runner (`--silk`), including CPU-vs-Silk parity tests.
- Shared causal-LM generation loop (`CausalLmGenerator`/`CausalLmOps`/`CausalLmChatClientBase`)
  used by Qwen, SmolLM, and BatchedChatClient clients.
- `--silk --precision fp16` exposure for minilm, distilbert, distilbert_sst, modernbert,
  and laya inference paths.
- Per-component backend reporting matrix printed by inference modes.
- `ToSilkWeights()` export helper on `BatchedTransformer`.

### Changed

- NivaraChat clients (Qwen, SmolLM, Batched) migrated to the shared causal-LM generator;
  KV cache defaults on for `BatchedChatClient` and `TransformerMode`.
- `SilkDistilBertTrainer` `Backward`/`AdamUpdateAll`/`ExportGradients` promoted to public;
  `ZeroGradients` added to `SilkLayaHeadTrainer`.
- Text/token classifiers documented as F32-only on Silk.
- Backend reporting and adaptive-eval parity reporting now state compared components.

### Fixed

- Silk runtime lifetime across head training (avoid dispose crash); deferred Silk
  head-training probe until after index builds.
- Gather row counts in the Silk TinyShakespeare runner.
- Context-window growth in the non-cached path and cache-overflow handling.

## [1.5.2] - 2026-11-16

### Added

- ONNX export (Phase 1) supported-subset verification: documented supported/unsupported modules and option constraints in `docs/ONNX.md`; parity against ONNX Runtime pinned by `tests/Nivara.Tests/Onnx/` (MLP, TransformerBlock, classifiers, conv, norms, mixed precision) plus unsupported-export throw tests.
- `Linear<TModel, TWeight>.Uninitialized(...)` / `Embedding<TModel, TWeight>.Uninitialized(...)`
  and `BindWeight(...)` — construct a module whose weight is left unallocated so a
  checkpoint can be bound without the load-time transient (the constructor previously
  allocated the weight twice: placeholder plus initialiser array). `Weight` is null until
  bound; `Forward`/`StateDict`/`GatherRows`/`ExportToOnnx` throw "… has not been loaded"
  rather than reading an empty tensor. `LoadStateDict` materialises the parameter when
  the module was constructed this way. `ModernBertEncoder`, `LayaDecisionHead`, and
  `LlamaForCausalLM` (and their layer/attention submodules) load this way internally.
- Follow-up #1237 tracks the same treatment for `MiniLMDistilled` / `DistilBert`.
- Frame-level dataset operations on `NivaraFrame`/`QueryFrame`: `Split`, `Shuffle`, `Batch`, and
  `StratifiedSplit` (with subset frames materialised via a full permutation slice), plus
  `FrameDatasetTests`.
- Public `TryGetReadOnlyTensorSpan` on `IColumnStorage<T>` and `NivaraSeries<T>` (and the
  `NivaraColumn` surface) exposing a zero-copy read-only tensor view when the column is
  contiguous and null-free, with parity/edge-case coverage.
- Native-by-default model loading for SmolLM, Qwen, Laya, and ModernBERT: each model loads
  at exactly one dtype (its checkpoint dtype), with zero-hop narrow reads, resident-weight
  byte reporting, and `--synthetic-weights` for reproducible testing. `MiniLM`/`DistilBERT`
  gained the same deferred-init treatment.
- Silk/OpenCL native paths: Qwen and SmolLM route their native/default path to BF16 on Silk;
  Laya routes to F16; Laya decision-head training runs on Silk (incl. BF16 narrow lane);
  NivaraChat gained Silk training and inference paths.
- Qwen parity fixtures (torch-generated) with native checkpoint and CLI argument coverage;
  `NivaraChat` updated to native-only load surface.

### Changed

- `StateDictLoader` mixed-target bind sites now use `BindWeight(...)` and default the
  bound tensor's `RequiresGrad` to `true` when the module was deferred (previously it
  silently became `false`).
- Same-dtype `Linear.LoadStateDict` / `Embedding.LoadStateDict` now preserve the target
  parameter's `RequiresGrad` instead of inheriting the (non-tracking) source's flag, so a
  checkpoint loaded into a trainable model keeps it trainable and a frozen parameter stays
  frozen. Closes #1238.
- `LayerNorm.Forward` now tracks gradients when only its affine parameters require grad,
  even on a constant input (previously it took the inference path and left `Weight`/`Bias`
  without gradients). Inference outside `GradientUtils.Grad()` is unchanged.
- `RMSNorm.Forward` and `BatchNorm1d`/`BatchNorm2d.Forward` (train and eval paths) now
  track gradients when only their affine parameters require grad, even on a constant
  input, mirroring the LayerNorm fix (#1240). `AccumulateGradient` calls are now guarded
  on the receiving tensor's `RequiresGrad` in `LayerNorm`, `RMSNorm`, `BatchNorm` and
  `Linear`, so frozen parameters no longer receive gradients. `LayerNorm` and `Linear`
  route their gate through `GradientUtils.ShouldTrackGrad` (single source of truth);
  `TransformerBlock`'s per-row norms own no parameters, so its six projections already
  trained on a constant input via `Linear`'s own gate (pinned by a new test).
- Laya `LoadWeights` no longer allocates the ~1.57 GB of short-lived ctor garbage
  (measured via `GC.GetAllocatedBytesForCurrentThread`); the allocation gate in
  `LayaNativeCheckpointTests` pins it below 16 MB.
- Removed the internal `Nivara.Data` mirror (type-name collision gate); callers use
  `Nivara.Dataset`. Stratified/split subset frames now go through a full permutation slice.
- Qwen/Silk native and BF16 default routing; SmolLM native-by-default loading; ModernBERT
  `TWeight`-generic mixed matmuls and fused-block views in `StateDictLoader`.
- `InferenceCliArgumentTests` coverage extended for the new modes and their guards.

## [1.5.1] - 2026-11-15

### Breaking changes (migration)

- `ResourceStatistics` (removed) → no replacement. The type was public but only ever reachable
  through the internal `NivaraResourceManager`, which has been deleted (#1168). Delete any
  reference; no shipped code path produced an instance.
- `QueryFrame.Dispose()` / `QueryFrame.DisposeAsync()` (and the typed `NivaraQuery<T>` /
  `NivaraGroupedQuery<TKey, T>` equivalents) no longer swallow a source-disposal failure:
  a failed close/flush now propagates out of `Dispose`/`DisposeAsync`. `Dispose` stays idempotent
  (a second call is a no-op, including after a failure), so `using`/`await using` cleanup can
  surface an I/O error. `ParquetLazySource.Dispose()` likewise propagates a reader-close failure
  instead of swallowing it. (#1170)

### Removed

- Internal abandoned-resource tracking subsystem (`NivaraResourceManager`: `Enable`/`Disable`/
  `ForceCleanup`/`GetResourceStatistics`/`TrackResource`/`UntrackResource`, the 30 s cleanup timer,
  and the tracking dictionary). It was internal and unreachable from a consumer, and its `Untrack`
  was an O(n) scan under a global lock on every frame/column dispose. Explicit `Dispose`/`Release`
  is now the only release path for frames, columns and query sources — the same one-source-one-release
  contract `FileStream` has.
- `NivaraColumn`/`NivaraFrame` no longer register themselves for abandoned-resource cleanup, and
  `NivaraFrame`'s constructor no longer computes the per-column memory estimate that was discarded
  when tracking was disabled.

### Changed

- `MemoryRecommendations` / `MemoryWarningLevel` moved to `src/Nivara/Helpers/MemoryRecommendations.cs`
  and `GetMemoryRecommendations` to the internal `MemoryAdvisor` class. Public API (`NivaraFrame.
  GetMemoryRecommendations`) and behaviour are unchanged.

### Fixed

- `NivaraBlas.UseBlas(path)` now honours `path` on the process's first OpenBLAS load and returns
  `false` with the path in `NivaraBlas.LastDiagnostic` when the file is missing or cannot be used;
  the previously dead `OpenBlasInterop.ExplicitPath` branch is live.
- The real reason a registration failed (ILP64 build, bad image, missing file) is now surfaced via
  `NivaraBlas.LastDiagnostic` instead of being swallowed and reported as "libopenblas.dll not
  found".

### Changed

- OpenBLAS thread count is applied once, at registration, instead of inside every `MatMul`/`Gemv`.
- `NivaraBlas.UseManaged()` and the `IDisposable` returned by `NivaraBlas.EnterBlas` restore the
  previous registration and the previous OpenBLAS pool size.
- `BlasOptions.OpenBlasThreads` is documented as process-wide; `BlasOptions.DllPath` is now wired
  through to the loader.

### Added

- `LayaDecisionHead.ForwardChoiceLogits` exposes differentiable choice logits for head-only training;
  the existing inference `Forward` path remains unchanged.
- `--rag-adaptive-eval` (#983): end-to-end adaptive retrieval/decision loop — retrieve, decide,
  learn from simulated feedback, persist the Laya head, evaluate on a held-out split, and write a
  deterministic markdown/JSON report. CPU path fully functional; Silk accelerates MiniLM embeddings
  and parity only.

## [1.5.0] - 2026-11-07

### Breaking changes (migration)

Nivara is pre-2.0 and 1.5.0 removes/renames several public types without an `[Obsolete]`
deprecation window. Migrate as follows:

- `DataFrameSchemaValidationException` (removed) → catch `QuerySchemaValidationException`
  (query engine) or `DataSchemaValidationException` (I/O) instead.
  `catch (DataFrameSchemaValidationException)` → `catch (QuerySchemaValidationException)` /
  `catch (DataSchemaValidationException)`.
- `SchemaValidationException` (ambiguous, removed) → `QuerySchemaValidationException` (query
  engine, ~60 call sites) or `DataSchemaValidationException` (Parquet reader/writer).
- `NivaraColumn` (non-generic factory, renamed) → `NivaraColumn`.
  `NivaraColumn.CreateFromNullable<T>(values)` → `NivaraColumn.CreateFromNullable<T>(values)`.
- Legacy `ExpressionEvaluator` (removed) → `FusedExpressionEvaluator`.
  `new ExpressionEvaluator()` → `new FusedExpressionEvaluator()`.
- Dead AutoDiff exceptions removed (`GradientComputationException`, `CircularDependencyException`,
  `InvalidBackwardCallException`, `TypeValidationException`) → `AutoGradException` or the standard
  `InvalidOperationException` / `ArgumentException` thrown by the hot paths.
- Array-based tensor conversions removed → span-based helpers in `TensorInteropExtensions`
  (`FromTensor`, `FromTensorSpan`, `ToTensor`, `FlattenFromTensor`, `ReshapeToTensor`).
- ILGPU removed from the shipped stack → Silk (OpenCL) backend (`Nivara.Silk`). See `docs/SILK.md`.

### Added

- **Silk (OpenCL) GPU backend + BERT/AI layer are first-class** — moved from samples into
  `src/Nivara.Extensions/Silk` (`Nivara.Silk`) and `src/Nivara.Extensions/AI` (`Nivara.AI`): runners, sessions, kernels, BERT/ModernBERT/Laya models, tokenizers, loaders, and the GPU seam.
- **Embeddings convention and Microsoft.Extensions.AI glue** — `NivaraEmbeddingExtensions` now maps between `NivaraColumn<float[]>`, `E0..E{n-1}` frames and `Microsoft.Extensions.AI` embeddings; null policies are explicit and named.
- **Arrow zero-copy export for real** — opt-in `ArrowConversionOptions.UseZeroCopy` aliases flat primitive column buffers (null-bearing columns rebuild validity bitmap); unsupported types throw `UnsupportedTypeException`.
- **Reachable streaming memory budget** — `QueryFrame.AsStream(NivaraExecutionContext)` plus `NivaraQuery<T>` overloads; context cloning; fixed default 10,000-row chunk.
- **ModernBERT benchmark levers** — `--seq`, `--warmup`, `--iters` on both CPU and GPU benchmark paths, selectable pass counts.
- **Qwen on Silk and faster decode** — distillation runs on the Silk backend; batched prefill and a fused per-token decoder; transposed-GEMV and fused GQA decode attention fast paths.
- **Seedable AutoDiff initializers and module overrides** — every initializer gained `seed`/`Random` constructors; `Conv*`/`VAE` accept custom initializers; seedable Kaiming init drives reproducible samples.
- **Documentation integrity gates** — every `File.cs:NN` reference, every gated csharp fence, the ADR index, and the docs navigation are machine-checked; 141 previously-ungated fences now have an authoring contract.

### Changed

- **Nullable columns are always mask-based** — `NivaraColumn<T>.Create` extracts a null mask and reports the underlying `ElementType`; null-nullable type checks removed.
- **Silk cached decode fuses projection norms** — Q/K/V and gate/up in one RMSNorm launch; no normalized-row materialization.
- **Conv defaults standardized** to He-uniform `sqrt(6/fanIn)` and fan-in aligned to weight shape.
- **Type-name disambiguation** — `SchemaValidationException` split into `QuerySchemaValidationException`/`DataSchemaValidationException`; `NivaraColumn` factory renamed `NivaraColumn`.
- **Rename: `DataFrameSchemaValidationException` removed** — never thrown; dead public surface.
- **BFloat16 and integer math** — BFloat16 admitted to AutoDiff types; mixed-type numerics use typed promotion.

### Fixed

- Flaky Streamix backpressure bridge test replaced ownership-gated overflow (see RELEASE15 review).
- 15 stale `CreateFromNullable` doc call sites and 84 dead doc references corrected.
- NivaraInference CLI hardened: rejects inert options before disk access; `--quick` alias for `--benchmark --iterations 1`.
- Streaming budget formulas no longer wrap around 2.1 TB; budget-derived sizing is reachable.
- Python vision benchmarks now pin `torch.set_num_threads`.
- BatchNorm, attention-mask, and fused kernel parity defects in Qwen path fixed (details in AUTODIFF addendum / QWEN doc).

### Removed

- **ILGPU** from the shipped stack as a first-class path; historical reference remains in tests/docs. Inference runs on Silk (OpenCL).
- Legacy `ExpressionEvaluator`, dead public AutoDiff exceptions, and array-based tensor conversions.

## [1.4.0] - 2026-08-21

### Summary

- Public streaming API (`QueryFrame.AsStream`, `ScanAsQueryFrame` factories, lazy factories), Over/WindowSpec window functions, fused expression engine with kernel IR, genuinely async `CollectAsync`, conditional expressions in LINQ, new aggregations (Quantile, Median, StdDev, Variance), public query/execution APIs, Parquet predicate pushdown, window overlap and streaming budget tracking.

### Notes

- AutoDiff promoted to inference-default with `GradientUtils.Grad()` opt-in; nullable domain enforced (ADR-001); spanified ops (ADR-002).
- .NET 10 → .NET 11 upgrade across core and extensions (System.Numerics.Tensors 11.x).

## [1.3.0] - 2026-08-14

### Summary

- Canonical `Json`/`Csv`/`Parquet` file-source entry points; immutable I/O options with `With()` builders; metadata-aware schema equality; `NivaraSeries<T>` virtual positional index and restored aggregates; Parquet/Arrow extended-domain round-trip; ML.NET faithful conversion; optimizer and loss APIs.

## [1.2.0] - 2026-08-05

### Summary

- Storage consolidated to single `ColumnStorage<T>`; tensor view zero-copy; AutoDiff boundary hardening and graph-building cleanup.
- Query engine: typed LINQ `frame.Query<T>()`, window expressions as first-class column expressions, rank family windows.
- Null-handling and numeric promotion across mixed types promoted to typed path.

### Breaking changes (high level)

- `NivaraFrame.Dot`/`CosineSimilarity`/`ColumnNorms`/`RowNorms` removed; `NivaraSeries.Sum/Min/Max` removed (use column reductions).
- Model/checkpoint serialization bumped to `nivara-ss-v2`/`nivara-ckpt-v2`.
- `UseZeroCopy` (Arrow) removed (returned in 1.5).

## [1.1.0] - 2026-07-31

### Summary

- Inference-default AutoDiff (reverse graph via `Grad()`), relaxed type constraint to `IFloatingPointIeee754<T>`.
- NN module system: Conv1d/2d/Transpose, BatchNorm, LayerNorm, DepthwiseSeparableConv, TransformerBlock, MHA, VAE/ConvVAE, MaxPool, AdaptiveAvgPool.
- Optimizers SGD/Adam/AdamW, training loop, data parallelism, serialization.
- Samples: NivaraInference (MobileNet/ResNet), NivaraFineTuning, NivaraTimeSeries, NivaraTorch (55 PyTorch validated tests).

## [1.0.0]

### Summary

- Initial stable release of the columnar DataFrame core: typed columns/frames, LINQ query engine (lazy/eager/streaming/parallel), null masks, join/group/aggregation, CSV/JSON, Parquet/Arrow/ML.NET interop, diagnostics and pooling.
- Initial reverse-mode AutoDiff and VAE/ConvVAE samples.
