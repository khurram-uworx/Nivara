# Changelog

All notable changes to Nivara are documented here. Released versions are published to NuGet via the tag-triggered CD workflow (`v*` tags on `main`).

## [Unreleased]

### Added

- Public API compatibility gate (#1165): `Microsoft.CodeAnalysis.PublicApiAnalyzers` with
  `PublicAPI.Shipped.txt`/`PublicAPI.Unshipped.txt` baselines for `Nivara` and
  `Nivara.Extensions`, alongside existing package validation. Public API additions/removals/changes
  now require explicit baseline updates.
- ADR-011 records the public API gate and planning-surface decision.
- Silk Llama LoRA training (#1457): chunked LM-head projection + prompt-masked cross-entropy
  in `SilkLlamaLoRATrainer` avoids persistent full `[seq, vocab]` device logits/dLogits
  buffers (Qwen ~152k vocab). Two-pass vocab-chunk CE (max/sumexp merge, then dLogits/dNormed
  accumulation) with configurable `ChunkVocab` (default 8192) and chunk-boundary parity tests.
- Silk flash-decode decode attention knob (#1497): `decode_gqa_attention_splitkv_partial` and
  `decode_gqa_attention_splitkv_reduce` kernels, `SilkFlashDecodeMode` / launcher overloads, and
  SmolLM/Qwen runner+session plumbing. Default remains split decode; `On` is an explicit knob and
  fails loudly on impossible/unsound configs. NivaraInference exposes `--flash-decode on|off` and
  `--flash-decode-kv-chunk N` for Silk smollm/qwen paths.

### Changed

- **Breaking:** Internalized the query-planning model (#1165, ADR-011). `IQueryOperation<T>`,
  `IQueryOperation`, `IQuerySource`, and `QueryPlan` are no longer public; `QueryFrame.ToQueryPlan()`
  is now internal. The supported query contract remains `NivaraFrame`/`QueryFrame` and public
  diagnostics/query APIs that do not expose planning types.
- **Breaking:** `ColumnExpression.ResultType` no longer exposes a public or protected setter (#1165).
  Trusted internal subclasses use a private protected setter; `ColumnExpression` remains a public
  expression value type for the QueryFrame DSL, not a supported external subclassing seam.
- Silk SmolLM/Qwen: fused RoPE into the QKV path (#1461, #1542). Cached decode uses fused
  `rms_norm_gemv_*_rope` kernels/launchers (f32, bf16, int8, subgroup variants) to apply half-split
  RoPE to Q/K inside RMSNorm+GEMV, removing the separate `RotaryQk` dispatch and Q/K read-write pass
  when no LoRA fallback is active. Prefill/full forward fuses Q/K bias+RoPE into
  `gemm_row4_bias_rope*` GEMM epilogues when no Q/K LoRA is active and head alignment holds,
  removing the post-GEMM Q/K materialization and separate `rotary_qk_bias` dispatch; V bias remains
  separate and LoRA/unaligned cases fall back to `RotaryQkBias`.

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
- `NivaraColumn` (non-generic factory, renamed) → `NivaraColumnFactory`.
  `NivaraColumn.CreateFromNullable<T>(values)` → `NivaraColumnFactory.CreateFromNullable<T>(values)`.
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
- **Type-name disambiguation** — `SchemaValidationException` split into `QuerySchemaValidationException`/`DataSchemaValidationException`; `NivaraColumn` factory renamed `NivaraColumnFactory`.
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
