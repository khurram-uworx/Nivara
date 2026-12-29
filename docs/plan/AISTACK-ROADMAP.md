# AISTACK-ROADMAP — the road to complementing the .NET AI stack

**Status:** planning reference · **Scope:** AI/data plane — AutoDiff, tensor interop, ML.NET interop, dataset/eval layer · **Lens:** `docs/plan/AISTACK-REVIEW.md`

**Reassessed 2026-11-18 (issue #1292):** Phases 1–5 delivered on `main`. Phase 1 (ONNX export) substantially implemented (#866 closed); Phase 2 (flat embedding convention) delivered (#867 closed); Phase 3 (frame-level split/shuffle/batch/stratified) delivered (#1291); Phase 4 (frame-scoped metrics) delivered (#868 closed); Phase 5 (read-only views incl. `TryGetReadOnlyTensorSpan`) delivered (#107, #1290). Remaining items are open follow-ups listed per phase. Scope note: SafeTensors import + model layer + dataset API grew beyond the roadmap's original assumptions; ONNX export is no longer "the sole remaining interchange gap" but a delivered capability with a bounded supported subset.

This is the travel plan for closing the last mile between Nivara and the **local .NET AI stack** (Azure/cloud off the table): `System.Numerics.Tensors`, ML.NET, ONNX Runtime, TorchSharp, `Microsoft.Extensions.AI`, `Microsoft.ML.Tokenizers`. It complements `docs/plan/POLARS-ROADMAP.md` (expression engine) and `docs/plan/ARROW-ROADMAP.md` (columnar physics), which together supply the span-first, null-aware foundation this roadmap builds on.

---

## 0. Vision

> **Train in Nivara. Exchange with the .NET AI ecosystem. Data in, models out — no cloud required.**

Concretely, when this roadmap is done:

- AutoDiff modules **export to ONNX** (train in Nivara, deploy/run anywhere ONNX Runtime or ML.NET runs); ONNX import/inference inside Nivara is a non-goal (first-party ML.NET/ONNX Runtime).- **Embeddings** work as a flat `[rows, dim]` frame convention (column of `float[]`) — similarity/top-k via existing kernels — wired to `Microsoft.Extensions.AI.Embedding<T>` (no new column kind).- **Dataset operations** (split / shuffle / batch) are frame operations that feed `TrainingLoop`; **frame-scoped metric ops** (confusion matrix, per-class/regression summary frames) compute on frames (pipeline-level evaluation stays in ML.NET).- Data↔tensor conversion is zero-boxing and read-only-safe: no writable span ever exposed over immutable columns.

### Revised scope (2026-11-03, governing the phases below)

- **Phase 1 (ONNX):** **export only** — train in Nivara, deploy via ML.NET/ONNX Runtime. ONNX import/inference is a **non-goal** (ML.NET's `Microsoft.ML.OnnxTransformer`/ONNX Runtime already own it, first-party); Nivara competes on the data layer, not the runtime (see `docs/TENSORS.md`).
- **Phase 2 (embeddings):** **flat `[rows, dim]` frame convention**, not a new column kind — a column of `float[]` plus existing `RowCosineSimilarity`/`TopKDescending` kernels and MEAI `IEmbeddingGenerator` glue (`NivaraEmbeddingGenerator`). A new embedding column type is a non-goal; ARROW Phase B dependency removed.
- **Phase 3 (dataset):** unchanged in intent; `TensorDataset`/`DataLoader` already landed at the training-API level, frame-level split/shuffle/batch still pending.
- **Phase 4 (metrics):** **delivered** — frame-producing metric operations (confusion-matrix frame, per-class accuracy frame, regression summary frame) in `src/Nivara/Metrics/`. Pipeline-level evaluation (ML.NET metrics) remains a non-goal, deferred to ML.NET's first-party surface.
- **Phase 5:** already delivered via `AsTensorView()` (#107); unchanged.

> Each revised phase below states the revised plan first, followed by the **original plan retained for archeology** (labelled "Original plan").

### Where we are today

The strongest lens of the three. AutoDiff is a complete on-device stack (`src/Nivara/AutoDiff/`); ML.NET interop is first-class (`src/Nivara.Extensions/MLNet/`); MEAI embedding integration is proven in samples (`samples/NivaraChess/ChessEmbeddingGenerator.cs`, `samples/NivaraChat/` uses MEAI + Agents + OllamaSharp); PyTorch-validated kernels bridge the weight ecosystem (the grown NivaraTorch suite: Llama decoder blocks, banded/batched attention, RMSNorm, rotary embeddings, …, in `tests/Nivara.Tests/NivaraTorch/`). Several pieces now landed beyond the original assumptions: dtype-aware SafeTensors import + model layer, MEAI `NivaraEmbeddingGenerator`, `RowCosineSimilarity`/`TopKDescending`, and `TensorDataset<T>` + `DataLoader`, plus a lazy zero-copy view via `AsTensorView()`. The last mile is now largely closed on `main` (reconciled 2026-11-18, issue #1292): **ONNX export** is delivered in `src/Nivara.Extensions/Onnx/OnnxExporter.cs` with `IOnnxExportContext`/`Module<T>.ExportToOnnx` hooks, documented in `docs/ONNX.md`, and runtime-parity verified via ONNX Runtime (`tests/Nivara.Tests/Onnx/*`); **flat embedding convention/AI glue** is delivered (`src/Nivara.Extensions/AI/NivaraEmbeddingGenerator.cs`, `NivaraEmbeddingExtensions.cs`, `docs/EMBEDDINGS.md`, `NivaraFrame.RowCosineSimilarity`/`RowDot`); **frame-level split/shuffle/batch/stratified ops** are delivered (`src/Nivara/Data/FrameDataset.cs`, `Nivara.Dataset`/`FrameDataset`); **frame-scoped metrics** are delivered (`src/Nivara/Metrics/*`, `docs/METRICS.md`); and **read-only tensor views** are delivered via `AsTensorView()` plus `TryGetReadOnlyTensorSpan` (#1290). What remains is bounded and additive: ONNX supported-subset gaps (`ConvTranspose2d`, `MaxPool`/`AvgPool`, standalone `MultiheadAttention`, batched `TransformerBlock` input), and chunked-column `TryGetReadOnlyTensorSpan` expansion. Frame-level batching is now wired into `TrainingLoop`/`DataParallelTrainer` additively alongside `DataLoader` (#1299). Other tensor conversions remain element-copy deliberately, for immutability (`src/Nivara/Tensors/TensorInteropExtensions.cs::ToTensorSpan`; zero-copy reads via `AsTensorView()`).
### Non-goals (explicit)

- **No Azure/cloud.** No Azure OpenAI, Azure ML, AI Foundry, or cloud vector stores — this roadmap stays fully local.
- **No reimplementation of ONNX Runtime or ML.NET.** They are *interchange targets*, not competitors. This roadmap bridges to them.
- **No runtime ONNX dependency in core.** ONNX interop belongs in `Nivara.Extensions` (same boundary rule as Arrow/Parquet); core keeps `System.Numerics.Tensors` only.
- **No mutable tensor exposure over immutable columns.** Read-only views or copies only — immutability is non-negotiable.
- **No ONNX import/inference in Nivara** (re-scoped 2026-11-03). Importing/running ONNX models is a first-party concern of ML.NET (`Microsoft.ML.OnnxTransformer`) and ONNX Runtime; Nivara does not reimplement them (see `docs/TENSORS.md`). Only **export** of Nivara-trained modules to `.onnx` is in scope.
- **No new "embedding column" kind.** Embeddings are a flat `[rows, dim]` frame convention (column of `float[]` + existing kernels + MEAI glue). No ARROW variable-binary layout, no column-type addition.
- **No pipeline-level evaluation/metrics.** Nivara ships only frame-scoped, frame-producing metric ops; pipeline/feature-level evaluation is ML.NET's first-party surface.
---

## 1. The roadmap

### Phase 1 — ONNX export *(revised)* / originally export+import

> **Revised plan (2026-11-03).** **Export only.** Train in Nivara, export the trained module to `.onnx`, and run inference elsewhere via ML.NET/ONNX Runtime. Provenance: user positioning steer (consistent with `docs/TENSORS.md` — Nivara owns the data layer, the platform owns the runtime); ONNX import/inference is a first-party ML.NET concern (`Microsoft.ML.OnnxTransformer`), so competing with it is out of scope. Smaller than the original, and honest about where Nivara ends.
>
> Scope (revised): traverse the module graph (`Module<T>`, `StateDict()`) and emit a minimal ONNX graph for the common module set — `Linear`, `Embedding`, `Conv1d`/`Conv2d`, `BatchNorm`, `LayerNorm`/`RMSNorm`, `TransformerBlock`/`MultiheadAttention`, activations, `Sequential` — including weights and inference-mode ops. Export lives in `Nivara.Extensions` (`Nivara.Onnx` namespace); **no ONNX import/inference**, **no runtime ONNX dependency in core**.
>
> Non-goal (explicit): importing/running ONNX models inside Nivara — use ML.NET/ONNX Runtime directly on the exported model or over frame data.
>
> Acceptance (revised): a trained `Linear`→`ReLU`→`Linear` (and a `TransformerBlock`) export to `.onnx`; the file loads in ONNX Runtime/ML.NET and reproduces inference output within float tolerance; round-trip tests vs. the same module run through Nivara directly.
>
> **Original plan retained for archeology** (below):
>
> ### Phase 1 (original) — ONNX export/import *(the highest-value bridge)*
**Motivation:** Nivara-trained modules currently speak only their own JSON state dicts and SafeTensors. ONNX is the universal local model format; export/import is what turns Nivara from a self-contained training stack into the data layer of the local .NET AI ecosystem.

**Status note (reconciled 2026-11-18, issue #1292; #866 closed):** SafeTensors import side delivered (dtype-aware loader + model layer + `StateDictLoader`); **ONNX export delivered** — `src/Nivara.Extensions/Onnx/OnnxExporter.cs` (+ diagnostics/proto), core hooks (`IOnnxExportContext`, `Module<T>.ExportToOnnx` overrides), `docs/ONNX.md`, and `tests/Nivara.Tests/Onnx/*` (MLP/classifier/conv/embedding/norm/transformer/mixed precision). Runtime parity verified via ONNX Runtime for the delivered subset. Import/inference remains a non-goal (first-party ML.NET/ONNX Runtime). Open follow-ups: `ConvTranspose2d`, `MaxPool`/`AvgPool`, standalone `MultiheadAttention` (use `TransformerBlock`), batched `TransformerBlock` input, grouped/asymmetric conv constraints (validated at export).
**Scope:**
- **Export:** traverse the module graph (`Module<T>`, `StateDict()`) and emit a minimal ONNX graph for the common module set — `Linear`, `Embedding`, `Conv1d`/`Conv2d`, `BatchNorm`, `LayerNorm`/`RMSNorm`, `TransformerBlock`/`MultiheadAttention`, activations, `Sequential` — including weights and inference-mode ops.
- **Import:** parse ONNX protobuf and materialize inference into Nivara (via a span-based ONNX reader or `Microsoft.ML.OnnxRuntime` in `Nivara.Extensions`), landing output tensors into frames.
- Target `Nivara.Extensions` (`Nivara.Onnx` namespace) with an `onnx` dependency there, never in core.

**Key files:** new `src/Nivara.Extensions/Onnx/` (exporter + importer), `src/Nivara/AutoDiff/Nn/` (module metadata/op enumeration for export), `src/Nivara/Tensors/TensorInteropExtensions.cs` (output → frame).

**Dependencies:** the span/null-aware foundation from POLARS-ROADMAP Phases 1–2 and ARROW-ROADMAP Phase D (zero-copy output landing).

**Acceptance criteria:**
- A trained `Linear`→`ReLU`→`Linear` and a `TransformerBlock` module export to `.onnx`; the file loads in ONNX Runtime and reproduces inference output within float tolerance.
- An ONNX model imports and runs over a `NivaraFrame` input, producing a frame output.
- Round-trip tests + parity vs. the same module run through Nivara directly.

**Risks:** ONNX op coverage (attention, layer-norm variance) is non-trivial; mitigation: start with the transformer/MLP subset actually exercised by samples, and use ONNX Runtime (not a hand-rolled interpreter) for import inference.

---

### Phase 2 — Embeddings as a flat `[rows, dim]` frame convention *(revised)* / originally "embedding columns as a data type"

> **Revised plan (2026-11-03).** **No new column kind.** Embeddings are a flat `[rows, dim]` frame convention — a column of `float[]` (or a frame of embedding columns) scored with the existing `RowCosineSimilarity`/`TopKDescending` kernels and MEAI `IEmbeddingGenerator` glue. Provenance: user positioning steer (consistent with `docs/TENSORS.md` — Nivara owns the table, the BCL owns the math); a new embedding column type is a non-goal; the ARROW Phase B (variable-binary layout) dependency is removed.
>
> Scope (revised):
> - Documented interop pattern: build a frame from `GeneratedEmbeddings<T>` and score rows via `NivaraFrame.RowCosineSimilarity`/`RowDot` (existing).
> - MEAI glue: promote `NivaraEmbeddingGenerator` (already in `src/Nivara.Extensions/AI/`) to the data-layer helper, with `NivaraFrame` ↔ `GeneratedEmbeddings<T>` conversion (already partially present).
> - Null semantics preserved (null embedding = null element, no NaN sentinel), per ADR-001.
>
> **Original plan retained for archeology** (below, the original called for a new embedding column kind):
>
> ### Phase 2 (original) — Embedding columns as a data type
**Motivation:** The MEAI integration pattern exists at the app layer (`ChessEmbeddingGenerator`), but the data layer has only scalar columns — embeddings land as raw floats, losing the "column of vectors" shape. A native complementer makes embeddings a *type*, not a projection.

**Status note (reconciled 2026-11-18, issue #1292; #867 closed):** Delivered as a flat `[rows, dim]` frame convention — `src/Nivara.Extensions/AI/NivaraEmbeddingGenerator.cs`, `NivaraEmbeddingExtensions.cs`, `docs/EMBEDDINGS.md`, and `NivaraFrame.RowCosineSimilarity`/`RowDot` — aligned with "no new column kind". A new embedding column type remains a non-goal.

**Scope:**
- New column kind: vector-valued elements (e.g., `NivaraColumn<T[]>`-backed by contiguous 2D storage or the ARROW-ROADMAP variable-binary layout) with `Similarity`/`CosineSimilarity`/`TopK` operations already present as kernels (`Dot`, `CosineSimilarity`, `TopKDescending`).
- Native interop with `Microsoft.Extensions.AI.Embedding<T>`: `NivaraFrame` ↔ `GeneratedEmbeddings<T>` conversion helpers (in `Nivara.Extensions`, where `Microsoft.Extensions.AI` already lives via samples).
- Wire an `IEmbeddingGenerator` over a frame column (the `ChessEmbeddingGenerator` pattern promoted to the data layer).

**Key files:** new `src/Nivara/` embedding column type (or `src/Nivara.Extensions/` if it needs MEAI types), `src/Nivara/Tensors/TensorsHelper.cs` (similarity kernels), new `src/Nivara.Extensions/AI/` MEAI conversions.

**Dependencies:** ARROW-ROADMAP Phase B (vector layout) if embeddings ride on variable-binary; otherwise standalone.

**Acceptance criteria:**
- An embedding column round-trips frame ↔ `Embedding<T>` list with values preserved.
- `TopKDescending`/`CosineSimilarity` over an embedding column match the scalar-kernel results.
- Null semantics preserved (a null embedding = null element, no NaN sentinel).

**Risks:** vector element storage adds layout complexity; mitigation: start with a contiguous `[rows, dim]` flat representation (frame `ToTensor<T>` already supports 2D) and layer the MEAI interop on top.

---

### Phase 3 — Dataset & data-loader layer

**Motivation:** Split/shuffle/batch are data operations today only by hand-rolling in each sample (`NivaraFineTuning`, `NivaraClassifier` each reinvent them). A complementer exposes them as frame operations that feed `TrainingLoop`.

**Status note (reconciled 2026-11-18, issue #1292):** `TensorDataset<T>` + `DataLoader` delivered at the training-API level, and frame-level split/shuffle/batch/chunk/stratified ops now delivered in `src/Nivara/Data/FrameDataset.cs` (`Nivara.Dataset`/`FrameDataset`/`Datasets`/`DatasetExtensions`). `TrainingLoop`/`DataParallelTrainer` now also accept frame-level batch sequences/per-epoch providers directly (#1299), while the `DataLoader` path remains intact.

**Scope:**
- Frame operations: `SplitTrainTest` (fraction/seed), `Shuffle` (seeded, reproducible), `Batch`/`Chunk` (frame → batch enumerables), `StratifiedSplit` for classification targets.
- A `Dataset<T>`/`DataLoader`-shaped API that yields batches as frames/tensors into `TrainingLoop`/`DataParallelTrainer`, replacing per-sample hand-rolled loaders.
- Seeded reproducibility so NivaraTorch parity and eval stay deterministic.

**Key files:** new `src/Nivara/Data/` (dataset ops), `src/Nivara/AutoDiff/Training/TrainingLoop.cs` (batch consumption), samples updated to use the new API.

**Dependencies:** POLARS-ROADMAP Phase 1 (typed expressions make split/shuffle predicates clean) and Phase 4 / ARROW-ROADMAP Phase F (async batching).

**Acceptance criteria:**
- Split/shuffle/batch results match hand-rolled equivalents in existing samples (parity tests).
- Same seed ⇒ same batches across runs.
- `TrainingLoop` consumes the new batching API without behavior change.

**Risks:** API shape churn against `TrainingLoop`'s existing batch management; mitigation: additive — keep `TrainingLoop`'s current entry points, add the dataset layer alongside, migrate samples incrementally.

---

### Phase 4 — Frame-scoped metrics module *(revised)* / originally "Evaluation & metrics module"

> **Revised plan (2026-11-03).** **Frame-scoped only.** A minimal module of frame-*producing* metric operations (a confusion-matrix frame, a per-class accuracy frame, a regression summary frame), null-excluding per ADR-001, vectorized on existing `TensorPrimitives` kernels. Provenance: user positioning steer; pipeline/feature-level evaluation is ML.NET's first-party surface (see `Microsoft.ML` evaluation) and is a non-goal for Nivara. The original broader module (accuracy/F1/loss curves/confusion as a single native surface) is out of scope; `TrainingLoop` loss-curve telemetry stays lightweight in-place rather than a metrics subsystem.
>
> Acceptance (revised): confusion-matrix frame and per-class/regression summary frames match hand-computed references on known fixtures (including null rows); vectorized for large frames (per `OperationDiagnostics`).
>
> **Status (2026-11-09, #868 closed):** delivered in `src/Nivara/Metrics/` — `NivaraMetrics.ConfusionMatrixFrame`, `PerClassMetricsFrame` and `RegressionSummaryFrame`, documented in `docs/METRICS.md`. Reconciled 2026-11-18 (issue #1292): status confirmed against `main`. Acceptance is met with one honest qualifier: regression is `TensorPrimitives` over `double` and records the kernel selector's verdict, while classification is a single typed hash pass and records `KernelType.Scalar` — there is no SIMD class-counting primitive, and the diagnostics say so. The original "loss-curve telemetry hook" line is stale: `TrainingLoop.OnEpochEnd` was already `protected virtual`, so no source change was needed and loss curves stay a training concern, not a metrics subsystem.
>
> **Original plan retained for archeology** (below):
>
> ### Phase 4 (original) — Evaluation & metrics module
**Motivation:** Evaluation is currently diagnostics + manual metrics in samples. The dataframe is the natural surface for metrics — vectorized and null-aware.

**Status note (reassessed 2026-10-23):** still open; ML.NET permutation importance is the closest existing surface.

**Scope:**
- Metric functions over frames: classification (`Accuracy`, `Precision`, `Recall`, `F1`, `ConfusionMatrix`), regression (`MAE`, `MSE`, `RMSE`, `R²`), and training telemetry (loss-curve aggregation from `TrainingLoop`).
- Null-aware semantics (predicted/target null pairs excluded, per ADR-001).
- Vectorized on existing `TensorPrimitives` kernels.

**Key files:** new `src/Nivara/Metrics/` (metrics module). ~~`src/Nivara/AutoDiff/Training/TrainingLoop.cs` (loss-curve telemetry hook)~~ — stale: `OnEpochEnd` is already `protected virtual`, so a subclass can compute frame-scoped metrics per epoch without a hook, and loss curves stayed in-place.

**Dependencies:** POLARS-ROADMAP Phase 2 (fused kernels) for single-pass metric computation; otherwise standalone on column kernels.

**Acceptance criteria:**
- Accuracy/F1/confusion match hand-computed references on known fixtures (including null rows).
- Loss curves aggregate correctly across epochs from `TrainingLoop`.
- Metrics run vectorized for large frames (per `OperationDiagnostics`).

**Risks:** null-handling ambiguity in metrics (ignore vs. error); mitigation: documented null-exclusion rule + property tests, matching the established mask semantics.

---

### Phase 5 — Safe read-only tensor views ✅ *delivered via public `AsTensorView()` (#107)*

**Status note (reconciled 2026-11-18, issue #1292):** delivered as the public zero-copy `NivaraColumn<T>.AsTensorView()` / `NivaraSeries<T>.AsTensorView()` surface (issue #107) — a lazy `Tensor<T>` view over the sole-owner backing array, guarded (nulls/reference types throw). The `TryGetReadOnlyTensorSpan` contract is now also delivered (#1290) on column/series/storage, returning a `ReadOnlyTensorSpan<T>` view for flat, contiguous, null-free, unmanaged columns and `false` otherwise. `ToTensorSpan` still copies to protect immutability. Open follow-up: chunked-column `TryGetReadOnlyTensorSpan` expansion (currently returns `false`/throws for chunked storage).

**Consumer note (reassessed 2026-10-23):** consumer of ARROW Phase D; partially addressed by `AsTensorView()` (lazy view; nulls/reference types throw; no `ReadOnlyTensorSpan` TryGet path yet).

**Motivation:** `ToTensorSpan` copies to protect immutability (`TensorInteropExtensions.cs::ToTensorSpan`) — the *right* principle, but a safe read-only view eliminates the copy for flat, null-free columns without ever exposing a writable span.

**Scope:**
- Add `TryGetReadOnlyTensorSpan<T>()` on `NivaraColumn<T>`/`NivaraSeries<T>` that returns a `ReadOnlyTensorSpan<T>` **view** over storage when the column is null-free and layout-compatible (flat), else `false` (caller falls back to the copy path).
- Aligns with ARROW-ROADMAP Phase D (true views) and feeds tensor-first kernels (`TensorPrimitives` chains) without copies.

**Key files:** `src/Nivara/NivaraColumn.cs`, `src/Nivara/NivaraSeries.cs`, `src/Nivara/Storage/ColumnStorage.cs` (the landed `AsTensorView`/`AsTensor` implementation).

**Dependencies:** ARROW-ROADMAP Phase D (internal zero-copy views) — this phase is its tensor-facing consumer.

**Acceptance criteria:**
- Null-free flat columns produce read-only views (no copy); null-bearing or non-flat columns fall back to the existing copy path.
- Immutability preserved: the view is `ReadOnlyTensorSpan<T>` and never a writable `TensorSpan<T>`.
- Tensor-kernel results via view == results via copy (parity tests).

**Risks:** tensor layout assumptions (nint dims, padding) vs. flat column buffers; mitigation: conservative `TryGet` contract — compatibility check, return `false` on any doubt.

---

## 2. Sequencing rationale

**Why ONNX first:** it is the highest-value, most ecosystem-visible bridge, and the samples already exercise the module subset it needs. It also forces the module-graph metadata that later phases (export of datasets, eval) benefit from.

**Why embeddings and dataset/eval follow:** both are data-layer types the samples already approximate at the app layer — promoting them is low-risk, high-consistency work.

**Why read-only views last:** it depends on ARROW-ROADMAP Phase D (internal zero-copy) and is an optimization, not a capability — correct to sequence after the correctness work.

**Cross-roadmap convergence:**

| AISTACK phase | Depends on | Because |
| --- | --- | --- |
| 1 · ONNX | POLARS 1–2, ARROW D | span/null-aware kernels + zero-copy output |
| 2 · Embedding columns | ARROW B | vector layout option |
| 3 · Dataset layer | POLARS 1, POLARS 4 / ARROW F | typed expressions + async batching |
| 4 · Metrics | POLARS 2 | fused single-pass kernels |
| 5 · Read-only views | ARROW D | internal zero-copy views |

**What we leverage, not reinvent:** `TrainingLoop`/`DataParallelTrainer` (batch machinery), `ModelSerializer`/`StateDict` (module graph enumeration for export), `SafeTensorsLoader` (dtype-aware read pattern), the MEAI `IEmbeddingGenerator` implementation in `samples/NivaraChess/`, `TensorInteropExtensions` (conversion + the immutability principle), and the PyTorch parity fixture machinery in `tests/Nivara.Tests/NivaraTorch/`.

---

## 3. Cross-cutting conventions (every phase)

- **Diagnostics:** record ONNX export (and layout/metric-kernel) decisions via `OperationDiagnostics` / `ExecutionEngine.LastDiagnostics`.- **Testing:** NUnit 4.x, `Method_Scenario_ExpectedBehavior`, parity fixtures against PyTorch references (extend the NivaraTorch pattern), round-trip tests (train→export→ONNX Runtime→compare), null-semantics property tests.
- **Null semantics:** ADR-001 holds; predicted/target nulls excluded from metrics; no NaN sentinels anywhere.
- **No runtime cloud dependency:** any `Microsoft.Extensions.AI`-typed interop stays in `Nivara.Extensions`/samples, never core.
- **No comments in code** beyond non-obvious decisions; `.editorconfig` is authoritative.

---

## 4. Definition of done

The vision at §0 holds, verified by:

- A Nivara-trained module exports to `.onnx` and runs in ONNX Runtime/ML.NET with parity (re-scoped 2026-11-03: **export only**; import/inference is a first-party ML.NET/ONNX Runtime concern and a non-goal for Nivara; SafeTensors import side is already delivered). Status (2026-11-18): **delivered** for the supported subset (MLP, TransformerBlock, conv, norm, classifier, embedding, mixed precision); open follow-ups listed in Phase 1.
- Embeddings work as a flat `[rows, dim]` frame convention with MEAI `Embedding<T>` interop and working similarity/top-k (re-scoped 2026-11-03: **no new column kind**; a new embedding column type is a non-goal). Status (2026-11-18): **delivered**.
- Split/shuffle/batch are frame operations consumed by `TrainingLoop`; frame-scoped metric ops (confusion matrix, per-class/regression summary frames) compute on frames (re-scoped 2026-11-03: **frame-scoped only**; pipeline-level evaluation stays in ML.NET). Status (2026-11-18, updated #1299): frame-level ops and metrics **delivered**; frame-level batches now feed `TrainingLoop`/`DataParallelTrainer` additively alongside `DataLoader`.
- Read-only tensor views eliminate copies for safe layouts without exposing writable spans. Status (2026-11-18): `AsTensorView()` and `TryGetReadOnlyTensorSpan` **delivered**; chunked-column expansion remains open.
- Full `dotnet build Nivara.slnx` + `dotnet test` green; zero cloud dependencies in core.

---

## Related documents

- `docs/plan/AISTACK-REVIEW.md` — the lens, the eight pillars, and the scorecard this roadmap closes out.
- `docs/plan/POLARS-ROADMAP.md` / `docs/plan/POLARS-REVIEW.md` — the expression-engine roadmap and lens this roadmap builds on.
- `docs/plan/ARROW-ROADMAP.md` / `docs/plan/ARROW-REVIEW.md` — the columnar-physics roadmap and lens (Phase D here depends on ARROW Phase D).
- `docs/AUTODIFF.md` — the AutoDiff subsystem all phases touch.
- `docs/TENSORS.md` — tensor/AI strategic framing (Nivara's standing and committed direction).
- `docs/adr/001-autodiff-nonnullable-domain.md` — the null-boundary rule metrics and embeddings must respect.
