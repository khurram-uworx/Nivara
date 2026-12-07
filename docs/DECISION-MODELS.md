# Decision models — TypeSafe ecosystem, Laya, and Venn VDM

Nivara treats a **decision model** as a first-class model kind: the caller declares typed questions up front and gets typed answers back, instead of prompting for free-form text. This page connects three layers of that story: the TypeSafe wire contract (the ecosystem), Laya (a trained typed head behind that contract), and NivaraVdm (a Venn-style Vector Decision Model composed from MEAI/MEVD/AutoDiff).

## 1. The TypeSafe ecosystem: "Chat Completions" for decisions

A decision model is not a text-completion model. The caller declares its questions up front —
a choice, a yes/no, a score — and the server returns a typed answer with a confidence for each,
rather than free-form text. The wire protocol for that is the **TypeSafe "System One"** API: one
`POST /v1/systemone` contract that a decision model sits behind the way OpenAI Chat Completions
sits behind text models.

[docs/LAYA.md](LAYA.md) describes the Laya decision head itself — a typed head on ModernBERT-large. This
page is the ecosystem around it: which engines serve decision models, how the `typesafe` demo in
[`samples/NivaraInference`](../samples/NivaraInference/README.md) talks to them, and how Nivara composes the same contract from platform-native building blocks.

### Engines

Three local engines speak the same route today:

| Engine | Default URL | Default model | What else it holds |
|--------|-------------|---------------|--------------------|
| **Ollaya** | `http://localhost:11435` | `laya:en` | one model |
| **Ollama 0.35+** | `http://localhost:11434` | `tev1:0.8b` | `nimble` (9B), `tev1` (4B) — see the [announcement](https://ollama.com/blog/ollama-now-supports-jev-style-decision-models) |
| **Nivara (in-process)** | in-process (Silk, native F16 by default) | `convaiinnovations/laya` | no HTTP round trip; one engine forward per question; forwards serialised per request. Defaults to native Laya weights (F16 storage / F32 compute) and honours `--precision f32|bf16|fp16|native` (same Laya contract). |

Because the route is identical, the engines are interchangeable from a client's point of view: only
the base URL and the model name change. That is the shape OpenAI's Chat Completions API gave text
models — one request/response contract that many servers implement, so a decision model becomes a
drop-in behind a stable endpoint. It is roughly what "OpenAI Chat Completions" is becoming for
decision models.

**Not every model an engine holds is a decision model.** Ollama in particular serves many models
that answer no `/v1/systemone` question set; asking one of them is not a client error but an
engine-side `400`, e.g. `beam is not a decision model`. The demo prints that response rather than
swallowing it, and exits non-zero when every assessment failed. The engine is therefore the
authority on what is a decision model — which is why `--model` below is a general override rather
than a checked list on the client.

## 2. Laya in Nivara: a typed decision head behind SystemOne

Laya is the trained typed-head path in Nivara: a decision head on ModernBERT-large, served through the same TypeSafe SystemOne contract. The `typesafe` demo in [`samples/NivaraInference`](../samples/NivaraInference/README.md) is the client; it can call Ollaya/Ollama over HTTP or run Nivara in-process.

### The demo

`typesafe` loads no weights; it is the HTTP client. The command line is:

```text
NivaraInference typesafe [engine] [mode] [--url <url>] [--model <name>] [--precision f32|bf16|fp16|native]
```

`engine` may now also be `nivara` (in-process Silk, default model `convaiinnovations/laya`, native F16 storage / F32 compute by default); `mode` may now also be `verify`. `--precision` applies only to the in-process `nivara` engine (same Laya contract); HTTP engines reject it loudly.

```bash
dotnet run --project samples/NivaraInference -c Release -- typesafe                            # Ollaya, laya:en
dotnet run --project samples/NivaraInference -c Release -- typesafe ollama                     # Ollama, tev1:0.8b
dotnet run --project samples/NivaraInference -c Release -- typesafe ollama --model tev1:0.8b   # model made explicit
dotnet run --project samples/NivaraInference -c Release -- typesafe --url http://host:11434 --model tev1:0.8b
dotnet run --project samples/NivaraInference -c Release -- typesafe nivara                     # in-process (native F16 storage / F32 compute)
dotnet run --project samples/NivaraInference -c Release -- typesafe nivara --precision f32      # in-process F32
dotnet run --project samples/NivaraInference -c Release -- typesafe nivara benchmark           # timed in-process assessments
dotnet run --project samples/NivaraInference -c Release -- typesafe nivara verify              # compare in-process vs Ollaya
```

`verify` keeps the typed decision as the hard gate and reports per-item/per-question deltas on
per-option probability, `AnswerConfidence`, and score. Observed maxima on the six news items:
per-option probability 0.0000, score 0.0000, `AnswerConfidence` 0.2507; the probability and
score deltas are the quantities expected to stay within 1e-3.

- **`engine`** is `ollaya` (the default), `ollama`, or `nivara`. It is a positional because engines
  are a table, not a set of flags: a third engine later is one row, not another boolean to type.
  `typesafe nivara` defaults to native Laya weights (F16 storage / F32 compute) and honours `--precision f32|bf16|fp16|native` (same contract as other Laya modes).
- **`mode`** is empty (the news assessment), `benchmark`, or `verify`. The two positional token
  sets are disjoint, which is what lets one slot hold both.
- **`--url`** takes a *required* absolute http(s) URL. Required rather than optional is a parsing
  decision: an optional value is a non-flag token that competes with the mode, and a mode read as a
  URL rejects a well-formed command.
- **`--model`** names the decision model to load on that engine. Both flags are `typesafe`-only and
  any other model rejects them.

The demo sends six AI/ML news headlines through one typed question set — a category choice, three
yes/no questions and two score questions — and prints the answer and confidence for each.

### Comparing engines: `typesafe benchmark`

```bash
dotnet run --project samples/NivaraInference -c Release -- typesafe benchmark
dotnet run --project samples/NivaraInference -c Release -- typesafe ollama benchmark
dotnet run --project samples/NivaraInference -c Release -- typesafe nivara benchmark
```

The protocol is the repo's existing one: **1 warmup + 3 timed passes per news item, median
reported**, with a whole `/v1/systemone` round trip as the unit of work. The Nivara row has no
transport but is still a `SystemOneAsync` call. These numbers are **not** comparable with
`laya benchmark`, which times one in-process forward pass over weights.

Run one, one machine (Windows, .NET 11, Release build, sequential, one request at a time):

| Engine | Median | Min | Max | items/s | Model load |
|--------|--------|-----|-----|---------|------------|
| Ollaya | 653.5 ms | 667 ms | 683 ms | 1.5 | — |
| Nivara | **1216 ms** | 1216 ms | 1224 ms | 0.8 | 4914 ms |
| Ollama | 2457.5 ms | 2278 ms | 2451 ms | 0.4 | — |

Per news item (median ms, min–max range):

| Item | Ollaya | Nivara | Ollama |
|------|--------|--------|--------|
| 1 | 668 (667–683) | 1219 (1216–1224) | 2267 (2267–2278) |
| 2 | 613 (604–615) | 1184 (1182–1186) | 2361 (2272–2365) |
| 3 | 719 (712–719) | 1368 (1360–1384) | 2483 (2476–2501) |
| 4 | 630 (621–631) | 1273 (1190–1275) | 2432 (2408–2451) |
| 5 | 655 (651–655) | 1211 (1209–1225) | 2910 (2482–2937) |
| 6 | 652 (650–656) | 1213 (1208–1216) | 2730 (2722–2789) |
| **Overall median** | **653.5** | **1216** | **2457.5** |

Nivara is consistently faster than Ollama and slower than Ollaya in this machine's measured run.
Absolute latency drifts run to run (Ollaya's overall moved +32% between two back-to-back runs,
Ollama's +12%), so use these to compare engines only by re-running both. Re-running the three
commands replaces every figure with your machine's numbers in the same shape.

### Correctness check: `typesafe nivara verify`

This compares the in-process Nivara (`convaiinnovations/laya`, native F16 storage / F32 compute by default; selectable via `--precision`) client against an HTTP Laya engine (Ollama/Ollaya, default `laya:en`, overridable with `--url`/`--model`). It exits non-zero only on a typed-decision disagreement, and the printed deltas show the model agreement quantitatively.

`typesafe nivara verify` keeps the typed decision as the hard gate and reports per-item/per-question
deltas on per-option probability, `AnswerConfidence`, and score. Current run on the six news items:
per-option probability 0.0000, score 0.0000, `AnswerConfidence` 0.2507; the probability and score
deltas are the quantities expected to stay within 1e-3. The command exits non-zero only on a typed
decision disagreement.

### Laya head training parity (#1568)

Laya head training is a Silk training workflow with a CPU AutoDiff counterpart in
`samples/NivaraInference/Laya.Train.cs` (`RunTrain` / `RunTrainGpu`) and Silk usage in
`samples/NivaraChat/Modes/RagAdaptiveEvalMode.cs` (`SilkUpdate`). The parity decision is recorded
as `Supported (best-effort / documented limits)` in [`docs/SILK-PARITY.md`](SILK-PARITY.md):
GPU-gated tests exist (`SilkLayaHeadTrainerTests`, BF16 parity/smoke tests), but this is not
blanket release certification across devices/drivers/precisions. See #1569 for evidence/gate
enumeration.

### Laya inference Silk parity evidence (#1597)

Laya inference Silk/CPU parity evidence is mapped in [`docs/SILK-PARITY-EVIDENCE.md`](SILK-PARITY-EVIDENCE.md): synthetic narrow/activation parity (`SilkLayaNarrowParityTests`), checkpointed native CPU↔Silk parity (`SilkLayaNativeParityTests`), and NivaraChat end-to-end Silk integration smoke (`LayaDecisionEngineSilkSmokeTests`, checkpointed, no numeric parity oracle). The evidence doc also defines the Laya checkpoint provenance/redaction/capture checklist and the release artifact layout (`release/vCurrent/laya-inference.*` → `release/vX.Y.Z/laya-inference.*` flat bundle). These are **not** release-claim bundles; residual capture gaps are tracked under #1588/#1569.

## 3. Venn VDM in .NET: NivaraVdm (MEAI + MEVD + AutoDiff + SystemOne)

Laya is one shape of decision model (a trained typed head). Venn-style Vector Decision Models (VDMs) are a complementary shape: a frozen reader produces reusable vectors, and a small decision layer answers typed questions over those vectors (described options, historical outcomes, or a small fitted family). Nivara composes this the platform-native way instead of fighting the Microsoft.Extensions ecosystem.

### Concept mapping

| Venn concept | .NET / Nivara composition |
|---|---|
| Reader (frozen embedder) | MEAI `IEmbeddingGenerator<string,Embedding<float>>` (pluggable) |
| Profile/tag (compatibility) | embedding profile (model/revision/dim/representation) asserted at boundaries |
| Outcome store (app-owned) | MEVD `VectorStoreCollection<TKey,TRecord>` (vector + option + outcome + evidence + metadata) |
| `nearest_outcome` (no head) | MEVD vector search + NivaraFrame evidence reduction (mean/count/spread/mean distance/evidence IDs; null = no evidence) |
| Fitted family / small head | Nivara AutoDiff `Module<float>` over frozen embeddings (reader never trains) |
| TypeSafe / SystemOne surface | `POST /v1/systemone` endpoint returning typed decision answers |

### NivaraVdm sample

[`samples/NivaraVdm`](../samples/NivaraVdm/README.md) (with reusable pieces in `Nivara.Samples.Vdm`) is the end-to-end sample:

- **MEAI reader**: explicit `--embedder` selection (`minilm`, `embeddinggemma2`, or `hash`). `minilm` and `embeddinggemma2` load local weights and fail loudly when missing; `hash` is an explicit no-weights deterministic demo embedder (not semantic). The real embedders use Nivara's Silk/OpenCL paths.
- **MEVD outcome store**: seeds past cases as `OutcomeRecord` vectors in a MEVD `VectorStoreCollection` (InMemory connector in the demo; real MEVD connectors swap in behind the same abstraction).
- **`nearest_outcome`**: searches MEVD, then reduces per-option evidence with NivaraFrame/columns (mean outcome, count, spread, mean distance, evidence IDs).
- **Trained head**: trains a `VdmLinearChoiceHead` (AutoDiff Linear + CrossEntropy + Adam, frozen reader) and returns choice probabilities/confidence/abstention.
- **TypeSafe endpoint**: serves a SystemOne-shaped `POST /v1/systemone` response, making the VDM a drop-in decision endpoint.

Run the demo:

```bash
dotnet run --project samples/NivaraVdm -c Release -- --no-serve --embedder hash
```

### PyTorch vs Nivara (VDM linear choice head)

A small PyTorch reference (`samples/NivaraVdm/Python/vdm_compare.py`) mirrors the same VDM workload (deterministic hash embedder, 9 labeled cases, 300 epochs Adam/CE, 1 prediction) for a side-by-side sanity/perf check. This is not a model-quality benchmark; it compares the small AutoDiff-trained head path.

```bash
# Nivara (in-process .NET, hash embedder)
dotnet run --project samples/NivaraVdm -c Release -- --benchmark --embedder hash --warmup 3 --iters 10

# PyTorch reference (in-process Python)
cd samples/NivaraVdm/Python
pip install -r requirements.txt
python vdm_compare.py benchmark --warmup 3 --iters 10
```

Local capture (2026-12, Windows, AC power, .NET 11 Release, Python/PyTorch CPU, same workload: embed 9 labeled cases + train linear head (300 epochs, lr=0.05, Adam, CE) + embed query + predict, hash embedder, dims=384, 3 warmup + 10 timed, median reported):

| Runtime | Median | Mean | Min | Max |
|---|---:|---:|---:|---:|
| Nivara (AutoDiff, .NET) | 38.264 ms | 61.582 ms | 28.404 ms | 133.145 ms |
| PyTorch (Python) | 113.369 ms | 112.784 ms | 106.185 ms | 119.793 ms |

Re-run both commands on the same machine/session for your numbers (warmup/first-run effects can dominate this tiny workload).

### Why this matters

This makes the "Responses API for decisions" shape concrete in .NET: TypeSafe SystemOne is the contract; Laya is a trained typed head; NivaraVdm is a composable VDM path (MEAI + MEVD + Nivara + AutoDiff) that can also be exposed behind the same contract. The same MEAI embedder can move from CPU to Silk, and the same MEVD record shape can move from InMemory to a real vector store.

EmbeddingGemma-2-270m is a MEAI `IEmbeddingGenerator<string,Embedding<float>>` for NivaraVdm (`EmbeddingGemma2Embedder`, Silk by default) behind `Nivara.Silk.SilkEmbeddingGemma2Session` (#1696, closed). The Silk path is a hybrid OpenCL path: GEMM, RMSNorm, RoPE, bidirectional GQA, GELU-tanh, per-head RMSNorm, PLE slice/norm, multiply/scale, and masked mean-pool run on device. CPU-glue decision (#1736): embedding lookup + embed scale and final L2 normalization remain intentionally CPU-side (embedding table is ~512 MB f32 for the 262k-vocab model, so device residency is impractical on shared-memory iGPU targets; final norm is 768 downloaded floats with no device reduce-sumsq kernel). RoPE cos/sin tables are CPU-built once at init for `maxSeqLen` and uploaded/cached as device buffers (no CPU trig in the forward path). The CPU encoder remains the parity oracle, and the Silk session does not fall back to it. Real-checkpoint CPU↔Silk parity and perf are recorded for one device in `release/vCurrent/embeddinggemma2-inference.md` (#1703, closed; Intel Iris Xe, 4 SearchDocument sentences, cosine 1.000000); the artifact is staged in `vCurrent` and is promoted to a versioned `release/vX.Y.Z/` folder when the relevant release is cut (same metadata/commands). Automated gate story: synthetic CPU↔Silk parity (`SilkEmbeddingGemma2ParityTests`, GPU-gated), real-checkpoint CPU↔Silk parity (`SilkEmbeddingGemma2RealCheckpointParityTests`, GPU+local-checkpoint gated, ignores cleanly), and CLI dispatch surface (`InferenceCliArgumentTests.EmbeddingGemma2_AcceptedModes_ReachDispatch`). No automated CLI end-to-end parity smoke (requires local 1.4 GB checkpoint + OpenCL device); manual CLI commands are documented in `samples/NivaraInference/README.md`. A local Torch cosine-matrix smoke exists (`samples/NivaraInference/Python/embeddinggemma2_benchmark.py`, AutoModel mean-pool + L2 post-process); it is not an HF raw-forward parity gate.

## See also

- [docs/LAYA.md](LAYA.md) — the Laya decision head, its calibration, and the wheel-pinned comparison.
- [`samples/NivaraInference/README.md`](../samples/NivaraInference/README.md) — TypeSafe/Laya demo usage.
- [`samples/NivaraVdm/README.md`](../samples/NivaraVdm/README.md) — Venn-style VDM sample (MEAI + MEVD + AutoDiff + SystemOne).
- [docs/SILK-PARITY.md](SILK-PARITY.md) — Silk parity contract/status for inference and training paths.
