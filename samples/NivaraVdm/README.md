# NivaraVdm — Venn-style Vector Decision Model (MEAI + MEVD + AutoDiff + TypeSafe)

A sample showing a Venn/VDM-style decision flow on .NET, composed the platform-native way: **MEAI** for embeddings, **MEVD** for the outcome vector store, **Nivara AutoDiff** for a small trained decision head, and a **TypeSafe-compatible** `/v1/systemone` endpoint.

**Target audience:** developers evaluating how Nivara composes with Microsoft.Extensions.AI / Microsoft.Extensions.VectorData to build typed decision systems (not chat/text generation).

## What it does

NivaraVdm seeds an app-owned outcome store with past cases (text + option + outcome + vector), then makes typed decisions two ways:

- **`nearest_outcome` (no trained head)** — embeds the query via MEAI, searches the MEVD vector collection, reduces per-option evidence in a NivaraFrame (mean outcome, count, spread, mean distance, evidence IDs), and picks the option with the best supported outcome.
- **Trained VDM head (linear choice family)** — trains a small `VdmLinearChoiceHead` with Nivara AutoDiff over frozen embeddings (cross-entropy on named options), then predicts choice probabilities/confidence/abstention.
- **TypeSafe endpoint** — serves `POST /v1/systemone` (SystemOne-shaped JSON) so the decision model is a drop-in "Chat Completions / Responses API for decision models".

## Quick start

```bash
# Run the end-to-end demo (requires explicit embedder choice)
dotnet run --project samples/NivaraVdm -c Release -- --no-serve --embedder minilm

# EmbeddingGemma-2-270m text embedder (requires local weights; see #1696)
dotnet run --project samples/NivaraVdm -c Release --no-launch-profile -- --no-serve --embedder embeddinggemma2 --model-dir samples/data/embeddinggemma2

# Explicit no-weights demo (deterministic hash, not semantic)
dotnet run --project samples/NivaraVdm -c Release -- --no-serve --embedder hash

# Run demo + start the TypeSafe-compatible endpoint on http://localhost:5080
dotnet run --project samples/NivaraVdm -c Release -- --embedder minilm
```

Embedder selection is required (`--embedder ...`):
- `--embedder minilm` : loads MiniLM from `samples/data/minilm` (or `--model-dir`) via `Nivara.Samples.MiniLMEmbedder` (`useSilk: true`). Missing weights fail loudly (no silent fallback).
- `--embedder embeddinggemma2 --model-dir <path>`: loads EmbeddingGemma-2-270m text via `Nivara.Samples.EmbeddingGemma2Embedder` (`IEmbeddingGenerator<string,Embedding<float>>`, pooled 768-dim vector). Missing weights fail loudly. Uses the Silk/OpenCL hybrid session (GEMM/RMSNorm/RoPE/GQA attention/GELU-tanh on device; small glue/mean-pool/L2 on CPU). Real-device parity/perf evidence is a follow-up (see #1696 / `docs/TODO.md`).
- `--embedder hash`: deterministic no-weights embedder (explicit opt-in only).

Example request (while server is running):

```bash
curl -X POST http://localhost:5080/v1/systemone -H "Content-Type: application/json" -d "{\"model\":\"nivara-vdm\",\"state\":\"I cannot sign in\",\"questions\":{\"team\":{\"type\":\"choice\",\"criteria\":{\"account\":\"login\",\"billing\":\"payments\",\"shipping\":\"delivery\"}}}}"
```

## Architecture

```
Text state
  -> MEAI IEmbeddingGenerator<string,Embedding<float>>   (frozen reader; HashEmbeddingGenerator demo / MiniLM / any MEAI)
  -> MEVD VectorStoreCollection<string,OutcomeRecord>    (app-owned outcome store: vector + option + outcome + evidence)
       -> nearest_outcome: MEVD SearchAsync + NivaraFrame evidence reduction (mean/count/spread/distance)
       -> training data: (embedding, option label) rows  (reader frozen)
            -> Nivara AutoDiff VdmLinearChoiceHead (Linear + CrossEntropyLoss + Adam, GradientUtils.Grad())
  -> typed decision (choice/probabilities/confidence/abstention or outcome evidence)
  -> TypeSafe-compatible POST /v1/systemone
```

## Venn concept mapping

| Venn concept | NivaraVdm |
|---|---|
| Reader (frozen embedder) | MEAI `IEmbeddingGenerator<string,Embedding<float>>` (pluggable) |
| Profile/tag | `EmbeddingProfile` (model/revision/dim/representation) |
| Outcome store (app-owned) | MEVD `VectorStoreCollection` + `OutcomeRecord` (vector, option, outcome, evidenceId) |
| `nearest_outcome` | MEVD search per query, NivaraFrame per-option evidence reduction |
| Linear choice family (trained head) | `VdmLinearChoiceHead` (AutoDiff Linear, softmax probabilities, optional none/abstention) |
| TypeSafe / SystemOne contract | `POST /v1/systemone` JSON endpoint (decision-model contract shape) |

## Nivara APIs demonstrated

| API | Where | Purpose |
|---|---|---|
| `IEmbeddingGenerator<string,Embedding<float>>` (MEAI) | `HashEmbeddingGenerator`, `Program.cs` | Pluggable embedding/reader (frozen) |
| `Microsoft.Extensions.VectorData` (`VectorStoreCollection`, `SearchAsync`, `UpsertAsync`) | `OutcomeStore`, `Program.cs` | MEVD outcome vector store load/search |
| `NivaraFrame` / `NivaraColumn<T>` | `OutcomeStore` | Evidence table / per-option reduction container |
| `ReverseGradTensor<T>` / `GradientUtils.Grad()` | `VdmLinearChoiceHead` | Manual AutoDiff training scope |
| `Linear<float>` / `CrossEntropyLoss<float>` / `Adam<float>` | `VdmLinearChoiceHead` | Linear choice head training (frozen reader) |
| `TypeSafeAI` (contract reference) / SystemOne JSON | `Program.cs` | TypeSafe-compatible decision endpoint |

## Files

```
samples/Nivara.Samples/Vdm/
├── OutcomeRecord.cs          # MEVD record + profile/evidence/decision models
├── HashEmbeddingGenerator.cs # Deterministic MEAI embedder (no weights, demo)
├── OutcomeStore.cs           # MEVD store + nearest_outcome reduction (NivaraFrame)
└── VdmChoiceHead.cs          # AutoDiff linear choice family (Venn-like)

samples/NivaraVdm/
├── Program.cs                # End-to-end demo + /v1/systemone endpoint
├── README.md                 # This file
└── NivaraVdm.csproj
```

## Library gaps this example exposed and resolved

| Gap | Problem | Resolution |
|---|---|---|
| No VDM composition sample | Nivara had MEAI/MEVD/AutoDiff pieces but no end-to-end decision-model flow. | Added `samples/Nivara.Samples/Vdm/*` (MEVD outcome record/store, MEAI hash embedder, AutoDiff linear choice head) + `samples/NivaraVdm` host. |
| No Venn-like linear choice head recipe | AutoDiff primitives existed, but no small "frozen reader + trained choice head" example. | Added `VdmLinearChoiceHead` (Linear + CrossEntropy + Adam, named options, probabilities, none/abstention, calibrated flag) as a reusable sample-library component. |
| MEVD+Nivara reduction pattern undocumented | MEVD search results needed a clear Nivara-side evidence reduction pattern. | `OutcomeStore` reduces MEVD hits into per-option evidence (mean/count/spread/mean distance/evidence IDs) with explicit null/no-evidence semantics. |

## What this validates / where it can grow (organic library growth)

- Validates the MEAI -> MEVD -> NivaraFrame/AutoDiff -> TypeSafe endpoint composition without custom glue frameworks.
- Natural next growth (follow-ups, not faked here): a real EmbeddingGemma-2-270m `IEmbeddingGenerator` (MiniLM-like factory), SILK-accelerated head/training path (best-effort per SILK-PARITY), richer Venn families (residual/none-logit head, numeric ridge, compiled outcome head), and MEVD pre-filtered per-option search.

## Limitations

- Default embedder is a deterministic hash embedder (no semantic model weights) so the demo runs anywhere; swap in a real MEAI embedder (e.g. MiniLM via `Nivara.Samples.MiniLMEmbedder.CreateGenerator`) for semantic quality.
- Nearest-outcome uses MEVD search then in-memory per-option reduction (portable); production should use MEVD pre-filtering and a real connector.
- Head is a linear choice family (no temperature calibration / no residual none-logit beyond explicit none option). Probabilities are not certified calibrated.
- No auth/rate limiting on the sample endpoint.

## Requirements

- .NET 11.0 SDK
- Nivara core + Nivara.Extensions + Nivara.Samples
- No model weights required for the default demo
