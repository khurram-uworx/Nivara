# NivaraVdm — Venn-style Vector Decision Model (MEAI + MEVD + AutoDiff)

A sample showing a Venn/VDM-style decision flow on .NET, composed the platform-native way: **MEAI** for embeddings, **MEVD** for the outcome vector store, **Nivara AutoDiff** for a small trained decision head, and a SystemOne-shaped `/v1/systemone` decision endpoint.

**Target audience:** developers evaluating how Nivara composes with Microsoft.Extensions.AI / Microsoft.Extensions.VectorData to build typed decision systems (not chat/text generation).

## What it does

NivaraVdm seeds an app-owned outcome store with past cases (text + option + outcome + vector), then makes typed decisions two ways:

- **`nearest_outcome` (no trained head)** - embeds the query via MEAI, searches the MEVD vector collection, reduces per-option evidence in a NivaraFrame (mean outcome, count, spread, mean distance, evidence IDs), and picks the option with the best supported outcome. Optional epsilon-greedy metadata (`NearestOutcomeDecisionOptions`) records the sampled action, its propensity, and whether it was exploratory; batch decisions (`DecideNearestOutcomeBatchAsync`) process any number of query vectors or state texts, including none, in input order. An empty list returns an empty result. There is no item cap. `NearestOutcomeVectorBatchItem`, `NearestOutcomeTextBatchItem`, and `VdmNearestOutcomeBatchItem` carry a per-item policy or a named question. The sample `--decision-log` path still uses the shared overload.
- **Ranking and decision logging** - `VdmRanking.RankCandidates` deterministically ranks 1–512 per-row candidate scores (descending score, ordinal candidate-id tie break; raw scores preserved, normalized `RankWeight` is a convenience only). `IReadOnlyList<double>`, `IReadOnlyList<float>`, and `CandidateScore` overloads delegate to the span overload. `VdmRanking.MaxCandidates` is the public cap. The cap is intentional: there is no streaming ranking path and no choice-head probability-map overload. `OutcomeDecisionLog.FromDecision` captures answer, sampled action/propensity, goal, evidence ids, and the search knobs (`K`, `MinSupport`, `DistanceMetric`, `ReadAfterWrite`, `UnsupportedValue`) for offline logs. `ToJson`, `ToJsonLines`, and `ToFrame` project that record; they do not estimate. The `--decision-log` print line is unchanged. `--decision-log` runs the batch, epsilon-metadata, ranking, and log calls on the hash path and exits before the trained head. Propensities and logs are for external/offline evaluation: Nivara ships no IPS/SNIPS/ESS or other off-policy estimator, and ranking scores are not a posterior or a distribution over candidates.
- **Trained VDM head (linear choice family)** — trains a small `VdmLinearChoiceHead` with Nivara AutoDiff over frozen embeddings (cross-entropy on named options), then predicts choice probabilities/confidence/abstention. The demo and the endpoint use a seeded head trained on six seeds. `acct-3`, `bill-3`, and `ship-3` are held out. `CalibrateTemperature(..., apply: true)` fits the softmax temperature on that slice, and a positive held-out coverage threshold can replace the `0.5` floor. The demo then prints `EvaluateCalibration` for that slice (ECE, Brier, mean NLL, coverage, answered accuracy, and non-empty reliability bins). Those numbers do not change `Calibrated` and are not a certification. The printed billing query can abstain while keeping the argmax label. A second head with `includeNone` and threshold `1.0` prints a `none` refusal and is not served.
- **Space operations (no head)** — `SpaceOps` answers geometric questions over the same embeddings: nearest reference, k-NN outlier scores, k-NN membership, and a seeded RBF MMD population-shift test. No training, no MEVD/MEAI dependency, and explicitly not a posterior.
- **Space-ops agent tools** — `SpaceOpsAIFunctions` exposes `NearestReference`, `MembershipByKnnDistance`, `PopulationShiftRbfMmd`, `CompareChoiceLogits`, `KnnOutlierScores`, and `LeaveOneOutCentroidDistances` as MEAI `AIFunction` tools with flat-array JSON inputs, caveated descriptions, and clear input validation.
- **Decision endpoint** — serves `POST /v1/systemone` (SystemOne-shaped JSON) as a decision-model endpoint surface.

This VDM use case drove EmbeddingGemma-2 embedder support (#1696) and the Silk/OpenCL hybrid Gemma path (GEMM, RMSNorm, RoPE, bidirectional GQA, GELU-tanh, per-head RMSNorm, PLE slice/norm, multiply/scale, and masked mean-pool on device; embedding lookup + embed scale and final L2 normalization intentionally CPU-side; RoPE cos/sin tables CPU-built once at init and cached on device, #1736).

## Quick start

```bash
# Run the end-to-end demo (requires explicit embedder choice)
dotnet run --project samples/NivaraVdm -c Release -- --no-serve --embedder minilm

# EmbeddingGemma-2-270m text embedder (requires local weights; see #1696)
dotnet run --project samples/NivaraVdm -c Release --no-launch-profile -- --no-serve --embedder embeddinggemma2 --model-dir samples/data/embeddinggemma2

# Explicit no-weights demo (deterministic hash, not semantic).
# Prints fitted T, baseline vs fitted NLL, threshold, ECE/Brier/answered accuracy, Calibrated, Abstained, and the choice or refusal.
dotnet run --project samples/NivaraVdm -c Release -- --no-serve --embedder hash

# Same demo with Silk/OpenCL heads (and Silk SpaceOps). Fails if OpenCL is missing. Not a speed claim.
dotnet run --project samples/NivaraVdm -c Release -- --no-serve --embedder hash --silk

# Benchmark (in-process, median/mean/min/max). Not the calibrated demo workload.
dotnet run --project samples/NivaraVdm -c Release -- --benchmark --embedder hash --warmup 3 --iters 10
dotnet run --project samples/NivaraVdm -c Release -- --benchmark --embedder minilm --warmup 3 --iters 10

# Space operations over the seed embeddings (no head/training)
dotnet run --project samples/NivaraVdm -c Release -- --space-ops --embedder hash

# Space operations registered and invoked as MEAI AIFunction agent tools
dotnet run --project samples/NivaraVdm -c Release -- --space-ops-tools --embedder hash

# Batch nearest-outcome decisions, epsilon metadata, ranking, and outcome logs.
# Deterministic on --embedder hash. Exits before the trained head and the endpoint.
dotnet run --project samples/NivaraVdm -c Release -- --decision-log --embedder hash

# Cosine, custom, and AutoDiff heads through VdmDecisionClient. Exits before the served head.
# Hash is deterministic, not semantic. Prints choice/refusal metadata, fallback reasons, and learned loss.
dotnet run --project samples/NivaraVdm -c Release -- --choice-heads --embedder hash

# Preview the head the endpoint would serve, without binding a port.
dotnet run --project samples/NivaraVdm -c Release -- --serve-head cosine --no-serve --embedder hash

# Four learned agent heads plus an organizational head that reconciles their recommendations.
dotnet run --project samples/NivaraVdm -c Release -- --org --embedder hash

# Run demo + start the SystemOne-shaped endpoint on http://localhost:5080
dotnet run --project samples/NivaraVdm -c Release -- --embedder minilm
```

Embedder selection is required (`--embedder ...`):
- `--embedder minilm` : loads MiniLM from `samples/data/minilm` (or `--model-dir`) via `Nivara.Samples.MiniLMEmbedder` (`useSilk: true`). Missing weights fail loudly (no silent fallback).
- `--embedder embeddinggemma2 --model-dir <path>`: loads EmbeddingGemma-2-270m text via `Nivara.Samples.EmbeddingGemma2Embedder` (`IEmbeddingGenerator<string,Embedding<float>>`, pooled 768-dim vector). Missing weights fail loudly. Uses the Silk/OpenCL hybrid session (GEMM, RMSNorm, RoPE, bidirectional GQA, GELU-tanh, per-head RMSNorm, PLE slice/norm, multiply/scale, and masked mean-pool on device; embedding lookup + embed scale and final L2 normalization intentionally CPU-side; RoPE cos/sin tables CPU-built once at init and cached on device). Real-checkpoint CPU↔Silk parity/perf is recorded in `release/vCurrent/silk-parity-evidences/embeddinggemma2-inference.md` (#1703, device-specific, staged; promote to versioned `release/vX.Y.Z/` at release cut).
- `--embedder hash`: deterministic no-weights embedder (explicit opt-in only).

Options:
- `--no-serve`: run demo/benchmark and exit (no HTTP endpoint).
- `--benchmark`: run in-process benchmark (warmup + timed iterations, median/mean/min/max). Workload = embed + MEVD store + nearest_outcome + train linear head (9 examples, 300 epochs, lr 0.05, weightSeed 1, uncalibrated, no abstention threshold) + 1 prediction. This is not the demo head.
- `--space-ops`: run the geometric space-ops demo over the seed embeddings (nearest reference, k-NN outliers, membership, population shift) and exit. No head/training.
- `--space-ops-tools`: register the `SpaceOps` MEAI `AIFunction` tools, print their names/descriptions, invoke `spaceNearestReference` with JSON-shaped arguments over the seed embeddings, and exit. No head/training.
- `--decision-log`: run `DecideNearestOutcomeBatchAsync` over three fixed state texts with `NearestOutcomeDecisionOptions { Epsilon = 0.2, Random = new Random(14) }`, print one `OutcomeDecisionLog` row per state (action, propensity, exploratory, evidence ids in option order), then `VdmRanking.RankCandidates` on fixed scores that tie (`acct-3` before `bill-3`). Exits before head training and the endpoint. `--embedder hash` is the deterministic path. Seed 14 is fixed so the first item explores on this runtime; propensity numbers are not a cross-runtime contract. No IPS/SNIPS/ESS. Rank weight is not a posterior. `--benchmark` and `--space-ops` / `--space-ops-tools` are checked first and win if combined with this flag. `--silk` is still constructed at startup and still fails closed without OpenCL; this mode does not use it.
- `--choice-heads`: inject three `IVdmChoiceHead` implementations into `VdmDecisionClient` and exit before the served linear head and the endpoint. Prints `choice-heads` lines for a cosine decision, a missing-question fallback, a `no_match` fallback, a custom decision, a custom deferral, a custom refusal, and a learned head before and after training. `--benchmark`, `--space-ops`, `--space-ops-tools`, and `--decision-log` are checked first and win if combined. `--embedder hash` is deterministic and not semantic. `--silk` scores the cosine head on OpenCL (`headId=silk-cosine`); the learned head stays CPU.
- `--serve-head linear|cosine|keyword|learned`: chooses the head `POST /v1/systemone` uses. Omitted means `linear`, the calibrated demo head, and the curl body is unchanged. `cosine` is the heuristic cosine head (`silk-cosine` when `--silk` is set). `keyword` is the sample custom head. `learned` is the sample AutoDiff head, trained on the six train seeds, and stays CPU even under `--silk`. With `--no-serve`, the flag prints one `serve-head` decision from that client and exits before the 300-epoch linear demo and before the endpoint. Unknown values fail before a decision. `--benchmark`, `--space-ops`, `--space-ops-tools`, `--decision-log`, `--choice-heads`, and `--org` are checked first and win if combined.
- `--org`: four agents (finance, engineering, security, commercial) each train a seeded linear head on their own outcomes, then an organizational head trains on the composed recommendations and reconciles them through `VdmDecisionClient`. Embeddings stay frozen. `HeadId` is the agent name. On `--embedder hash` the agents select reject, revise, reject, and approve, and the org head selects reject. That is token overlap, not a semantic claim. Exits before the served head and the endpoint. Earlier modes win if combined.
- `--warmup N` / `--iters N`: benchmark pass counts (defaults: 3 warmup, 10 timed).
- `--model-dir <path>`: override model directory for `minilm`/`embeddinggemma2`.
- `--silk`: run SpaceOps and both VDM heads on Silk/OpenCL. Construction fails if OpenCL is unavailable; there is no CPU fallback. Without this flag the heads stay on CPU even when `--embedder minilm` or `embeddinggemma2` already runs the reader on Silk. F32 only. This is a showcase, not a throughput recommendation: a few output classes do not hide kernel launch cost.

Example request (while server is running, PowerShell) — SystemOne/Ollama wire protocol:

```powershell
$body = @'
{
  "model": "nivara-vdm",
  "state": "I cannot sign in",
  "questions": {
    "team": {
      "type": "choice",
      "instructions": "Which team should handle this issue?",
      "criteria": {
        "account": "login",
        "billing": "payments",
        "shipping": "delivery"
      }
    }
  }
}
'@

curl.exe -X POST http://localhost:5080/v1/systemone `
  -H "Content-Type: application/json" `
  --data-binary $body
```

## Space operations (no head/training)

`SpaceOps` (`Nivara.AI`) answers geometric questions over vectors the caller already has. It has no MEVD/MEAI dependency and no training step; results are explicitly **not posteriors**. The `--space-ops` mode runs it over the seed embeddings:

```csharp
// seedVectors: one embedding per seed case; seedLabelIndices maps each to options[]
var nearest = SpaceOps.NearestReference(queryEmbedding.Span, seedLabelIndices, seedVectors, options);
var outliers = SpaceOps.KnnOutlierScores(seedVectors, k: 2);
var membership = SpaceOps.MembershipByKnnDistance(queryEmbedding.Span, seedVectors);

// Two populations of embeddings (account vs billing seed cases)
var shift = SpaceOps.PopulationShiftRbfMmd(accountVectors, billingVectors, permutations: 99);
// shift.PValue is not P(shifted); shift.EffectSize = sqrt(MMD)
```

`CompareChoiceLogits` is the fourth primitive: it compares two option sets' choice logits by identity (including the implicit `none` column) and reports added/removed options, per-row choice/abstention changes, tie sets, and shared-logit deltas.

### MEAI agent tools

`Nivara.AI.SpaceOpsAIFunctions` wraps the six operations as MEAI `AIFunction`s (`spaceNearestReference`, `spaceMembershipByKnnDistance`, `spacePopulationShiftRbfMmd`, `spaceCompareChoiceLogits`, `spaceKnnOutlierScores`, `spaceLeaveOneOutCentroidDistances`). Inputs are JSON-friendly flat arrays (`float[]`/`double[]`), labels/options are `string[]`, and results are the existing `Nivara.AI` result records (serialized camelCase) or, for the outlier/centroid tools, a result record with per-input-row `scores`/`distances` and an in-band `semantics` caveat (not a posterior, squared Euclidean). Descriptions repeat **not a posterior** and, for population shift, **p-value is not P(shifted)**; outlier scores state that larger means more isolated and leave-one-out centroid distances state the centroid-of-others distance (both squared Euclidean). Generated schemas advertise canonical `distance` values (`cosine`, `dotProduct`, `squaredEuclidean`; `dot`/`dot_product`/`squared_euclidean` aliases remain accepted at invocation for backward compatibility) and encode row-major shape/bounds constraints (positive dimensions/row counts, array minimum lengths, and parameter ranges). Malformed or invalid inputs throw clear errors rather than returning partial results. Register the tools with any `IChatClient` and invoke them through MEAI:

```csharp
var tools = SpaceOpsAIFunctions.CreateAll();
ChatOptions chatOptions = new() { Tools = [.. tools] };

var nearest = tools.Single(t => t.Name == SpaceOpsAIFunctions.NearestReferenceToolName);
var result = await nearest.InvokeAsync(new AIFunctionArguments
{
    ["query"] = JsonSerializer.SerializeToElement(queryEmbedding.ToArray()),
    ["referenceLabelIndices"] = JsonSerializer.SerializeToElement(seedLabelIndices),
    ["referencesFlat"] = JsonSerializer.SerializeToElement(referencesFlat),
    ["labels"] = JsonSerializer.SerializeToElement(options)
});
// result JSON: label, margin, bestScore, secondBestScore, semantics ("not a posterior")
```

`--space-ops-tools` runs this flow end-to-end over the seed embeddings.

## Choice heads

`--choice-heads` is the runnable demonstration that a decision strategy is replaceable. The same outcome store is shared. Each head is passed to `new VdmDecisionClient(store, head)`. A non-null head decision is final. `null` falls back to nearest-outcome evidence. `VdmDecisionMetadata.TryGet` reads source, head id, calibration, none probability, abstention, and fallback reason from either a choice answer or a refusal.

1. **Zero-shot cosine.** `VdmCosineAbstentionChoiceHead.Heuristic` on CPU, or the Silk cosine head when `--silk` is set. A question whose billing description overlaps the state is decided by the head. Blank instructions fall back with `missing_question`. A `no_match` option falls back with `none_label`.
2. **Custom strategy.** `KeywordMarginChoiceHead` (`headId=keyword-margin`) scores option descriptions against the state and instructions. The token `defer` reports not applicable and returns null, so the client falls back with `not_applicable`. The token `abstain` returns a non-null abstention, which is a final refusal (`source=head`, `abstention=threshold`) and does not fall back.
3. **AutoDiff head.** `SampleLearnedChoiceHead` (`headId=sample-linear`) owns a seeded `Linear<float>`, `CrossEntropyLoss<float>`, and `Adam<float>`. Training runs inside `GradientUtils.Grad()` on frozen store embeddings (the six train seeds, not `acct-3` / `bill-3` / `ship-3`). The printed `loss` and `bias0` are the before/after view of that strategy. This head stays on CPU even when `--silk` is set. It is a sample, not a second library trainer.

Hash overlap can select `billing` without a semantic embedder. That pins the wiring. It is not a claim that hash embeddings understand the question.

## Organization

`--org` is the bounded form of independently trainable agent heads. One proposal is embedded once per agent. Finance, engineering, security, and commercial each own a `VdmLinearChoiceHead` trained on that agent's labeled outcomes. The reader does not train. Each decision goes through `VdmDecisionClient`, and `HeadId` names the agent so metadata does not collapse to `linear`.

The organizational head is a fifth learned client. Its state text is the four recommendations (`finance=reject engineering=revise security=reject commercial=approve` on the hash path). It was trained on that disagreement, plus unanimous approve and revise cases, so the reconciliation is a learned decision rather than a handwritten vote. On hash it selects `reject`. That shows the building blocks: separate strategies, frozen embeddings, and a head that learns how to reconcile them. It is not a multi-agent runtime.

## Architecture

```mermaid
flowchart LR
    A["Text state"] --> B["MEAI embedder<br/>(frozen)<br/>MiniLM / Gemma-2 / Hash"] --> C["MEVD outcome store<br/>vector + option + outcome + evidence"]
    C --> D["nearest_outcome<br/>search + NivaraFrame reduction"]
    C --> E["Training rows<br/>embedding + label"] --> F["VdmLinearChoiceHead<br/>AutoDiff Linear + CE + Adam"]
    D --> G["Typed decision<br/>choice / confidence / abstention"]
    F --> G
    G --> H["POST /v1/systemone"]
```

## Venn concept mapping

| Venn concept | NivaraVdm |
|---|---|
| Reader (frozen embedder) | MEAI `IEmbeddingGenerator<string,Embedding<float>>` (pluggable: EmbeddingGemma-2 / MiniLM / explicit hash) |
| Profile/tag | `EmbeddingProfile` (model/revision/dim/representation) |
| Outcome store (app-owned) | MEVD `VectorStoreCollection` + `OutcomeRecord` (vector, option, outcome, evidenceId) |
| `nearest_outcome` | MEVD search per query, NivaraFrame per-option evidence reduction |
| Linear choice family (trained head) | `VdmLinearChoiceHead` (AutoDiff Linear, softmax probabilities, optional none/abstention, temperature scaling + threshold). Default train is one Adam step per example; `Train(examples, epochs, batchSize)` is a separate mini-batch trajectory. |
| Decision endpoint contract | `POST /v1/systemone` SystemOne-shaped JSON endpoint (decision-model contract shape) |

## Nivara APIs demonstrated

| API | Where | Purpose |
|---|---|---|
| `IEmbeddingGenerator<string,Embedding<float>>` (MEAI) | `HashEmbeddingGenerator`, `Program.cs` | Pluggable embedding/reader (frozen) |
| `Microsoft.Extensions.VectorData` (`VectorStoreCollection`, `SearchAsync`, `UpsertAsync`) | `OutcomeStore`, `Program.cs` | MEVD outcome vector store load/search |
| `NivaraFrame` / `NivaraColumn<T>` | `OutcomeStore` | Evidence table / per-option reduction container |
| `ReverseGradTensor<T>` / `GradientUtils.Grad()` | `VdmLinearChoiceHead` | Manual AutoDiff training scope |
| `Linear<float>` / `CrossEntropyLoss<float>` / `Adam<float>` | `VdmLinearChoiceHead` | Linear choice head training (frozen reader) |
| `VdmDecisionClient` / MEAI `IDecisionClient` | `Program.cs` | `/v1/systemone` SystemOne/Ollama wire endpoint mapped to MEAI `DecisionRequest`/`DecisionResponse` internally |
| `IVdmChoiceHead` / `VdmCosineAbstentionChoiceHead` | `ChoiceHeadDemo.cs` `--choice-heads` | Zero-shot cosine, custom, and sample AutoDiff heads injected into `VdmDecisionClient`; fallback and refusal metadata |
| `SpaceOps` (nearest/membership/shift/counterfactual) | `Program.cs` | Geometric vector-space decisions over caller-supplied embeddings; no head/training, not a posterior |
| `SpaceOpsAIFunctions` (MEAI `AIFunction`) | `Program.cs` | Agent-tool wrappers with flat-array JSON inputs, caveated descriptions, and clear input errors |
| `NearestOutcomeDecisionOptions` / `DecideNearestOutcomeBatchAsync` | `OutcomeStore.cs`, `Program.cs` `--decision-log` | Optional epsilon-greedy action/propensity metadata and ordered batch decisions (any count, including none; no item cap) |
| `VdmRanking.RankCandidates` | `VdmRanking.cs`, `Program.cs` `--decision-log` | Deterministic pointwise score ranking (raw score, ordinal tie break, convenience rank weight, not a posterior) |
| `OutcomeDecisionLog.FromDecision` | `OutcomeRecord.cs`, `Program.cs` `--decision-log` | Offline decision-log record: action, propensity, goal, evidence ids, search knobs, optional metadata; `ToJson` / `ToJsonLines` / `ToFrame` export it |

## Files

```
src/Nivara.Extensions/AI/
├── OutcomeRecord.cs          # MEVD record + profile/evidence/decision models + OutcomeDecisionLog (Nivara.AI)
├── OutcomeDecisionLog.Export.cs  # JSON, JSON-lines, and one-row frame export for OutcomeDecisionLog
├── OutcomeStore.cs           # MEVD store + nearest_outcome reduction, batch decisions, epsilon-greedy metadata (NivaraFrame)
VdmRanking.cs             # Deterministic pointwise candidate ranking helper (Nivara.AI)
├── VdmChoiceHead.cs          # AutoDiff linear choice family (Venn-like)
├── VdmDecisionClient.cs      # MEAI IDecisionClient adapter (choice/binary/score)
├── SpaceOps.cs               # Vector-space primitives: nearest reference, leave-one-out
├── SpaceOps.Knn.cs           # k-NN outlier scores + cosine k-NN membership
├── SpaceOps.PopulationShift.cs # Seeded permutation RBF MMD population shift
├── SpaceOps.CompareChoiceLogits.cs # Counterfactual choice-logit comparison
└── SpaceOpsResults.cs        # VectorDistance, limits, and result records

samples/Nivara.Samples/Vdm/
└── HashEmbeddingGenerator.cs # Deterministic MEAI embedder (no weights, demo)

samples/Nivara.Samples/
├── EmbeddingGemma2Embedder.cs # MEAI embedder for EmbeddingGemma-2 (Silk/OpenCL hybrid)
└── MiniLMEmbedder.cs          # MEAI embedder for MiniLM

samples/NivaraVdm/
├── Program.cs                # End-to-end demo + /v1/systemone endpoint
├── ChoiceHeadDemo.cs         # --choice-heads: cosine, custom, and AutoDiff heads through VdmDecisionClient
├── ServeHeadDemo.cs          # --serve-head: endpoint head selection
├── OrgDecisionDemo.cs        # --org: four learned agent heads and one reconciling head
├── README.md                 # This file
├── NivaraVdm.csproj
└── Python/
    ├── vdm_compare.py        # PyTorch reference (hash embed + linear choice head) + benchmark
    └── requirements.txt
```

## Python reference (PyTorch vs Nivara)

`Python/vdm_compare.py` mirrors the hash demo's split and reports in PyTorch: train on six seeds, fit temperature on `acct-3`/`bill-3`/`ship-3`, select a min-coverage threshold, print diagnostics, and show a with-none refusal that is not the comparison head. It is a workload comparison, not a numeric match. PyTorch uses full-batch Adam and `torch.manual_seed(42)`, not Nivara's per-example Adam or `weightSeed` 1. The Python benchmark stays nine examples, uncalibrated, matching the C# benchmark rather than the calibrated demo.

```bash
cd samples/NivaraVdm/Python
pip install -r requirements.txt
python vdm_compare.py                 # same split and reports as the C# hash demo; not the same weights
python vdm_compare.py benchmark --warmup 3 --iters 10
```

## Library gaps this example exposed and resolved

| Gap | Problem | Resolution |
|---|---|---|
| No VDM composition sample | Nivara had MEAI/MEVD/AutoDiff pieces but no end-to-end decision-model flow. | Added VDM composition (`Nivara.AI` engine pieces + `samples/Nivara.Samples/Vdm/HashEmbeddingGenerator` + `samples/NivaraVdm` host). |
| No Venn-like linear choice head recipe | AutoDiff primitives existed, but no small "frozen reader + trained choice head" example. | Added `VdmLinearChoiceHead` (Linear + CrossEntropy + Adam, named options, probabilities, none/abstention, calibrated flag) as a reusable sample-library component. |
| MEVD+Nivara reduction pattern undocumented | MEVD search results needed a clear Nivara-side evidence reduction pattern. | `OutcomeStore` reduces MEVD hits into per-option evidence (mean/count/spread/mean distance/evidence IDs) with explicit null/no-evidence semantics. |
| VDM needed a real semantic embedder | Hash demo proved the flow but not semantic quality; Gemma support was missing. | Added EmbeddingGemma-2-270m MEAI embedder (`EmbeddingGemma2Embedder`) backed by Silk/OpenCL hybrid session/runner (`GEMM`, `RMSNorm`, `RoPE`, bidirectional GQA, `GELU-tanh`, per-head RMSNorm, PLE slice/norm, multiply/scale, and masked mean-pool on device; embedding lookup + embed scale and final L2 normalization intentionally CPU-side; RoPE cos/sin tables CPU-built once at init and cached on device). VDM requires explicit `--embedder` selection and fails loudly when weights are missing (#1696, #1703, #1736). |

## What this validates / where it can grow (organic library growth)

- Validates the MEAI -> MEVD -> NivaraFrame/AutoDiff -> decision-endpoint composition without custom glue frameworks.
- Validates a real local semantic embedder path (EmbeddingGemma-2 via Silk hybrid, or MiniLM) alongside an explicit no-weights hash demo.
- Natural next growth (follow-ups, not faked here): EmbeddingGemma-2 perf re-measure on the same protocol after CPU-glue decision (#1736, human-run) and versioned release-evidence promotion at release cut, richer Venn families (residual/none-logit head, numeric ridge, compiled outcome head), and MEVD pre-filtered per-option search. Silk heads are already the `--silk` showcase (`SilkVdmLinearChoiceHead`, `SilkVdmCosineAbstentionChoiceHead`); they are not a measured speedup.

## Limitations

- Embedder selection is required (`--embedder minilm|embeddinggemma2|hash`). `hash` is deterministic/no-weights and not semantic; use MiniLM or EmbeddingGemma-2 for semantic quality.
- Heads are CPU unless `--silk` is set. Reader Silk and head Silk are separate knobs. `--silk` is F32, fails loudly without OpenCL, and does not claim to be faster than the CPU head.
- EmbeddingGemma-2 and MiniLM require local model weights (`--model-dir` or the default `samples/data/<model>` location); missing weights fail loudly (no silent fallback).
- EmbeddingGemma-2 Silk path is hybrid/correctness-first (pooled 768-dim vector). CPU-glue decision (#1736): embedding lookup + embed scale and final L2 normalization intentionally CPU-side; RoPE cos/sin tables CPU-built once at init and cached on device. Real-checkpoint CPU↔Silk parity/perf is recorded in `release/vCurrent/silk-parity-evidences/embeddinggemma2-inference.md` (#1703, device-specific, staged; promote to versioned `release/vX.Y.Z/` at release cut). No automated CLI end-to-end parity smoke (manual-only; requires local checkpoint + OpenCL device).
- The `/v1/systemone` endpoint uses the SystemOne/Ollama wire protocol (request: `model/state/questions` object; response: `model/answers` object) and maps to MEAI abstractions internally (`DecisionRequest` -> `VdmDecisionClient` -> `DecisionResponse` -> `VdmSystemOneWire.Map` -> wire). Supports `choice`, `noul`/`binary`, and `score` question mappings; refusal/abstention is returned as a wire answer with `error` (SystemOne-compatible). Refusals also emit additive `source`, `abstentionReason`, `confidence`, `calibrated`, `noneProbability`, `abstained`, `threshold` (`null` when the head decision did not carry one), `headId`, `fallbackReason`, and `fallbackReasons`. Answered choice/noul/score objects keep their existing fields and add `source`, `calibrated`, `abstained`, `noneProbability`, `headId`, `fallbackReason`, and `fallbackReasons`.
- There is no endpoint-mapping test for the sample HTTP host. The mapping itself lives in `Nivara.Samples` and is covered by `VdmSystemOneWireTests`.
- Nearest-outcome uses explicit per-option MEVD pre-filtered search (squared_l2 distance, connector-independent) with optional scalar metadata filters and exact-match fast path; production should still use a real vector connector/backing store.
- Head is a linear choice family: supports an explicit `none`/`no_match` option, inference-time softmax temperature scaling, and an optional confidence abstention threshold; there is no residual none-logit beyond the explicit option. `Calibrated` is true only after `CalibrateTemperature(..., apply: true)` fits and applies a temperature on supplied examples (pass held-out examples); it means a calibration transform was applied, not an ECE/bootstrap/report-backed certification. `SelectAbstentionThreshold` selects a threshold on held-out examples for a target answered-accuracy/coverage objective (not-found when unattainable; `apply` only sets the threshold) and `EvaluateCalibration` reports plain held-out diagnostics (ECE, Brier score, mean NLL, reliability bins, answered accuracy/coverage) without claiming report-backed certification. The linear head's learned `none` option differs from Hyperplane's constant `-1e4` none logit.
- The demo and `POST /v1/systemone` share one head: `weightSeed` 1, trained on `acct-1`/`acct-2`/`bill-1`/`bill-2`/`ship-1`/`ship-2`, temperature fitted on `acct-3`/`bill-3`/`ship-3`. A held-out min-coverage selection replaces the `0.5` floor only when the selected threshold is strictly above 0. On the recorded `--embedder hash` run the selection is `0.417`, so the billing query abstains (`choice` stays `billing`, `Abstained=true`) while `bill-3` and `ship-3` are answered. That number is the seeded hash run, not a contract for another runtime. An answered row can still be wrong (`bill-3` is labeled billing and predicted shipping). The threshold is not a correctness guarantee. A second printed head uses `includeNone` and threshold `1.0` to show `choice=none`; that head is not served and is not calibrated. The hash demo also prints held-out diagnostics after the threshold is applied. On the recorded run that is `answered=2`, `answeredAccuracy=0.500`, `ece=0.079155`, `brier=0.623509`. That is why `Calibrated=true` is not a certification. `--benchmark` still trains on all nine seeds, uncalibrated, with the same weight seed. `Python/vdm_compare.py` uses the same six/three split and the same report shape, with its own optimizer and torch seed, so its `T` and threshold differ. The shipped constructor without `weightSeed` still draws from `Random.Shared`.
- No auth/rate limiting on the sample endpoint.
- Propensities, `OutcomeDecisionLog` records, and their JSON or frame export are for external/offline evaluation only; Nivara does not provide IPS/SNIPS/ESS or another off-policy estimator. Null search knobs mean not captured. Rewards stay in the outcome store and are joined by evidence id. Batch decisions are in-memory and sequential, with no item cap; an empty list returns an empty result. `VdmRanking.RankCandidates` is pointwise over 1 to `VdmRanking.MaxCandidates` candidates, treats per-row scores as not a distribution over candidates or a posterior, and leaves option-set/scorer consistency and `none`/abstention filtering to the caller. The cap is public and intentional: there is no streaming ranking path and no choice-head probability-map overload. List and `CandidateScore` overloads delegate to the span overload.

## Requirements

- .NET 11.0 SDK
- Nivara core + Nivara.Extensions + Nivara.Samples
- No model weights required for `--embedder hash`; `minilm`/`embeddinggemma2` require local model weights

