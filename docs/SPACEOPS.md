# SpaceOps — geometric vector-space primitives

`SpaceOps` (`Nivara.AI`) answers vector-space questions directly over caller-supplied vectors/matrices — no MEVD collection, no MEAI generator, no trained head, and no training loop. Every result is explicitly geometric, **not a posterior**.

SpaceOps is the lower-level geometric layer beneath the Venn VDM/decision-model flows described in [DECISION-MODELS.md](DECISION-MODELS.md). It complements `OutcomeStore.DecideNearestOutcomeAsync`: the store retrieves and reduces evidence, while `SpaceOps` answers geometric questions over vectors the caller already has (for example, embeddings from `OutcomeStore.EmbedAsync` or `NivaraEmbeddingExtensions`).

## Primitives

- **Nearest reference** (`NearestReference`) — per-label maximum score, stable last-tie-wins label choice, and the best-minus-second margin. Cosine, dot-product, or negated squared-Euclidean scores.
- **Set membership / outliers** (`MembershipByKnnDistance`, `LeaveOneOutCentroidDistances`, `KnnOutlierScores`) — cosine k-NN density against a member-population quantile, leave-one-out centroid distances, and k-th-nearest-neighbour isolation scores.
- **Population shift** (`PopulationShiftRbfMmd`) — seeded permutation-calibrated RBF MMD. The p-value is **not** `P(shifted)`; effect size is `sqrt(MMD)`.
- **Counterfactual choice** (`CompareChoiceLogits`) — compares choice logits by option identity across two option sets, including the implicit `none` column, added/removed options, per-row choice/abstention changes, and shared-logit deltas.

Quadratic operations document their cost: k-NN/membership use a 4096-row pairwise-matrix path and an on-the-fly path above it; population shift defaults to 512 rows per population / 1024 combined with an array-limit guard. The NivaraVdm sample's `--space-ops` mode shows the composition with the same MEAI embedder and seed outcomes.

## Frame-native overloads

Frame-native overloads accept a `NivaraFrame` with a `float[]` embedding column (plus flat `ReadOnlySpan<float>` row-major overloads for the quadratic ops) and result variants return one-row or per-row frames that compose with the query engine. A null embedding row never silently becomes a zero vector: without a `NullEmbeddingReplacement` policy the adapter throws, and an all-null column requires an explicit `dimension`.

```csharp
using Nivara;
using Nivara.AI;
using Nivara.Expressions;
using Nivara.Operations;

using var frame = NivaraFrame.Create(
    ("Id", (IColumn)NivaraColumn.Create(new[] { 1, 2, 3, 4 })),
    ("Embedding", (IColumn)NivaraColumn.Create(new[]
    {
        new float[] { 0f, 0f },
        new float[] { 1f, 0f },
        new float[] { 0f, 1f },
        new float[] { 10f, 10f }
    })));

// Per-row result frame (Row, OutlierScore), then filter/sort in the query engine.
using var scores = frame.KnnOutlierScoresFrame(k: 1);
using var isolated = scores.AsQueryFrame()
    .Where(ColumnExpressions.Col("OutlierScore") > 2.0)
    .Sort("OutlierScore", SortDirection.Descending)
    .Collect();

// One-row result frames: MembershipFrame, NearestReferenceFrame, PopulationShiftFrame.
using var membership = frame.MembershipFrame("Embedding", candidate: new float[] { 0.5f, 0.5f });

// Null embedding rows require an explicit policy, for example:
// frame.KnnOutlierScores(k: 1, nullReplacement: (row, dimension) => new float[dimension]);
```

## MEAI agent tools

For agent flows, `Nivara.AI.SpaceOpsAIFunctions` (shipped in `Nivara.Extensions`) wraps `NearestReference`, `MembershipByKnnDistance`, `PopulationShiftRbfMmd`, `CompareChoiceLogits`, `KnnOutlierScores`, and `LeaveOneOutCentroidDistances` as Microsoft.Extensions.AI `AIFunction` tools (`spaceNearestReference`, `spaceMembershipByKnnDistance`, `spacePopulationShiftRbfMmd`, `spaceCompareChoiceLogits`, `spaceKnnOutlierScores`, `spaceLeaveOneOutCentroidDistances`).

Inputs are JSON-friendly flat arrays (`float[]`/`double[]`) and string label/option arrays rather than spans; results reuse the `SpaceOps` result records (or, for the outlier/centroid tools, a result record with per-input-row `scores`/`distances` and an in-band `semantics` caveat), serialized camelCase. Tool descriptions repeat **not a posterior** and, for population shift, **p-value is not P(shifted)**; outlier scores state that larger means more isolated and leave-one-out centroid distances state the centroid-of-others distance, both in squared Euclidean units.

Generated schemas advertise canonical `distance` values (`cosine`, `dotProduct`, `squaredEuclidean`; `dot`/`dot_product`/`squared_euclidean` aliases remain accepted at invocation for backward compatibility) and encode shape/bounds constraints (row-major flat-array layout, positive dimensions/row counts, and parameter ranges). Flat-array shape mismatches, unknown distance names, invalid `k`/row-count inputs, and invalid operation arguments throw clear errors rather than returning partial results.

Register the tools via `CreateAll()` and invoke them through any MEAI `IChatClient` function-calling loop. The `--space-ops-tools` mode in NivaraVdm demonstrates registration and invocation over the seed embeddings.

```csharp
using Microsoft.Extensions.AI;
using Nivara.AI;
using System.Text.Json;

var tools = SpaceOpsAIFunctions.CreateAll();
ChatOptions chatOptions = new() { Tools = [.. tools] };

var nearest = tools.Single(t => t.Name == SpaceOpsAIFunctions.NearestReferenceToolName);
var result = await nearest.InvokeAsync(new AIFunctionArguments
{
    ["query"] = JsonSerializer.SerializeToElement(new float[] { 1f, 0f, 0f }),
    ["referenceLabelIndices"] = JsonSerializer.SerializeToElement(new int[] { 0, 1, 1 }),
    ["referencesFlat"] = JsonSerializer.SerializeToElement(new float[] { 1f, 0f, 0f, 0f, 1f, 0f, 0f, 2f, 0f }),
    ["labels"] = JsonSerializer.SerializeToElement(new[] { "account", "billing" })
});

// result JSON includes label, margin, bestScore, secondBestScore, semantics ("not a posterior")
```

### Corpus-bound MEAI tools

`Nivara.AI.CorpusSpaceOpsAIFunctions` (shipped in `Nivara.Extensions`) wraps the same SpaceOps primitives as corpus-bound `AIFunction` tools over a Nivara embedding frame (`Embedding` column by convention) plus a caller-supplied query-embedding delegate. It reads chunk metadata from frame columns (`ChunkId`/`Source`/`Title`/`AclGroup`, configurable) and does not depend on sample RAG types.

```csharp
using Microsoft.Extensions.AI;
using Nivara;
using Nivara.AI;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;

var frame = NivaraFrame.Create(
    ("ChunkId", NivaraColumn.Create(new[] { "docs-1" })),
    ("Source", NivaraColumn.Create(new[] { "corpus/guide.md" })),
    ("Title", NivaraColumn.Create(new[] { "Guide" })),
    ("AclGroup", NivaraColumn.Create(new[] { "docs" })),
    ("Embedding", NivaraColumn.Create(new[] { new float[] { 1f, 0f } })));

IReadOnlyList<AIFunction> tools = CorpusSpaceOpsAIFunctions.CreateAll(
    frame,
    embedQuery: (text, ct) => Task.FromResult<float[]?>(new float[] { 1f, 0f }), // caller-owned embedder
    embeddingColumnName: "Embedding",
    aclGroupFilter: "docs"); // optional

// tools: check_query_in_scope, find_outlier_chunks, nearest_doc_section, compare_corpus_shift
```

The sample `RagSpaceOpsTools` adapter remains as a thin convenience over `RagIndex`/`RagChunk`.

## MEAI decision client

`SpaceOpsDecisionClient` (`Nivara.AI`, `Nivara.Extensions`) is an in-process `Microsoft.Extensions.AI.IDecisionClient` that answers typed MEAI decisions (choice/binary/score) from labeled reference embeddings using SpaceOps nearest-reference scoring. It does not use `OutcomeStore`/MEVD and does not require a trained head.

- Inputs: an `IEmbeddingGenerator<string, Embedding<float>>` plus labeled references (`SpaceOpsLabeledReference(Label, Embedding)`). Text state and text contents use that embedder. One non-text request content item, with no text state, uses `Services` or `EmbeddingOverrides` the same way `VdmDecisionClient` does and does not call the text embedder. The vector must be finite and the same length as the references. Mixed text and non-text still throws. There is no fusion. Question instructions and option criteria that are non-text throw `NotSupportedException`: SpaceOps scores labels, it does not score criteria images. Missing state and contents throws `ArgumentException`. Unsupported content with no generator throws `NotSupportedException`.
- Scoring: for each requested candidate/level id, the client takes the best geometric score among references whose label exactly matches that id (ordinal comparison). Scores use `VectorDistance` semantics (`Cosine`, `DotProduct`, `SquaredEuclidean` as negated distance; larger is closer).
- Distribution: per-candidate best scores are normalized with softmax into probabilities. This is geometric normalization for MEAI answer shape, **not a posterior and not calibrated**.
- Refusal: returns `UnansweredDecisionAnswer` (`DecisionUnansweredReason.Refusal`) when references are missing, a requested candidate has no matching reference, fewer than two candidates can be scored, or an optional `MinMargin` gate fails.
- Options/metadata: defaults via `SpaceOpsDecisionClient.Distance`/`MinMargin` (and optional cosine `MembershipGateK`/`MembershipQuantile`); per-call overrides via `SpaceOpsDecisionOptions` or `DecisionOptions.AdditionalProperties` keys (`nivara.spaceops.distance`, `nivara.spaceops.minMargin`, `nivara.spaceops.membershipGateK`, `nivara.spaceops.membershipQuantile`). `SpaceOpsDecisionMetadata` (`nivara.spaceops`) records source, distance, best score, margin, confidence, abstention, `Calibrated=false`, candidate best-score breakdown, and geometric semantics.
- Composition/helpers: `SpaceOpsDecisionClient.CreateReferences(...)` builds labeled references from a frame embedding+label column; `SpaceOpsChoiceHead` implements `IVdmChoiceHead` for composing SpaceOps scoring into `VdmDecisionClient` when an `OutcomeStore` is present.

## GPU (Silk, opt-in)

`SilkSpaceOps` (`Nivara.Silk`, `Nivara.Extensions`) is an opt-in GPU path for the quadratic SpaceOps. It takes a `SilkRuntime`; CPU `SpaceOps` remains the dependency-light default. The library offers knobs (runtime, row-major/list/frame overloads, public low-level building blocks) and does not silently fall back between CPU and GPU — choose the backend explicitly. No change to default `SpaceOps` behavior.

- **What runs on GPU:** the pairwise Gram matrix `X * X^T` is computed via `SilkLauncher.GemmNt` (float32). k-NN/membership use the GPU Gram plus a GPU k-th selection kernel (`SilkLauncher.KnnKthSquaredEuclideanFromGram` / `KnnKthCosineDistanceFromGram`); population-shift RBF MMD uses the GPU Gram plus GPU-batched permutation quadratics (`W*K`, then `T*W^T` diagonal) with the same deterministic xoshiro256**/SplitMix64 permutation stream as CPU.
- **Building blocks (knobs):** `SilkSpaceOps.Gram`, `PairwiseSquaredEuclideanDistancesFromGram`, `PairwiseCosineDistancesFromGram`, and `RbfKernelFromGram` expose the low-level pieces for custom pipelines.
- **Precision:** the Gram is float32 while CPU `SpaceOps` is float64 end to end, so results can differ within a small float32-vs-float64 bound (distances/scores/effect size close; MMD p-value can differ by a small permutation-count margin near ties). Use CPU `SpaceOps` when bitwise CPU parity is required.
- **Shape/size guidance (needed/used for SpaceOps):** intended shapes are n=512/1024, d=128/384/768 (issue #1903). GPU helps most when the `n*n*d` Gram dominates launch overhead; very small n or tiny d can be closer to launch-overhead-dominated. Measured on Intel(R) Graphics (.NET 11.0.1, `tests/Nivara.PerformanceTests -- --spaceops-silk`, promoted copy `release/v1.5.9/spaceops-silk-bench.txt`, same capture as `release/vCurrent/spaceops-silk-bench.txt`): Silk won all measured shapes (knn 1.42x–7.14x, mmd 2.83x–5.00x); the smallest margin was knn n=1024,d=128 (1.42x). Speedup is device/driver-dependent; run the human benchmark command before claiming a win for your device.
- **Memory:** quadratic ops materialize `n*n` Gram/kernel data (O(n^2)). For large n this is intentionally explicit (no silent fallback); choose CPU `SpaceOps` or smaller batches when memory is the constraint. Population shift remains bounded by `PopulationShiftLimits` (default 512/1024, array-limit guard) unless you raise the limit.
- **Availability:** requires an OpenCL GPU/Silk runtime; GPU tests are `[Category("Gpu")]` and skip cleanly when OpenCL is unavailable. `samples/NivaraVdm --space-ops --silk` and `--space-ops-tools --silk` select the Silk path.

## See also

- [DECISION-MODELS.md](DECISION-MODELS.md) - how SpaceOps fits into the MEAI/Laya/VDM decision-model story.
- [SILK.md](SILK.md) - Silk/OpenCL backend and runtime notes.
- [`samples/NivaraVdm/README.md`](../samples/NivaraVdm/README.md) - end-to-end VDM sample (`--space-ops`, `--space-ops-tools`).