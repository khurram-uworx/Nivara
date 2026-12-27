# Decision models — MEAI, Laya, and Venn VDM

Nivara treats a **decision model** as a first-class model kind: the caller declares typed questions up front and gets typed answers back, instead of prompting for free-form text. This page connects three layers of that story: the Microsoft.Extensions.AI (MEAI) decision abstraction (the .NET ecosystem shape), Laya (a trained typed head behind that contract), and NivaraVdm (a Venn-style Vector Decision Model composed from MEAI/MEVD/AutoDiff).

## 1. The MEAI decision abstraction: "Chat Completions" for decisions

A decision model is not a text-completion model. The caller declares its questions up front —
a choice, a yes/no (binary), a score — and the client returns a typed answer with probabilities/confidence for each,
rather than free-form text. The .NET abstraction for that is MEAI's `IDecisionClient` (MEAI001, shipped in Microsoft.Extensions.AI.Abstractions/Microsoft.Extensions.AI 11.1.0): one `GetDecisionAsync(DecisionRequest, ...)` contract that a decision model sits behind the way `IChatClient` sits behind text models.

The request carries shared `State`/`Contents` and an ordered batch of questions (`BinaryDecisionQuestion`, `ChoiceDecisionQuestion`, `ScoreDecisionQuestion`). The response returns one answer per question in request order (`BinaryDecisionAnswer`, `ChoiceDecisionAnswer`, `ScoreDecisionAnswer`, or `UnansweredDecisionAnswer`). See `docs/research/MEAI-DECISION.md` for the captured API/contract notes.

This is the same problem space as the TypeSafe "System One" wire protocol (`POST /v1/systemone`) and Azure OpenAI Decisions service: typed decision questions with probability-bearing answers. Nivara aligns to the MEAI abstraction so the local Laya engine can plug into the same .NET ecosystem patterns (typed definitions, `AsAIFunction`, DI/middleware).

## 2. Laya in Nivara: a typed decision head behind `IDecisionClient`

Laya is the trained typed-head path in Nivara: a decision head on ModernBERT-large. The in-process engine is exposed as `NivaraLayaDecisionClient : IDecisionClient` (`samples/NivaraInference/NivaraLayaDecisionClient.cs`), mapping MEAI questions to Laya prompts and decoding Laya outputs back to MEAI decision answers. The `decision` demo in [`samples/NivaraInference`](../samples/NivaraInference/README.md) is the client.

### The demo

```text
NivaraInference decision [engine] [mode] [--url <url>] [--model <name>] [--precision f32|bf16|fp16|native]
```

`engine` may be `nivara` (in-process Silk, default model `convaiinnovations/laya`, native F16 by default). `mode` may be empty (news assessment), `benchmark`, or `verify` (verify currently applies to the in-process path noted in the sample). `--precision` applies only to the in-process `nivara` engine.

```bash
dotnet run --project samples/NivaraInference -c Release -- decision nivara                     # in-process (native F16 storage / F32 compute)
dotnet run --project samples/NivaraInference -c Release -- decision nivara --precision f32      # in-process F32
dotnet run --project samples/NivaraInference -c Release -- decision nivara benchmark           # timed in-process assessments
```

The demo sends six AI/ML news headlines through one typed MEAI question set — a category choice, binary (yes/no) questions and score questions — and prints the answer and confidence for each.

### Comparing engines: `decision benchmark`

```bash
dotnet run --project samples/NivaraInference -c Release -- decision nivara benchmark
```

The protocol is the repo's existing one: **1 warmup + 3 timed passes per news item, median reported**, with a whole `GetDecisionAsync` request as the unit of work.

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

## 3. Venn VDM in .NET: NivaraVdm (MEAI + MEVD + AutoDiff)

Laya is one shape of decision model (a trained typed head). Venn-style Vector Decision Models (VDMs) are a complementary shape: a frozen reader produces reusable vectors, and a small decision layer answers typed questions over those vectors (described options, historical outcomes, or a small fitted family). Nivara composes this the platform-native way.

### Where this fits (if you already use MEAI + MEVD)

If you are a .NET developer already using the Microsoft.Extensions.AI / vector-data stack, the "what next?" is usually: *I can embed and search, but how do I turn that into a decision?*

- **You already have (MEAI/MEVD):** an `IEmbeddingGenerator<string,Embedding<float>>` (MEAI) to produce vectors, and a MEVD `VectorStoreCollection<TKey,TRecord>` to store/search them — plus outcome/evidence records (which option was chosen, what happened).
- **The gap:** MEAI defines the decision *contract* (`IDecisionClient` + typed `DecisionRequest/DecisionResponse`) but not a local decision maker. Vector similarity search returns nearest vectors; it does not give you a typed answer with per-option probabilities and in-band refusal semantics.
- **What Nivara adds (composable, in-process):** `OutcomeStore` wraps your MEVD collection + MEAI embedder and reduces nearest evidence with NivaraFrame; `VdmDecisionClient : IDecisionClient` turns that into typed MEAI decisions; an optional `IVdmChoiceHead` seam accepts a learned `VdmLinearChoiceHead`, a zero-shot `VdmCosineAbstentionChoiceHead`, a nearest-outcome head, a composite of those, or a custom head/scorer over the same frozen embeddings. No external decision service is required, and the same MEAI/MEVD pieces can move to real embedders/stores.

### Composition (3 steps)

1. **Bring your MEAI/MEVD pieces** — an `IEmbeddingGenerator<string,Embedding<float>>`, a `VectorStoreCollection<string,OutcomeRecord>`, and an `EmbeddingProfile` (model/revision/dimensions/representation tag) that identifies the embedding space.
2. **Wrap as an outcome store** — `new OutcomeStore(collection, embedder, profile)`, then upsert `OutcomeRecord`s (option, outcome, evidence id, text, vector). Nearest-outcome decisions work at this point with no training.
3. **Expose as a MEAI decision client** — `new VdmDecisionClient(store /*, optional head/scorer */)` and call `GetDecisionAsync` with a `DecisionRequest` (choice/binary/score). Nearest-outcome knobs (`k`/`minSupport`/`goal`) are configurable per client and per call via `VdmDecisionOptions`.

<!-- Illustrative only (not gate-compiled; DECISION-MODELS.md is ungated): requires MEVD collection + embedding generator setup; see samples/NivaraVdm and VdmDecisionClientTests for runnable usage -->
```csharp
using Microsoft.Extensions.AI;
using Nivara.AI;

// 1) You already have these MEAI/MEVD pieces.
IEmbeddingGenerator<string, Embedding<float>> embedder = /* your MEAI embedder */;
VectorStoreCollection<string, OutcomeRecord> collection = /* your MEVD collection */;
var profile = new EmbeddingProfile(model: "my-embedder", revision: "1", dimensions: 384, representation: "text");

// 2) Wrap as an outcome store (MEVD search + Nivara evidence reduction).
var store = new OutcomeStore(collection, embedder, profile);
await store.EnsureReadyAsync();
await store.UpsertAsync(new OutcomeRecord { Key = "e1", Option = "billing", Outcome = 1.0, EvidenceId = "e1", Text = "duplicate charge", Vector = await store.EmbedAsync("duplicate charge") });

// 3) Expose as a MEAI IDecisionClient (no external decision service).
using IDecisionClient client = new VdmDecisionClient(store);

var response = await client.GetDecisionAsync(new DecisionRequest([
    new ChoiceDecisionQuestion("team",
        [new DecisionCandidate("account", "login"), new DecisionCandidate("billing", "payments")],
        "Route the issue")
]) { State = JsonSerializer.SerializeToElement("refund duplicate charge") });
```

`RequestEmbeddingCache` memoizes text embeddings for one profile and one piece of work. Build it, use it, and dispose it when that work ends. `UseMemory` owns an in-memory cache with no expiration and no size limit. `UseDictionary` owns a dictionary with that same lifetime, and each `Build` creates a new one. `Use` accepts an `IEmbeddingCacheStore` when another store should keep the vectors; the cache does not dispose a store you pass in. The last `Use*` wins. `VdmDecisionClient.GetDecisionAsync` creates one cache per call that has a choice head, seeds the state vector it already embedded, and disposes the cache when that call returns. A nearest-outcome call with no head does not allocate a cache. A later call constructs a new cache and embeds again. `GetOrEmbedManyAsync` embeds the unique misses in one call. `VdmChoiceContext.EmbedTextsAsync` is the same hook for a choice head, and the cosine heads use it for the option texts and the question.

<!-- Illustrative only (not gate-compiled; DECISION-MODELS.md is ungated) -->
```csharp
using Nivara.AI;

var profile = new EmbeddingProfile(model: "my-embedder", revision: "1", dimensions: 384, representation: "text");
using var cache = new RequestEmbeddingCacheBuilder(profile).UseMemory().Build();

ValueTask<ReadOnlyMemory<float>> EmbedAsync(string text, CancellationToken cancellationToken) =>
    new(new float[] { text.Length });

ValueTask<IReadOnlyList<ReadOnlyMemory<float>>> EmbedManyAsync(IReadOnlyList<string> texts, CancellationToken cancellationToken) =>
    new(texts.Select(text => new ReadOnlyMemory<float>([text.Length])).ToArray());

var first = await cache.GetOrEmbedAsync("duplicate charge", EmbedAsync);
var second = await cache.GetOrEmbedAsync("duplicate charge", EmbedAsync);
var many = await cache.GetOrEmbedManyAsync(["duplicate charge", "refund"], EmbedManyAsync);
cache.Set("refund", new ReadOnlyMemory<float>([1f, 0f]));
var seeded = await cache.GetOrEmbedAsync("refund", EmbedAsync);
```

### Two modes

- **Nearest-outcome (no training):** searches MEVD for nearest evidence per option and reduces it with NivaraFrame (`mean`/`count`/`spread`/`mean distance`/evidence IDs). No evidence / below `minSupport` => in-band `UnansweredDecisionAnswer` (`Reason=Refusal`). Good default when you have historical outcomes.
- **Trained head (optional):** `VdmLinearChoiceHead` is a small AutoDiff linear head over frozen embeddings (reader never trains). `VdmDecisionClient` uses it when its options cover the requested candidates; otherwise it falls back to nearest-outcome. Use it when you want a learned local classifier over the same frozen embeddings.
- **Question/option-aware head (optional):** `VdmCosineAbstentionChoiceHead` implements `IVdmChoiceHead` and scores pre-embedded state/question/options using centered-cosine logits plus an implicit `none` outcome. It is zero-shot/heuristic in its current mode and can be passed directly to `new VdmDecisionClient(store, head)`; it lazily embeds question and option text through `VdmChoiceContext`.
- **Non-text content:** text stays on the outcome-store `IEmbeddingGenerator<string, Embedding<float>>`. Any other `AIContent` is embedded only when DI supplies `IEmbeddingGenerator<TInput, Embedding<float>>` for that type, or when `VdmDecisionClient.EmbeddingOverrides` registers one. An image embedder is `IEmbeddingGenerator<DataContent, Embedding<float>>`, unkeyed or keyed by `image`; video uses the same closed type keyed by `video`. Overrides win over DI, including a media-type override such as `image/png` or `video`. One slot is either text or exactly one non-text item. Mixed text and non-text, or more than one non-text item in one slot, throws `NotSupportedException`. A missing generator throws the same exception and does not drop the item. The returned vector must be finite and the same length as the text profile. Same length is not a joint-space proof. A request whose only input is one non-text item uses that vector as the state embedding and does not call the text embedder. Text plus non-text in the same request throws. Cosine heads embed a non-text question or option through `VdmChoiceContext.EmbedContentAsync` and implement `IVdmContentAwareChoiceHead`. A composite skips a step that cannot represent the item, so a later cosine head still runs. A linear head, a nearest head, a headless nearest fallback, or any other head that does not implement that interface throws `NotSupportedException` instead of answering from the state vector and dropping the item. There is no text-plus-image fusion: a mixed slot, or text state plus a non-text request content item, still throws.
- **Head selection, fallback, and refusal:** `VdmDecisionClient` accepts any `IVdmChoiceHead` via a constructor overload while keeping the concrete `VdmLinearChoiceHead` constructor. When a head returns a non-null decision, it is final: a success reports requested option probabilities as observed (not renormalized) with `VdmDecisionMetadata.Source = "head"`, and an abstention or `none` choice returns `UnansweredDecisionAnswer` (`Reason=Refusal`) with `Source = "head"`, propagated `Calibrated`/`NoneProbability`, the observed top `Confidence` (not rewritten to 0), and an `AbstentionReason` — it does **not** fall back even when nearest-outcome evidence is available. `natural_none` means the none/no-match outcome was the winning mass. `threshold` means the choice was kept below the threshold or rewritten to none while another outcome still held the winning mass. `AbstentionThreshold` is copied from the head decision. Linear `Predict` and cosine `Score` set it when a threshold was applied; a custom head can set the field. Cosine `DecideAsync` still passes no threshold, and a geometric margin is not this field, so those paths stay null. `HeadId` names the head. Built-in ids are `linear`, `cosine`, `silk-linear`, `silk-cosine`, `spaceops`, and `nearest`. A head publishes one by implementing `IVdmIdentifiedChoiceHead`. `VdmDecisionClient.HeadId`, when set to a non-whitespace value, overrides that id. A custom head that does not identify itself leaves `HeadId` null unless the caller sets it. `Source` stays `head` or `nearest_outcome`; identity is not a new source. When a head returns `null` (not applicable) or no head is configured, the client falls back to nearest-outcome evidence. A configured head that returned `null` also sets `FallbackReason`: `options_mismatch` (fixed options do not cover the requested ids), `missing_question` (blank question instructions), `none_label` (a requested id is `none` or `no_match`), `missing_reference` (SpaceOps has no reference for an option), `insufficient_options` (SpaceOps was given fewer than two options), or `not_applicable` when the head reported nothing. A custom head may report any non-empty string through `VdmChoiceContext.ReportNotApplicable`; the first report in one observation wins, and a later step appends its own first report. `FallbackReason` is that last report, or `not_applicable` when nobody reported. `FallbackReasons` is the full list, in report order, or an empty list when nobody reported. Both are null on a head success, a head refusal, and when no head was configured. If nearest-outcome then refuses, the skip list stays and `AbstentionReason` says why the evidence path refused (`missing_evidence` or `insufficient_evidence`). A composite stamps the winning step's id and does not leak a skipped step's reasons onto that success. An exact requested id of `none` is reserved by nearest-outcome. After a head returns `null`, the client does not search and does not throw: it returns a refusal with the reported skip reasons and a null `AbstentionReason`. With no head configured, that same id still throws. `no_match` is not reserved, so it completes the search. MEAI rejects empty choice candidates and score questions with fewer than two levels, so an empty option list is not a public refusal path.
- **Composing heads:** `VdmCompositeChoiceHead` walks heads in order. `null` always tries the next head. A non-null abstention or `none`/`no_match` choice is final unless that `VdmChoiceHeadStep` sets `FallThroughOnAbstention`. Pass steps as one list; separate step arguments bind to the head overload, which keeps abstention final. If every step falls through, the composite returns `null` and the client's nearest-outcome fallback still runs. The composite does not have its own id. On a success it copies the winning step's `IVdmIdentifiedChoiceHead.HeadId` into metadata, unless the caller set `VdmDecisionClient.HeadId`. On a total fall-through it keeps every reported skip reason. `FallbackReason` is the last one. `FallbackReasons` is the list. A single head that is not wrapped in a composite is unchanged: its abstention stays final.
- **Evidence before a semantic head:** `VdmNearestOutcomeChoiceHead` uses the same store and the context's resolved `NearestK`, `MinSupport`, `Goal`, and `NearestDecisionOptions`, including per-call `VdmDecisionOptions`. Semantic heads ignore that policy and do not sample an action. Enough evidence returns the same distribution the client would have used, with `Source = "nearest_outcome"`, `Calibrated` false, and `NoneProbability` 0. Missing or insufficient evidence returns `null`, so the next head can answer. If no later head answers, the client reuses that refusal instead of searching again, but only when that search used the same policy instance. The refusal is still `Source = "nearest_outcome"` with `missing_evidence` or `insufficient_evidence`. A custom head can set `VdmChoiceDecision.ReportedSource` to `nearest_outcome` with an object initializer. Any other value is reported as `head`.

### Space operations (no head, no training)

`SpaceOps` (`Nivara.AI`) is the lower-level geometric layer beneath the two modes above. It answers vector-space questions directly over caller-supplied vectors/matrices — no MEVD collection, no MEAI generator, no trained head, and no training loop. Every result is explicitly geometric, **not a posterior**.

These primitives complement `OutcomeStore.DecideNearestOutcomeAsync`: the store retrieves and reduces evidence, while `SpaceOps` answers geometric questions over vectors the caller already has. See [SPACEOPS.md](SPACEOPS.md) for the full primitive list, frame-native overloads, agent-tool (`Nivara.AI.SpaceOpsAIFunctions`, shipped in `Nivara.Extensions`) registration/invocation example, and semantics/cost caveats (including **p-value is not P(shifted)** for population shift). For the same geometry exposed as a MEAI `IDecisionClient` over labeled reference embeddings (no `OutcomeStore`/MEVD), see `SpaceOpsDecisionClient` in [SPACEOPS.md](SPACEOPS.md).
### Ranking, epsilon-greedy propensities, and outcome logging

Nearest-outcome decisions can optionally record a sampled epsilon-greedy action (issue #1893, extending the action metadata from #1896) while keeping the best-supported evidence answer:

- **Decision metadata:** pass `NearestOutcomeDecisionOptions` to `DecideNearestOutcomeAsync` (vector or state-text overloads) or the batch overloads. `Answer` remains the best-supported option (or `none`). With `Epsilon = null` the action metadata stays absent. With `Epsilon = 0` the greedy option is selected deterministically; with `0 < Epsilon <= 1` the policy explores uniformly over all supplied options with probability `Epsilon` and otherwise exploits uniformly over the greedy option set. `Action`, `ActionProbability`, and `Exploratory` describe the sampled action, which may differ from `Answer`. When the sampled action is in the greedy set its recorded propensity is `Epsilon / options.Count + (1 - Epsilon) / greedyCount`; otherwise it is `Epsilon / options.Count`. If there are no candidates, `Answer` and `Action` are `none` and `ActionProbability` is null. Supplied `Random` instances advance deterministically given a fixed seed and call order.
- **Batch decisions:** `DecideNearestOutcomeBatchAsync` accepts any number of precomputed query vectors or state texts, including none, and returns one decision per item in input order. An empty list returns an empty result. It does not embed, search, or consume a `Random`, and it does not observe cancellation. A null list throws. There is no item cap. The result is one in-memory list, not a stream. `k`, `minSupport`, `goal`, and `decisionOptions` are shared across the batch; execution is a sequential in-memory loop over the existing single-item path, and a shared `Random` advances across items that reach action selection. The state-text `DecideNearestOutcomeAsync` overload and both shared batch overloads validate options, goal, and bounds before embedding or per-item work, so invalid arguments fail before a canceled token is observed. `NearestOutcomeVectorBatchItem` and `NearestOutcomeTextBatchItem` are the heterogeneous overloads: each item carries its own option list, `k`, `minSupport`, `goal`, and `NearestOutcomeDecisionOptions`. A null policy means no sampled action. A shared `Random` advances in input order and is not consumed by an item whose epsilon is null or that has no action candidates. Two `new Random(seed)` instances each restart. Identical ordinal state texts in one call share one embedding. A repeated text still gets its own decision, and cancellation is checked before that decision. Case-different texts are embedded separately. `QueryVector` record equality is the memory region, not the element values.
- **Deterministic candidate ranking:** `VdmRanking.RankCandidates` takes 1 to 512 distinct, non-empty candidate ids and matching finite, non-negative scores. `VdmRanking.MaxCandidates` is the public cap (512). `IReadOnlyList<double>` and `IReadOnlyList<float>` overloads copy at most that many values and delegate to the `ReadOnlySpan<double>` overload, so order, raw `Score`, `RankWeight`, and `Semantics` match it. `CandidateScore` is a paired id-and-score input, not `RankedCandidate` and not a probability map; `RankCandidates` on that list uses the same core. Collection expressions and `double[]` still bind to the span overload. It orders by descending raw `Score`, breaking ties by ordinal candidate id, and preserves the caller's raw score. `RankWeight` is a convenience sum-normalized weight (uniform when all scores are zero); it is **not** a posterior. Scores are per-row values (for example, each row's selected-option probability), so they are not a distribution over candidates and do not model mutual exclusivity. Callers own option-set, scorer, and temperature consistency, any `none` or abstention filtering before ranking, and the choice of what to rank; the helper does not synthesize a `none` option. The cap is intentional: the result materializes the full order, so there is no streaming or paged ranking path. A nearest-outcome batch is not capped; rank a longer batch in slices of at most `VdmRanking.MaxCandidates`. There is no head scorer. `VdmChoiceDecision.Probabilities` is a softmax over one row's options, not a candidate-id to score map; do not pass it to ranking.
- **Outcome logging:** `OutcomeDecisionLog.FromDecision(stateId, decision)` produces a log-shaped record with the caller's state id, the answer, sampled action and propensity, exploratory flag, goal, and per-option evidence ids. It also copies `K`, `MinSupport`, `DistanceMetric`, `ReadAfterWrite`, and `UnsupportedValue`. A second overload attaches a caller-supplied string metadata map (for example a scorer or policy version); the two-argument factory leaves that map null. Null knobs mean the value was not captured, not that the search used zero. `ToJson` and `ToJsonLines` write a fixed PascalCase projection: option and metadata keys are sorted ordinal, evidence-id order is preserved, and null scalars are JSON null. `ToFrame` is one row per log, in input order, with those same evidence and metadata objects in `evidence_ids` and `metadata`. It does not explode the maps. Rewards stay on the outcome store and are joined by evidence id.
- **Evaluation boundary:** propensities, logs, and the JSON or frame export are intended for **external/offline** evaluation and analysis. Nivara does not ship IPS, SNIPS, effective-sample-size (ESS), or any other off-policy estimator, and does not add a new vector-store connector contract. Consumers own logging-policy support, propensity validity, and any downstream estimator.

### MEAI client policy (#1917)

`GetDecisionAsync` still returns one MEAI answer per question. The selected value stays the evidence distribution. It is not the sampled action. A nearest-outcome answer of `none` stays `UnansweredDecisionAnswer` with `Reason=Refusal`, even when epsilon sampled an action. Default calls do not pass decision options and do not add an action entry.

Opt in on `VdmDecisionOptions`, or with the scalar additional-properties keys below. Typed properties win when set. There is no client-level epsilon or random source.

- `Epsilon` (`nivara.vdm.epsilon`, `double`). Null does not sample. A value must be finite and in `[0, 1]`, and it requires `Random` or `RandomSeed`. The client does not use `Random.Shared`.
- `Random` is in-process only. It is not read from additional properties. `RandomSeed` (`nivara.vdm.randomSeed`, `int`) builds `new Random(seed)` for that call. Setting both throws. A seed or `Random` without epsilon throws. The same seed is deterministic for a given runtime and call order; it is not a cross-runtime sequence contract. One source is shared across the questions in one request, in request order. A semantic head success does not consume it.
- `UnsupportedValue` (`nivara.vdm.unsupportedValue`, `double`) is the prior used for action selection. It does not change the evidence answer.
- `Filters` and `ExactMatch` are typed only. Filters follow the store limits: at most 32, non-empty keys, finite numbers. An empty filter dictionary is unset.
- `IncludeDecisionTrace` attaches action metadata even when no policy field is set. `Action` stays null unless epsilon was set.
- `Clone` copies the VDM knobs. It shares the `Random` instance and copies the filter dictionary. A base `DecisionOptions.Clone` would drop those knobs.

When the caller opts in and that question ran nearest-outcome, the answer also carries `VdmActionMetadata` at `nivara.vdm.action`. `Answer` is the evidence answer. `Action`, `ActionProbability`, and `Exploratory` describe the sample. The metadata also carries `K`, `MinSupport`, `DistanceMetric`, and `ReadAfterWrite` when it was built from a decision. `ToLog(stateId)` copies those knobs and `UnsupportedValue` onto an `OutcomeDecisionLog` and leaves caller metadata null; the caller supplies the state id and any scorer or policy map. A hand-built metadata record leaves the search knobs null. A `Random` object stored in additional properties does not count as a seed.

`DecideNearestOutcomeBatchAsync` applies one question to any number of state texts, including none, and returns `VdmBatchedNearestOutcome` in input order. An empty list returns an empty result and does not observe cancellation. It does not run a configured head. `VdmNearestOutcomeBatchItem` is the text overload: each item is one state text, one named question, and an optional `VdmDecisionOptions`. Identical ordinal state texts in that call share one embedding. `VdmNearestOutcomeVectorBatchItem` is the precomputed-vector overload and does not embed. Option sets come from the question. Null options use the client `NearestK`, `MinSupport`, and `Goal` and do not sample. Duplicate question ids are allowed; correlate by input order and `Answer.QuestionId`. There is no 32-question cap. A shared `Random` advances in item order. The same `RandomSeed` on two items builds two generators and does not continue one sequence. The client never uses `Random.Shared`. A client batch adds one internal terminal-search count per item after validation and before the store call. An empty list adds nothing. These batch overloads do not run a configured head. `GetDecisionAsync` remains the one-state, head-aware path. Log from `Decision` with `OutcomeDecisionLog.FromDecision`. Ranking stays `VdmRanking.RankCandidates`: filter refusals yourself, then pass per-row scores. Rank a batch longer than 512 in caller-owned slices. Rank weight is not a posterior.

### Concept mapping

| Venn concept | .NET / Nivara composition |
|---|---|
| Reader (frozen embedder) | MEAI `IEmbeddingGenerator<string,Embedding<float>>` (pluggable) |
| Profile/tag (compatibility) | embedding profile (model/revision/dim/representation) asserted at boundaries |
| Outcome store (app-owned) | MEVD `VectorStoreCollection<TKey,TRecord>` (vector + option + outcome + evidence + metadata) |
| `nearest_outcome` (no head) | MEVD vector search + NivaraFrame evidence reduction (mean/count/spread/mean distance/evidence IDs; null = no evidence) |
| Fitted family / small head | Nivara AutoDiff `Module<float>` over frozen embeddings (reader never trains) |
| Decision endpoint surface | SystemOne-shaped `POST /v1/systemone` endpoint returning typed decision answers (hand-rolled JSON in the sample) |
| In-process MEAI decision client | `VdmDecisionClient : IDecisionClient` (`Nivara.AI`) over `OutcomeStore` + optional `IVdmChoiceHead` (`VdmLinearChoiceHead`, `VdmCosineAbstentionChoiceHead`, `VdmNearestOutcomeChoiceHead`, or `VdmCompositeChoiceHead`; choice/binary/score, per-question option restriction, abstention as `UnansweredDecisionAnswer`, nearest-outcome `k`/`minSupport`/`goal` configurable per client and per call via `VdmDecisionOptions`; opt-in epsilon, filters, and `VdmActionMetadata` do not replace the MEAI selected value) |
| Geometry-only MEAI decision client | `SpaceOpsDecisionClient : IDecisionClient` (`Nivara.AI`) over caller-supplied labeled reference embeddings + `IEmbeddingGenerator`; no `OutcomeStore`/MEVD/head. Nearest-reference geometric scoring (`VectorDistance`), softmax-normalized per-candidate probabilities (geometric; not a posterior), in-band refusal for missing/ambiguous references, optional min-margin/cosine-membership gates via `SpaceOpsDecisionOptions` or AdditionalProperties keys. `SpaceOpsChoiceHead` can compose the same scoring into `VdmDecisionClient` as an `IVdmChoiceHead`. |

### NivaraVdm sample

[`samples/NivaraVdm`](../samples/NivaraVdm/README.md) (with reusable engine pieces in `Nivara.AI`: `OutcomeStore`, `VdmLinearChoiceHead`, `VdmDecisionClient`) is the end-to-end sample:

- **MEAI reader**: explicit `--embedder` selection (`minilm`, `embeddinggemma2`, or `hash`).
- **MEVD outcome store**: seeds past cases as `OutcomeRecord` vectors in a MEVD `VectorStoreCollection`.
- **`nearest_outcome`**: searches MEVD, then reduces per-option evidence with NivaraFrame/columns.
- **Trained head**: by default trains a `VdmLinearChoiceHead` (AutoDiff Linear + CrossEntropy + Adam, frozen reader) and returns choice probabilities/confidence/abstention. `--silk` uses `SilkVdmLinearChoiceHead` instead, and also scores a heuristic `SilkVdmCosineAbstentionChoiceHead`. The reader can already be Silk when the head is still CPU. Silk heads borrow a caller-owned runtime, fail if OpenCL is missing, and are a showcase rather than a speed claim. `Train(examples, epochs)` is one Adam step per example. `Train(examples, epochs, batchSize)` is an explicit mini-batch trajectory (no shuffle); it is not a faster replay of the per-example weights. The head supports inference-time temperature scaling and an optional confidence abstention threshold; `Calibrated` is true only after `CalibrateTemperature(..., apply: true)` fits and applies a temperature transform on supplied examples (prefer held-out examples), and does not by itself claim ECE/bootstrap/report-backed certification. `SelectAbstentionThreshold` deterministically selects an abstention threshold on held-out examples for a target answered-accuracy or coverage objective (returns a clear not-found result when unattainable; `apply` sets only the threshold and never marks calibrated). `EvaluateCalibration` reports plain held-out diagnostics (coverage, answered accuracy, ECE, Brier score, mean NLL, reliability bins) and does not claim ECE/report-backed certification or change `Calibrated` meaning.
- **In-process decision client**: `VdmDecisionClient` exposes the same VDM decision path as a MEAI `IDecisionClient` (choice/binary/score, per-question option restriction, refusal on insufficient evidence) and composes `VdmLinearChoiceHead`, `VdmCosineAbstentionChoiceHead`, `VdmNearestOutcomeChoiceHead`, `VdmCompositeChoiceHead`, or any custom `IVdmChoiceHead` through the shared head seam.
- **Decision endpoint**: serves a SystemOne-shaped `POST /v1/systemone` response.
- **Batch decisions, ranking, and outcome logs**: `--decision-log` runs `DecideNearestOutcomeBatchAsync` over three fixed state texts with epsilon `0.2` and `Random(14)`, prints `OutcomeDecisionLog` rows, and ranks a fixed tie with `VdmRanking.RankCandidates`, then exits before the trained head and the endpoint. `--embedder hash` is the deterministic path. Propensity numbers are not a cross-runtime contract, and rank weight is not a posterior.
- **Pluggable heads, endpoint head, and organization**: `--choice-heads` runs a zero-shot cosine head, a custom head, and a sample AutoDiff head through `VdmDecisionClient`, including fallback and refusal metadata. `--serve-head linear|cosine|keyword|learned` selects the head `POST /v1/systemone` uses; omitted stays the calibrated linear head, and the SystemOne body is unchanged. `--org` trains finance, engineering, security, and commercial heads on their own outcomes, then a fifth head reconciles their recommendations. Hash overlap is deterministic and not semantic. Details are in the sample README linked above.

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

This makes the "Responses API for decisions" shape concrete in .NET: MEAI `IDecisionClient` is the .NET abstraction; Laya is a trained typed head implementing it in-process; NivaraVdm is a composable VDM path (MEAI + MEVD + Nivara + AutoDiff) that can also be exposed behind a decision endpoint. The same MEAI embedder can move from CPU to Silk, and the same MEVD record shape can move from InMemory to a real vector store.

EmbeddingGemma-2-270m is a MEAI `IEmbeddingGenerator<string,Embedding<float>>` for NivaraVdm (`EmbeddingGemma2Embedder`, Silk by default) behind `Nivara.Silk.SilkEmbeddingGemma2Session` (#1696, closed). The Silk path is a hybrid OpenCL path (permanent documented contract, #1736/#1839): GEMM, RMSNorm, RoPE, bidirectional GQA, GELU-tanh, per-head RMSNorm, PLE slice/norm, multiply/scale, and masked mean-pool run on device. Embedding lookup + embed scale and final L2 normalization remain intentionally CPU-side (embedding table is ~512 MB f32 for the 262k-vocab model, so device residency is impractical on shared-memory iGPU targets; final norm is 768 downloaded floats with no device reduce-sumsq kernel). RoPE cos/sin tables are CPU-built once at init for `maxSeqLen` and uploaded/cached as device buffers (no CPU trig in the forward path). The CPU encoder remains the parity oracle, and the Silk session does not fall back to it. Real-checkpoint CPU↔Silk parity and perf are recorded for one device in `release/vCurrent/silk-parity-evidences/embeddinggemma2-inference.md` (#1703, closed; Intel Iris Xe, 4 SearchDocument sentences, cosine 1.000000); the artifact is staged in `vCurrent` and is promoted to a versioned `release/vX.Y.Z/` folder when the relevant release is cut (same metadata/commands). Automated gate story: synthetic CPU↔Silk parity (`SilkEmbeddingGemma2ParityTests`, GPU-gated), real-checkpoint CPU↔Silk parity (`SilkEmbeddingGemma2RealCheckpointParityTests`, GPU+local-checkpoint gated, ignores cleanly), CLI dispatch surface (`InferenceCliArgumentTests.EmbeddingGemma2_AcceptedModes_ReachDispatch`), and automated GPU-gated CLI end-to-end smoke (`SilkCliParitySmokeTests`, checkpoint-gated exit/signal only, not numeric CPU↔Silk parity; #1834). Manual CLI commands are documented in `samples/NivaraInference/README.md`. A local Torch cosine-matrix smoke exists (`samples/NivaraInference/Python/embeddinggemma2_benchmark.py`, AutoModel mean-pool + L2 post-process); it is not an HF raw-forward parity gate.

## See also

- [docs/SPACEOPS.md](SPACEOPS.md) — SpaceOps geometric primitives, frame-native overloads, and MEAI agent-tool registration.
- [docs/LAYA.md](LAYA.md) — the Laya decision head, its calibration, and the wheel-pinned comparison.
- [docs/research/MEAI-DECISION.md](research/MEAI-DECISION.md) — MEAI decision API notes (7795/7796/7999/7957) and Nivara mapping.
- [`samples/NivaraInference/README.md`](../samples/NivaraInference/README.md) — TypeSafe/Laya demo usage.
- [`samples/NivaraVdm/README.md`](../samples/NivaraVdm/README.md) — Venn-style VDM sample (MEAI + MEVD + AutoDiff).
- [docs/SILK-PARITY.md](SILK-PARITY.md) — Silk parity contract/status for inference and training paths.
