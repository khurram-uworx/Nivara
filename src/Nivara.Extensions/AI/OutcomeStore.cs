using Microsoft.Extensions.AI;
using Microsoft.Extensions.VectorData;
using Nivara;
using System.Numerics.Tensors;

namespace Nivara.AI;

/// <summary>
/// MEVD-backed outcome store + Nivara reduction.
/// Vectors are loaded/searched via VectorStoreCollection (MEVD). Decisions are reduced with NivaraFrame.
/// </summary>
public sealed class OutcomeStore
{
    /// <summary>Default explicit distance metric reported by this store.</summary>
    public const string DefaultDistanceMetric = "squared_l2";

    /// <summary>Default read-after-write consistency reported by this store.</summary>
    public const string DefaultReadAfterWrite = "immediate in-process";

    readonly VectorStoreCollection<string, OutcomeRecord> collection;
    readonly IEmbeddingGenerator<string, Embedding<float>> embedder;
    readonly EmbeddingProfile profile;

    /// <summary>
    /// Initializes a new outcome store.
    /// </summary>
    public OutcomeStore(
        VectorStoreCollection<string, OutcomeRecord> collection,
        IEmbeddingGenerator<string, Embedding<float>> embedder,
        EmbeddingProfile profile)
    {
        this.collection = collection ?? throw new ArgumentNullException(nameof(collection));
        this.embedder = embedder ?? throw new ArgumentNullException(nameof(embedder));
        this.profile = profile ?? throw new ArgumentNullException(nameof(profile));
        ValidateProfile(profile);
    }

    /// <summary>Gets the embedding profile used by this store.</summary>
    public EmbeddingProfile Profile => profile;

    /// <summary>Gets the explicit distance metric reported by search/decision results.</summary>
    public string DistanceMetric => DefaultDistanceMetric;

    /// <summary>Gets the read-after-write consistency statement for this store.</summary>
    public string ReadAfterWrite => DefaultReadAfterWrite;

    /// <summary>Ensures the underlying MEVD collection exists.</summary>
    public async Task EnsureReadyAsync(CancellationToken ct = default)
        => await collection.EnsureCollectionExistsAsync(ct);

    /// <summary>Upserts an outcome record using this store's profile tag.</summary>
    public async Task UpsertAsync(OutcomeRecord record, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(record);
        ValidateRecord(record);
        record.Profile = profile.Tag;
        await collection.UpsertAsync(record, ct);
    }

    /// <summary>Upserts outcome records using this store's profile tag.</summary>
    public async Task UpsertAsync(IEnumerable<OutcomeRecord> records, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(records);
        foreach (var record in records)
        {
            ArgumentNullException.ThrowIfNull(record);
            ValidateRecord(record);
            record.Profile = profile.Tag;
            await collection.UpsertAsync(record, ct);
        }
    }

    /// <summary>
    /// Embeds state text and decides by nearest-outcome evidence.
    /// </summary>
    public async Task<NearestOutcomeDecision> DecideNearestOutcomeAsync(
        string stateText,
        IReadOnlyList<string> options,
        int k = 5,
        int minSupport = 1,
        string goal = "maximize",
        CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(stateText);
        ValidateOptions(options);
        ValidateGoal(goal);
        ValidateDecisionBounds(k, minSupport);
        var embedding = await EmbedAsync(stateText, ct);
        return await DecideNearestOutcomeAsync(embedding, options, k, minSupport, goal, ct);
    }

    /// <summary>
    /// Embeds state text and decides by nearest-outcome evidence with explicit decision options.
    /// </summary>
    public async Task<NearestOutcomeDecision> DecideNearestOutcomeAsync(
        string stateText,
        IReadOnlyList<string> options,
        int k,
        int minSupport,
        string goal,
        NearestOutcomeDecisionOptions? decisionOptions,
        CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(stateText);
        ValidateOptions(options);
        ValidateGoal(goal);
        ValidateDecisionBounds(k, minSupport);
        ValidateDecisionOptions(decisionOptions);
        var embedding = await EmbedAsync(stateText, ct);
        return await DecideNearestOutcomeAsync(embedding, options, k, minSupport, goal, decisionOptions, ct);
    }

    /// <summary>
    /// Decides by nearest-outcome evidence for multiple precomputed query vectors in input order.
    /// An empty list returns an empty result after the other argument checks. It does not search and does not
    /// observe cancellation. A null list throws. There is no item cap. Invalid options, goal, bounds, decision
    /// options, or vectors still fail before any decision, including when the token is already canceled.
    /// </summary>
    public async Task<IReadOnlyList<NearestOutcomeDecision>> DecideNearestOutcomeBatchAsync(
        IReadOnlyList<ReadOnlyMemory<float>> queryVectors,
        IReadOnlyList<string> options,
        int k = 5,
        int minSupport = 1,
        string goal = "maximize",
        NearestOutcomeDecisionOptions? decisionOptions = null,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(queryVectors);
        ValidateOptions(options);
        ValidateGoal(goal);
        ValidateDecisionBounds(k, minSupport);
        ValidateDecisionOptions(decisionOptions);
        for (int i = 0; i < queryVectors.Count; i++)
            ValidateQueryVector(queryVectors[i]);

        var decisions = new List<NearestOutcomeDecision>(queryVectors.Count);
        for (int i = 0; i < queryVectors.Count; i++)
        {
            ct.ThrowIfCancellationRequested();
            decisions.Add(await DecideNearestOutcomeAsync(queryVectors[i], options, k, minSupport, goal, decisionOptions, ct));
        }
        return decisions;
    }

    /// <summary>
    /// Embeds multiple state texts and decides by nearest-outcome evidence in input order.
    /// An empty list returns an empty result after the other argument checks. It does not embed and does not
    /// observe cancellation. A null list throws. There is no item cap. Invalid options, goal, bounds, decision
    /// options, or state texts still fail before any embedding, including when the token is already canceled.
    /// Identical state texts in one call share one embedding. The comparison is ordinal and not trimmed.
    /// A repeated text still runs its own decision, so a shared <see cref="Random"/> still advances.
    /// </summary>
    public async Task<IReadOnlyList<NearestOutcomeDecision>> DecideNearestOutcomeBatchAsync(
        IReadOnlyList<string> stateTexts,
        IReadOnlyList<string> options,
        int k = 5,
        int minSupport = 1,
        string goal = "maximize",
        NearestOutcomeDecisionOptions? decisionOptions = null,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(stateTexts);
        for (int i = 0; i < stateTexts.Count; i++)
            ArgumentException.ThrowIfNullOrWhiteSpace(stateTexts[i]);
        ValidateOptions(options);
        ValidateGoal(goal);
        ValidateDecisionBounds(k, minSupport);
        ValidateDecisionOptions(decisionOptions);

        var decisions = new List<NearestOutcomeDecision>(stateTexts.Count);
        var embeddings = new Dictionary<string, ReadOnlyMemory<float>>(StringComparer.Ordinal);
        for (int i = 0; i < stateTexts.Count; i++)
        {
            ct.ThrowIfCancellationRequested();
            var embedding = await EmbedCachedAsync(stateTexts[i], embeddings, ct);
            decisions.Add(await DecideNearestOutcomeAsync(embedding, options, k, minSupport, goal, decisionOptions, ct));
        }
        return decisions;
    }

    /// <summary>
    /// Decides each precomputed query in input order.
    /// An empty list returns an empty result and does not observe cancellation. A null list or a null item throws.
    /// There is no item cap. Each item carries its own option list, bounds, goal, and policy.
    /// A shared <see cref="NearestOutcomeDecisionOptions.Random"/> advances in input order, and only on items whose
    /// epsilon reaches action selection. Two separately constructed <see cref="Random"/> instances do not continue
    /// one sequence. Invalid items fail before any decision.
    /// </summary>
    public async Task<IReadOnlyList<NearestOutcomeDecision>> DecideNearestOutcomeBatchAsync(
        IReadOnlyList<NearestOutcomeVectorBatchItem> items,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(items);
        for (int i = 0; i < items.Count; i++)
            ValidateVectorBatchItem(items[i]);

        var decisions = new List<NearestOutcomeDecision>(items.Count);
        for (int i = 0; i < items.Count; i++)
        {
            ct.ThrowIfCancellationRequested();
            var item = items[i];
            decisions.Add(await DecideNearestOutcomeAsync(item.QueryVector, item.Options, item.K, item.MinSupport, item.Goal, item.DecisionOptions, ct));
        }

        return decisions;
    }

    /// <summary>
    /// Embeds each state text and decides in input order.
    /// An empty list returns an empty result and does not observe cancellation. A null list or a null item throws.
    /// There is no item cap. Each item carries its own option list, bounds, goal, and policy.
    /// Identical state texts in one call share one embedding. The comparison is ordinal and not trimmed.
    /// A repeated text still runs its own decision. A shared <see cref="NearestOutcomeDecisionOptions.Random"/>
    /// advances in input order, and only on items whose epsilon reaches action selection. Invalid items fail before
    /// any embedding.
    /// </summary>
    public async Task<IReadOnlyList<NearestOutcomeDecision>> DecideNearestOutcomeBatchAsync(
        IReadOnlyList<NearestOutcomeTextBatchItem> items,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(items);
        for (int i = 0; i < items.Count; i++)
            ValidateTextBatchItem(items[i]);

        var decisions = new List<NearestOutcomeDecision>(items.Count);
        var embeddings = new Dictionary<string, ReadOnlyMemory<float>>(StringComparer.Ordinal);
        for (int i = 0; i < items.Count; i++)
        {
            ct.ThrowIfCancellationRequested();
            var item = items[i];
            var embedding = await EmbedCachedAsync(item.StateText, embeddings, ct);
            decisions.Add(await DecideNearestOutcomeAsync(embedding, item.Options, item.K, item.MinSupport, item.Goal, item.DecisionOptions, ct));
        }

        return decisions;
    }

    /// <summary>
    /// Decides by nearest-outcome evidence for a precomputed query vector.
    /// </summary>
    public async Task<NearestOutcomeDecision> DecideNearestOutcomeAsync(
        ReadOnlyMemory<float> queryVector,
        IReadOnlyList<string> options,
        int k = 5,
        int minSupport = 1,
        string goal = "maximize",
        CancellationToken ct = default)
        => await DecideNearestOutcomeAsync(queryVector, options, k, minSupport, goal, decisionOptions: null, ct);

    /// <summary>
    /// Decides by nearest-outcome evidence for a precomputed query vector.
    /// </summary>
    public async Task<NearestOutcomeDecision> DecideNearestOutcomeAsync(
        ReadOnlyMemory<float> queryVector,
        IReadOnlyList<string> optionsList,
        int k,
        int minSupport,
        string goal,
        NearestOutcomeDecisionOptions? decisionOptions,
        CancellationToken ct = default)
    {
        ValidateOptions(optionsList);
        ValidateGoal(goal);
        ValidateDecisionBounds(k, minSupport);
        ValidateQueryVector(queryVector);

        ValidateDecisionOptions(decisionOptions);
        var searchOptions = decisionOptions is null ? null : new OutcomeSearchOptions { Filters = decisionOptions.Filters, ExactMatch = decisionOptions.ExactMatch };
        var unsupportedValue = decisionOptions?.UnsupportedValue;

        var summaries = new Dictionary<string, OutcomeOptionSummary>(StringComparer.Ordinal);
        foreach (var option in optionsList)
        {
            var evidence = await SearchOptionAsync(queryVector, option, k, searchOptions, ct);
            summaries[option] = Summarize(option, evidence, minSupport);
        }

        var answer = PickAnswer(summaries, goal, minSupport);
        var (action, actionProbability, exploratory) = PickAction(summaries, optionsList, goal, decisionOptions?.UnsupportedValue, decisionOptions?.Epsilon, decisionOptions?.Random);
        return new NearestOutcomeDecision(
            answer,
            summaries,
            NormalizeGoal(goal),
            k,
            minSupport,
            DistanceMetric,
            ReadAfterWrite,
            Action: action,
            ActionProbability: actionProbability,
            Exploratory: exploratory,
            UnsupportedValue: decisionOptions?.UnsupportedValue);
    }

    /// <summary>
    /// Searches nearest outcome evidence for a single option.
    /// </summary>
    public async Task<IReadOnlyList<OutcomeEvidence>> SearchAsync(
        ReadOnlyMemory<float> queryVector,
        string option,
        int k,
        OutcomeSearchOptions? options = null,
        CancellationToken ct = default)
    {
        ValidateOptionName(option, nameof(option));
        ValidateOptions([option]);
        ValidateK(k);
        ValidateQueryVector(queryVector);
        return await SearchOptionAsync(queryVector, option, k, options, ct);
    }

    async Task<IReadOnlyList<OutcomeEvidence>> SearchOptionAsync(
        ReadOnlyMemory<float> queryVector,
        string option,
        int k,
        OutcomeSearchOptions? options,
        CancellationToken ct)
    {
        if (k == 0)
            return Array.Empty<OutcomeEvidence>();

        ValidateFilters(options?.Filters);

        if (options?.ExactMatch == true)
        {
            var exact = await FindExactMatchAsync(queryVector, option, options.Filters, ct);
            if (exact is not null)
                return [exact];
        }

        // Filters must be applied before k-NN selection. When metadata filters are present,
        // evaluate candidates from the option partition and rank by explicit distance.
        // When no metadata filters are present, use MEVD per-option pre-filtered vector search.
        if (options?.Filters is { Count: > 0 })
            return await SearchFilteredByDistanceAsync(queryVector, option, k, options.Filters, ct);

        var evidence = new List<(OutcomeEvidence Evidence, int Ordinal)>();
        var searchOptions = new VectorSearchOptions<OutcomeRecord>
        {
            Filter = r => r.Option == option,
        };

        int ordinal = 0;
        await foreach (var result in collection.SearchAsync(queryVector, top: k, searchOptions, ct))
        {
            ct.ThrowIfCancellationRequested();
            var record = result.Record;
            if (record is null)
                continue;

            var distance = SquaredL2(queryVector.Span, record.Vector.Span);
            evidence.Add((new OutcomeEvidence(record.EvidenceId ?? string.Empty, option, record.Outcome, distance), ordinal++));
        }

        return evidence
            .OrderBy(x => x.Evidence.Distance)
            .ThenBy(x => x.Evidence.EvidenceId, StringComparer.Ordinal)
            .ThenBy(x => x.Ordinal)
            .Take(k)
            .Select(x => x.Evidence)
            .ToArray();
    }

    async Task<IReadOnlyList<OutcomeEvidence>> SearchFilteredByDistanceAsync(
        ReadOnlyMemory<float> queryVector,
        string option,
        int k,
        IReadOnlyDictionary<string, object?> filters,
        CancellationToken ct)
    {
        var evidence = new List<(OutcomeEvidence Evidence, int Ordinal)>();
        int ordinal = 0;
        await foreach (var record in collection.GetAsync(r => r.Option == option, top: int.MaxValue, cancellationToken: ct))
        {
            ct.ThrowIfCancellationRequested();
            if (!MatchesFilters(record, filters))
                continue;
            if (record.Vector.Length != profile.Dimensions || !IsFinite(record.Vector.Span))
                continue;

            var distance = SquaredL2(queryVector.Span, record.Vector.Span);
            evidence.Add((new OutcomeEvidence(record.EvidenceId ?? string.Empty, option, record.Outcome, distance), ordinal++));
        }

        return evidence
            .OrderBy(x => x.Evidence.Distance)
            .ThenBy(x => x.Evidence.EvidenceId, StringComparer.Ordinal)
            .ThenBy(x => x.Ordinal)
            .Take(k)
            .Select(x => x.Evidence)
            .ToArray();
    }

    async Task<OutcomeEvidence?> FindExactMatchAsync(
        ReadOnlyMemory<float> queryVector,
        string option,
        IReadOnlyDictionary<string, object?>? filters,
        CancellationToken ct)
    {
        var queryFingerprint = Fingerprint(queryVector.Span);
        await foreach (var record in collection.GetAsync(r => r.Option == option, top: int.MaxValue, cancellationToken: ct))
        {
            ct.ThrowIfCancellationRequested();
            if (!MatchesFilters(record, filters))
                continue;
            if (!IsFinite(record.Vector.Span) || record.Vector.Length != profile.Dimensions)
                continue;
            if (string.Equals(Fingerprint(record.Vector.Span), queryFingerprint, StringComparison.Ordinal))
                return new OutcomeEvidence(record.EvidenceId ?? string.Empty, option, record.Outcome, 0.0);
        }

        return null;
    }

    static OutcomeOptionSummary Summarize(string option, IReadOnlyList<OutcomeEvidence> evidence, int minSupport)
    {
        if (evidence.Count == 0)
        {
            return new OutcomeOptionSummary(option, MeanOutcome: null, Count: 0, Spread: null, MeanDistance: null,
                EvidenceIds: Array.Empty<string>(), Supported: false, Evidence: Array.Empty<OutcomeEvidence>());
        }

        double sumOutcome = 0d;
        double sumDistance = 0d;
        for (int i = 0; i < evidence.Count; i++)
        {
            sumOutcome += evidence[i].Outcome;
            sumDistance += evidence[i].Distance;
        }

        double meanOutcome = sumOutcome / evidence.Count;
        double meanDistance = sumDistance / evidence.Count;

        double variance = 0d;
        for (int i = 0; i < evidence.Count; i++)
        {
            double delta = evidence[i].Outcome - meanOutcome;
            variance += delta * delta;
        }
        // Population spread (existing Nivara contract); pinned by tests.
        double spread = Math.Sqrt(variance / evidence.Count);
        var evidenceIds = evidence.Select(e => e.EvidenceId).Where(x => !string.IsNullOrEmpty(x)).ToArray();

        return new OutcomeOptionSummary(
            option,
            MeanOutcome: meanOutcome,
            Count: evidence.Count,
            Spread: spread,
            MeanDistance: meanDistance,
            EvidenceIds: evidenceIds,
            Supported: evidence.Count >= minSupport,
            Evidence: evidence.ToArray());
    }

    static string PickAnswer(IReadOnlyDictionary<string, OutcomeOptionSummary> summaries, string goal, int minSupport)
    {
        var supported = summaries.Values.Where(s => s.Supported && s.Count >= minSupport && s.MeanOutcome.HasValue).ToList();
        if (supported.Count == 0)
            return "none";

        bool maximize = !string.Equals(goal, "minimize", StringComparison.OrdinalIgnoreCase);
        OutcomeOptionSummary best = supported[0];
        foreach (var s in supported.Skip(1))
        {
            if (maximize)
            {
                if (s.MeanOutcome!.Value > best.MeanOutcome!.Value) best = s;
            }
            else
            {
                if (s.MeanOutcome!.Value < best.MeanOutcome!.Value) best = s;
            }
        }
        return best.Option;
    }

    static (string? Action, double? ActionProbability, bool Exploratory) PickAction(
        IReadOnlyDictionary<string, OutcomeOptionSummary> summaries,
        IReadOnlyList<string> orderedOptions,
        string goal,
        double? unsupportedValue,
        double? epsilon,
        Random? random)
    {
        if (epsilon is null)
            return (null, null, false);

        double eps = epsilon.Value;
        if (!double.IsFinite(eps) || eps < 0d || eps > 1d)
            throw new ArgumentOutOfRangeException(nameof(epsilon), eps, "Epsilon must be finite and within [0, 1].");

        var candidates = new List<(string Option, double Utility)>(orderedOptions.Count);
        for (int i = 0; i < orderedOptions.Count; i++)
        {
            var option = orderedOptions[i];
            if (!summaries.TryGetValue(option, out var summary))
                continue;
            if (summary.Supported && summary.MeanOutcome.HasValue)
                candidates.Add((option, summary.MeanOutcome.Value));
            else if (unsupportedValue.HasValue)
                candidates.Add((option, unsupportedValue.Value));
        }

        if (candidates.Count == 0)
            return ("none", null, false);

        bool maximize = !string.Equals(goal, "minimize", StringComparison.OrdinalIgnoreCase);
        double bestUtility = candidates[0].Utility;
        foreach (var c in candidates)
        {
            if (maximize ? c.Utility > bestUtility : c.Utility < bestUtility)
                bestUtility = c.Utility;
        }

        var greedy = candidates.Where(c => c.Utility == bestUtility).Select(c => c.Option).ToArray();
        var greedySet = new HashSet<string>(greedy, StringComparer.Ordinal);
        var rng = random ?? Random.Shared;

        bool explore = rng.NextDouble() < eps;
        string action = explore
            ? orderedOptions[rng.Next(orderedOptions.Count)]
            : greedy[rng.Next(greedy.Length)];

        double probability = eps / orderedOptions.Count;
        if (greedySet.Contains(action))
            probability += (1d - eps) / greedy.Length;

        bool exploratory = explore || !(summaries.TryGetValue(action, out var chosen) && chosen.Supported);
        return (action, probability, exploratory);
    }

    static void ValidateProfile(EmbeddingProfile profile)
    {
        if (profile.Dimensions <= 0)
            throw new ArgumentOutOfRangeException(nameof(profile), profile.Dimensions, "Embedding profile dimensions must be positive.");
        if (string.IsNullOrWhiteSpace(profile.Model) || string.IsNullOrWhiteSpace(profile.Revision) || string.IsNullOrWhiteSpace(profile.Representation))
            throw new ArgumentException("Embedding profile model/revision/representation must be non-empty.", nameof(profile));
    }

    void ValidateRecord(OutcomeRecord record)
    {
        if (string.IsNullOrWhiteSpace(record.Key))
            throw new ArgumentException("Outcome record key must not be empty.", nameof(record));
        ValidateOptionName(record.Option, nameof(record));
        if (string.IsNullOrWhiteSpace(record.EvidenceId))
            throw new ArgumentException("Outcome record evidence id must not be empty.", nameof(record));
        if (!double.IsFinite(record.Outcome))
            throw new ArgumentOutOfRangeException(nameof(record), record.Outcome, "Outcome must be finite.");

        ValidateVector(record.Vector.Span, nameof(record));
        ValidateFilters(record.Metadata);
    }

    void ValidateQueryVector(ReadOnlyMemory<float> queryVector)
        => ValidateVector(queryVector.Span, nameof(queryVector));

    void ValidateVector(ReadOnlySpan<float> vector, string paramName)
    {
        if (vector.Length != profile.Dimensions)
            throw new ArgumentException($"Vector dimension {vector.Length} does not match profile dimension {profile.Dimensions}.", paramName);
        if (!IsFinite(vector))
            throw new ArgumentException("Vector values must be finite.", paramName);
        if (!IsZeroVectorAllowed() && IsZeroVector(vector))
            throw new ArgumentException("Vector must be nonzero unless the embedding profile representation is 'features'.", paramName);
    }

    bool IsZeroVectorAllowed()
        => string.Equals(profile.Representation, "features", StringComparison.OrdinalIgnoreCase);

    // IsFiniteAll / IsZeroAll return false for an empty span. Keep the previous vacuous-true result.
    internal static bool IsFinite(ReadOnlySpan<float> values)
        => values.Length == 0 || TensorPrimitives.IsFiniteAll(values);

    internal static bool IsZeroVector(ReadOnlySpan<float> values)
        => values.Length == 0 || TensorPrimitives.IsZeroAll(values);

    static void ValidateOptions(IReadOnlyList<string> options)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (options.Count == 0)
            throw new ArgumentException("At least one option is required.", nameof(options));

        var seen = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < options.Count; i++)
        {
            ValidateOptionName(options[i], nameof(options));
            if (!seen.Add(options[i]))
                throw new ArgumentException($"Duplicate option '{options[i]}' is not allowed.", nameof(options));
        }
    }

    static void ValidateOptionName(string? option, string paramName)
    {
        if (string.IsNullOrWhiteSpace(option))
            throw new ArgumentException("Option must not be empty.", paramName);
        if (string.Equals(option, "none", StringComparison.Ordinal))
            throw new ArgumentException("Option value 'none' is reserved.", paramName);
    }

    static void ValidateK(int k)
    {
        if (k < 0)
            throw new ArgumentOutOfRangeException(nameof(k), k, "k must be non-negative.");
    }

    void ValidateVectorBatchItem(NearestOutcomeVectorBatchItem? item)
    {
        ArgumentNullException.ThrowIfNull(item);
        ValidateOptions(item.Options);
        ValidateGoal(item.Goal);
        ValidateDecisionBounds(item.K, item.MinSupport);
        ValidateDecisionOptions(item.DecisionOptions);
        ValidateQueryVector(item.QueryVector);
    }

    void ValidateTextBatchItem(NearestOutcomeTextBatchItem? item)
    {
        ArgumentNullException.ThrowIfNull(item);
        ArgumentException.ThrowIfNullOrWhiteSpace(item.StateText);
        ValidateOptions(item.Options);
        ValidateGoal(item.Goal);
        ValidateDecisionBounds(item.K, item.MinSupport);
        ValidateDecisionOptions(item.DecisionOptions);
    }

    static void ValidateDecisionOptions(NearestOutcomeDecisionOptions? decisionOptions)
    {
        if (decisionOptions is null)
            return;

        var unsupportedValue = decisionOptions.UnsupportedValue;
        if (unsupportedValue.HasValue && !double.IsFinite(unsupportedValue.Value))
            throw new ArgumentOutOfRangeException(nameof(decisionOptions), unsupportedValue.Value, "UnsupportedValue must be finite.");

        if (decisionOptions.Epsilon is { } epsilon && (!double.IsFinite(epsilon) || epsilon < 0d || epsilon > 1d))
            throw new ArgumentOutOfRangeException(nameof(decisionOptions), epsilon, "Epsilon must be finite and within [0, 1].");

        ValidateFilters(decisionOptions.Filters);
    }

    static void ValidateDecisionBounds(int k, int minSupport)
    {
        ValidateK(k);
        if (minSupport < 1)
            throw new ArgumentOutOfRangeException(nameof(minSupport), minSupport, "minSupport must be >= 1.");
        if (minSupport > k)
            throw new ArgumentOutOfRangeException(nameof(minSupport), minSupport, "minSupport must be <= k.");
    }

    static void ValidateGoal(string goal)
    {
        if (!string.Equals(goal, "maximize", StringComparison.OrdinalIgnoreCase)
            && !string.Equals(goal, "minimize", StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("Goal must be 'maximize' or 'minimize'.", nameof(goal));
    }

    static string NormalizeGoal(string goal)
        => string.Equals(goal, "minimize", StringComparison.OrdinalIgnoreCase) ? "minimize" : "maximize";

    static void ValidateFilters(IReadOnlyDictionary<string, object?>? filters)
    {
        if (filters is null)
            return;
        if (filters.Count > 32)
            throw new ArgumentException("At most 32 metadata filters are supported.", nameof(filters));
        foreach (var kvp in filters)
        {
            if (string.IsNullOrWhiteSpace(kvp.Key))
                throw new ArgumentException("Metadata filter keys must not be empty.", nameof(filters));
            if (kvp.Value is double d && !double.IsFinite(d))
                throw new ArgumentException($"Metadata filter '{kvp.Key}' must be finite.", nameof(filters));
            if (kvp.Value is float f && !float.IsFinite(f))
                throw new ArgumentException($"Metadata filter '{kvp.Key}' must be finite.", nameof(filters));
        }
    }

    static bool MatchesFilters(OutcomeRecord record, IReadOnlyDictionary<string, object?>? filters)
    {
        if (filters is null || filters.Count == 0)
            return true;
        if (record.Metadata is null)
            return false;

        foreach (var kvp in filters)
        {
            if (!record.Metadata.TryGetValue(kvp.Key, out var actual))
                return false;
            if (!ScalarEquals(actual, kvp.Value))
                return false;
        }

        return true;
    }

    static bool ScalarEquals(object? actual, object? expected)
    {
        if (actual is null || expected is null)
            return Equals(actual, expected);

        if (actual is string || expected is string)
            return string.Equals(actual as string, expected as string, StringComparison.Ordinal);

        if (actual is bool || expected is bool)
            return actual is bool ab && expected is bool eb && ab == eb;

        if (IsNumeric(actual) && IsNumeric(expected))
            return Convert.ToDouble(actual) == Convert.ToDouble(expected);

        return Equals(actual, expected);
    }

    static bool IsNumeric(object value)
        => value is sbyte or byte or short or ushort or int or uint or long or ulong or float or double or decimal;

    static double SquaredL2(ReadOnlySpan<float> query, ReadOnlySpan<float> record)
    {
        int len = Math.Min(query.Length, record.Length);
        double sum = 0d;
        for (int i = 0; i < len; i++)
        {
            double delta = (double)query[i] - record[i];
            sum += delta * delta;
        }
        // Include tail dimensions when lengths differ (should not happen after validation).
        for (int i = len; i < query.Length; i++)
            sum += (double)query[i] * query[i];
        for (int i = len; i < record.Length; i++)
            sum += (double)record[i] * record[i];
        return Math.Max(0d, sum);
    }

    static string Fingerprint(ReadOnlySpan<float> vector)
    {
        // SHA-256 over float16 bit pattern (reference VDM exact-match key).
        var bytes = new byte[vector.Length * sizeof(ushort)];
        for (int i = 0; i < vector.Length; i++)
        {
            ushort bits = BitConverter.HalfToUInt16Bits((Half)vector[i]);
            bytes[i * 2] = (byte)(bits & 0xFF);
            bytes[i * 2 + 1] = (byte)(bits >> 8);
        }
        var hash = System.Security.Cryptography.SHA256.HashData(bytes);
        return Convert.ToHexString(hash);
    }

    async Task<ReadOnlyMemory<float>> EmbedCachedAsync(
        string stateText,
        Dictionary<string, ReadOnlyMemory<float>> cache,
        CancellationToken ct)
    {
        if (cache.TryGetValue(stateText, out var cached))
            return cached;

        var embedding = await EmbedAsync(stateText, ct);
        cache[stateText] = embedding;
        return embedding;
    }

    /// <summary>Embeds text using the configured MEAI embedding generator.</summary>
    public async Task<ReadOnlyMemory<float>> EmbedAsync(string text, CancellationToken ct = default)
    {
        var generated = await embedder.GenerateAsync([text], cancellationToken: ct);
        var embedding = generated.FirstOrDefault();
        if (embedding is null)
            throw new InvalidOperationException("Embedding generator returned no embedding.");
        return embedding.Vector;
    }

    internal async Task<IReadOnlyList<ReadOnlyMemory<float>>> EmbedManyAsync(IReadOnlyList<string> texts, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(texts);
        if (texts.Count == 0)
            return [];

        var generated = await embedder.GenerateAsync(texts, cancellationToken: ct).ConfigureAwait(false);
        if (generated.Count != texts.Count)
            throw new InvalidOperationException("Embedding generator returned a different number of embeddings than texts.");

        var vectors = new ReadOnlyMemory<float>[texts.Count];
        for (int i = 0; i < texts.Count; i++)
            vectors[i] = generated[i].Vector;
        return vectors;
    }

    /// <summary>Exports outcome records as a NivaraFrame.</summary>
    public async Task<NivaraFrame> ExportAsFrameAsync(IEnumerable<OutcomeRecord> records)
    {
        var list = records.ToList();
        // Embedding column + metadata columns (Nivara embedding convention).
        var vectors = list.Select(r => r.Vector.ToArray()).ToArray();
        return await Task.FromResult(NivaraFrame.Create(
            ("evidence_id", NivaraColumn.Create(list.Select(r => r.EvidenceId).ToArray())),
            ("option", NivaraColumn.Create(list.Select(r => r.Option).ToArray())),
            ("outcome", NivaraColumn.Create(list.Select(r => r.Outcome).ToArray())),
            ("text", NivaraColumn.Create(list.Select(r => r.Text).ToArray())),
            ("embedding", NivaraColumn.Create(vectors))));
    }
}
