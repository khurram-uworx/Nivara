using Microsoft.Extensions.AI;
using Microsoft.Extensions.VectorData;
using Nivara;

namespace Nivara.AI;

/// <summary>
/// MEVD-backed outcome store + Nivara reduction.
/// Vectors are loaded/searched via VectorStoreCollection (MEVD). Decisions are reduced with NivaraFrame.
/// </summary>
public sealed class OutcomeStore
{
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
    }

    /// <summary>Gets the embedding profile used by this store.</summary>
    public EmbeddingProfile Profile => profile;

    /// <summary>Ensures the underlying MEVD collection exists.</summary>
    public async Task EnsureReadyAsync(CancellationToken ct = default)
        => await collection.EnsureCollectionExistsAsync(ct);

    /// <summary>Upserts an outcome record using this store's profile tag.</summary>
    public async Task UpsertAsync(OutcomeRecord record, CancellationToken ct = default)
    {
        record.Profile = profile.Tag;
        await collection.UpsertAsync(record, ct);
    }

    /// <summary>Upserts outcome records using this store's profile tag.</summary>
    public async Task UpsertAsync(IEnumerable<OutcomeRecord> records, CancellationToken ct = default)
    {
        foreach (var record in records)
        {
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
        ArgumentNullException.ThrowIfNull(options);
        if (options.Count == 0) throw new ArgumentException("At least one option is required.", nameof(options));

        var embedding = await EmbedAsync(stateText, ct);
        return await DecideNearestOutcomeAsync(embedding, options, k, minSupport, goal, ct);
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
    {
        if (queryVector.Length != profile.Dimensions)
            throw new ArgumentException($"Query vector dimension {queryVector.Length} does not match profile dimension {profile.Dimensions}.");
        if (k <= 0) throw new ArgumentOutOfRangeException(nameof(k));
        if (minSupport < 0) throw new ArgumentOutOfRangeException(nameof(minSupport));

        // MEVD search: load nearest candidates, then reduce per option.
        // (Pre-filter by option is connector-dependent; filtering after MEVD search keeps this portable.)
        var candidates = new List<(OutcomeRecord Record, double Distance)>();
        await foreach (var result in collection.SearchAsync(queryVector, top: Math.Max(k * Math.Max(1, options.Count), k), cancellationToken: ct))
        {
            var record = result.Record;
            var distance = 1.0 - (result.Score ?? 0.0); // cosine similarity -> distance-ish (lower is closer)
            candidates.Add((record, distance));
        }

        var summaries = new Dictionary<string, OutcomeOptionSummary>(StringComparer.Ordinal);
        foreach (var option in options)
        {
            var optionHits = candidates
                .Where(c => string.Equals(c.Record.Option, option, StringComparison.Ordinal))
                .OrderBy(c => c.Distance)
                .Take(k)
                .ToList();

            summaries[option] = Summarize(option, optionHits, minSupport);
        }

        var answer = PickAnswer(summaries, goal, minSupport);
        return new NearestOutcomeDecision(answer, summaries, goal, k, minSupport);
    }

    static OutcomeOptionSummary Summarize(string option, List<(OutcomeRecord Record, double Distance)> hits, int minSupport)
    {
        if (hits.Count == 0)
        {
            return new OutcomeOptionSummary(option, MeanOutcome: null, Count: 0, Spread: null, MeanDistance: null,
                EvidenceIds: Array.Empty<string>(), Supported: false);
        }

        // NivaraFrame evidence reduction (null-correct, explicit).
        var outcomes = hits.Select(h => h.Record.Outcome).ToArray();
        var distances = hits.Select(h => h.Distance).ToArray();
        var frame = NivaraFrame.Create(
            ("outcome", NivaraColumn.Create(outcomes)),
            ("distance", NivaraColumn.Create(distances)));

        double? meanOutcome = outcomes.Length == 0 ? null : outcomes.Average();
        double? meanDistance = distances.Length == 0 ? null : distances.Average();
        double? spread = null;
        if (outcomes.Length > 1)
        {
            double avg = outcomes.Average();
            double variance = outcomes.Sum(v => (v - avg) * (v - avg)) / outcomes.Length; // population spread
            spread = Math.Sqrt(variance);
        }
        else if (outcomes.Length == 1)
        {
            spread = 0.0;
        }
        var evidence = hits.Select(h => h.Record.EvidenceId).Where(x => !string.IsNullOrEmpty(x)).ToArray();

        return new OutcomeOptionSummary(
            option,
            MeanOutcome: meanOutcome,
            Count: hits.Count,
            Spread: spread,
            MeanDistance: meanDistance,
            EvidenceIds: evidence,
            Supported: hits.Count >= minSupport);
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

    /// <summary>Embeds text using the configured MEAI embedding generator.</summary>
    public async Task<ReadOnlyMemory<float>> EmbedAsync(string text, CancellationToken ct = default)
    {
        var generated = await embedder.GenerateAsync([text], cancellationToken: ct);
        var embedding = generated.FirstOrDefault();
        if (embedding is null)
            throw new InvalidOperationException("Embedding generator returned no embedding.");
        return embedding.Vector;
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
