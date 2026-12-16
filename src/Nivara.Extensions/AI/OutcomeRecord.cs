using Microsoft.Extensions.VectorData;

namespace Nivara.AI;

/// <summary>
/// App-owned outcome record stored in a MEVD vector collection.
/// Venn equivalent: (vector, option, outcome, evidence id, metadata/tag).
/// </summary>
public sealed class OutcomeRecord
{
    /// <summary>Gets or sets the record key.</summary>
    [VectorStoreKey]
    public string Key { get; set; } = string.Empty;

    /// <summary>Gets or sets the option this outcome belongs to.</summary>
    [VectorStoreData(IsIndexed = true)]
    public string Option { get; set; } = string.Empty;

    /// <summary>Gets or sets the observed outcome value.</summary>
    [VectorStoreData]
    public double Outcome { get; set; }

    /// <summary>Gets or sets the evidence identifier.</summary>
    [VectorStoreData]
    public string EvidenceId { get; set; } = string.Empty;

    /// <summary>Gets or sets the source text.</summary>
    [VectorStoreData]
    public string Text { get; set; } = string.Empty;

    /// <summary>Gets or sets the embedding profile tag.</summary>
    [VectorStoreData(IsIndexed = true)]
    public string Profile { get; set; } = string.Empty;

    /// <summary>Gets or sets app-owned scalar metadata used for equality filters before k-NN selection.</summary>
    [VectorStoreData]
    public Dictionary<string, object?>? Metadata { get; set; }

    /// <summary>Gets or sets the embedding vector.</summary>
    [VectorStoreVector(dimensions: 384)]
    public ReadOnlyMemory<float> Vector { get; set; }
}

/// <summary>
/// Identifies the embedding profile used to produce vectors for an outcome store.
/// </summary>
public sealed record EmbeddingProfile(string Model, string Revision, int Dimensions, string Representation)
{
    /// <summary>Gets a stable profile tag.</summary>
    public string Tag => $"{Model}:{Revision}:{Representation}:{Dimensions}";
}

/// <summary>
/// Evidence item contributing to a nearest-outcome decision.
/// </summary>
public sealed record OutcomeEvidence(string EvidenceId, string Option, double Outcome, double Distance);

/// <summary>
/// Per-option evidence summary produced by nearest-outcome reduction.
/// </summary>
public sealed record OutcomeOptionSummary(
    string Option,
    double? MeanOutcome,
    int Count,
    double? Spread,
    double? MeanDistance,
    IReadOnlyList<string> EvidenceIds,
    bool Supported,
    IReadOnlyList<OutcomeEvidence> Evidence)
{
    /// <summary>
    /// Initializes a per-option summary (compatibility constructor).
    /// </summary>
    public OutcomeOptionSummary(
        string Option,
        double? MeanOutcome,
        int Count,
        double? Spread,
        double? MeanDistance,
        IReadOnlyList<string> EvidenceIds,
        bool Supported)
        : this(Option, MeanOutcome, Count, Spread, MeanDistance, EvidenceIds, Supported, Array.Empty<OutcomeEvidence>())
    {
    }
}

/// <summary>
/// Result of a nearest-outcome decision over MEVD evidence.
/// </summary>
public sealed record NearestOutcomeDecision(
    string Answer,
    IReadOnlyDictionary<string, OutcomeOptionSummary> Options,
    string Goal,
    int K,
    int MinSupport,
    string DistanceMetric = OutcomeStore.DefaultDistanceMetric,
    string ReadAfterWrite = OutcomeStore.DefaultReadAfterWrite,
    string? Action = null,
    double? ActionProbability = null,
    bool Exploratory = false,
    double? UnsupportedValue = null);

/// <summary>
/// Options controlling nearest-outcome search.
/// </summary>
public class OutcomeSearchOptions
{
    /// <summary>Gets or sets scalar-equality metadata filters applied before k-NN selection.</summary>
    public IReadOnlyDictionary<string, object?>? Filters { get; init; }

    /// <summary>Gets or sets whether an exact float16-fingerprint match is returned alone at distance 0.</summary>
    public bool ExactMatch { get; init; }
}

/// <summary>
/// Options controlling nearest-outcome decisions.
/// </summary>
public sealed class NearestOutcomeDecisionOptions : OutcomeSearchOptions
{
    /// <summary>Gets or sets the optional prior utility used for unsupported options during action selection.</summary>
    public double? UnsupportedValue { get; init; }

    /// <summary>Gets or sets epsilon for epsilon-greedy action selection. Null/0 disables exploration.</summary>
    public double? Epsilon { get; init; }

    /// <summary>Gets or sets the RNG used for epsilon-greedy action selection (for deterministic tests).</summary>
    public Random? Random { get; init; }
}

