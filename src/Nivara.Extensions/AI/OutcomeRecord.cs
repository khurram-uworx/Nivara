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
/// Log-shaped view of a nearest-outcome decision for recording the sampled action,
/// propensity (action probability), and option evidence ids. The propensity is intended
/// for external/offline evaluators; Nivara does not provide an off-policy estimator.
/// </summary>
/// <param name="StateId">Caller-supplied identifier for the state or query being logged.</param>
/// <param name="Answer">The nearest-outcome answer (best supported option, or <c>none</c>).</param>
/// <param name="Action">The sampled action when epsilon-greedy decision options requested one; otherwise <c>null</c>.</param>
/// <param name="ActionProbability">Propensity of the sampled action; <c>null</c> when no action was sampled.</param>
/// <param name="Exploratory">Whether the action was exploratory or unsupported.</param>
/// <param name="Goal">The normalized optimization goal (<c>maximize</c> or <c>minimize</c>).</param>
/// <param name="EvidenceIdsByOption">Per-option evidence ids that supported the decision.</param>
public sealed record OutcomeDecisionLog(
    string StateId,
    string Answer,
    string? Action,
    double? ActionProbability,
    bool Exploratory,
    string Goal,
    IReadOnlyDictionary<string, IReadOnlyList<string>> EvidenceIdsByOption)
{
    /// <summary>
    /// Creates a decision-log entry from a nearest-outcome decision.
    /// </summary>
    /// <param name="stateId">Caller-supplied non-empty identifier for the state or query.</param>
    /// <param name="decision">The decision to log.</param>
    public static OutcomeDecisionLog FromDecision(string stateId, NearestOutcomeDecision decision)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(stateId);
        ArgumentNullException.ThrowIfNull(decision);

        var evidenceIdsByOption = new Dictionary<string, IReadOnlyList<string>>(StringComparer.Ordinal);
        foreach (var (option, summary) in decision.Options)
        {
            evidenceIdsByOption[option] = summary.EvidenceIds is { Count: > 0 } ids
                ? ids.ToArray()
                : Array.Empty<string>();
        }

        return new OutcomeDecisionLog(
            stateId,
            decision.Answer,
            decision.Action,
            decision.ActionProbability,
            decision.Exploratory,
            decision.Goal,
            evidenceIdsByOption);
    }
}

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

