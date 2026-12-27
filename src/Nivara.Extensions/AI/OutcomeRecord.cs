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
/// propensity (action probability), option evidence ids, and the search knobs that produced them.
/// Null knobs mean the value was not captured. The propensity is intended for external/offline
/// evaluators; Nivara does not provide an off-policy estimator and does not attach a reward.
/// </summary>
/// <param name="StateId">Caller-supplied identifier for the state or query being logged.</param>
/// <param name="Answer">The nearest-outcome answer (best supported option, or <c>none</c>).</param>
/// <param name="Action">The sampled action when epsilon-greedy decision options requested one; otherwise <c>null</c>.</param>
/// <param name="ActionProbability">Propensity of the sampled action; <c>null</c> when no action was sampled.</param>
/// <param name="Exploratory">Whether the action was exploratory or unsupported.</param>
/// <param name="Goal">The normalized optimization goal (<c>maximize</c> or <c>minimize</c>).</param>
/// <param name="EvidenceIdsByOption">Per-option evidence ids that supported the decision.</param>
public sealed partial record OutcomeDecisionLog(
    string StateId,
    string Answer,
    string? Action,
    double? ActionProbability,
    bool Exploratory,
    string Goal,
    IReadOnlyDictionary<string, IReadOnlyList<string>> EvidenceIdsByOption)
{
    int? k;
    int? minSupport;
    string? distanceMetric;
    string? readAfterWrite;
    double? unsupportedValue;
    IReadOnlyDictionary<string, string>? metadata;

    /// <summary>Gets the neighbor count used for the decision, or <c>null</c> when it was not captured.</summary>
    public int? K
    {
        get => k;
        init => k = OutcomeDecisionAudit.RequireK(value);
    }

    /// <summary>Gets the support threshold used for the decision, or <c>null</c> when it was not captured.</summary>
    public int? MinSupport
    {
        get => minSupport;
        init => minSupport = OutcomeDecisionAudit.RequireMinSupport(value);
    }

    /// <summary>Gets the distance metric name, or <c>null</c> when it was not captured.</summary>
    public string? DistanceMetric
    {
        get => distanceMetric;
        init => distanceMetric = OutcomeDecisionAudit.RequireText(value, nameof(DistanceMetric));
    }

    /// <summary>Gets the read-after-write contract, or <c>null</c> when it was not captured.</summary>
    public string? ReadAfterWrite
    {
        get => readAfterWrite;
        init => readAfterWrite = OutcomeDecisionAudit.RequireText(value, nameof(ReadAfterWrite));
    }

    /// <summary>Gets the unsupported-option prior, or <c>null</c> when none was supplied or captured.</summary>
    public double? UnsupportedValue
    {
        get => unsupportedValue;
        init => unsupportedValue = OutcomeDecisionAudit.RequireFinite(value, nameof(UnsupportedValue));
    }

    /// <summary>
    /// Gets caller-supplied audit metadata, such as a scorer or policy version.
    /// <c>null</c> means the caller did not supply a map. A supplied map is copied.
    /// </summary>
    public IReadOnlyDictionary<string, string>? Metadata
    {
        get => metadata;
        init => metadata = OutcomeDecisionAudit.CopyMetadata(value);
    }

    /// <summary>
    /// Creates a decision-log entry from a nearest-outcome decision.
    /// Copies the search knobs. <see cref="Metadata"/> stays <c>null</c>.
    /// Does not estimate off-policy value.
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
            evidenceIdsByOption)
        {
            K = decision.K,
            MinSupport = decision.MinSupport,
            DistanceMetric = decision.DistanceMetric,
            ReadAfterWrite = decision.ReadAfterWrite,
            UnsupportedValue = decision.UnsupportedValue,
        };
    }

    /// <summary>
    /// Creates a decision-log entry and attaches a caller-supplied metadata map.
    /// </summary>
    /// <param name="stateId">Caller-supplied non-empty identifier for the state or query.</param>
    /// <param name="decision">The decision to log.</param>
    /// <param name="metadata">Optional scorer or policy metadata. <c>null</c> leaves <see cref="Metadata"/> unset.</param>
    public static OutcomeDecisionLog FromDecision(
        string stateId,
        NearestOutcomeDecision decision,
        IReadOnlyDictionary<string, string>? metadata)
        => FromDecision(stateId, decision) with { Metadata = metadata };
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

static class OutcomeDecisionAudit
{
    internal static int? RequireK(int? value)
    {
        if (value is < 0)
            throw new ArgumentOutOfRangeException(nameof(OutcomeDecisionLog.K), value, "K must be non-negative.");
        return value;
    }

    internal static int? RequireMinSupport(int? value)
    {
        if (value is < 1)
            throw new ArgumentOutOfRangeException(nameof(OutcomeDecisionLog.MinSupport), value, "MinSupport must be >= 1.");
        return value;
    }

    internal static string? RequireText(string? value, string name)
    {
        if (value is not null && string.IsNullOrWhiteSpace(value))
            throw new ArgumentException($"{name} must not be empty.", name);
        return value;
    }

    internal static double? RequireFinite(double? value, string name)
    {
        if (value is { } number && !double.IsFinite(number))
            throw new ArgumentOutOfRangeException(name, number, $"{name} must be finite.");
        return value;
    }

    internal static IReadOnlyDictionary<string, string>? CopyMetadata(IReadOnlyDictionary<string, string>? metadata)
    {
        if (metadata is null)
            return null;

        var copy = new Dictionary<string, string>(metadata.Count, StringComparer.Ordinal);
        foreach (var (key, value) in metadata)
        {
            if (string.IsNullOrWhiteSpace(key))
                throw new ArgumentException("Metadata key must not be empty.", nameof(OutcomeDecisionLog.Metadata));
            if (value is null)
                throw new ArgumentException("Metadata value must not be null.", nameof(OutcomeDecisionLog.Metadata));
            copy[key] = value;
        }

        return copy;
    }
}

