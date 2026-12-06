using Microsoft.Extensions.VectorData;

namespace Nivara.Samples.Vdm;

/// <summary>
/// App-owned outcome record stored in a MEVD vector collection.
/// Venn equivalent: (vector, option, outcome, evidence id, metadata/tag).
/// </summary>
public sealed class OutcomeRecord
{
    [VectorStoreKey]
    public string Key { get; set; } = string.Empty;

    [VectorStoreData]
    public string Option { get; set; } = string.Empty;

    [VectorStoreData]
    public double Outcome { get; set; }

    [VectorStoreData]
    public string EvidenceId { get; set; } = string.Empty;

    [VectorStoreData]
    public string Text { get; set; } = string.Empty;

    [VectorStoreData]
    public string Profile { get; set; } = string.Empty;

    [VectorStoreVector(dimensions: 384)]
    public ReadOnlyMemory<float> Vector { get; set; }
}

public sealed record EmbeddingProfile(string Model, string Revision, int Dimensions, string Representation)
{
    public string Tag => $"{Model}:{Revision}:{Representation}:{Dimensions}";
}

public sealed record OutcomeEvidence(string EvidenceId, string Option, double Outcome, double Distance);

public sealed record OutcomeOptionSummary(
    string Option,
    double? MeanOutcome,
    int Count,
    double? Spread,
    double? MeanDistance,
    IReadOnlyList<string> EvidenceIds,
    bool Supported);

public sealed record NearestOutcomeDecision(
    string Answer,
    IReadOnlyDictionary<string, OutcomeOptionSummary> Options,
    string Goal,
    int K,
    int MinSupport);
