using Microsoft.Extensions.AI;

namespace Nivara.AI;

/// <summary>
/// Provider-specific action metadata emitted by <see cref="VdmDecisionClient"/> when a caller opts into
/// nearest-outcome policy or decision trace. Attached to <see cref="DecisionAnswer.AdditionalProperties"/>
/// under <see cref="AdditionalPropertiesKey"/>. This is not the MEAI selected value: <see cref="Answer"/> is
/// the best-supported evidence answer (or <c>none</c>), and <see cref="Action"/> is the sampled action when
/// epsilon-greedy options requested one.
/// </summary>
/// <param name="Answer">The nearest-outcome answer (best supported option, or <c>none</c>).</param>
/// <param name="Action">The sampled action when epsilon-greedy options requested one; otherwise <c>null</c>.</param>
/// <param name="ActionProbability">Propensity of the sampled action; <c>null</c> when no action was sampled.</param>
/// <param name="Exploratory">Whether the action was exploratory or unsupported.</param>
/// <param name="UnsupportedValue">The prior utility supplied for unsupported options, or <c>null</c>.</param>
/// <param name="Goal">The normalized optimization goal (<c>maximize</c> or <c>minimize</c>).</param>
/// <param name="EvidenceIdsByOption">Per-option evidence ids that supported the decision.</param>
public sealed record VdmActionMetadata(
    string Answer,
    string? Action,
    double? ActionProbability,
    bool Exploratory,
    double? UnsupportedValue,
    string Goal,
    IReadOnlyDictionary<string, IReadOnlyList<string>> EvidenceIdsByOption)
{
    int? k;
    int? minSupport;
    string? distanceMetric;
    string? readAfterWrite;

    /// <summary>Additional-properties key used to store action metadata on a MEAI decision answer.</summary>
    public const string AdditionalPropertiesKey = "nivara.vdm.action";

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

    /// <summary>Tries to read action metadata from a decision answer's additional properties.</summary>
    public static bool TryGet(DecisionAnswer answer, out VdmActionMetadata? metadata)
    {
        ArgumentNullException.ThrowIfNull(answer);

        if (answer.AdditionalProperties?.TryGetValue(AdditionalPropertiesKey, out object? value) == true
            && value is VdmActionMetadata typed)
        {
            metadata = typed;
            return true;
        }

        metadata = null;
        return false;
    }

    /// <summary>
    /// Creates an outcome-decision log from this metadata.
    /// Copies captured search knobs. <see cref="OutcomeDecisionLog.Metadata"/> stays <c>null</c>;
    /// the caller supplies that map on the log. The propensity is for external/offline evaluators;
    /// this method does not estimate off-policy value.
    /// </summary>
    /// <param name="stateId">Caller-supplied non-empty identifier for the state or query.</param>
    public OutcomeDecisionLog ToLog(string stateId)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(stateId);
        return new OutcomeDecisionLog(
            stateId,
            Answer,
            Action,
            ActionProbability,
            Exploratory,
            Goal,
            EvidenceIdsByOption)
        {
            K = K,
            MinSupport = MinSupport,
            DistanceMetric = DistanceMetric,
            ReadAfterWrite = ReadAfterWrite,
            UnsupportedValue = UnsupportedValue,
        };
    }

    internal static VdmActionMetadata FromDecision(NearestOutcomeDecision decision)
    {
        ArgumentNullException.ThrowIfNull(decision);

        var evidenceIdsByOption = new Dictionary<string, IReadOnlyList<string>>(StringComparer.Ordinal);
        foreach (var (option, summary) in decision.Options)
        {
            evidenceIdsByOption[option] = summary.EvidenceIds is { Count: > 0 } ids
                ? ids.ToArray()
                : [];
        }

        return new VdmActionMetadata(
            decision.Answer,
            decision.Action,
            decision.ActionProbability,
            decision.Exploratory,
            decision.UnsupportedValue,
            decision.Goal,
            evidenceIdsByOption)
        {
            K = decision.K,
            MinSupport = decision.MinSupport,
            DistanceMetric = decision.DistanceMetric,
            ReadAfterWrite = decision.ReadAfterWrite,
        };
    }

    internal void AttachTo(DecisionAnswer answer)
    {
        answer.AdditionalProperties ??= new AdditionalPropertiesDictionary();
        answer.AdditionalProperties[AdditionalPropertiesKey] = this;
    }
}
