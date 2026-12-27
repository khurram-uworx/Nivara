using Microsoft.Extensions.AI;

namespace Nivara.AI;

/// <summary>
/// Provider-specific metadata emitted by <see cref="VdmDecisionClient"/> for VDM decisions.
/// Attached to <see cref="DecisionAnswer.AdditionalProperties"/> so adapters can preserve
/// VDM head/nearest-outcome details without bypassing the MEAI decision path.
/// </summary>
/// <param name="Calibrated">
/// Whether the reported probabilities come from a temperature calibration transform that was fitted
/// and applied to the head. This is not an ECE/bootstrap/report-backed certification.
/// </param>
/// <param name="NoneProbability">Probability mass assigned to the modeled none/no-match outcome, when applicable.</param>
/// <param name="Abstained">Whether the engine abstained from selecting a concrete option (none/no-match outcome or confidence below the configured threshold).</param>
/// <param name="Confidence">
/// Confidence of the selected answer. For an answered decision this is the max probability over requested candidates.
/// For a head refusal this is the observed top probability (winner mass), not rewritten to 0.
/// For a nearest-outcome refusal this is 0, because that path has no probability distribution.
/// </param>
/// <param name="Source">Decision source: <c>head</c>, or <c>nearest_outcome</c> for the client fallback, a successful <see cref="VdmNearestOutcomeChoiceHead"/>, or a head that set <see cref="VdmChoiceDecision.ReportedSource"/> to that value.</param>
/// <param name="AbstentionReason">
/// Why a refusal abstained, or <c>null</c> on an answered decision. Values are the
/// <c>AbstentionReason*</c> constants on this type.
/// </param>
/// <param name="AbstentionThreshold">
/// Confidence threshold carried on the head decision, or <c>null</c> when that decision did not apply one
/// or the answer is not a head refusal. A null threshold is a deliberate omission, not a threshold of zero.
/// Cosine <c>DecideAsync</c> does not pass a threshold. A geometric margin is not this field.
/// </param>
/// <param name="HeadId">
/// Stable id of the head that produced the decision, or of the configured head when a head returned
/// <c>null</c> and nearest-outcome ran. <c>null</c> when no head was configured, or when the configured
/// head does not identify itself and the caller did not set <see cref="VdmDecisionClient.HeadId"/>.
/// </param>
/// <param name="FallbackReason">
/// The last reason a configured head reported before nearest-outcome ran, or <c>not_applicable</c>
/// when a head returned <c>null</c> and reported nothing. <c>null</c> when this answer is not a
/// head-skip fallback. A head success or head refusal is not a fallback.
/// </param>
/// <param name="FallbackReasons">
/// Every not-applicable reason reported before nearest-outcome ran, in report order, or <c>null</c>
/// when this answer is not a head-skip fallback. An empty list means the head returned <c>null</c>
/// and reported nothing. <see cref="FallbackReason"/> is the last entry, or <c>not_applicable</c>
/// when the list is empty. Equality of this list is by reference, not by contents.
/// </param>
public sealed record VdmDecisionMetadata(
    bool Calibrated,
    double NoneProbability,
    bool Abstained,
    double Confidence,
    string Source,
    string? AbstentionReason,
    double? AbstentionThreshold,
    string? HeadId,
    string? FallbackReason,
    IReadOnlyList<string>? FallbackReasons)
{
    /// <summary>
    /// Initializes metadata without an abstention reason, threshold, head id, or fallback reason.
    /// Existing positional and named callers keep this constructor.
    /// </summary>
    /// <param name="Calibrated">Whether a temperature calibration transform was fitted and applied.</param>
    /// <param name="NoneProbability">Probability mass of the modeled none/no-match outcome.</param>
    /// <param name="Abstained">Whether the engine abstained.</param>
    /// <param name="Confidence">Selected-answer confidence, or 0 for a nearest-outcome refusal.</param>
    /// <param name="Source">Decision source: <c>head</c> or <c>nearest_outcome</c>.</param>
    public VdmDecisionMetadata(bool Calibrated, double NoneProbability, bool Abstained, double Confidence, string Source)
        : this(Calibrated, NoneProbability, Abstained, Confidence, Source, AbstentionReason: null, AbstentionThreshold: null, HeadId: null, FallbackReason: null, FallbackReasons: null)
    {
    }

    /// <summary>
    /// Initializes metadata without a head id or fallback reason.
    /// Existing positional and named callers keep this constructor.
    /// </summary>
    /// <param name="Calibrated">Whether a temperature calibration transform was fitted and applied.</param>
    /// <param name="NoneProbability">Probability mass of the modeled none/no-match outcome.</param>
    /// <param name="Abstained">Whether the engine abstained.</param>
    /// <param name="Confidence">Selected-answer confidence, or 0 for a nearest-outcome refusal.</param>
    /// <param name="Source">Decision source: <c>head</c> or <c>nearest_outcome</c>.</param>
    /// <param name="AbstentionReason">Why a refusal abstained, or <c>null</c> on an answered decision.</param>
    /// <param name="AbstentionThreshold">Confidence threshold carried on the head decision, or <c>null</c>.</param>
    public VdmDecisionMetadata(
        bool Calibrated,
        double NoneProbability,
        bool Abstained,
        double Confidence,
        string Source,
        string? AbstentionReason,
        double? AbstentionThreshold)
        : this(Calibrated, NoneProbability, Abstained, Confidence, Source, AbstentionReason, AbstentionThreshold, HeadId: null, FallbackReason: null, FallbackReasons: null)
    {
    }

    /// <summary>
    /// Deconstructs the original five metadata fields. Later fields are not included.
    /// </summary>
    /// <param name="Calibrated">Whether a temperature calibration transform was fitted and applied.</param>
    /// <param name="NoneProbability">Probability mass of the modeled none/no-match outcome.</param>
    /// <param name="Abstained">Whether the engine abstained.</param>
    /// <param name="Confidence">Selected-answer confidence, or 0 for a nearest-outcome refusal.</param>
    /// <param name="Source">Decision source: <c>head</c> or <c>nearest_outcome</c>.</param>
    public void Deconstruct(out bool Calibrated, out double NoneProbability, out bool Abstained, out double Confidence, out string Source)
    {
        Calibrated = this.Calibrated;
        NoneProbability = this.NoneProbability;
        Abstained = this.Abstained;
        Confidence = this.Confidence;
        Source = this.Source;
    }

    /// <summary>
    /// Deconstructs the seven metadata fields from the abstention addition. Head id and fallback reason are not included.
    /// </summary>
    /// <param name="Calibrated">Whether a temperature calibration transform was fitted and applied.</param>
    /// <param name="NoneProbability">Probability mass of the modeled none/no-match outcome.</param>
    /// <param name="Abstained">Whether the engine abstained.</param>
    /// <param name="Confidence">Selected-answer confidence, or 0 for a nearest-outcome refusal.</param>
    /// <param name="Source">Decision source: <c>head</c> or <c>nearest_outcome</c>.</param>
    /// <param name="AbstentionReason">Why a refusal abstained, or <c>null</c> on an answered decision.</param>
    /// <param name="AbstentionThreshold">Confidence threshold carried on the head decision, or <c>null</c>.</param>
    public void Deconstruct(
        out bool Calibrated,
        out double NoneProbability,
        out bool Abstained,
        out double Confidence,
        out string Source,
        out string? AbstentionReason,
        out double? AbstentionThreshold)
    {
        Calibrated = this.Calibrated;
        NoneProbability = this.NoneProbability;
        Abstained = this.Abstained;
        Confidence = this.Confidence;
        Source = this.Source;
        AbstentionReason = this.AbstentionReason;
        AbstentionThreshold = this.AbstentionThreshold;
    }

    /// <summary>
    /// Initializes metadata without a fallback-reason list.
    /// Existing positional and named callers keep this constructor.
    /// </summary>
    /// <param name="Calibrated">Whether a temperature calibration transform was fitted and applied.</param>
    /// <param name="NoneProbability">Probability mass of the modeled none/no-match outcome.</param>
    /// <param name="Abstained">Whether the engine abstained.</param>
    /// <param name="Confidence">Selected-answer confidence, or 0 for a nearest-outcome refusal.</param>
    /// <param name="Source">Decision source: <c>head</c> or <c>nearest_outcome</c>.</param>
    /// <param name="AbstentionReason">Why a refusal abstained, or <c>null</c> on an answered decision.</param>
    /// <param name="AbstentionThreshold">Confidence threshold carried on the head decision, or <c>null</c>.</param>
    /// <param name="HeadId">Stable head id, or <c>null</c>.</param>
    /// <param name="FallbackReason">Last reported skip reason, or <c>null</c> when this is not a fallback.</param>
    public VdmDecisionMetadata(
        bool Calibrated,
        double NoneProbability,
        bool Abstained,
        double Confidence,
        string Source,
        string? AbstentionReason,
        double? AbstentionThreshold,
        string? HeadId,
        string? FallbackReason)
        : this(Calibrated, NoneProbability, Abstained, Confidence, Source, AbstentionReason, AbstentionThreshold, HeadId, FallbackReason, FallbackReasons: null)
    {
    }

    /// <summary>
    /// Deconstructs the nine metadata fields from the head-identity addition. The reason list is not included.
    /// </summary>
    /// <param name="Calibrated">Whether a temperature calibration transform was fitted and applied.</param>
    /// <param name="NoneProbability">Probability mass of the modeled none/no-match outcome.</param>
    /// <param name="Abstained">Whether the engine abstained.</param>
    /// <param name="Confidence">Selected-answer confidence, or 0 for a nearest-outcome refusal.</param>
    /// <param name="Source">Decision source: <c>head</c> or <c>nearest_outcome</c>.</param>
    /// <param name="AbstentionReason">Why a refusal abstained, or <c>null</c> on an answered decision.</param>
    /// <param name="AbstentionThreshold">Confidence threshold carried on the head decision, or <c>null</c>.</param>
    /// <param name="HeadId">Stable head id, or <c>null</c>.</param>
    /// <param name="FallbackReason">Last reported skip reason, or <c>null</c> when this is not a fallback.</param>
    public void Deconstruct(
        out bool Calibrated,
        out double NoneProbability,
        out bool Abstained,
        out double Confidence,
        out string Source,
        out string? AbstentionReason,
        out double? AbstentionThreshold,
        out string? HeadId,
        out string? FallbackReason)
    {
        Calibrated = this.Calibrated;
        NoneProbability = this.NoneProbability;
        Abstained = this.Abstained;
        Confidence = this.Confidence;
        Source = this.Source;
        AbstentionReason = this.AbstentionReason;
        AbstentionThreshold = this.AbstentionThreshold;
        HeadId = this.HeadId;
        FallbackReason = this.FallbackReason;
    }

    /// <summary>Additional-properties key used to store VDM metadata on a MEAI decision answer.</summary>
    public const string AdditionalPropertiesKey = "nivara.vdm";

    /// <summary>Abstention reason: the none/no-match outcome was the winning mass.</summary>
    public const string AbstentionReasonNaturalNone = "natural_none";

    /// <summary>Abstention reason: top confidence was below the configured threshold, or the choice was rewritten to none.</summary>
    public const string AbstentionReasonThreshold = "threshold";

    /// <summary>Abstention reason: nearest-outcome search found no evidence for any requested option.</summary>
    public const string AbstentionReasonMissingEvidence = "missing_evidence";

    /// <summary>Abstention reason: nearest-outcome hits exist, but none meet the support requirement.</summary>
    public const string AbstentionReasonInsufficientEvidence = "insufficient_evidence";

    /// <summary>Fallback reason: the head's fixed options do not cover the requested ids.</summary>
    public const string FallbackReasonOptionsMismatch = "options_mismatch";

    /// <summary>Fallback reason: the question instructions were missing or blank.</summary>
    public const string FallbackReasonMissingQuestion = "missing_question";

    /// <summary>Fallback reason: a requested option id is the none/no-match label.</summary>
    public const string FallbackReasonNoneLabel = "none_label";

    /// <summary>Fallback reason: a requested option has no SpaceOps reference, or the head has no references.</summary>
    public const string FallbackReasonMissingReference = "missing_reference";

    /// <summary>Fallback reason: fewer than two options were requested.</summary>
    public const string FallbackReasonInsufficientOptions = "insufficient_options";

    /// <summary>Fallback reason: a head returned null and did not report a more specific reason.</summary>
    public const string FallbackReasonNotApplicable = "not_applicable";

    /// <summary>The head does not use a non-text content item on the question or an option.</summary>
    public const string FallbackReasonUnrepresentedContent = "unrepresented_content";

    /// <summary>Tries to read VDM metadata from a decision answer's additional properties.</summary>
    public static bool TryGet(DecisionAnswer answer, out VdmDecisionMetadata? metadata)
    {
        ArgumentNullException.ThrowIfNull(answer);

        if (answer.AdditionalProperties?.TryGetValue(AdditionalPropertiesKey, out object? value) == true
            && value is VdmDecisionMetadata typed)
        {
            metadata = typed;
            return true;
        }

        metadata = null;
        return false;
    }

    internal void AttachTo(DecisionAnswer answer)
    {
        answer.AdditionalProperties ??= new AdditionalPropertiesDictionary();
        answer.AdditionalProperties[AdditionalPropertiesKey] = this;
    }
}
