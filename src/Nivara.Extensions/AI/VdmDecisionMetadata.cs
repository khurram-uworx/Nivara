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
/// <param name="Confidence">Confidence of the selected answer (max probability over requested candidates), or 0 for refusals.</param>
/// <param name="Source">Decision source: <c>head</c> (any configured <see cref="IVdmChoiceHead"/> implementation) or <c>nearest_outcome</c>.</param>
public sealed record VdmDecisionMetadata(
    bool Calibrated,
    double NoneProbability,
    bool Abstained,
    double Confidence,
    string Source)
{
    /// <summary>Additional-properties key used to store VDM metadata on a MEAI decision answer.</summary>
    public const string AdditionalPropertiesKey = "nivara.vdm";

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
