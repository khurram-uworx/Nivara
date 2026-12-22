using Microsoft.Extensions.AI;

namespace Nivara.AI;

/// <summary>
/// Provider-specific metadata emitted by <see cref="SpaceOpsDecisionClient"/> for geometric SpaceOps decisions.
/// Attached to <see cref="DecisionAnswer.AdditionalProperties"/> so callers can inspect the geometric evidence
/// without bypassing the MEAI decision path.
/// </summary>
/// <param name="Source">Decision source identifier (<c>spaceops</c>).</param>
/// <param name="Distance">The geometric score/distance used for reference scoring.</param>
/// <param name="BestScore">Best per-candidate score for the selected/leading candidate.</param>
/// <param name="Margin">Best per-candidate score minus the second-best per-candidate score.</param>
/// <param name="Confidence">Selected answer confidence (max probability over requested candidates), or 0 for refusals.</param>
/// <param name="Abstained">Whether the client refused to select a concrete option.</param>
/// <param name="Calibrated">Always <see langword="false"/>; SpaceOps scores are geometric normalizations, not calibrated posteriors.</param>
/// <param name="Semantics">Explicit semantics description. Geometric; not a posterior.</param>
/// <param name="CandidateScores">Optional best geometric score per requested candidate/level id (ordinal keys), for debugging and audit.</param>
public sealed record SpaceOpsDecisionMetadata(
    string Source,
    VectorDistance Distance,
    double BestScore,
    double Margin,
    double Confidence,
    bool Abstained,
    bool Calibrated,
    string Semantics,
    IReadOnlyDictionary<string, double>? CandidateScores = null)
{
    /// <summary>Additional-properties key used to store SpaceOps metadata on a MEAI decision answer.</summary>
    public const string AdditionalPropertiesKey = "nivara.spaceops";

    /// <summary>Tries to read SpaceOps metadata from a decision answer's additional properties.</summary>
    public static bool TryGet(DecisionAnswer answer, out SpaceOpsDecisionMetadata? metadata)
    {
        ArgumentNullException.ThrowIfNull(answer);

        if (answer.AdditionalProperties?.TryGetValue(AdditionalPropertiesKey, out object? value) == true
            && value is SpaceOpsDecisionMetadata typed)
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
