using Microsoft.Extensions.AI;
using Nivara.AI;

namespace Nivara.Samples.Vdm;

/// <summary>
/// Maps a MEAI decision answer to the SystemOne/Ollama wire object used by the NivaraVdm sample.
/// Existing fields stay. Calibration, abstention, head id, and fallback reason fields are additive.
/// </summary>
public static class VdmSystemOneWire
{
    /// <summary>Maps one decision answer to wire fields. Keys are the JSON property names.</summary>
    public static IReadOnlyDictionary<string, object?> Map(DecisionAnswer answer)
    {
        ArgumentNullException.ThrowIfNull(answer);

        if (answer is UnansweredDecisionAnswer unanswered)
        {
            VdmDecisionMetadata.TryGet(answer, out var refused);
            return new Dictionary<string, object?>
            {
                ["type"] = WireType(answer.Kind),
                ["error"] = unanswered.Reason?.ToString()?.ToLowerInvariant() ?? "refusal",
                ["source"] = refused?.Source,
                ["abstentionReason"] = refused?.AbstentionReason,
                ["confidence"] = refused?.Confidence ?? 0d,
                ["calibrated"] = refused?.Calibrated ?? false,
                ["noneProbability"] = refused?.NoneProbability ?? 0d,
                ["abstained"] = refused?.Abstained ?? true,
                ["threshold"] = refused?.AbstentionThreshold,
                ["headId"] = refused?.HeadId,
                ["fallbackReason"] = refused?.FallbackReason,
                ["fallbackReasons"] = refused?.FallbackReasons
            };
        }

        VdmDecisionMetadata.TryGet(answer, out var metadata);
        return answer switch
        {
            ChoiceDecisionAnswer choice => Answered(
                "choice",
                metadata,
                ("choice", choice.SelectedCandidateId),
                ("probabilities", choice.Probabilities.ToDictionary(p => p.Id, p => p.Value, StringComparer.Ordinal)),
                ("confidence", metadata?.Confidence ?? choice.Probabilities.FirstOrDefault(p => string.Equals(p.Id, choice.SelectedCandidateId, StringComparison.Ordinal))?.Value ?? 0.0)),
            BinaryDecisionAnswer binary => Answered(
                "noul",
                metadata,
                ("noul", binary.TrueProbability),
                ("confidence", metadata?.Confidence ?? Math.Max(binary.TrueProbability, 1.0 - binary.TrueProbability))),
            ScoreDecisionAnswer score => Answered(
                "score",
                metadata,
                ("score", score.Score ?? 0.0),
                ("probabilities", score.Probabilities.ToDictionary(p => p.Id, p => p.Value, StringComparer.Ordinal)),
                ("confidence", metadata?.Confidence ?? 0.0)),
            _ => new Dictionary<string, object?>
            {
                ["type"] = WireType(answer.Kind),
                ["error"] = "unsupported answer type"
            }
        };
    }

    static Dictionary<string, object?> Answered(string type, VdmDecisionMetadata? metadata, params (string Key, object? Value)[] fields)
    {
        var wire = new Dictionary<string, object?> { ["type"] = type };
        foreach (var (key, value) in fields)
            wire[key] = value;
        wire["source"] = metadata?.Source;
        wire["calibrated"] = metadata?.Calibrated ?? false;
        wire["abstained"] = metadata?.Abstained ?? false;
        wire["noneProbability"] = metadata?.NoneProbability ?? 0d;
        wire["headId"] = metadata?.HeadId;
        wire["fallbackReason"] = metadata?.FallbackReason;
        wire["fallbackReasons"] = metadata?.FallbackReasons;
        return wire;
    }

    static string WireType(DecisionKind kind) => kind switch
    {
        DecisionKind.Choice => "choice",
        DecisionKind.Binary => "noul",
        DecisionKind.Score => "score",
        _ => "unknown"
    };
}
