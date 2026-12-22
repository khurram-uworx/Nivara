using Microsoft.Extensions.AI;

namespace Nivara.AI;

/// <summary>
/// Per-call options for <see cref="SpaceOpsDecisionClient"/>.
/// Extends <see cref="DecisionOptions"/> with SpaceOps-specific knobs. When a property is
/// <see langword="null"/>, the client's configured default is used.
/// </summary>
public sealed class SpaceOpsDecisionOptions : DecisionOptions
{
    /// <summary>Gets or sets the geometric score/distance used for reference scoring. <see langword="null"/> uses the client default.</summary>
    public VectorDistance? Distance { get; set; }

    /// <summary>
    /// Gets or sets the minimum best-minus-second-best score margin required to select an option.
    /// When set and the observed margin is below this value, the client returns a refusal.
    /// <see langword="null"/> uses the client default.
    /// </summary>
    public double? MinMargin { get; set; }
}
