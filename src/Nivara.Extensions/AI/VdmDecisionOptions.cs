using Microsoft.Extensions.AI;

namespace Nivara.AI;

/// <summary>
/// Per-call options for <see cref="VdmDecisionClient"/> nearest-outcome decisions.
/// Extends <see cref="DecisionOptions"/> with VDM-specific knobs. When a property is
/// <see langword="null"/>, the client's configured default is used.
/// </summary>
public sealed class VdmDecisionOptions : DecisionOptions
{
    /// <summary>Additional-properties key for <see cref="NearestK"/> (value type: <see cref="int"/>).</summary>
    public const string NearestKKey = "nivara.vdm.nearestK";

    /// <summary>Additional-properties key for <see cref="MinSupport"/> (value type: <see cref="int"/>).</summary>
    public const string MinSupportKey = "nivara.vdm.minSupport";

    /// <summary>Additional-properties key for <see cref="Goal"/> (value type: <see cref="string"/>).</summary>
    public const string GoalKey = "nivara.vdm.goal";

    /// <summary>Gets or sets the number of nearest neighbors requested per option. <see langword="null"/> uses the client default.</summary>
    public int? NearestK { get; set; }

    /// <summary>Gets or sets the minimum evidence count required for an option to be supported. <see langword="null"/> uses the client default.</summary>
    public int? MinSupport { get; set; }

    /// <summary>Gets or sets the optimization goal (<c>maximize</c> or <c>minimize</c>). <see langword="null"/> uses the client default.</summary>
    public string? Goal { get; set; }
}
