using Microsoft.Extensions.AI;

namespace Nivara.AI;

/// <summary>
/// Per-call options for <see cref="SpaceOpsDecisionClient"/>.
/// Extends <see cref="DecisionOptions"/> with SpaceOps-specific knobs. When a property is
/// <see langword="null"/>, the client's configured default is used.
/// </summary>
public sealed class SpaceOpsDecisionOptions : DecisionOptions
{
    /// <summary>Additional-properties key for <see cref="Distance"/> (value type: <see cref="VectorDistance"/> or <see cref="string"/>).</summary>
    public const string DistanceKey = "nivara.spaceops.distance";

    /// <summary>Additional-properties key for <see cref="MinMargin"/> (value type: <see cref="double"/>).</summary>
    public const string MinMarginKey = "nivara.spaceops.minMargin";

    /// <summary>Additional-properties key for <see cref="MembershipGateK"/> (value type: <see cref="int"/>).</summary>
    public const string MembershipGateKKey = "nivara.spaceops.membershipGateK";

    /// <summary>Additional-properties key for <see cref="MembershipQuantile"/> (value type: <see cref="double"/>).</summary>
    public const string MembershipQuantileKey = "nivara.spaceops.membershipQuantile";

    /// <summary>Gets or sets the geometric score/distance used for reference scoring. <see langword="null"/> uses the client default.</summary>
    public VectorDistance? Distance { get; set; }

    /// <summary>
    /// Gets or sets the minimum best-minus-second-best score margin required to select an option.
    /// When set and the observed margin is below this value, the client returns a refusal.
    /// <see langword="null"/> uses the client default.
    /// </summary>
    public double? MinMargin { get; set; }

    /// <summary>
    /// Gets or sets the k value for the optional cosine membership gate. When set together with
    /// <see cref="MembershipQuantile"/>, the client refuses when the query is outside the reference-membership cutoff.
    /// Only valid for <see cref="VectorDistance.Cosine"/>.
    /// </summary>
    public int? MembershipGateK { get; set; }

    /// <summary>
    /// Gets or sets the quantile for the optional cosine membership gate. When set together with
    /// <see cref="MembershipGateK"/>, the client refuses when the query is outside the reference-membership cutoff.
    /// Only valid for <see cref="VectorDistance.Cosine"/>.
    /// </summary>
    public double? MembershipQuantile { get; set; }
}
