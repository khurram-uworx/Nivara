using Microsoft.Extensions.AI;

namespace Nivara.AI;

/// <summary>
/// Per-call options for <see cref="VdmDecisionClient"/> nearest-outcome decisions.
/// Extends <see cref="DecisionOptions"/> with VDM-specific knobs. When a property is
/// <see langword="null"/>, the client's configured default is used.
/// <see cref="Clone"/> copies those knobs. It shares <see cref="Random"/> and copies the filter dictionary.
/// </summary>
public sealed class VdmDecisionOptions : DecisionOptions
{
    /// <summary>Initializes a new instance of the <see cref="VdmDecisionOptions"/> class.</summary>
    public VdmDecisionOptions()
    {
    }

    private VdmDecisionOptions(VdmDecisionOptions other) : base(other)
    {
        NearestK = other.NearestK;
        MinSupport = other.MinSupport;
        Goal = other.Goal;
        Epsilon = other.Epsilon;
        RandomSeed = other.RandomSeed;
        Random = other.Random;
        UnsupportedValue = other.UnsupportedValue;
        Filters = other.Filters is null ? null : new Dictionary<string, object?>(other.Filters);
        ExactMatch = other.ExactMatch;
        IncludeDecisionTrace = other.IncludeDecisionTrace;
    }
    /// <summary>Additional-properties key for <see cref="NearestK"/> (value type: <see cref="int"/>).</summary>
    public const string NearestKKey = "nivara.vdm.nearestK";

    /// <summary>Additional-properties key for <see cref="MinSupport"/> (value type: <see cref="int"/>).</summary>
    public const string MinSupportKey = "nivara.vdm.minSupport";

    /// <summary>Additional-properties key for <see cref="Goal"/> (value type: <see cref="string"/>).</summary>
    public const string GoalKey = "nivara.vdm.goal";

    /// <summary>Additional-properties key for <see cref="Epsilon"/> (value type: <see cref="double"/>).</summary>
    public const string EpsilonKey = "nivara.vdm.epsilon";

    /// <summary>Additional-properties key for <see cref="UnsupportedValue"/> (value type: <see cref="double"/>).</summary>
    public const string UnsupportedValueKey = "nivara.vdm.unsupportedValue";

    /// <summary>Additional-properties key for <see cref="RandomSeed"/> (value type: <see cref="int"/>).</summary>
    public const string RandomSeedKey = "nivara.vdm.randomSeed";

    /// <summary>Gets or sets the number of nearest neighbors requested per option. <see langword="null"/> uses the client default.</summary>
    public int? NearestK { get; set; }

    /// <summary>Gets or sets the minimum evidence count required for an option to be supported. <see langword="null"/> uses the client default.</summary>
    public int? MinSupport { get; set; }

    /// <summary>Gets or sets the optimization goal (<c>maximize</c> or <c>minimize</c>). <see langword="null"/> uses the client default.</summary>
    public string? Goal { get; set; }

    /// <summary>
    /// Gets or sets epsilon for epsilon-greedy action selection.
    /// <see langword="null"/> does not sample an action. A value requires <see cref="Random"/> or <see cref="RandomSeed"/>.
    /// </summary>
    public double? Epsilon { get; set; }

    /// <summary>
    /// Gets or sets the seed used to construct the epsilon-greedy random source for this call.
    /// Ignored when <see cref="Random"/> is set. Do not set both.
    /// </summary>
    public int? RandomSeed { get; set; }

    /// <summary>
    /// Gets or sets the in-process random source for epsilon-greedy action selection.
    /// This is not read from <see cref="DecisionOptions.AdditionalProperties"/>.
    /// </summary>
    public Random? Random { get; set; }

    /// <summary>Gets or sets the optional prior utility used for unsupported options during action selection.</summary>
    public double? UnsupportedValue { get; set; }

    /// <summary>
    /// Gets or sets scalar-equality metadata filters applied before k-NN selection.
    /// Typed only; not read from <see cref="DecisionOptions.AdditionalProperties"/>.
    /// </summary>
    public IReadOnlyDictionary<string, object?>? Filters { get; set; }

    /// <summary>
    /// Gets or sets whether an exact float16-fingerprint match is returned alone at distance 0.
    /// <see langword="null"/> uses the store default. Typed only.
    /// </summary>
    public bool? ExactMatch { get; set; }

    /// <summary>
    /// Gets or sets whether nearest-outcome answers attach <see cref="VdmActionMetadata"/> even when no policy field is set.
    /// </summary>
    public bool IncludeDecisionTrace { get; set; }

    /// <summary>
    /// Creates a shallow clone that keeps the VDM knobs.
    /// <see cref="Random"/> is the same instance. <see cref="Filters"/> is a new dictionary with the same entries.
    /// </summary>
    public override DecisionOptions Clone() => new VdmDecisionOptions(this);
}
