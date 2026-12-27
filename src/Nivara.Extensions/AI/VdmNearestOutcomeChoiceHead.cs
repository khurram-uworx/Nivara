namespace Nivara.AI;

/// <summary>
/// An <see cref="IVdmChoiceHead"/> that decides from nearest-outcome evidence in an <see cref="OutcomeStore"/>.
/// Insufficient evidence returns <c>null</c> so a later head can run. That refusal is kept on the context,
/// so the client does not search again when no later head answers. A successful decision reports
/// <c>Source = nearest_outcome</c> when used through <see cref="VdmDecisionClient"/>.
/// Use the same store the client was constructed with. Neighbor count, support, goal, and policy come from
/// <see cref="VdmChoiceContext"/>, including per-call <see cref="VdmDecisionOptions"/>.
/// </summary>
public sealed class VdmNearestOutcomeChoiceHead : IVdmIdentifiedChoiceHead
{
    readonly OutcomeStore store;

    /// <summary>
    /// Initializes a nearest-outcome choice head.
    /// </summary>
    /// <param name="store">The outcome store that holds the evidence. Must match the decision client's store.</param>
    public VdmNearestOutcomeChoiceHead(OutcomeStore store)
    {
        this.store = store ?? throw new ArgumentNullException(nameof(store));
    }

    /// <summary>Gets the stable head id reported on decision metadata.</summary>
    public string HeadId => "nearest";

    /// <inheritdoc />
    public async ValueTask<VdmChoiceDecision?> DecideAsync(VdmChoiceContext context, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        cancellationToken.ThrowIfCancellationRequested();
        if (context.Options.Count == 0)
            return null;

        var optionIds = new string[context.Options.Count];
        for (int i = 0; i < context.Options.Count; i++)
            optionIds[i] = context.Options[i].Id;

        var nearest = await store.DecideNearestOutcomeAsync(
            context.StateEmbedding,
            optionIds,
            k: context.NearestK,
            minSupport: context.MinSupport,
            goal: context.Goal,
            decisionOptions: context.NearestDecisionOptions,
            ct: cancellationToken).ConfigureAwait(false);
        context.ProducedNearestDecision = nearest;
        context.ProducedNearestSearch = true;
        context.ProducedWithOptions = context.NearestDecisionOptions;
        var mapped = VdmDecisionMapping.MapNearestDistribution(nearest, optionIds, context.Goal);
        if (mapped.Refused)
        {
            context.ReusableNearestRefusal = nearest;
            return null;
        }

        return new VdmChoiceDecision(
            mapped.Choice,
            mapped.Confidence,
            mapped.Probabilities,
            NoneProbability: 0d,
            Abstained: false,
            Calibrated: false)
        {
            ReportedSource = "nearest_outcome",
        };
    }
}
