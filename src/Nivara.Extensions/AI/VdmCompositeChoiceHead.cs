using Microsoft.Extensions.AI;

namespace Nivara.AI;

/// <summary>
/// An ordered chain of <see cref="IVdmChoiceHead"/> implementations.
/// A <c>null</c> result is not applicable and the next head is tried.
/// A non-null abstention is final unless that step sets <see cref="VdmChoiceHeadStep.FallThroughOnAbstention"/>.
/// If every step falls through, this head returns <c>null</c> so <see cref="VdmDecisionClient"/> can use nearest-outcome evidence.
/// </summary>
public sealed class VdmCompositeChoiceHead : IVdmContentAwareChoiceHead
{
    readonly VdmChoiceHeadStep[] steps;

    /// <summary>
    /// Initializes a chain. Abstention is final on every step.
    /// </summary>
    /// <param name="heads">Heads in precedence order. The first applicable non-abstaining decision wins.</param>
    public VdmCompositeChoiceHead(params IVdmChoiceHead[] heads)
        : this(ToSteps(heads))
    {
    }

    /// <summary>
    /// Initializes a chain with a per-step abstention policy.
    /// </summary>
    /// <param name="steps">
    /// Steps in precedence order, passed as one list. Separate step arguments bind to the head overload instead.
    /// Must contain at least one head.
    /// </param>
    public VdmCompositeChoiceHead(IReadOnlyList<VdmChoiceHeadStep> steps)
    {
        ArgumentNullException.ThrowIfNull(steps);
        if (steps.Count == 0)
            throw new ArgumentException("At least one choice head is required.", nameof(steps));

        var copy = new VdmChoiceHeadStep[steps.Count];
        for (int i = 0; i < steps.Count; i++)
        {
            var step = steps[i];
            ArgumentNullException.ThrowIfNull(step);
            ArgumentNullException.ThrowIfNull(step.Head);
            copy[i] = step;
        }

        this.steps = copy;
    }

    /// <inheritdoc />
    public bool CanRepresent(AIContent content)
    {
        ArgumentNullException.ThrowIfNull(content);
        for (int i = 0; i < steps.Length; i++)
        {
            if (steps[i].Head is IVdmContentAwareChoiceHead aware && aware.CanRepresent(content))
                return true;
        }

        return false;
    }

    /// <inheritdoc />
    public async ValueTask<VdmChoiceDecision?> DecideAsync(VdmChoiceContext context, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        bool hasNonText = VdmDecisionMapping.HasNonText(context.Question, context.Options);
        foreach (var step in steps)
        {
            cancellationToken.ThrowIfCancellationRequested();
            context.BeginApplicabilityObservation();
            if (hasNonText && !VdmDecisionMapping.Represents(step.Head, context.Question, context.Options))
            {
                context.ReportNotApplicable(VdmDecisionMetadata.FallbackReasonUnrepresentedContent);
                continue;
            }

            var decision = await step.Head.DecideAsync(context, cancellationToken).ConfigureAwait(false);
            if (decision is null)
                continue;

            bool abstained = decision.Abstained || VdmDecisionMapping.IsNone(decision.Choice);
            if (abstained && step.FallThroughOnAbstention)
                continue;

            if (step.Head is IVdmIdentifiedChoiceHead identified && !string.IsNullOrWhiteSpace(identified.HeadId))
                context.ProducingHeadId = identified.HeadId;
            return decision;
        }

        return null;
    }

    static VdmChoiceHeadStep[] ToSteps(IVdmChoiceHead[] heads)
    {
        ArgumentNullException.ThrowIfNull(heads);
        if (heads.Length == 0)
            throw new ArgumentException("At least one choice head is required.", nameof(heads));

        var steps = new VdmChoiceHeadStep[heads.Length];
        for (int i = 0; i < heads.Length; i++)
        {
            ArgumentNullException.ThrowIfNull(heads[i]);
            steps[i] = new VdmChoiceHeadStep(heads[i]);
        }

        return steps;
    }
}

/// <summary>
/// One step in a <see cref="VdmCompositeChoiceHead"/>.
/// </summary>
/// <param name="Head">The head to consult.</param>
/// <param name="FallThroughOnAbstention">
/// When <c>true</c>, a non-null abstention or <c>none</c> choice tries the next step.
/// When <c>false</c>, that abstention is final. A <c>null</c> result always tries the next step.
/// </param>
public sealed record VdmChoiceHeadStep(IVdmChoiceHead Head, bool FallThroughOnAbstention = false);
