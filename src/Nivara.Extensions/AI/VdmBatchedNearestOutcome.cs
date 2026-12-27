using Microsoft.Extensions.AI;

namespace Nivara.AI;

/// <summary>
/// One nearest-outcome result from <see cref="VdmDecisionClient.DecideNearestOutcomeBatchAsync"/>.
/// <see cref="Answer"/> is the MEAI answer. <see cref="Decision"/> is the store decision, including a sampled
/// action when epsilon-greedy options requested one. Those two are not aliases.
/// </summary>
/// <param name="Answer">The MEAI answer for this state. A refusal stays <see cref="UnansweredDecisionAnswer"/>.</param>
/// <param name="Decision">The nearest-outcome decision that produced <paramref name="Answer"/>.</param>
public sealed record VdmBatchedNearestOutcome(DecisionAnswer Answer, NearestOutcomeDecision Decision);
