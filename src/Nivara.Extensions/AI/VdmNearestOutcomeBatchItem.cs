using Microsoft.Extensions.AI;

namespace Nivara.AI;

/// <summary>
/// One named nearest-outcome question in a heterogeneous client batch.
/// A null <see cref="Options"/> uses the client <c>NearestK</c>, <c>MinSupport</c>, and <c>Goal</c>, and does not sample an action.
/// Duplicate <see cref="DecisionQuestion.Id"/> values are allowed. Results are correlated by input order, not by id.
/// </summary>
/// <param name="StateText">Non-empty state text for this question.</param>
/// <param name="Question">Named question. Its candidates or levels are this item's option set.</param>
/// <param name="Options">Per-item knobs. Null means the client defaults and no epsilon policy.</param>
public sealed record VdmNearestOutcomeBatchItem(
    string StateText,
    DecisionQuestion Question,
    VdmDecisionOptions? Options = null);
