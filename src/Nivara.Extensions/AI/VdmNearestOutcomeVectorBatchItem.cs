using Microsoft.Extensions.AI;

namespace Nivara.AI;

/// <summary>
/// One named nearest-outcome question over a precomputed query vector.
/// A null <see cref="Options"/> uses the client <c>NearestK</c>, <c>MinSupport</c>, and <c>Goal</c>, and does not sample an action.
/// Record equality for <see cref="QueryVector"/> compares the memory region, not the element values.
/// This item is not embedded.
/// </summary>
/// <param name="QueryVector">Precomputed query vector. Region equality, not element equality.</param>
/// <param name="Question">Named question. Its candidates or levels are this item's option set.</param>
/// <param name="Options">Per-item knobs. Null means the client defaults and no epsilon policy.</param>
public sealed record VdmNearestOutcomeVectorBatchItem(
    ReadOnlyMemory<float> QueryVector,
    DecisionQuestion Question,
    VdmDecisionOptions? Options = null);
