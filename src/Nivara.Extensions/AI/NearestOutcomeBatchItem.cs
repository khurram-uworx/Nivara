namespace Nivara.AI;

/// <summary>
/// One precomputed query in a heterogeneous nearest-outcome batch.
/// A null <see cref="DecisionOptions"/> means no epsilon-greedy policy.
/// Record equality for <see cref="QueryVector"/> compares the memory region, not the element values.
/// </summary>
/// <param name="QueryVector">Precomputed query vector. Region equality, not element equality.</param>
/// <param name="Options">Option ids for this item. Must be non-empty and distinct.</param>
/// <param name="K">Neighbor count for this item.</param>
/// <param name="MinSupport">Support threshold for this item.</param>
/// <param name="Goal"><c>maximize</c> or <c>minimize</c>.</param>
/// <param name="DecisionOptions">Per-item policy. Null means no sampled action.</param>
public sealed record NearestOutcomeVectorBatchItem(
    ReadOnlyMemory<float> QueryVector,
    IReadOnlyList<string> Options,
    int K = 5,
    int MinSupport = 1,
    string Goal = "maximize",
    NearestOutcomeDecisionOptions? DecisionOptions = null);

/// <summary>
/// One state text in a heterogeneous nearest-outcome batch.
/// A null <see cref="DecisionOptions"/> means no epsilon-greedy policy.
/// Identical state texts in one call share one embedding. The comparison is ordinal.
/// </summary>
/// <param name="StateText">Non-empty state text to embed for this item.</param>
/// <param name="Options">Option ids for this item. Must be non-empty and distinct.</param>
/// <param name="K">Neighbor count for this item.</param>
/// <param name="MinSupport">Support threshold for this item.</param>
/// <param name="Goal"><c>maximize</c> or <c>minimize</c>.</param>
/// <param name="DecisionOptions">Per-item policy. Null means no sampled action.</param>
public sealed record NearestOutcomeTextBatchItem(
    string StateText,
    IReadOnlyList<string> Options,
    int K = 5,
    int MinSupport = 1,
    string Goal = "maximize",
    NearestOutcomeDecisionOptions? DecisionOptions = null);
