namespace Nivara.AI;

/// <summary>
/// A labeled reference embedding used by <see cref="SpaceOpsDecisionClient"/>.
/// The <see cref="Label"/> is matched against requested MEAI candidate/level ids using ordinal comparison.
/// </summary>
/// <param name="Label">The candidate/label id this reference belongs to.</param>
/// <param name="Embedding">The reference embedding vector.</param>
public sealed record SpaceOpsLabeledReference(string Label, ReadOnlyMemory<float> Embedding);
