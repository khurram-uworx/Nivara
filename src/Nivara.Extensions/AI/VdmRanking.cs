namespace Nivara.AI;

/// <summary>
/// One candidate row in a deterministic pointwise ranking produced by
/// <see cref="VdmRanking.RankCandidates(System.Collections.Generic.IReadOnlyList{string}, System.ReadOnlySpan{double})"/>.
/// </summary>
/// <param name="CandidateId">Distinct, non-empty caller-supplied candidate identifier.</param>
/// <param name="Score">Raw caller-supplied per-row score (for example, that row's selected option probability); never rewritten.</param>
/// <param name="RankWeight">Convenience normalization of <paramref name="Score"/> by the sum of scores (uniform when all scores are zero); not a posterior over candidates.</param>
public sealed record RankedCandidate(string CandidateId, double Score, double RankWeight);

/// <summary>
/// Result of <see cref="VdmRanking.RankCandidates(System.Collections.Generic.IReadOnlyList{string}, System.ReadOnlySpan{double})"/>.
/// </summary>
/// <param name="Candidates">Candidates ordered by descending raw score, with ties broken by ordinal candidate id.</param>
/// <param name="Semantics">Explicit non-posterior semantics statement.</param>
public sealed record CandidateRankingResult(
    IReadOnlyList<RankedCandidate> Candidates,
    string Semantics = VdmRanking.DefaultSemantics);

/// <summary>
/// Deterministic pointwise ranking helper over caller-supplied per-row candidate scores.
/// Per-row scores are not a distribution over candidates and are not a posterior: candidate
/// ranking treats each row independently, does not model mutual exclusivity, and does not add a
/// <c>none</c>/abstention option. Callers own option-set, scorer, and temperature consistency and
/// decide whether to exclude abstaining rows before ranking.
/// </summary>
/// <remarks>
/// The 1 to 512 candidate cap is intentional. <see cref="CandidateRankingResult"/> materializes the
/// full order, and the batch decision producer is capped below that. There is no streaming or paged
/// ranking overload and no head or probability-map scorer. <see cref="VdmChoiceDecision.Probabilities"/>
/// is a softmax over one row's options, not a candidate-id to score map; do not pass it here.
/// </remarks>
public static class VdmRanking
{
    /// <summary>
    /// Maximum candidate count accepted by every <c>RankCandidates</c> overload.
    /// The cap is intentional: the result materializes the full order, and there is no streaming path above it.
    /// </summary>
    public const int MaxCandidates = 512;

    /// <summary>Explicit semantics statement attached to every <see cref="CandidateRankingResult"/>.</summary>
    public const string DefaultSemantics = "Pointwise ranking over per-row candidate scores; per-row probabilities are not a distribution over candidates, rank weights are a convenience normalization, and neither is a posterior.";

    /// <summary>
    /// Ranks candidate rows by descending per-row score, breaking ties by ordinal candidate id.
    /// </summary>
    /// <param name="candidateIds">Distinct, non-empty candidate identifiers (1 to 512).</param>
    /// <param name="scores">One finite, non-negative per-row score per candidate (for example, the selected option probability for that row).</param>
    /// <returns>The deterministic ranking. <see cref="RankedCandidate.RankWeight"/> is a convenience normalization only (uniform when all scores are zero) and is not a posterior.</returns>
    /// <remarks>
    /// The 512-candidate cap is intentional. There is no streaming or paged overload. List overloads delegate here, so they cannot accept a larger set or a choice-head probability map.
    /// </remarks>
    public static CandidateRankingResult RankCandidates(IReadOnlyList<string> candidateIds, ReadOnlySpan<double> scores)
    {
        ArgumentNullException.ThrowIfNull(candidateIds);
        int count = candidateIds.Count;
        if (count < 1)
            throw new ArgumentException("At least one candidate is required.", nameof(candidateIds));
        if (count > MaxCandidates)
            throw new ArgumentOutOfRangeException(nameof(candidateIds), count, $"At most {MaxCandidates} candidates are supported.");
        if (scores.Length != count)
            throw new ArgumentException($"Score count {scores.Length} does not match candidate count {count}.", nameof(scores));

        var seen = new HashSet<string>(StringComparer.Ordinal);
        double maxScore = 0d;
        for (int i = 0; i < count; i++)
        {
            string candidateId = candidateIds[i];
            if (string.IsNullOrWhiteSpace(candidateId))
                throw new ArgumentException("Candidate id must not be empty.", nameof(candidateIds));
            if (!seen.Add(candidateId))
                throw new ArgumentException($"Duplicate candidate id '{candidateId}' is not allowed.", nameof(candidateIds));

            double score = scores[i];
            if (!double.IsFinite(score) || score < 0d)
                throw new ArgumentOutOfRangeException(nameof(scores), score, "Candidate scores must be finite and non-negative.");
            if (score > maxScore)
                maxScore = score;
        }

        double scaledSum = 0d;
        if (maxScore > 0d)
        {
            for (int i = 0; i < count; i++)
                scaledSum += scores[i] / maxScore;
        }

        var entries = new (string CandidateId, double Score)[count];
        for (int i = 0; i < count; i++)
            entries[i] = (candidateIds[i], scores[i]);

        Array.Sort(entries, static (left, right) =>
        {
            int byScore = right.Score.CompareTo(left.Score);
            return byScore != 0 ? byScore : StringComparer.Ordinal.Compare(left.CandidateId, right.CandidateId);
        });

        double uniform = 1d / count;
        var ranked = new RankedCandidate[count];
        for (int i = 0; i < count; i++)
        {
            var (candidateId, score) = entries[i];
            double rankWeight = maxScore > 0d ? (score / maxScore) / scaledSum : uniform;
            ranked[i] = new RankedCandidate(candidateId, score, rankWeight);
        }

        return new CandidateRankingResult(ranked, DefaultSemantics);
    }

    /// <summary>
    /// Ranks candidate rows by descending per-row score, breaking ties by ordinal candidate id.
    /// </summary>
    /// <param name="candidateIds">Distinct, non-empty candidate identifiers (1 to 512).</param>
    /// <param name="scores">One finite, non-negative per-row score per candidate.</param>
    /// <returns>The same ranking as <see cref="RankCandidates(IReadOnlyList{string}, ReadOnlySpan{double})"/>. <see cref="RankedCandidate.RankWeight"/> is a convenience normalization only and is not a posterior.</returns>
    /// <remarks>
    /// Copies at most 512 scores and delegates to the span overload, so order, raw score, rank weight, and semantics match it. There is no streaming path and this does not accept a choice-head probability map.
    /// </remarks>
    public static CandidateRankingResult RankCandidates(IReadOnlyList<string> candidateIds, IReadOnlyList<double> scores)
    {
        ArgumentNullException.ThrowIfNull(candidateIds);
        ArgumentNullException.ThrowIfNull(scores);
        int count = candidateIds.Count;
        if (count < 1 || count > MaxCandidates)
            return RankCandidates(candidateIds, ReadOnlySpan<double>.Empty);

        if (scores.Count != count)
            throw new ArgumentException($"Score count {scores.Count} does not match candidate count {count}.", nameof(scores));

        Span<double> buffer = stackalloc double[count];
        for (int i = 0; i < count; i++)
            buffer[i] = scores[i];
        return RankCandidates(candidateIds, buffer);
    }

    /// <summary>
    /// Ranks candidate rows by descending per-row score, breaking ties by ordinal candidate id.
    /// </summary>
    /// <param name="candidateIds">Distinct, non-empty candidate identifiers (1 to 512).</param>
    /// <param name="scores">One finite, non-negative per-row score per candidate. Each value is promoted to <see cref="double"/> exactly.</param>
    /// <returns>The same ranking as <see cref="RankCandidates(IReadOnlyList{string}, ReadOnlySpan{double})"/> called with the promoted scores. <see cref="RankedCandidate.RankWeight"/> is a convenience normalization only and is not a posterior.</returns>
    /// <remarks>
    /// Copies at most 512 promoted scores and delegates to the span overload. There is no streaming path and this does not accept a choice-head probability map.
    /// </remarks>
    public static CandidateRankingResult RankCandidates(IReadOnlyList<string> candidateIds, IReadOnlyList<float> scores)
    {
        ArgumentNullException.ThrowIfNull(candidateIds);
        ArgumentNullException.ThrowIfNull(scores);
        int count = candidateIds.Count;
        if (count < 1 || count > MaxCandidates)
            return RankCandidates(candidateIds, ReadOnlySpan<double>.Empty);

        if (scores.Count != count)
            throw new ArgumentException($"Score count {scores.Count} does not match candidate count {count}.", nameof(scores));

        Span<double> buffer = stackalloc double[count];
        for (int i = 0; i < count; i++)
            buffer[i] = scores[i];
        return RankCandidates(candidateIds, buffer);
    }
}
