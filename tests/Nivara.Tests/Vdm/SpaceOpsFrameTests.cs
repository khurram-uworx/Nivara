using Nivara.AI;
using Nivara.Exceptions;
using Nivara.Expressions;
using Nivara.Operations;
using NUnit.Framework;

namespace Nivara.Tests.Vdm;

[TestFixture]
public class SpaceOpsFrameTests
{
    const string Embedding = "Embedding";

    static float[] Flatten(params float[][] vectors)
    {
        int width = vectors.Sum(vector => vector.Length);
        var result = new float[width];
        int offset = 0;
        foreach (var vector in vectors)
        {
            vector.CopyTo(result, offset);
            offset += vector.Length;
        }

        return result;
    }

    static ReadOnlyMemory<float>[] Memories(params float[][] vectors)
    {
        var result = new ReadOnlyMemory<float>[vectors.Length];
        for (int i = 0; i < vectors.Length; i++)
            result[i] = vectors[i];

        return result;
    }

    static NivaraFrame EmbeddingFrame(params float[]?[] vectors)
    {
        var values = new float[vectors.Length][];
        for (int i = 0; i < vectors.Length; i++)
            values[i] = vectors[i]!;

        return NivaraFrame.Create((Embedding, (IColumn)NivaraColumn.Create(values)));
    }

    static NivaraFrame EmbeddingFrameWithMeta(params float[]?[] vectors)
    {
        var values = new float[vectors.Length][];
        var ids = new int[vectors.Length];
        var tags = new string[vectors.Length];
        for (int i = 0; i < vectors.Length; i++)
        {
            values[i] = vectors[i]!;
            ids[i] = i * 10;
            tags[i] = $"row-{i}";
        }

        return NivaraFrame.Create(
            ("Id", (IColumn)NivaraColumn.Create(ids)),
            (Embedding, (IColumn)NivaraColumn.Create(values)),
            ("Tag", (IColumn)NivaraColumn.Create(tags)));
    }

    static NivaraFrame ReferenceFrame(float[][] vectors, params string[] labels) =>
        NivaraFrame.Create(
            (Embedding, (IColumn)NivaraColumn.Create(vectors)),
            ("Label", (IColumn)NivaraColumn.Create(labels)));

    static void AssertDoublesMatch(IReadOnlyList<double> actual, IReadOnlyList<double> expected)
    {
        Assert.That(actual.Count, Is.EqualTo(expected.Count));
        for (int i = 0; i < expected.Count; i++)
            Assert.That(actual[i], Is.EqualTo(expected[i]), $"index {i}");
    }

    static void AssertDoublesMatch(KnnOutlierScoresResult actual, KnnOutlierScoresResult expected) =>
        AssertDoublesMatch(actual.Scores, expected.Scores);

    static void AssertDoublesMatch(LeaveOneOutCentroidDistancesResult actual, LeaveOneOutCentroidDistancesResult expected) =>
        AssertDoublesMatch(actual.Distances, expected.Distances);

    static void AssertMembershipMatches(MembershipResult actual, MembershipResult expected)
    {
        Assert.That(actual.IsMember, Is.EqualTo(expected.IsMember));
        Assert.That(actual.Distance, Is.EqualTo(expected.Distance));
        Assert.That(actual.ReferenceCutoff, Is.EqualTo(expected.ReferenceCutoff));
        Assert.That(actual.K, Is.EqualTo(expected.K));
        Assert.That(actual.Quantile, Is.EqualTo(expected.Quantile));
    }

    static void AssertNearestReferenceMatches(NearestReferenceResult actual, NearestReferenceResult expected)
    {
        Assert.That(actual.Label, Is.EqualTo(expected.Label));
        Assert.That(actual.LabelIndex, Is.EqualTo(expected.LabelIndex));
        Assert.That(actual.Margin, Is.EqualTo(expected.Margin));
        Assert.That(actual.BestScore, Is.EqualTo(expected.BestScore));
        Assert.That(actual.SecondBestScore, Is.EqualTo(expected.SecondBestScore));
    }

    static void AssertPopulationShiftMatches(PopulationShiftResult actual, PopulationShiftResult expected)
    {
        Assert.That(actual.Shifted, Is.EqualTo(expected.Shifted));
        Assert.That(actual.PValue, Is.EqualTo(expected.PValue));
        Assert.That(actual.EffectSize, Is.EqualTo(expected.EffectSize));
        Assert.That(actual.Permutations, Is.EqualTo(expected.Permutations));
        Assert.That(actual.Bandwidth, Is.EqualTo(expected.Bandwidth));
        Assert.That(actual.Alpha, Is.EqualTo(expected.Alpha));
        Assert.That(actual.Semantics, Is.EqualTo(expected.Semantics));
    }

    // ── Flat row-major overloads ───────────────────────────────────

    [Test]
    public void LeaveOneOutCentroidDistances_Flat_MatchListOverloadExactly()
    {
        float[][] vectors = [[0f, 0f], [2f, 0f], [0f, 2f], [0f, 0f]];
        var expected = SpaceOps.LeaveOneOutCentroidDistances(Memories(vectors));

        var actual = SpaceOps.LeaveOneOutCentroidDistances(Flatten(vectors), 4, 2);

        AssertDoublesMatch(actual, expected);
        Assert.That(actual.Distances[0], Is.EqualTo(8d / 9d));
    }

    [Test]
    public void LeaveOneOutCentroidDistances_Flat_CanceledToken_ThrowsOperationCanceled()
    {
        using var cts = new CancellationTokenSource();
        cts.Cancel();

        Assert.That(
            () => SpaceOps.LeaveOneOutCentroidDistances(Flatten([0f, 0f], [1f, 0f], [0f, 1f]), 3, 2, cts.Token),
            Throws.TypeOf<OperationCanceledException>());
    }

    [Test]
    public void KnnOutlierScores_Flat_MatchListOverloadExactly()
    {
        float[][] vectors = [[0f], [1f], [2f], [10f], [0f]];
        var expectedK1 = SpaceOps.KnnOutlierScores(Memories(vectors), k: 1);
        var expectedK2 = SpaceOps.KnnOutlierScores(Memories(vectors), k: 2);

        var flatK1 = SpaceOps.KnnOutlierScores(Flatten(vectors), 5, 1, k: 1);
        var flatK2 = SpaceOps.KnnOutlierScores(Flatten(vectors), 5, 1, k: 2);

        AssertDoublesMatch(flatK1, expectedK1);
        AssertDoublesMatch(flatK2, expectedK2);
    }

    [Test]
    public void KnnOutlierScores_Flat_AboveMatrixThreshold_MatchListOverloadExactly()
    {
        const int count = 4097;
        var values = new float[count * 2];
        for (int i = 0; i < count; i++)
        {
            values[i * 2] = i % 3;
            values[i * 2 + 1] = i % 5;
        }

        var vectors = new ReadOnlyMemory<float>[count];
        for (int i = 0; i < count; i++)
            vectors[i] = values.AsMemory(i * 2, 2);

        var expected = SpaceOps.KnnOutlierScores(vectors, k: 1);
        var actual = SpaceOps.KnnOutlierScores(values, count, 2, k: 1);

        AssertDoublesMatch(actual, expected);
    }

    [Test]
    public void MembershipByKnnDistance_Flat_MatchListOverloadExactly()
    {
        float[][] members = [[1f, 0f], [0f, 1f], [0f, 0f], [0.9f, 0.1f]];
        float[] candidate = [1f, 0f];

        var expected = SpaceOps.MembershipByKnnDistance(candidate, Memories(members), quantile: 0.5);
        var actual = SpaceOps.MembershipByKnnDistance(candidate, Flatten(members), 4, 2, quantile: 0.5);

        AssertMembershipMatches(actual, expected);
        Assert.That(actual.K, Is.EqualTo(3));
    }

    [Test]
    public void NearestReference_Flat_MatchListOverloadExactly()
    {
        float[][] references = [[1f, 0f], [0f, 1f], [0.9f, 0.1f]];
        int[] labelIndices = [0, 1, 0];
        string[] labels = ["alpha", "beta"];
        float[] query = [1f, 0f];

        foreach (var distance in new[]
                 {
                     VectorDistance.Cosine,
                     VectorDistance.DotProduct,
                     VectorDistance.SquaredEuclidean
                 })
        {
            var expected = SpaceOps.NearestReference(query, labelIndices, Memories(references), labels, distance);
            var actual = SpaceOps.NearestReference(query, labelIndices, Flatten(references), 3, 2, labels, distance);
            AssertNearestReferenceMatches(actual, expected);
        }
    }

    [Test]
    public void PopulationShiftRbfMmd_Flat_MatchListOverloadExactly()
    {
        float[][] a = [[0f, 0f], [0.1f, 0f], [0f, 0.1f]];
        float[][] b = [[5f, 5f], [5.1f, 5f], [5f, 5.1f]];

        var expected = SpaceOps.PopulationShiftRbfMmd(
            Memories(a),
            Memories(b),
            bandwidth: 1.5,
            permutations: 39,
            seed: 42,
            alpha: 0.05);
        var actual = SpaceOps.PopulationShiftRbfMmd(
            Flatten(a),
            3,
            Flatten(b),
            3,
            2,
            bandwidth: 1.5,
            permutations: 39,
            seed: 42,
            alpha: 0.05);

        AssertPopulationShiftMatches(actual, expected);
        Assert.That(actual.Shifted, Is.True);
    }

    [Test]
    public void FlatOverloads_InvalidShapeOrValues_ThrowClearErrors()
    {
        float[] flat = [0f, 1f, 2f, 3f];

        Assert.That(() => SpaceOps.LeaveOneOutCentroidDistances(flat, 1, 2),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("rowCount"));
        Assert.That(() => SpaceOps.LeaveOneOutCentroidDistances(flat, 2, 0),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("dimension"));
        Assert.That(() => SpaceOps.LeaveOneOutCentroidDistances(flat.AsSpan(0, 3), 2, 2),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("rowMajorVectors"));
        Assert.That(() => SpaceOps.LeaveOneOutCentroidDistances([0f, float.NaN, 2f, 3f], 2, 2),
            Throws.ArgumentException.With.Message.Contains("finite"));

        Assert.That(() => SpaceOps.KnnOutlierScores([0f, float.PositiveInfinity], 2, 1, k: 1),
            Throws.ArgumentException.With.Message.Contains("finite"));
        Assert.That(() => SpaceOps.KnnOutlierScores(flat.AsSpan(0, 3), 2, 2, k: 1),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("rowMajorVectors"));

        float[] candidate = [1f, 0f];
        Assert.That(() => SpaceOps.MembershipByKnnDistance(candidate, flat, 1, 2),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("memberCount"));
        Assert.That(() => SpaceOps.MembershipByKnnDistance(candidate, flat.AsSpan(0, 3), 2, 2),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("rowMajorMembers"));
        Assert.That(() => SpaceOps.MembershipByKnnDistance([1f, 0f, 0f], flat, 2, 2),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("candidate"));
        Assert.That(() => SpaceOps.MembershipByKnnDistance(candidate, flat, 2, 2, quantile: 1.5),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("quantile"));
        Assert.That(() => SpaceOps.MembershipByKnnDistance(candidate, flat, 2, 2, k: 2),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("k"));

        string[] labels = ["alpha", "beta"];
        int[] labelIndices = [0, 1];
        Assert.That(() => SpaceOps.NearestReference(candidate, labelIndices, flat.AsSpan(0, 3), 2, 2, labels),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("rowMajorReferences"));
        Assert.That(() => SpaceOps.NearestReference([1f, 0f, 0f], labelIndices, flat, 2, 2, labels),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("query"));
        Assert.That(() => SpaceOps.NearestReference(candidate, labelIndices, flat, 2, 2, ["only"]),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("labels"));

        Assert.That(() => SpaceOps.PopulationShiftRbfMmd(flat, 1, flat, 2, 2, permutations: 19),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("rowCountA"));
        Assert.That(() => SpaceOps.PopulationShiftRbfMmd(flat, 2, flat, 1, 2, permutations: 19),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("rowCountB"));
        Assert.That(() => SpaceOps.PopulationShiftRbfMmd(flat.AsSpan(0, 3), 2, flat, 2, 2, permutations: 19),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("rowMajorA"));
        Assert.That(() => SpaceOps.PopulationShiftRbfMmd(flat, 2, flat.AsSpan(0, 3), 2, 2, permutations: 19),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("rowMajorB"));
        Assert.That(() => SpaceOps.PopulationShiftRbfMmd(flat, 2, flat, 2, 2, bandwidth: 0d, permutations: 19),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("bandwidth"));
    }

    // ── Frame adapters: parity and shape ──────────────────────────

    [Test]
    public void KnnOutlierScores_FrameWithMetaColumns_MatchesListOverloadExactly()
    {
        float[][] vectors = [[0f], [1f], [2f], [10f]];
        using var frame = EmbeddingFrameWithMeta(vectors[0], vectors[1], vectors[2], vectors[3]);
        var expected = SpaceOps.KnnOutlierScores(Memories(vectors), k: 1);

        var actual = frame.KnnOutlierScores(k: 1);

        AssertDoublesMatch(actual, expected);
        Assert.That(frame.ColumnNames, Is.EqualTo(new[] { "Id", Embedding, "Tag" }));
    }

    [Test]
    public void KnnOutlierScores_SlicedAndFilteredFrames_MatchListOverloadExactly()
    {
        float[][] vectors =
        [
            [0f, 0f],
            [2f, 0f],
            [0f, 2f],
            [0f, 0f],
            [5f, 5f],
            [2f, 0f]
        ];
        using var frame = EmbeddingFrameWithMeta(vectors[0], vectors[1], vectors[2], vectors[3], vectors[4], vectors[5]);
        using var sliced = frame.Slice(1, 4);
        using var filtered = frame.FilterByMask(NivaraColumn.Create(new[] { true, false, true, false, true, true }));

        var slicedExpected = SpaceOps.KnnOutlierScores(
            Memories(vectors[1], vectors[2], vectors[3], vectors[4]),
            k: 1);
        var filteredExpected = SpaceOps.KnnOutlierScores(
            Memories(vectors[0], vectors[2], vectors[4], vectors[5]),
            k: 1);

        AssertDoublesMatch(sliced.KnnOutlierScores(k: 1), slicedExpected);
        AssertDoublesMatch(filtered.KnnOutlierScores(k: 1), filteredExpected);
    }

    [Test]
    public void KnnOutlierScores_ExplicitDimension_OverridesInference()
    {
        float[][] vectors = [[0f, 0f], [1f, 0f], [0f, 1f]];
        using var frame = EmbeddingFrame(vectors[0], vectors[1], vectors[2]);
        var expected = SpaceOps.KnnOutlierScores(Flatten(vectors), 3, 2, k: 1);

        var actual = frame.KnnOutlierScores(k: 1, dimension: 2);

        AssertDoublesMatch(actual, expected);

        Assert.That(() => frame.KnnOutlierScores(k: 1, dimension: 3),
            Throws.InvalidOperationException.With.Message.Contains("Row 0")
                .And.Message.Contains("Embedding")
                .And.Message.Contains("dimensions"));
        Assert.That(() => frame.KnnOutlierScores(k: 1, dimension: 0),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("dimension"));
    }

    [Test]
    public void LeaveOneOutCentroidDistances_FrameWithMetaColumns_MatchesListOverloadExactly()
    {
        float[][] vectors = [[0f, 0f], [2f, 0f], [0f, 2f], [0f, 0f]];
        using var frame = EmbeddingFrameWithMeta(vectors[0], vectors[1], vectors[2], vectors[3]);
        var expected = SpaceOps.LeaveOneOutCentroidDistances(Memories(vectors));

        var actual = frame.LeaveOneOutCentroidDistances();

        AssertDoublesMatch(actual, expected);
        Assert.That(frame.ColumnNames, Is.EqualTo(new[] { "Id", Embedding, "Tag" }));
    }

    [Test]
    public void LeaveOneOutCentroidDistances_SlicedAndFilteredFrames_MatchListOverloadExactly()
    {
        float[][] vectors =
        [
            [0f, 0f],
            [2f, 0f],
            [0f, 2f],
            [0f, 0f],
            [5f, 5f],
            [2f, 0f]
        ];
        using var frame = EmbeddingFrameWithMeta(vectors[0], vectors[1], vectors[2], vectors[3], vectors[4], vectors[5]);
        using var sliced = frame.Slice(1, 4);
        using var filtered = frame.FilterByMask(NivaraColumn.Create(new[] { true, false, true, false, true, true }));

        var slicedExpected = SpaceOps.LeaveOneOutCentroidDistances(
            Memories(vectors[1], vectors[2], vectors[3], vectors[4]));
        var filteredExpected = SpaceOps.LeaveOneOutCentroidDistances(
            Memories(vectors[0], vectors[2], vectors[4], vectors[5]));

        AssertDoublesMatch(sliced.LeaveOneOutCentroidDistances(), slicedExpected);
        AssertDoublesMatch(filtered.LeaveOneOutCentroidDistances(), filteredExpected);
    }

    [Test]
    public void LeaveOneOutCentroidDistances_ExplicitDimension_OverridesInference()
    {
        float[][] vectors = [[0f, 0f], [1f, 0f], [0f, 1f]];
        using var frame = EmbeddingFrame(vectors[0], vectors[1], vectors[2]);
        var expected = SpaceOps.LeaveOneOutCentroidDistances(Flatten(vectors), 3, 2);

        var actual = frame.LeaveOneOutCentroidDistances(dimension: 2);

        AssertDoublesMatch(actual, expected);

        Assert.That(() => frame.LeaveOneOutCentroidDistances(dimension: 3),
            Throws.InvalidOperationException.With.Message.Contains("Row 0")
                .And.Message.Contains("Embedding")
                .And.Message.Contains("dimensions"));
        Assert.That(() => frame.LeaveOneOutCentroidDistances(dimension: 0),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("dimension"));
    }

    [Test]
    public void FrameAdapters_NonFiniteVectorOrInvalidK_ThrowClearErrors()
    {
        using var frame = EmbeddingFrame([0f, 0f], [float.NaN, 0f], [0f, 0f]);

        Assert.That(() => frame.KnnOutlierScores(k: 1),
            Throws.ArgumentException.With.Message.Contains("finite"));
        Assert.That(() => frame.KnnOutlierScores(k: 0),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("k"));
        Assert.That(() => frame.MembershipByKnnDistance(Embedding, [1f, 0f], k: 1),
            Throws.ArgumentException.With.Message.Contains("finite"));
        Assert.That(() => frame.NearestReference(Embedding, "Label", [1f, 0f]),
            Throws.TypeOf<ColumnNotFoundException>().With.Message.Contains("Label"));
        Assert.That(() => frame.LeaveOneOutCentroidDistances(),
            Throws.ArgumentException.With.Message.Contains("finite"));
    }

    [Test]
    public void FrameAdapters_MissingOrMistypedEmbeddingColumn_ThrowClearErrors()
    {
        using var noColumn = NivaraFrame.Create(("Other", (IColumn)NivaraColumn.Create(new[] { 1, 2 })));
        using var mistyped = NivaraFrame.Create((Embedding, (IColumn)NivaraColumn.Create(new[] { 1f, 2f })));

        Assert.That(() => noColumn.KnnOutlierScores(),
            Throws.TypeOf<ColumnNotFoundException>().With.Message.Contains(Embedding));
        Assert.That(() => mistyped.KnnOutlierScores(),
            Throws.TypeOf<ColumnTypeMismatchException>().With.Message.Contains(Embedding));
        Assert.That(() => ((NivaraFrame)null!).KnnOutlierScores(),
            Throws.ArgumentNullException.With.Property("ParamName").EqualTo("frame"));
        Assert.That(() => noColumn.KnnOutlierScores(" "),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("embeddingColumnName"));

        Assert.That(() => noColumn.LeaveOneOutCentroidDistances(),
            Throws.TypeOf<ColumnNotFoundException>().With.Message.Contains(Embedding));
        Assert.That(() => mistyped.LeaveOneOutCentroidDistances(),
            Throws.TypeOf<ColumnTypeMismatchException>().With.Message.Contains(Embedding));
        Assert.That(() => ((NivaraFrame)null!).LeaveOneOutCentroidDistances(),
            Throws.ArgumentNullException.With.Property("ParamName").EqualTo("frame"));
        Assert.That(() => noColumn.LeaveOneOutCentroidDistances(" "),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("embeddingColumnName"));
    }

    [Test]
    public void FrameAdapters_EmptyOrSingleRowFrames_ThrowAtLeastTwoRows()
    {
        using var empty = NivaraFrame.Create(
            (Embedding, (IColumn)NivaraColumn.Create(Array.Empty<float[]>())));
        using var single = EmbeddingFrame([1f, 0f]);

        Assert.That(() => empty.KnnOutlierScores(),
            Throws.ArgumentException.With.Message.Contains("at least two rows"));
        Assert.That(() => single.KnnOutlierScores(k: 1),
            Throws.ArgumentException.With.Message.Contains("at least two rows"));
        Assert.That(() => empty.LeaveOneOutCentroidDistances(),
            Throws.ArgumentException.With.Message.Contains("at least two rows"));
        Assert.That(() => single.LeaveOneOutCentroidDistances(),
            Throws.ArgumentException.With.Message.Contains("at least two rows"));
        Assert.That(() => empty.MembershipByKnnDistance(Embedding, [1f, 0f]),
            Throws.ArgumentException.With.Message.Contains("at least two members"));
        Assert.That(() => empty.PopulationShiftRbfMmd(single),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("populationA"));
        Assert.That(() => single.PopulationShiftRbfMmd(empty),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("populationA"));
        using var twoRows = EmbeddingFrame([1f, 0f], [2f, 0f]);
        Assert.That(() => twoRows.PopulationShiftRbfMmd(empty),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("populationB"));
    }

    [Test]
    public void FrameAdapters_Cancellation_ThrowsOperationCanceled()
    {
        using var frame = EmbeddingFrame([0f, 0f], [1f, 0f], [0f, 1f]);
        using var canceled = new CancellationTokenSource();
        canceled.Cancel();

        Assert.That(() => frame.KnnOutlierScores(k: 1, cancellationToken: canceled.Token),
            Throws.TypeOf<OperationCanceledException>());
        Assert.That(() => frame.MembershipByKnnDistance(
                Embedding,
                [1f, 0f],
                k: 1,
                cancellationToken: canceled.Token),
            Throws.TypeOf<OperationCanceledException>());
        Assert.That(() => frame.LeaveOneOutCentroidDistances(cancellationToken: canceled.Token),
            Throws.TypeOf<OperationCanceledException>());
    }

    // ── Null policy ────────────────────────────────────────────────

    [Test]
    public void KnnOutlierScores_NullEmbeddingWithoutPolicy_ThrowsAndNamesRowAndPolicy()
    {
        using var frame = EmbeddingFrame([1f, 0f], null, [0f, 1f], [2f, 0f]);

        var exception = Assert.Throws<InvalidOperationException>(() => frame.KnnOutlierScores(k: 1));

        Assert.That(exception!.Message, Does.Contain("Row 1"));
        Assert.That(exception.Message, Does.Contain($"column '{Embedding}'"));
        Assert.That(exception.Message, Does.Contain("nullReplacement"));
    }

    [Test]
    public void KnnOutlierScores_NullEmbeddingWithPolicy_UsesReplacementInsteadOfZeroFill()
    {
        using var frame = EmbeddingFrame([1f, 0f], null, [0f, 1f], [2f, 0f]);
        var calls = new List<(int Row, int Dimension)>();

        var zeroFill = frame.KnnOutlierScores(
            k: 1,
            nullReplacement: (row, dimension) =>
            {
                calls.Add((row, dimension));
                return new float[] { 0f, 0f };
            });
        var otherFill = frame.KnnOutlierScores(k: 1, nullReplacement: (_, _) => new float[] { 5f, 5f });
        var expectedZero = SpaceOps.KnnOutlierScores(
            Memories([1f, 0f], [0f, 0f], [0f, 1f], [2f, 0f]),
            k: 1);

        AssertDoublesMatch(zeroFill, expectedZero);
        Assert.That(calls, Is.EqualTo(new[] { (1, 2) }));
        Assert.That(otherFill.Scores[1], Is.Not.EqualTo(zeroFill.Scores[1]));
    }

    [Test]
    public void NullEmbeddingReplacement_InvalidResult_ThrowsClearErrors()
    {
        using var frame = EmbeddingFrame([1f, 0f], null, [0f, 1f]);

        Assert.That(
            () => frame.KnnOutlierScores(k: 1, nullReplacement: (_, _) => new float[] { 1f }),
            Throws.InvalidOperationException.With.Message.Contains("row 1")
                .And.Message.Contains("length 1")
                .And.Message.Contains("expected 2"));
        Assert.That(
            () => frame.KnnOutlierScores(k: 1, nullReplacement: (_, _) => null!),
            Throws.InvalidOperationException.With.Message.Contains("row 1")
                .And.Message.Contains("null"));
    }

    [Test]
    public void AllNullEmbeddings_WithoutExplicitDimension_ThrowsRequiresDimension()
    {
        using var frame = EmbeddingFrame(null, null, null);
        using var good = EmbeddingFrame([0f, 0f], [1f, 0f]);

        Assert.That(() => frame.KnnOutlierScores(k: 1),
            Throws.InvalidOperationException.With.Message.Contains("no non-null embedding")
                .And.Message.Contains("dimension"));
        Assert.That(
            () => frame.PopulationShiftRbfMmd(good, permutations: 19),
            Throws.InvalidOperationException.With.Message.Contains("population A")
                .And.Message.Contains("no non-null embedding")
                .And.Message.Contains("dimension"));
        Assert.That(
            () => good.PopulationShiftRbfMmd(frame, permutations: 19),
            Throws.InvalidOperationException.With.Message.Contains("population B")
                .And.Message.Contains("Row 0")
                .And.Message.Contains("null embedding")
                .And.Message.Contains("nullReplacement"));
    }

    [Test]
    public void AllNullEmbeddings_WithExplicitDimensionAndReplacement_ComputesScores()
    {
        using var frame = EmbeddingFrame(null, null, null);
        var replacementCalls = new List<int>();
        NullEmbeddingReplacement replacement = (row, dimension) =>
        {
            replacementCalls.Add(row);
            Assert.That(dimension, Is.EqualTo(2));
            return new float[] { row, 0f };
        };

        var scores = frame.KnnOutlierScores(k: 1, dimension: 2, nullReplacement: replacement);

        AssertDoublesMatch(scores, SpaceOps.KnnOutlierScores(
            Memories([0f, 0f], [1f, 0f], [2f, 0f]),
            k: 1));
        Assert.That(replacementCalls, Is.EqualTo(new[] { 0, 1, 2 }));
    }

    [Test]
    public void LeaveOneOutCentroidDistances_NullEmbeddingWithoutPolicy_ThrowsAndNamesRowAndPolicy()
    {
        using var frame = EmbeddingFrame([1f, 0f], null, [0f, 1f], [2f, 0f]);

        var exception = Assert.Throws<InvalidOperationException>(() => frame.LeaveOneOutCentroidDistances());

        Assert.That(exception!.Message, Does.Contain("Row 1"));
        Assert.That(exception.Message, Does.Contain($"column '{Embedding}'"));
        Assert.That(exception.Message, Does.Contain("nullReplacement"));
    }

    [Test]
    public void LeaveOneOutCentroidDistances_NullEmbeddingWithPolicy_UsesReplacementInsteadOfZeroFill()
    {
        using var frame = EmbeddingFrame([1f, 0f], null, [0f, 1f], [2f, 0f]);
        var calls = new List<(int Row, int Dimension)>();

        var zeroFill = frame.LeaveOneOutCentroidDistances(
            nullReplacement: (row, dimension) =>
            {
                calls.Add((row, dimension));
                return new float[] { 0f, 0f };
            });
        var otherFill = frame.LeaveOneOutCentroidDistances(nullReplacement: (_, _) => new float[] { 5f, 5f });
        var expectedZero = SpaceOps.LeaveOneOutCentroidDistances(
            Memories([1f, 0f], [0f, 0f], [0f, 1f], [2f, 0f]));

        AssertDoublesMatch(zeroFill, expectedZero);
        Assert.That(calls, Is.EqualTo(new[] { (1, 2) }));
        Assert.That(otherFill.Distances[1], Is.Not.EqualTo(zeroFill.Distances[1]));
    }

    [Test]
    public void LeaveOneOutCentroidDistances_NullEmbeddingReplacement_InvalidResult_ThrowsClearErrors()
    {
        using var frame = EmbeddingFrame([1f, 0f], null, [0f, 1f]);

        Assert.That(
            () => frame.LeaveOneOutCentroidDistances(nullReplacement: (_, _) => new float[] { 1f }),
            Throws.InvalidOperationException.With.Message.Contains("row 1")
                .And.Message.Contains("length 1")
                .And.Message.Contains("expected 2"));
        Assert.That(
            () => frame.LeaveOneOutCentroidDistances(nullReplacement: (_, _) => null!),
            Throws.InvalidOperationException.With.Message.Contains("row 1")
                .And.Message.Contains("null"));
    }

    [Test]
    public void LeaveOneOutCentroidDistances_AllNullEmbeddings_WithoutExplicitDimension_ThrowsRequiresDimension()
    {
        using var frame = EmbeddingFrame(null, null, null);

        Assert.That(() => frame.LeaveOneOutCentroidDistances(),
            Throws.InvalidOperationException.With.Message.Contains("no non-null embedding")
                .And.Message.Contains("dimension"));
    }

    [Test]
    public void LeaveOneOutCentroidDistances_AllNullEmbeddings_WithExplicitDimensionAndReplacement_ComputesScores()
    {
        using var frame = EmbeddingFrame(null, null, null);
        var replacementCalls = new List<int>();
        NullEmbeddingReplacement replacement = (row, dimension) =>
        {
            replacementCalls.Add(row);
            Assert.That(dimension, Is.EqualTo(2));
            return new float[] { row, 0f };
        };

        var scores = frame.LeaveOneOutCentroidDistances(dimension: 2, nullReplacement: replacement);

        AssertDoublesMatch(scores, SpaceOps.LeaveOneOutCentroidDistances(
            Memories([0f, 0f], [1f, 0f], [2f, 0f])));
        Assert.That(replacementCalls, Is.EqualTo(new[] { 0, 1, 2 }));
    }

    [Test]
    public void EmptyEmbeddingVector_CannotInferDimension_UnlessExplicit()
    {
        using var frame = EmbeddingFrame(Array.Empty<float>(), [1f, 0f]);

        Assert.That(() => frame.KnnOutlierScores(k: 1),
            Throws.InvalidOperationException.With.Message.Contains("empty embedding")
                .And.Message.Contains("dimension"));
        Assert.That(() => frame.KnnOutlierScores(k: 1, dimension: 2),
            Throws.InvalidOperationException.With.Message.Contains("Row 0")
                .And.Message.Contains("dimensions"));
    }

    [Test]
    public void HeterogeneousEmbeddingDimensions_ThrowRowIndexedError()
    {
        using var frame = EmbeddingFrame([1f, 0f], [1f, 0f, 0f]);

        var exception = Assert.Throws<InvalidOperationException>(() => frame.KnnOutlierScores(k: 1));

        Assert.That(exception!.Message, Does.Contain("Row 1"));
        Assert.That(exception.Message, Does.Contain("Embedding"));
        Assert.That(exception.Message, Does.Contain("embedding dimension is 2"));
    }

    [Test]
    public void MembershipByKnnDistance_Frame_MatchesListAndPolicy()
    {
        float[][] members = [[1f, 0f], [0f, 1f], [0.9f, 0.1f]];
        using var frame = EmbeddingFrame(members[0], members[1], members[2]);
        float[] candidate = [1f, 0f];

        var expected = SpaceOps.MembershipByKnnDistance(candidate, Memories(members), quantile: 0.5);
        var actual = frame.MembershipByKnnDistance(Embedding, candidate, quantile: 0.5);

        AssertMembershipMatches(actual, expected);
        Assert.That(() => frame.MembershipByKnnDistance(Embedding, []),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("candidate"));

        using var withNull = EmbeddingFrame([1f, 0f], null, [0f, 1f]);
        Assert.That(() => withNull.MembershipByKnnDistance(Embedding, candidate, k: 1),
            Throws.InvalidOperationException.With.Message.Contains("Row 1"));
        var replaced = withNull.MembershipByKnnDistance(
            Embedding,
            candidate,
            k: 1,
            nullReplacement: (_, _) => new float[] { 0f, 0f });
        var replacedExpected = SpaceOps.MembershipByKnnDistance(
            candidate,
            Memories([1f, 0f], [0f, 0f], [0f, 1f]),
            k: 1);
        AssertMembershipMatches(replaced, replacedExpected);
    }

    [Test]
    public void NearestReference_FrameUsesOrdinalLabelOrderAndMatchesList()
    {
        float[][] references = [[1f, 0f], [0f, 1f], [0.9f, 0.1f]];
        using var frame = ReferenceFrame(references, "beta", "alpha", "beta");
        float[] query = [1f, 0f];

        var expected = SpaceOps.NearestReference(
            query,
            [1, 0, 1],
            Memories(references),
            ["alpha", "beta"]);
        var actual = frame.NearestReference(Embedding, "Label", query);

        AssertNearestReferenceMatches(actual, expected);
        Assert.That(actual.Label, Is.EqualTo("beta"));

        var tied = SpaceOps.NearestReference(
            query,
            [0, 1],
            Memories([1f, 0f], [1f, 0f]),
            ["alpha", "beta"]);
        using var tiedFrame = ReferenceFrame([[1f, 0f], [1f, 0f]], "alpha", "beta");
        AssertNearestReferenceMatches(tiedFrame.NearestReference(Embedding, "Label", query), tied);
        Assert.That(tied.Label, Is.EqualTo("beta"));
    }

    [Test]
    public void NearestReference_Frame_NullEmbeddingAndInvalidLabels_ThrowClearErrors()
    {
        float[] query = [1f, 0f];
        using var nullVectorFrame = NivaraFrame.Create(
            (Embedding, (IColumn)NivaraColumn.Create(new float[][] { [1f, 0f], null!, [0f, 1f] })),
            ("Label", (IColumn)NivaraColumn.Create(new[] { "alpha", "beta", "beta" })));

        Assert.That(() => nullVectorFrame.NearestReference(Embedding, "Label", query),
            Throws.InvalidOperationException.With.Message.Contains("Row 1"));

        var replaced = nullVectorFrame.NearestReference(
            Embedding,
            "Label",
            query,
            nullReplacement: (_, _) => new float[] { 0.5f, 0.5f });
        var expected = SpaceOps.NearestReference(
            query,
            [0, 1, 1],
            Memories([1f, 0f], [0.5f, 0.5f], [0f, 1f]),
            ["alpha", "beta"]);
        AssertNearestReferenceMatches(replaced, expected);

        var nullLabelValues = new string[2];
        nullLabelValues[0] = "alpha";
        nullLabelValues[1] = null!;
        using var labelsWithNull = NivaraFrame.Create(
            (Embedding, (IColumn)NivaraColumn.Create(new float[][] { [1f, 0f], [0f, 1f] })),
            ("Label", (IColumn)NivaraColumn.Create(nullLabelValues)));
        Assert.That(() => labelsWithNull.NearestReference(Embedding, "Label", query),
            Throws.InvalidOperationException.With.Message.Contains("Row 1")
                .And.Message.Contains("label column 'Label' is null"));

        using var singleLabel = ReferenceFrame([[1f, 0f], [0f, 1f]], "alpha", "alpha");
        Assert.That(() => singleLabel.NearestReference(Embedding, "Label", query),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("labels"));
    }

    [Test]
    public void PopulationShiftRbfMmd_Frame_MatchesListAndUsesLocalRowIndices()
    {
        float[][] a = [[0f, 0f], [0.1f, 0f], [0f, 0.1f]];
        float[][] b = [[5f, 5f], [5.1f, 5f], [5f, 5.1f]];
        using var frameA = EmbeddingFrame(a[0], a[1], a[2]);
        using var frameB = EmbeddingFrame(b[0], b[1], b[2]);

        var expected = SpaceOps.PopulationShiftRbfMmd(
            Memories(a),
            Memories(b),
            bandwidth: 1.5,
            permutations: 39,
            seed: 42,
            alpha: 0.05);
        var actual = frameA.PopulationShiftRbfMmd(
            frameB,
            bandwidth: 1.5,
            permutations: 39,
            seed: 42,
            alpha: 0.05);

        AssertPopulationShiftMatches(actual, expected);

        using var nullA = EmbeddingFrame(a[0], null, a[2]);
        using var nullB = EmbeddingFrame(b[0], null, b[2]);
        var calls = new List<(int Row, int Dimension)>();
        var replaced = nullA.PopulationShiftRbfMmd(
            nullB,
            bandwidth: 1.5,
            permutations: 39,
            seed: 42,
            alpha: 0.05,
            nullReplacement: (row, dimension) =>
            {
                calls.Add((row, dimension));
                return calls.Count == 1 ? a[1] : b[1];
            });
        var replacedExpected = SpaceOps.PopulationShiftRbfMmd(
            Memories(a),
            Memories(b),
            bandwidth: 1.5,
            permutations: 39,
            seed: 42,
            alpha: 0.05);

        Assert.That(calls, Is.EqualTo(new[] { (1, 2), (1, 2) }));
        AssertPopulationShiftMatches(replaced, replacedExpected);

        var aCalls = new List<(int Row, int Dimension)>();
        var bCalls = new List<(int Row, int Dimension)>();
        var replacedPerPopulation = nullA.PopulationShiftRbfMmd(
            nullB,
            "Embedding",
            nullReplacementA: (row, dimension) =>
            {
                aCalls.Add((row, dimension));
                return a[1];
            },
            nullReplacementB: (row, dimension) =>
            {
                bCalls.Add((row, dimension));
                return b[1];
            },
            bandwidth: 1.5,
            permutations: 39,
            seed: 42,
            alpha: 0.05);

        Assert.That(aCalls, Is.EqualTo(new[] { (1, 2) }));
        Assert.That(bCalls, Is.EqualTo(new[] { (1, 2) }));
        AssertPopulationShiftMatches(replacedPerPopulation, replacedExpected);
    }

    [Test]
    public void PopulationShiftRbfMmd_Frame_DimensionMismatchAndLimits_ThrowClearErrors()
    {
        using var frameA = EmbeddingFrame([0f, 0f], [1f, 0f]);
        using var frameB = EmbeddingFrame([0f, 0f, 0f], [1f, 0f, 0f]);

        Assert.That(() => frameA.PopulationShiftRbfMmd(frameB, permutations: 19),
            Throws.InvalidOperationException.With.Message.Contains("Row 0")
                .And.Message.Contains("embedding dimension is 2"));
        Assert.That(() => frameA.PopulationShiftRbfMmd(frameA, permutations: 5),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("permutations"));
        Assert.That(
            () => frameA.PopulationShiftRbfMmd(
                frameA,
                permutations: 19,
                limits: new PopulationShiftLimits(MaxRowsPerPopulation: 1)),
            Throws.ArgumentException.With.Message.Contains("per-population limit is 1"));
        Assert.That(() => frameA.PopulationShiftRbfMmd(null!, permutations: 19),
            Throws.ArgumentNullException.With.Property("ParamName").EqualTo("populationB"));
    }

    [Test]
    public void PopulationShiftRbfMmd_Frame_NullPolicyErrors_IdentifyPopulation()
    {
        using var goodA = EmbeddingFrame([0f, 0f], [1f, 0f]);
        using var nullA = EmbeddingFrame([0f, 0f], null, [1f, 0f]);
        using var goodB = EmbeddingFrame([5f, 5f], [6f, 5f]);
        using var nullB = EmbeddingFrame([5f, 5f], null, [6f, 5f]);

        Assert.That(() => nullA.PopulationShiftRbfMmd(goodB, permutations: 19),
            Throws.InvalidOperationException.With.Message.Contains("population A")
                .And.Message.Contains("Row 1")
                .And.Message.Contains("column 'Embedding'")
                .And.Message.Contains("nullReplacement"));

        Assert.That(() => goodA.PopulationShiftRbfMmd(nullB, permutations: 19),
            Throws.InvalidOperationException.With.Message.Contains("population B")
                .And.Message.Contains("Row 1")
                .And.Message.Contains("column 'Embedding'"));

        Assert.That(
            () => goodA.PopulationShiftRbfMmd(nullB, "Embedding", nullReplacementA: null, nullReplacementB: (_, _) => new float[] { 1f }, permutations: 19),
            Throws.InvalidOperationException.With.Message.Contains("population B")
                .And.Message.Contains("row 1")
                .And.Message.Contains("column 'Embedding'")
                .And.Message.Contains("length 1")
                .And.Message.Contains("expected 2"));

        Assert.That(
            () => nullA.PopulationShiftRbfMmd(goodB, "Embedding", nullReplacementA: (_, _) => null!, nullReplacementB: null, permutations: 19),
            Throws.InvalidOperationException.With.Message.Contains("population A")
                .And.Message.Contains("row 1")
                .And.Message.Contains("column 'Embedding'")
                .And.Message.Contains("null"));

        using var mismatchedB = EmbeddingFrame([0f, 0f, 0f], [1f, 0f, 0f]);
        Assert.That(() => goodA.PopulationShiftRbfMmd(mismatchedB, permutations: 19),
            Throws.InvalidOperationException.With.Message.Contains("population B")
                .And.Message.Contains("Row 0")
                .And.Message.Contains("embedding dimension is 2"));
    }

    // ── Result frames ──────────────────────────────────────────────

    [Test]
    public void KnnOutlierScoresFrame_ProducesRowAndScoreColumns()
    {
        float[][] vectors = [[0f], [1f], [2f], [10f]];
        using var frame = EmbeddingFrameWithMeta(vectors[0], vectors[1], vectors[2], vectors[3]);
        var expected = SpaceOps.KnnOutlierScores(Memories(vectors), k: 1);

        using var result = frame.KnnOutlierScoresFrame(k: 1);

        Assert.That(result.ColumnNames, Is.EqualTo(new[] { "Row", "OutlierScore" }));
        Assert.That(result.GetColumn<int>("Row").ToArray(), Is.EqualTo(new[] { 0, 1, 2, 3 }));
        AssertDoublesMatch(result.GetColumn<double>("OutlierScore").ToArray(), expected.Scores);

        using var custom = frame.KnnOutlierScoresFrame(
            k: 1,
            scoreColumnName: "Score",
            rowIndexColumnName: "Index");
        Assert.That(custom.ColumnNames, Is.EqualTo(new[] { "Index", "Score" }));
        Assert.That(custom.GetColumn<int>("Index").ToArray(), Is.EqualTo(new[] { 0, 1, 2, 3 }));

        Assert.That(() => frame.KnnOutlierScoresFrame(k: 1, scoreColumnName: " "),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("scoreColumnName"));
        Assert.That(() => frame.KnnOutlierScoresFrame(k: 1, rowIndexColumnName: " "),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("rowIndexColumnName"));
    }

    [Test]
    public void KnnOutlierScoresFrame_ComposesWithFilterSortAndJoin()
    {
        float[][] vectors = [[0f], [1f], [2f], [10f]];
        using var frame = EmbeddingFrameWithMeta(vectors[0], vectors[1], vectors[2], vectors[3]);
        using var scores = frame.KnnOutlierScoresFrame(k: 1);

        using var filtered = scores.AsQueryFrame()
            .Where(ColumnExpressions.Col("OutlierScore") > 1.0)
            .Collect();
        Assert.That(filtered.GetColumn<int>("Row").ToArray(), Is.EqualTo(new[] { 3 }));
        Assert.That(filtered.GetColumn<double>("OutlierScore")[0], Is.EqualTo(64d));

        using var sorted = scores.AsQueryFrame()
            .Sort("OutlierScore", SortDirection.Descending)
            .Collect();
        Assert.That(sorted.GetColumn<int>("Row").ToArray(), Is.EqualTo(new[] { 3, 0, 1, 2 }));
        Assert.That(sorted.GetColumn<double>("OutlierScore").ToArray(), Is.EqualTo(new[] { 64d, 1d, 1d, 1d }));

        using var labels = NivaraFrame.Create(
            ("Row", (IColumn)NivaraColumn.Create(new[] { 0, 1, 2, 3 })),
            ("Label", (IColumn)NivaraColumn.Create(new[] { "zero", "one", "two", "ten" })));
        using var joined = scores.Join(labels, JoinType.Inner, "Row");
        using var joinedSorted = joined.AsQueryFrame().Sort("Row").Collect();
        Assert.That(joinedSorted.RowCount, Is.EqualTo(4));
        Assert.That(
            joinedSorted.GetColumn<string>("Label").ToArray(),
            Is.EqualTo(new[] { "zero", "one", "two", "ten" }));
        Assert.That(joinedSorted.GetColumn<double>("OutlierScore").ToArray(), Is.EqualTo(new[] { 1d, 1d, 1d, 64d }));
    }

    [Test]
    public void LeaveOneOutCentroidDistancesFrame_ProducesRowAndScoreColumns()
    {
        float[][] vectors = [[0f, 0f], [2f, 0f], [0f, 2f], [0f, 0f]];
        using var frame = EmbeddingFrameWithMeta(vectors[0], vectors[1], vectors[2], vectors[3]);
        var expected = SpaceOps.LeaveOneOutCentroidDistances(Memories(vectors));

        using var result = frame.LeaveOneOutCentroidDistancesFrame();

        Assert.That(result.ColumnNames, Is.EqualTo(new[] { "Row", "CentroidDistance" }));
        Assert.That(result.GetColumn<int>("Row").ToArray(), Is.EqualTo(new[] { 0, 1, 2, 3 }));
        AssertDoublesMatch(result.GetColumn<double>("CentroidDistance").ToArray(), expected.Distances);

        using var custom = frame.LeaveOneOutCentroidDistancesFrame(
            scoreColumnName: "Score",
            rowIndexColumnName: "Index");
        Assert.That(custom.ColumnNames, Is.EqualTo(new[] { "Index", "Score" }));
        Assert.That(custom.GetColumn<int>("Index").ToArray(), Is.EqualTo(new[] { 0, 1, 2, 3 }));

        Assert.That(() => frame.LeaveOneOutCentroidDistancesFrame(scoreColumnName: " "),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("scoreColumnName"));
        Assert.That(() => frame.LeaveOneOutCentroidDistancesFrame(rowIndexColumnName: " "),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("rowIndexColumnName"));
    }

    [Test]
    public void LeaveOneOutCentroidDistancesFrame_ComposesWithFilterSortAndJoin()
    {
        float[][] vectors = [[0f, 0f], [2f, 0f], [0f, 2f], [0f, 0f]];
        using var frame = EmbeddingFrameWithMeta(vectors[0], vectors[1], vectors[2], vectors[3]);
        using var scores = frame.LeaveOneOutCentroidDistancesFrame();

        // Leave-one-out centroid distances for this set are [8/9, 40/9, 40/9, 8/9].
        using var filtered = scores.AsQueryFrame()
            .Where(ColumnExpressions.Col("CentroidDistance") > 1.0)
            .Collect();
        Assert.That(filtered.GetColumn<int>("Row").ToArray(), Is.EqualTo(new[] { 1, 2 }));
        AssertDoublesMatch(filtered.GetColumn<double>("CentroidDistance").ToArray(), new[] { 40d / 9d, 40d / 9d });

        using var sorted = scores.AsQueryFrame()
            .Sort("CentroidDistance", SortDirection.Descending)
            .Collect();
        Assert.That(sorted.GetColumn<int>("Row").ToArray(), Is.EqualTo(new[] { 1, 2, 0, 3 }));
        AssertDoublesMatch(sorted.GetColumn<double>("CentroidDistance").ToArray(), new[] { 40d / 9d, 40d / 9d, 8d / 9d, 8d / 9d });

        using var labels = NivaraFrame.Create(
            ("Row", (IColumn)NivaraColumn.Create(new[] { 0, 1, 2, 3 })),
            ("Label", (IColumn)NivaraColumn.Create(new[] { "origin-a", "right", "up", "origin-b" })));
        using var joined = scores.Join(labels, JoinType.Inner, "Row");
        using var joinedSorted = joined.AsQueryFrame().Sort("Row").Collect();
        Assert.That(joinedSorted.RowCount, Is.EqualTo(4));
        Assert.That(
            joinedSorted.GetColumn<string>("Label").ToArray(),
            Is.EqualTo(new[] { "origin-a", "right", "up", "origin-b" }));
        AssertDoublesMatch(joinedSorted.GetColumn<double>("CentroidDistance").ToArray(), new[] { 8d / 9d, 40d / 9d, 40d / 9d, 8d / 9d });
    }

    [Test]
    public void MembershipFrame_ProducesExpectedSchemaAndValues()
    {
        float[][] members = [[1f, 0f], [0f, 1f], [0.9f, 0.1f]];
        using var frame = EmbeddingFrame(members[0], members[1], members[2]);
        float[] candidate = [1f, 0f];
        var expected = SpaceOps.MembershipByKnnDistance(candidate, Memories(members), quantile: 0.5);

        using var result = frame.MembershipFrame(Embedding, candidate, quantile: 0.5);

        Assert.That(
            result.ColumnNames,
            Is.EqualTo(new[] { "IsMember", "Distance", "ReferenceCutoff", "K", "Quantile" }));
        Assert.That(result.RowCount, Is.EqualTo(1));
        Assert.That(result.GetColumn<bool>("IsMember")[0], Is.EqualTo(expected.IsMember));
        Assert.That(result.GetColumn<double>("Distance")[0], Is.EqualTo(expected.Distance));
        Assert.That(result.GetColumn<double>("ReferenceCutoff")[0], Is.EqualTo(expected.ReferenceCutoff));
        Assert.That(result.GetColumn<int>("K")[0], Is.EqualTo(expected.K));
        Assert.That(result.GetColumn<double>("Quantile")[0], Is.EqualTo(expected.Quantile));
    }

    [Test]
    public void NearestReferenceFrame_ProducesExpectedSchemaAndValues()
    {
        float[][] references = [[1f, 0f], [0f, 1f], [0.9f, 0.1f]];
        using var frame = ReferenceFrame(references, "alpha", "beta", "alpha");
        float[] query = [1f, 0f];
        var expected = frame.NearestReference(Embedding, "Label", query);

        using var result = frame.NearestReferenceFrame(Embedding, "Label", query);

        Assert.That(
            result.ColumnNames,
            Is.EqualTo(new[] { "Label", "LabelIndex", "Margin", "BestScore", "SecondBestScore" }));
        Assert.That(result.RowCount, Is.EqualTo(1));
        Assert.That(result.GetColumn<string>("Label")[0], Is.EqualTo(expected.Label));
        Assert.That(result.GetColumn<int>("LabelIndex")[0], Is.EqualTo(expected.LabelIndex));
        Assert.That(result.GetColumn<double>("Margin")[0], Is.EqualTo(expected.Margin));
        Assert.That(result.GetColumn<double>("BestScore")[0], Is.EqualTo(expected.BestScore));
        Assert.That(result.GetColumn<double>("SecondBestScore")[0], Is.EqualTo(expected.SecondBestScore));
    }

    [Test]
    public void PopulationShiftFrame_ProducesExpectedSchemaAndValues()
    {
        float[][] a = [[0f, 0f], [0.1f, 0f], [0f, 0.1f]];
        float[][] b = [[5f, 5f], [5.1f, 5f], [5f, 5.1f]];
        using var frameA = EmbeddingFrame(a[0], a[1], a[2]);
        using var frameB = EmbeddingFrame(b[0], b[1], b[2]);
        var expected = frameA.PopulationShiftRbfMmd(
            frameB,
            bandwidth: 1.5,
            permutations: 39,
            seed: 42,
            alpha: 0.05);

        using var result = frameA.PopulationShiftFrame(
            frameB,
            bandwidth: 1.5,
            permutations: 39,
            seed: 42,
            alpha: 0.05);

        Assert.That(
            result.ColumnNames,
            Is.EqualTo(new[] { "Shifted", "PValue", "EffectSize", "Permutations", "Bandwidth", "Alpha", "Semantics" }));
        Assert.That(result.RowCount, Is.EqualTo(1));
        Assert.That(result.GetColumn<bool>("Shifted")[0], Is.EqualTo(expected.Shifted));
        Assert.That(result.GetColumn<double>("PValue")[0], Is.EqualTo(expected.PValue));
        Assert.That(result.GetColumn<double>("EffectSize")[0], Is.EqualTo(expected.EffectSize));
        Assert.That(result.GetColumn<int>("Permutations")[0], Is.EqualTo(expected.Permutations));
        Assert.That(result.GetColumn<double>("Bandwidth")[0], Is.EqualTo(expected.Bandwidth));
        Assert.That(result.GetColumn<double>("Alpha")[0], Is.EqualTo(expected.Alpha));
        Assert.That(result.GetColumn<string>("Semantics")[0], Is.EqualTo(expected.Semantics));
    }
}
