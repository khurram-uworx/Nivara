namespace Nivara.AI;

public static partial class SpaceOps
{
    /// <summary>
    /// Computes each embedding row's squared Euclidean distance to its k-th nearest other
    /// row; larger means more isolated. Geometric; not a posterior.
    /// </summary>
    /// <param name="frame">Frame holding the <c>float[]</c> embedding column.</param>
    /// <param name="embeddingColumnName">Name of the column holding the vectors.</param>
    /// <param name="k">Neighbour rank; must satisfy 1 &lt;= k &lt; row count.</param>
    /// <param name="nullReplacement">Supplies a vector for each null embedding row. Required when the column contains nulls.</param>
    /// <param name="dimension">Embedding dimension. Inferred from the first non-null vector when omitted.</param>
    /// <param name="cancellationToken">Cancels the quadratic computation.</param>
    /// <returns>The per-row outlier scores and non-posterior semantics.</returns>
    public static KnnOutlierScoresResult KnnOutlierScores(
        this NivaraFrame frame,
        string embeddingColumnName = "Embedding",
        int k = 5,
        NullEmbeddingReplacement? nullReplacement = null,
        int? dimension = null,
        CancellationToken cancellationToken = default)
    {
        var data = ReadRowMajor(frame, embeddingColumnName, dimension, nullReplacement, out int rowCount, out int resolvedDimension, "frame");
        return KnnOutlierScores(data, rowCount, resolvedDimension, k, cancellationToken);
    }

    /// <summary>
    /// Computes each embedding row's k-NN outlier score and returns a frame with the original
    /// row index and score. Geometric; not a posterior.
    /// </summary>
    /// <param name="frame">Frame holding the <c>float[]</c> embedding column.</param>
    /// <param name="embeddingColumnName">Name of the column holding the vectors.</param>
    /// <param name="k">Neighbour rank; must satisfy 1 &lt;= k &lt; row count.</param>
    /// <param name="scoreColumnName">Name of the produced score column.</param>
    /// <param name="rowIndexColumnName">Name of the produced zero-based row-index column.</param>
    /// <param name="nullReplacement">Supplies a vector for each null embedding row. Required when the column contains nulls.</param>
    /// <param name="dimension">Embedding dimension. Inferred from the first non-null vector when omitted.</param>
    /// <param name="cancellationToken">Cancels the quadratic computation.</param>
    /// <returns>A frame with one row per input row and the row index and score columns.</returns>
    public static NivaraFrame KnnOutlierScoresFrame(
        this NivaraFrame frame,
        string embeddingColumnName = "Embedding",
        int k = 5,
        string scoreColumnName = "OutlierScore",
        string rowIndexColumnName = "Row",
        NullEmbeddingReplacement? nullReplacement = null,
        int? dimension = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(scoreColumnName);
        ArgumentException.ThrowIfNullOrWhiteSpace(rowIndexColumnName);

        var scores = frame.KnnOutlierScores(embeddingColumnName, k, nullReplacement, dimension, cancellationToken);
        var scoreValues = new double[scores.Scores.Count];
        for (int i = 0; i < scoreValues.Length; i++)
            scoreValues[i] = scores.Scores[i];

        var rows = new int[frame.RowCount];
        for (int i = 0; i < rows.Length; i++)
            rows[i] = i;

        return NivaraFrame.Create(
            (rowIndexColumnName, (IColumn)NivaraColumn.Create(rows)),
            (scoreColumnName, (IColumn)NivaraColumn.Create(scoreValues)));
    }

    /// <summary>
    /// Computes each embedding row's squared Euclidean distance to the centroid of the other
    /// rows (leave-one-out). Geometric; not a posterior.
    /// </summary>
    /// <param name="frame">Frame holding the <c>float[]</c> embedding column.</param>
    /// <param name="embeddingColumnName">Name of the column holding the vectors.</param>
    /// <param name="nullReplacement">Supplies a vector for each null embedding row. Required when the column contains nulls.</param>
    /// <param name="dimension">Embedding dimension. Inferred from the first non-null vector when omitted.</param>
    /// <param name="cancellationToken">Cancels the computation.</param>
    /// <returns>The per-row leave-one-out centroid distances and non-posterior semantics.</returns>
    public static LeaveOneOutCentroidDistancesResult LeaveOneOutCentroidDistances(
        this NivaraFrame frame,
        string embeddingColumnName = "Embedding",
        NullEmbeddingReplacement? nullReplacement = null,
        int? dimension = null,
        CancellationToken cancellationToken = default)
    {
        var data = ReadRowMajor(frame, embeddingColumnName, dimension, nullReplacement, out int rowCount, out int resolvedDimension, "frame");
        return LeaveOneOutCentroidDistances(data, rowCount, resolvedDimension, cancellationToken);
    }

    /// <summary>
    /// Computes each embedding row's squared Euclidean leave-one-out centroid distance and
    /// returns a frame with the original row index and distance. Geometric; not a posterior.
    /// </summary>
    /// <param name="frame">Frame holding the <c>float[]</c> embedding column.</param>
    /// <param name="embeddingColumnName">Name of the column holding the vectors.</param>
    /// <param name="scoreColumnName">Name of the produced distance column.</param>
    /// <param name="rowIndexColumnName">Name of the produced zero-based row-index column.</param>
    /// <param name="nullReplacement">Supplies a vector for each null embedding row. Required when the column contains nulls.</param>
    /// <param name="dimension">Embedding dimension. Inferred from the first non-null vector when omitted.</param>
    /// <param name="cancellationToken">Cancels the computation.</param>
    /// <returns>A frame with one row per input row and the row index and distance columns.</returns>
    public static NivaraFrame LeaveOneOutCentroidDistancesFrame(
        this NivaraFrame frame,
        string embeddingColumnName = "Embedding",
        string scoreColumnName = "CentroidDistance",
        string rowIndexColumnName = "Row",
        NullEmbeddingReplacement? nullReplacement = null,
        int? dimension = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(scoreColumnName);
        ArgumentException.ThrowIfNullOrWhiteSpace(rowIndexColumnName);

        var scores = frame.LeaveOneOutCentroidDistances(embeddingColumnName, nullReplacement, dimension, cancellationToken);
        var scoreValues = new double[scores.Distances.Count];
        for (int i = 0; i < scoreValues.Length; i++)
            scoreValues[i] = scores.Distances[i];

        var rows = new int[frame.RowCount];
        for (int i = 0; i < rows.Length; i++)
            rows[i] = i;

        return NivaraFrame.Create(
            (rowIndexColumnName, (IColumn)NivaraColumn.Create(rows)),
            (scoreColumnName, (IColumn)NivaraColumn.Create(scoreValues)));
    }

    /// <summary>
    /// Candidate-vs-members k-NN density test in cosine space using the members' embedding
    /// column. The candidate is a member when its k-th cosine distance is at or below the
    /// requested quantile of the members' own k-th distances. Geometric; not a posterior.
    /// </summary>
    /// <param name="members">Frame holding the members' <c>float[]</c> embedding column.</param>
    /// <param name="embeddingColumnName">Name of the column holding the vectors.</param>
    /// <param name="candidate">The candidate vector.</param>
    /// <param name="k">Neighbour rank, or 0 for <c>min(10, member count - 1)</c>.</param>
    /// <param name="quantile">Cutoff quantile in [0, 1] over member self-distances.</param>
    /// <param name="nullReplacement">Supplies a vector for each null member embedding. Required when the column contains nulls.</param>
    /// <param name="cancellationToken">Cancels the quadratic computation.</param>
    /// <returns>The membership decision, candidate distance, and reference cutoff.</returns>
    public static MembershipResult MembershipByKnnDistance(
        this NivaraFrame members,
        string embeddingColumnName,
        ReadOnlySpan<float> candidate,
        int k = 0,
        double quantile = 0.95,
        NullEmbeddingReplacement? nullReplacement = null,
        CancellationToken cancellationToken = default)
    {
        if (candidate.Length == 0)
            throw new ArgumentException("Candidate vector must be non-empty.", nameof(candidate));

        var data = ReadRowMajor(members, embeddingColumnName, candidate.Length, nullReplacement, out int memberCount, out int dimension, "members");
        return MembershipByKnnDistance(candidate, data, memberCount, dimension, k, quantile, cancellationToken);
    }

    /// <summary>
    /// Candidate-vs-members k-NN density test in cosine space and returns a one-row frame with
    /// the decision, distance, cutoff, neighbour count, and quantile. Geometric; not a posterior.
    /// </summary>
    /// <param name="members">Frame holding the members' <c>float[]</c> embedding column.</param>
    /// <param name="embeddingColumnName">Name of the column holding the vectors.</param>
    /// <param name="candidate">The candidate vector.</param>
    /// <param name="k">Neighbour rank, or 0 for <c>min(10, member count - 1)</c>.</param>
    /// <param name="quantile">Cutoff quantile in [0, 1] over member self-distances.</param>
    /// <param name="nullReplacement">Supplies a vector for each null member embedding. Required when the column contains nulls.</param>
    /// <param name="cancellationToken">Cancels the quadratic computation.</param>
    /// <returns>A one-row frame with the membership result columns.</returns>
    public static NivaraFrame MembershipFrame(
        this NivaraFrame members,
        string embeddingColumnName,
        ReadOnlySpan<float> candidate,
        int k = 0,
        double quantile = 0.95,
        NullEmbeddingReplacement? nullReplacement = null,
        CancellationToken cancellationToken = default)
    {
        var result = members.MembershipByKnnDistance(
            embeddingColumnName,
            candidate,
            k,
            quantile,
            nullReplacement,
            cancellationToken);

        return NivaraFrame.Create(
            ("IsMember", (IColumn)NivaraColumn.Create(new[] { result.IsMember })),
            ("Distance", (IColumn)NivaraColumn.Create(new[] { result.Distance })),
            ("ReferenceCutoff", (IColumn)NivaraColumn.Create(new[] { result.ReferenceCutoff })),
            ("K", (IColumn)NivaraColumn.Create(new[] { result.K })),
            ("Quantile", (IColumn)NivaraColumn.Create(new[] { result.Quantile })));
    }

    /// <summary>
    /// Scores each reference row against <paramref name="query"/>, takes the maximum score per
    /// label from the frame's label column, and returns the best label with its margin.
    /// Geometric score; not a posterior.
    /// </summary>
    /// <param name="references">Frame holding the reference <c>float[]</c> embedding column and a label column.</param>
    /// <param name="embeddingColumnName">Name of the column holding the reference vectors.</param>
    /// <param name="labelColumnName">Name of the string label column.</param>
    /// <param name="query">The query vector.</param>
    /// <param name="distance">Geometric score. Squared Euclidean is negated so larger is closer.</param>
    /// <param name="nullReplacement">Supplies a vector for each null reference embedding. Required when the column contains nulls.</param>
    /// <returns>The winning label, its index, and the best/second-best margin.</returns>
    public static NearestReferenceResult NearestReference(
        this NivaraFrame references,
        string embeddingColumnName,
        string labelColumnName,
        ReadOnlySpan<float> query,
        VectorDistance distance = VectorDistance.Cosine,
        NullEmbeddingReplacement? nullReplacement = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(labelColumnName);
        if (query.Length == 0)
            throw new ArgumentException("Query vector must be non-empty.", nameof(query));

        var labels = ReadLabels(references, labelColumnName, out int[] labelIndices);
        var data = ReadRowMajor(references, embeddingColumnName, query.Length, nullReplacement, out int referenceCount, out int resolvedDimension, "references");
        return NearestReference(query, labelIndices, data, referenceCount, resolvedDimension, labels, distance);
    }

    /// <summary>
    /// Scores each reference row against <paramref name="query"/> and returns a one-row frame
    /// with the winning label, its index, and the best/second-best margin. Geometric; not a posterior.
    /// </summary>
    /// <param name="references">Frame holding the reference <c>float[]</c> embedding column and a label column.</param>
    /// <param name="embeddingColumnName">Name of the column holding the reference vectors.</param>
    /// <param name="labelColumnName">Name of the string label column.</param>
    /// <param name="query">The query vector.</param>
    /// <param name="distance">Geometric score. Squared Euclidean is negated so larger is closer.</param>
    /// <param name="nullReplacement">Supplies a vector for each null reference embedding. Required when the column contains nulls.</param>
    /// <returns>A one-row frame with the nearest-reference result columns.</returns>
    public static NivaraFrame NearestReferenceFrame(
        this NivaraFrame references,
        string embeddingColumnName,
        string labelColumnName,
        ReadOnlySpan<float> query,
        VectorDistance distance = VectorDistance.Cosine,
        NullEmbeddingReplacement? nullReplacement = null)
    {
        var result = references.NearestReference(
            embeddingColumnName,
            labelColumnName,
            query,
            distance,
            nullReplacement);

        return NivaraFrame.Create(
            ("Label", (IColumn)NivaraColumn.Create(new[] { result.Label })),
            ("LabelIndex", (IColumn)NivaraColumn.Create(new[] { result.LabelIndex })),
            ("Margin", (IColumn)NivaraColumn.Create(new[] { result.Margin })),
            ("BestScore", (IColumn)NivaraColumn.Create(new[] { result.BestScore })),
            ("SecondBestScore", (IColumn)NivaraColumn.Create(new[] { result.SecondBestScore })));
    }

    /// <summary>
    /// Permutation-calibrated RBF MMD test between two frames' embedding columns. The p-value
    /// is not <c>P(shifted)</c>. Geometric; not a posterior.
    /// </summary>
    /// <param name="populationA">Frame holding the first population's <c>float[]</c> embedding column.</param>
    /// <param name="populationB">Frame holding the second population's <c>float[]</c> embedding column.</param>
    /// <param name="embeddingColumnName">Name of the column holding the vectors in both frames.</param>
    /// <param name="bandwidth">Positive finite RBF bandwidth.</param>
    /// <param name="permutations">Number of permutations; at least 19.</param>
    /// <param name="seed">Seed for the deterministic permutation stream.</param>
    /// <param name="alpha">Significance threshold in (0, 1).</param>
    /// <param name="limits">Optional row limits; defaults to 512 per population / 1024 combined.</param>
    /// <param name="nullReplacement">Supplies a vector for each null embedding row in either population. Required when either column contains nulls.</param>
    /// <param name="dimension">Embedding dimension. Inferred from the first non-null vector when omitted.</param>
    /// <param name="cancellationToken">Cancels kernel construction or permutation evaluation.</param>
    /// <returns>The shift decision, p-value, effect size, and test description.</returns>
    public static PopulationShiftResult PopulationShiftRbfMmd(
        this NivaraFrame populationA,
        NivaraFrame populationB,
        string embeddingColumnName = "Embedding",
        double bandwidth = 1.0,
        int permutations = 199,
        int seed = 42,
        double alpha = 0.05,
        PopulationShiftLimits? limits = null,
        NullEmbeddingReplacement? nullReplacement = null,
        int? dimension = null,
        CancellationToken cancellationToken = default)
        => PopulationShiftRbfMmdCore(
            populationA,
            populationB,
            embeddingColumnName,
            bandwidth,
            permutations,
            seed,
            alpha,
            limits,
            nullReplacement,
            nullReplacement,
            dimension,
            cancellationToken);

    /// <summary>
    /// Permutation-calibrated RBF MMD test between two frames' embedding columns. The p-value
    /// is not <c>P(shifted)</c>. Geometric; not a posterior.
    /// </summary>
    /// <param name="populationA">Frame holding the first population's <c>float[]</c> embedding column.</param>
    /// <param name="populationB">Frame holding the second population's <c>float[]</c> embedding column.</param>
    /// <param name="embeddingColumnName">Name of the column holding the vectors in both frames.</param>
    /// <param name="nullReplacementA">Supplies a vector for each null embedding row in <paramref name="populationA"/>. Required when population A contains nulls.</param>
    /// <param name="nullReplacementB">Supplies a vector for each null embedding row in <paramref name="populationB"/>. Required when population B contains nulls.</param>
    /// <param name="bandwidth">Positive finite RBF bandwidth.</param>
    /// <param name="permutations">Number of permutations; at least 19.</param>
    /// <param name="seed">Seed for the deterministic permutation stream.</param>
    /// <param name="alpha">Significance threshold in (0, 1).</param>
    /// <param name="limits">Optional row limits; defaults to 512 per population / 1024 combined.</param>
    /// <param name="dimension">Embedding dimension. Inferred from the first non-null vector when omitted.</param>
    /// <param name="cancellationToken">Cancels kernel construction or permutation evaluation.</param>
    /// <returns>The shift decision, p-value, effect size, and test description.</returns>
    public static PopulationShiftResult PopulationShiftRbfMmd(
        this NivaraFrame populationA,
        NivaraFrame populationB,
        string embeddingColumnName,
        NullEmbeddingReplacement? nullReplacementA,
        NullEmbeddingReplacement? nullReplacementB,
        double bandwidth = 1.0,
        int permutations = 199,
        int seed = 42,
        double alpha = 0.05,
        PopulationShiftLimits? limits = null,
        int? dimension = null,
        CancellationToken cancellationToken = default)
        => PopulationShiftRbfMmdCore(
            populationA,
            populationB,
            embeddingColumnName,
            bandwidth,
            permutations,
            seed,
            alpha,
            limits,
            nullReplacementA,
            nullReplacementB,
            dimension,
            cancellationToken);

    /// <summary>
    /// Permutation-calibrated RBF MMD test between two frames' embedding columns and returns a
    /// one-row result frame. The p-value is not <c>P(shifted)</c>. Geometric; not a posterior.
    /// </summary>
    /// <param name="populationA">Frame holding the first population's <c>float[]</c> embedding column.</param>
    /// <param name="populationB">Frame holding the second population's <c>float[]</c> embedding column.</param>
    /// <param name="embeddingColumnName">Name of the column holding the vectors in both frames.</param>
    /// <param name="bandwidth">Positive finite RBF bandwidth.</param>
    /// <param name="permutations">Number of permutations; at least 19.</param>
    /// <param name="seed">Seed for the deterministic permutation stream.</param>
    /// <param name="alpha">Significance threshold in (0, 1).</param>
    /// <param name="limits">Optional row limits; defaults to 512 per population / 1024 combined.</param>
    /// <param name="nullReplacement">Supplies a vector for each null embedding row in either population. Required when either column contains nulls.</param>
    /// <param name="dimension">Embedding dimension. Inferred from the first non-null vector when omitted.</param>
    /// <param name="cancellationToken">Cancels kernel construction or permutation evaluation.</param>
    /// <returns>A one-row frame with the population-shift result columns.</returns>
    public static NivaraFrame PopulationShiftFrame(
        this NivaraFrame populationA,
        NivaraFrame populationB,
        string embeddingColumnName = "Embedding",
        double bandwidth = 1.0,
        int permutations = 199,
        int seed = 42,
        double alpha = 0.05,
        PopulationShiftLimits? limits = null,
        NullEmbeddingReplacement? nullReplacement = null,
        int? dimension = null,
        CancellationToken cancellationToken = default)
        => PopulationShiftFrameCore(
            populationA.PopulationShiftRbfMmd(
                populationB,
                embeddingColumnName,
                bandwidth,
                permutations,
                seed,
                alpha,
                limits,
                nullReplacement,
                dimension,
                cancellationToken));

    /// <summary>
    /// Permutation-calibrated RBF MMD test between two frames' embedding columns and returns a
    /// one-row result frame. The p-value is not <c>P(shifted)</c>. Geometric; not a posterior.
    /// </summary>
    /// <param name="populationA">Frame holding the first population's <c>float[]</c> embedding column.</param>
    /// <param name="populationB">Frame holding the second population's <c>float[]</c> embedding column.</param>
    /// <param name="embeddingColumnName">Name of the column holding the vectors in both frames.</param>
    /// <param name="nullReplacementA">Supplies a vector for each null embedding row in <paramref name="populationA"/>. Required when population A contains nulls.</param>
    /// <param name="nullReplacementB">Supplies a vector for each null embedding row in <paramref name="populationB"/>. Required when population B contains nulls.</param>
    /// <param name="bandwidth">Positive finite RBF bandwidth.</param>
    /// <param name="permutations">Number of permutations; at least 19.</param>
    /// <param name="seed">Seed for the deterministic permutation stream.</param>
    /// <param name="alpha">Significance threshold in (0, 1).</param>
    /// <param name="limits">Optional row limits; defaults to 512 per population / 1024 combined.</param>
    /// <param name="dimension">Embedding dimension. Inferred from the first non-null vector when omitted.</param>
    /// <param name="cancellationToken">Cancels kernel construction or permutation evaluation.</param>
    /// <returns>A one-row frame with the population-shift result columns.</returns>
    public static NivaraFrame PopulationShiftFrame(
        this NivaraFrame populationA,
        NivaraFrame populationB,
        string embeddingColumnName,
        NullEmbeddingReplacement? nullReplacementA,
        NullEmbeddingReplacement? nullReplacementB,
        double bandwidth = 1.0,
        int permutations = 199,
        int seed = 42,
        double alpha = 0.05,
        PopulationShiftLimits? limits = null,
        int? dimension = null,
        CancellationToken cancellationToken = default)
        => PopulationShiftFrameCore(
            populationA.PopulationShiftRbfMmd(
                populationB,
                embeddingColumnName,
                nullReplacementA,
                nullReplacementB,
                bandwidth,
                permutations,
                seed,
                alpha,
                limits,
                dimension,
                cancellationToken));

    static PopulationShiftResult PopulationShiftRbfMmdCore(
        NivaraFrame populationA,
        NivaraFrame populationB,
        string embeddingColumnName,
        double bandwidth,
        int permutations,
        int seed,
        double alpha,
        PopulationShiftLimits? limits,
        NullEmbeddingReplacement? nullReplacementA,
        NullEmbeddingReplacement? nullReplacementB,
        int? dimension,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(populationB);
        if (populationA.RowCount < 2)
            throw new ArgumentException("Population shift needs at least two rows in population A.", nameof(populationA));
        if (populationB.RowCount < 2)
            throw new ArgumentException("Population shift needs at least two rows in population B.", nameof(populationB));

        var dataA = ReadRowMajor(populationA, embeddingColumnName, dimension, nullReplacementA, out int rowCountA, out int resolvedDimension, "population A");
        var dataB = ReadRowMajor(populationB, embeddingColumnName, resolvedDimension, nullReplacementB, out int rowCountB, out _, "population B");
        return PopulationShiftRbfMmd(
            dataA,
            rowCountA,
            dataB,
            rowCountB,
            resolvedDimension,
            bandwidth,
            permutations,
            seed,
            alpha,
            limits,
            cancellationToken);
    }

    static NivaraFrame PopulationShiftFrameCore(PopulationShiftResult result)
        => NivaraFrame.Create(
            ("Shifted", (IColumn)NivaraColumn.Create(new[] { result.Shifted })),
            ("PValue", (IColumn)NivaraColumn.Create(new[] { result.PValue })),
            ("EffectSize", (IColumn)NivaraColumn.Create(new[] { result.EffectSize })),
            ("Permutations", (IColumn)NivaraColumn.Create(new[] { result.Permutations })),
            ("Bandwidth", (IColumn)NivaraColumn.Create(new[] { result.Bandwidth })),
            ("Alpha", (IColumn)NivaraColumn.Create(new[] { result.Alpha })),
            ("Semantics", (IColumn)NivaraColumn.Create(new[] { result.Semantics })));

    static float[] ReadRowMajor(
        NivaraFrame frame,
        string embeddingColumnName,
        int? dimension,
        NullEmbeddingReplacement? nullReplacement,
        out int rowCount,
        out int resolvedDimension,
        string populationLabel)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentException.ThrowIfNullOrWhiteSpace(embeddingColumnName);

        var column = frame.GetColumn<float[]>(embeddingColumnName);
        rowCount = column.Length;
        resolvedDimension = ResolveEmbeddingDimension(column, dimension, embeddingColumnName, populationLabel);

        long cells = (long)rowCount * resolvedDimension;
        if (cells > Array.MaxLength)
            throw new ArgumentException(
                $"Column '{embeddingColumnName}' in {populationLabel} has {cells} cells, exceeding the array limit.",
                nameof(frame));

        var data = new float[(int)cells];
        for (int row = 0; row < rowCount; row++)
        {
            int offset = row * resolvedDimension;
            if (column.IsNull(row))
            {
                if (nullReplacement is null)
                    throw new InvalidOperationException(
                        $"Row {row} of column '{embeddingColumnName}' in {populationLabel} holds a null embedding. Supply a "
                        + $"'{nameof(nullReplacement)}' policy, or filter the row out of the frame before calling SpaceOps.");

                var replacement = nullReplacement(row, resolvedDimension);
                if (replacement is null || replacement.Length != resolvedDimension)
                    throw new InvalidOperationException(
                        $"The '{nameof(nullReplacement)}' supplied for row {row} of column '{embeddingColumnName}' in {populationLabel} returned a vector of length "
                        + $"{replacement?.Length.ToString() ?? "null"}, expected {resolvedDimension}.");

                replacement.AsSpan().CopyTo(data.AsSpan(offset, resolvedDimension));
                continue;
            }

            var vector = column[row];
            if (vector.Length != resolvedDimension)
                throw new InvalidOperationException(
                    $"Row {row} of column '{embeddingColumnName}' in {populationLabel} has {vector.Length} dimensions, "
                    + $"but the embedding dimension is {resolvedDimension}. Embeddings in one column must share a dimension.");

            vector.AsSpan().CopyTo(data.AsSpan(offset, resolvedDimension));
        }

        return data;
    }

    static int ResolveEmbeddingDimension(NivaraColumn<float[]> column, int? dimension, string embeddingColumnName, string populationLabel)
    {
        if (dimension is { } explicitDimension)
        {
            if (explicitDimension <= 0)
                throw new ArgumentOutOfRangeException(nameof(dimension), explicitDimension, "Embedding dimension must be positive.");

            return explicitDimension;
        }

        if (column.Length == 0)
            return 1;

        for (int row = 0; row < column.Length; row++)
        {
            if (column.IsNull(row))
                continue;

            var vector = column[row];
            if (vector.Length == 0)
                throw new InvalidOperationException(
                    $"Row {row} of column '{embeddingColumnName}' in {populationLabel} holds an empty embedding, so the dimension cannot be inferred. "
                    + "Pass 'dimension' explicitly.");

            return vector.Length;
        }

        throw new InvalidOperationException(
            $"Column '{embeddingColumnName}' in {populationLabel} holds no non-null embedding, so the dimension cannot be inferred. "
            + "Pass 'dimension' explicitly.");
    }

    static IReadOnlyList<string> ReadLabels(NivaraFrame frame, string labelColumnName, out int[] labelIndices)
    {
        ArgumentNullException.ThrowIfNull(frame);
        var column = frame.GetColumn<string>(labelColumnName);
        var distinct = new SortedSet<string>(StringComparer.Ordinal);
        for (int row = 0; row < column.Length; row++)
        {
            if (column.IsNull(row))
                throw new InvalidOperationException($"Row {row} of label column '{labelColumnName}' is null.");

            distinct.Add(column[row]);
        }

        var labels = new List<string>(distinct);
        var lookup = new Dictionary<string, int>(labels.Count, StringComparer.Ordinal);
        for (int i = 0; i < labels.Count; i++)
            lookup[labels[i]] = i;

        labelIndices = new int[column.Length];
        for (int row = 0; row < column.Length; row++)
            labelIndices[row] = lookup[column[row]];

        return labels;
    }
}
