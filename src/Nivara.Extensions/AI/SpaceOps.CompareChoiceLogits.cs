namespace Nivara.AI;

public static partial class SpaceOps
{
    /// <summary>
    /// Compares choice logits (options followed by a final <c>none</c> column)
    /// across two frames by option identity. Geometric comparison; not a posterior.
    /// </summary>
    /// <param name="baseOptions">Base option identities; must be unique, non-empty, and not <c>none</c>.</param>
    /// <param name="baseLogitsFlat">Row-major base logits, <paramref name="rowCount"/> rows of <c>baseOptions.Count + 1</c> values.</param>
    /// <param name="variantOptions">Variant option identities; must be unique, non-empty, and not <c>none</c>.</param>
    /// <param name="variantLogitsFlat">Row-major variant logits, <paramref name="rowCount"/> rows of <c>variantOptions.Count + 1</c> values.</param>
    /// <param name="rowCount">Number of state rows.</param>
    /// <param name="atol">Absolute tolerance for tie sets and shared-score equality.</param>
    /// <returns>Option-set differences and per-row choice/abstention comparisons.</returns>
    public static CounterfactualChoiceResult CompareChoiceLogits(
        IReadOnlyList<string> baseOptions,
        ReadOnlySpan<double> baseLogitsFlat,
        IReadOnlyList<string> variantOptions,
        ReadOnlySpan<double> variantLogitsFlat,
        int rowCount,
        double atol = 1e-6)
    {
        ArgumentNullException.ThrowIfNull(baseOptions);
        ArgumentNullException.ThrowIfNull(variantOptions);
        if (rowCount < 1)
            throw new ArgumentOutOfRangeException(nameof(rowCount), rowCount, "At least one state row is required.");
        if (!double.IsFinite(atol) || atol < 0d)
            throw new ArgumentOutOfRangeException(nameof(atol), atol, "atol must be finite and non-negative.");

        ValidateChoiceOptions(baseOptions, nameof(baseOptions));
        ValidateChoiceOptions(variantOptions, nameof(variantOptions));

        int baseWidth = baseOptions.Count + 1;
        int variantWidth = variantOptions.Count + 1;
        if (baseLogitsFlat.Length != (long)rowCount * baseWidth)
            throw new ArgumentException($"Base logits must have {rowCount} rows of {baseWidth} values (options + one none column).", nameof(baseLogitsFlat));
        if (variantLogitsFlat.Length != (long)rowCount * variantWidth)
            throw new ArgumentException($"Variant logits must have {rowCount} rows of {variantWidth} values (options + one none column).", nameof(variantLogitsFlat));
        if (!IsFinite(baseLogitsFlat))
            throw new ArgumentException("Base logits must be finite.", nameof(baseLogitsFlat));
        if (!IsFinite(variantLogitsFlat))
            throw new ArgumentException("Variant logits must be finite.", nameof(variantLogitsFlat));

        var baseNames = new List<string>(baseOptions)
        {
            NoneOption
        };
        var variantNames = new List<string>(variantOptions)
        {
            NoneOption
        };

        var variantPositions = new Dictionary<string, int>(variantNames.Count, StringComparer.Ordinal);
        for (int i = 0; i < variantNames.Count; i++)
            variantPositions[variantNames[i]] = i;

        var compared = new List<string>();
        var baseIndices = new List<int>();
        var variantIndices = new List<int>();
        for (int i = 0; i < baseNames.Count; i++)
        {
            if (variantPositions.TryGetValue(baseNames[i], out int variantIndex))
            {
                compared.Add(baseNames[i]);
                baseIndices.Add(i);
                variantIndices.Add(variantIndex);
            }
        }

        var baseSet = new HashSet<string>(baseOptions, StringComparer.Ordinal);
        var variantSet = new HashSet<string>(variantOptions, StringComparer.Ordinal);
        var added = new List<string>();
        foreach (var name in variantOptions)
        {
            if (!baseSet.Contains(name))
                added.Add(name);
        }

        var removed = new List<string>();
        foreach (var name in baseOptions)
        {
            if (!variantSet.Contains(name))
                removed.Add(name);
        }

        bool sameOptionSet = baseSet.SetEquals(variantSet);
        var rows = new CounterfactualChoiceRow[rowCount];
        for (int r = 0; r < rowCount; r++)
        {
            var baseRow = baseLogitsFlat.Slice(r * baseWidth, baseWidth);
            var variantRow = variantLogitsFlat.Slice(r * variantWidth, variantWidth);

            var (baseChoice, baseTies) = ChoiceAndTies(baseRow, baseNames, atol);
            var (variantChoice, variantTies) = ChoiceAndTies(variantRow, variantNames, atol);

            double maxDelta = 0d;
            bool unchanged = true;
            for (int c = 0; c < compared.Count; c++)
            {
                double delta = Math.Abs(baseRow[baseIndices[c]] - variantRow[variantIndices[c]]);
                if (!double.IsFinite(delta))
                    throw new ArgumentException("Shared logit deltas must be finite.", nameof(baseLogitsFlat));

                maxDelta = Math.Max(maxDelta, delta);
                if (delta > atol)
                    unchanged = false;
            }

            rows[r] = new CounterfactualChoiceRow(
                baseChoice,
                variantChoice,
                !string.Equals(baseChoice, variantChoice, StringComparison.Ordinal),
                string.Equals(baseChoice, NoneOption, StringComparison.Ordinal) != string.Equals(variantChoice, NoneOption, StringComparison.Ordinal),
                baseTies,
                variantTies,
                maxDelta,
                unchanged);
        }

        return new CounterfactualChoiceResult(sameOptionSet, added, removed, compared, rows);
    }

    /// <summary>
    /// Compares choice logits supplied as per-state rows. See the flat-span overload
    /// for semantics. Geometric comparison; not a posterior.
    /// </summary>
    /// <param name="baseOptions">Base option identities; must be unique, non-empty, and not <c>none</c>.</param>
    /// <param name="baseLogits">Base logit rows, each holding <c>baseOptions.Count + 1</c> values.</param>
    /// <param name="variantOptions">Variant option identities; must be unique, non-empty, and not <c>none</c>.</param>
    /// <param name="variantLogits">Variant logit rows, each holding <c>variantOptions.Count + 1</c> values.</param>
    /// <param name="atol">Absolute tolerance for tie sets and shared-score equality.</param>
    /// <returns>Option-set differences and per-row choice/abstention comparisons.</returns>
    public static CounterfactualChoiceResult CompareChoiceLogits(
        IReadOnlyList<string> baseOptions,
        IReadOnlyList<ReadOnlyMemory<double>> baseLogits,
        IReadOnlyList<string> variantOptions,
        IReadOnlyList<ReadOnlyMemory<double>> variantLogits,
        double atol = 1e-6)
    {
        ArgumentNullException.ThrowIfNull(baseOptions);
        ArgumentNullException.ThrowIfNull(baseLogits);
        ArgumentNullException.ThrowIfNull(variantOptions);
        ArgumentNullException.ThrowIfNull(variantLogits);
        if (baseLogits.Count != variantLogits.Count)
            throw new ArgumentException("Both frames must have corresponding state rows.", nameof(variantLogits));
        if (baseLogits.Count < 1)
            throw new ArgumentException("At least one state row is required.", nameof(baseLogits));

        int baseWidth = baseOptions.Count + 1;
        int variantWidth = variantOptions.Count + 1;
        var baseFlat = new double[baseLogits.Count * baseWidth];
        var variantFlat = new double[variantLogits.Count * variantWidth];
        for (int r = 0; r < baseLogits.Count; r++)
        {
            if (baseLogits[r].Length != baseWidth)
                throw new ArgumentException($"Base logits row {r} must have {baseWidth} values (options + one none column).", nameof(baseLogits));

            baseLogits[r].Span.CopyTo(baseFlat.AsSpan(r * baseWidth, baseWidth));
        }

        for (int r = 0; r < variantLogits.Count; r++)
        {
            if (variantLogits[r].Length != variantWidth)
                throw new ArgumentException($"Variant logits row {r} must have {variantWidth} values (options + one none column).", nameof(variantLogits));

            variantLogits[r].Span.CopyTo(variantFlat.AsSpan(r * variantWidth, variantWidth));
        }

        return CompareChoiceLogits(
            baseOptions,
            baseFlat,
            variantOptions,
            variantFlat,
            baseLogits.Count,
            atol);
    }

    static void ValidateChoiceOptions(IReadOnlyList<string> options, string paramName)
    {
        if (options.Count == 0)
            throw new ArgumentException("At least one option is required.", paramName);

        var seen = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < options.Count; i++)
        {
            var option = options[i];
            if (string.IsNullOrEmpty(option)
                || string.Equals(option, NoneOption, StringComparison.Ordinal)
                || !seen.Add(option))
            {
                throw new ArgumentException("Options must be unique non-empty identities other than 'none'.", paramName);
            }
        }
    }

    static (string Choice, string[] Ties) ChoiceAndTies(
        ReadOnlySpan<double> row,
        List<string> names,
        double atol)
    {
        int best = 0;
        for (int i = 1; i < row.Length; i++)
        {
            if (row[i] > row[best])
                best = i;
        }

        double maximum = row[best];
        var ties = new List<string>();
        for (int i = 0; i < row.Length; i++)
        {
            if (maximum - row[i] <= atol)
                ties.Add(names[i]);
        }

        return (names[best], ties.ToArray());
    }
}
