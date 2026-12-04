using System.Globalization;
using System.Text;

namespace Nivara.Samples.Chat.Helpers;

/// <summary>
/// Deterministic k-fold assignment by stable hash. Persisted assignments are the source of truth
/// so a future hash-code change cannot silently move folds.
/// </summary>
public sealed record QueryFolds(
    IReadOnlyDictionary<string, int> Assignments,
    int FoldCount,
    int Seed)
{
    public const int DefaultFoldCount = 5;

    public static QueryFolds Create(
        IEnumerable<string> queries,
        int foldCount = DefaultFoldCount,
        int seed = QuerySplit.DefaultSeed)
    {
        ArgumentNullException.ThrowIfNull(queries);
        ArgumentOutOfRangeException.ThrowIfLessThan(foldCount, 2);

        var assignments = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var query in queries.Distinct(StringComparer.Ordinal))
            assignments[query] = FoldFor(query, foldCount, seed);

        return new QueryFolds(assignments, foldCount, seed);
    }

    public static int FoldFor(string query, int foldCount = DefaultFoldCount, int seed = QuerySplit.DefaultSeed)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(query);
        ArgumentOutOfRangeException.ThrowIfLessThan(foldCount, 2);

        var bucket = Bucket(query, seed);
        var fold = (int)Math.Floor(bucket * foldCount);
        if (fold >= foldCount) fold = foldCount - 1;
        return fold;
    }

    public IReadOnlyList<string> QueriesInFold(int fold)
    {
        ValidateFold(fold);
        return Assignments
            .Where(pair => pair.Value == fold)
            .Select(pair => pair.Key)
            .OrderBy(query => query, StringComparer.Ordinal)
            .ToList();
    }

    public IReadOnlyList<string> QueriesOutsideFold(int fold)
    {
        ValidateFold(fold);
        return Assignments
            .Where(pair => pair.Value != fold)
            .Select(pair => pair.Key)
            .OrderBy(query => query, StringComparer.Ordinal)
            .ToList();
    }

    public void Save(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        var directory = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(directory))
            Directory.CreateDirectory(directory);

        var lines = new List<string>
        {
            $"# folds\tfoldCount={FoldCount.ToString(CultureInfo.InvariantCulture)}\tseed={Seed.ToString(CultureInfo.InvariantCulture)}"
        };

        foreach (var pair in Assignments.OrderBy(pair => pair.Key, StringComparer.Ordinal))
            lines.Add(pair.Key + "\t" + pair.Value.ToString(CultureInfo.InvariantCulture));

        File.WriteAllText(path, string.Join("\n", lines) + "\n", new UTF8Encoding(false));
    }

    public static QueryFolds Load(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        if (!File.Exists(path))
            throw new FileNotFoundException($"Fold file not found: {path}", path);

        var assignments = new Dictionary<string, int>(StringComparer.Ordinal);
        var foldCount = DefaultFoldCount;
        var seed = QuerySplit.DefaultSeed;

        foreach (var raw in File.ReadAllLines(path))
        {
            var line = raw.TrimEnd('\r');
            if (string.IsNullOrWhiteSpace(line))
                continue;

            if (line.StartsWith('#'))
            {
                ParseHeader(line, ref foldCount, ref seed);
                continue;
            }

            var parts = line.Split('\t');
            if (parts.Length < 2)
                continue;

            var query = parts[0].Trim();
            if (string.IsNullOrWhiteSpace(query))
                continue;
            if (!int.TryParse(parts[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out var fold))
                throw new FormatException($"Invalid fold value for query '{query}' in '{path}'.");

            assignments[query] = fold;
        }

        var observedMax = assignments.Count == 0 ? -1 : assignments.Values.Max();
        if (observedMax >= foldCount)
            foldCount = observedMax + 1;

        var folds = new QueryFolds(assignments, foldCount, seed);
        folds.ValidateAssignments();
        return folds;
    }

    public void ValidateAssignments()
    {
        foreach (var pair in Assignments)
        {
            if (pair.Value < 0 || pair.Value >= FoldCount)
                throw new InvalidOperationException($"Query '{pair.Key}' has fold {pair.Value} outside [0, {FoldCount}).");
        }
    }

    void ValidateFold(int fold)
    {
        if (fold < 0 || fold >= FoldCount)
            throw new ArgumentOutOfRangeException(nameof(fold), fold, $"Fold must be in [0, {FoldCount}).");
    }

    static void ParseHeader(string line, ref int foldCount, ref int seed)
    {
        var parts = line.Split('\t', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        foreach (var part in parts)
        {
            if (part.StartsWith("foldCount=", StringComparison.OrdinalIgnoreCase) &&
                int.TryParse(part["foldCount=".Length..], NumberStyles.Integer, CultureInfo.InvariantCulture, out var parsedFoldCount))
            {
                foldCount = parsedFoldCount;
            }
            else if (part.StartsWith("seed=", StringComparison.OrdinalIgnoreCase) &&
                int.TryParse(part["seed=".Length..], NumberStyles.Integer, CultureInfo.InvariantCulture, out var parsedSeed))
            {
                seed = parsedSeed;
            }
        }
    }

    static double Bucket(string query, int seed)
    {
        var hash = 2166136261u ^ (uint)seed;
        foreach (var value in Encoding.UTF8.GetBytes(query))
        {
            hash ^= value;
            hash *= 16777619u;
        }

        return hash / (double)uint.MaxValue;
    }
}
