using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Nivara.Samples.Chat.Helpers;

/// <summary>
/// Persistent cache for LLM judge grades.
/// </summary>
public sealed record LabelResult(int Grade, int Runs, double StdDev);

public sealed record RagEvalProvenance(
    int SchemaVersion,
    string Model,
    string ModelDigest,
    string PromptVersion,
    double Temperature,
    long? Seed,
    int Runs,
    string CorpusFingerprint,
    string ChunkerVersion,
    int ChunkSize,
    string Backend,
    int Dimension,
    int FileCount,
    int ChunkCount,
    string DateUtc)
{
    public const int CurrentSchemaVersion = 1;
    public const string HeaderPrefix = "# rag-eval-provenance ";

    public static RagEvalProvenance Create(
        string model,
        string? modelDigest,
        string promptVersion,
        double temperature,
        long? seed,
        int runs,
        CorpusIdentity corpus)
    {
        ArgumentNullException.ThrowIfNull(corpus);
        return new RagEvalProvenance(
            CurrentSchemaVersion,
            model ?? string.Empty,
            string.IsNullOrWhiteSpace(modelDigest) ? "unavailable" : modelDigest,
            promptVersion ?? string.Empty,
            temperature,
            seed,
            runs,
            ComputeCorpusFingerprint(corpus),
            corpus.ChunkerVersion ?? string.Empty,
            corpus.ChunkSize,
            corpus.Backend ?? string.Empty,
            corpus.Dimension,
            corpus.FileCount,
            corpus.ChunkCount,
            DateTimeOffset.UtcNow.ToString("O", CultureInfo.InvariantCulture));
    }

    public static string ComputeCorpusFingerprint(CorpusIdentity corpus)
    {
        ArgumentNullException.ThrowIfNull(corpus);
        var payload = string.Join("\n",
        [
            corpus.ContentHash ?? string.Empty,
            corpus.ChunkerVersion ?? string.Empty,
            corpus.ChunkSize.ToString(CultureInfo.InvariantCulture),
            corpus.Backend ?? string.Empty,
            corpus.Dimension.ToString(CultureInfo.InvariantCulture),
            corpus.FileCount.ToString(CultureInfo.InvariantCulture),
            corpus.ChunkCount.ToString(CultureInfo.InvariantCulture),
        ]);
        var bytes = SHA256.HashData(Encoding.UTF8.GetBytes(payload));
        return Convert.ToHexString(bytes).ToLowerInvariant();
    }

    public string ToHeaderLine()
    {
        var json = JsonSerializer.Serialize(this, JsonOptions);
        return HeaderPrefix + json;
    }

    public static bool TryParseHeader(string line, out RagEvalProvenance? provenance)
    {
        provenance = null;
        if (string.IsNullOrWhiteSpace(line))
            return false;
        var trimmed = line.TrimEnd('\r');
        if (!trimmed.StartsWith(HeaderPrefix, StringComparison.Ordinal))
            return false;

        var json = trimmed[HeaderPrefix.Length..].Trim();
        provenance = JsonSerializer.Deserialize<RagEvalProvenance>(json, JsonOptions);
        return provenance is not null;
    }

    public void ValidateRequired()
    {
        if (SchemaVersion <= 0) throw new InvalidOperationException("Rag eval provenance missing SchemaVersion.");
        if (string.IsNullOrWhiteSpace(Model)) throw new InvalidOperationException("Rag eval provenance missing Model.");
        if (string.IsNullOrWhiteSpace(ModelDigest)) throw new InvalidOperationException("Rag eval provenance missing ModelDigest.");
        if (string.IsNullOrWhiteSpace(PromptVersion)) throw new InvalidOperationException("Rag eval provenance missing PromptVersion.");
        if (Runs <= 0) throw new InvalidOperationException("Rag eval provenance missing Runs.");
        if (string.IsNullOrWhiteSpace(CorpusFingerprint)) throw new InvalidOperationException("Rag eval provenance missing CorpusFingerprint.");
        if (string.IsNullOrWhiteSpace(ChunkerVersion)) throw new InvalidOperationException("Rag eval provenance missing ChunkerVersion.");
        if (ChunkSize <= 0) throw new InvalidOperationException("Rag eval provenance missing ChunkSize.");
        if (string.IsNullOrWhiteSpace(Backend)) throw new InvalidOperationException("Rag eval provenance missing Backend.");
        if (Dimension <= 0) throw new InvalidOperationException("Rag eval provenance missing Dimension.");
        if (string.IsNullOrWhiteSpace(DateUtc)) throw new InvalidOperationException("Rag eval provenance missing DateUtc.");
    }

    public void EnsureCompatible(RagEvalProvenance expected)
    {
        ArgumentNullException.ThrowIfNull(expected);
        ValidateRequired();
        expected.ValidateRequired();

        var mismatches = new List<string>();
        if (SchemaVersion != expected.SchemaVersion) mismatches.Add($"SchemaVersion expected {expected.SchemaVersion} actual {SchemaVersion}");
        if (!string.Equals(Model, expected.Model, StringComparison.Ordinal)) mismatches.Add($"Model expected '{expected.Model}' actual '{Model}'");
        if (!string.Equals(PromptVersion, expected.PromptVersion, StringComparison.Ordinal)) mismatches.Add($"PromptVersion expected '{expected.PromptVersion}' actual '{PromptVersion}'");
        if (Math.Abs(Temperature - expected.Temperature) > 1e-9) mismatches.Add($"Temperature expected {expected.Temperature.ToString(CultureInfo.InvariantCulture)} actual {Temperature.ToString(CultureInfo.InvariantCulture)}");
        if (Seed != expected.Seed) mismatches.Add($"Seed expected {expected.Seed?.ToString(CultureInfo.InvariantCulture) ?? "null"} actual {Seed?.ToString(CultureInfo.InvariantCulture) ?? "null"}");
        if (Runs != expected.Runs) mismatches.Add($"Runs expected {expected.Runs} actual {Runs}");
        if (!string.Equals(CorpusFingerprint, expected.CorpusFingerprint, StringComparison.Ordinal)) mismatches.Add("CorpusFingerprint mismatch");
        if (!string.Equals(ChunkerVersion, expected.ChunkerVersion, StringComparison.Ordinal)) mismatches.Add($"ChunkerVersion expected '{expected.ChunkerVersion}' actual '{ChunkerVersion}'");
        if (ChunkSize != expected.ChunkSize) mismatches.Add($"ChunkSize expected {expected.ChunkSize} actual {ChunkSize}");
        if (!string.Equals(Backend, expected.Backend, StringComparison.Ordinal)) mismatches.Add($"Backend expected '{expected.Backend}' actual '{Backend}'");
        if (Dimension != expected.Dimension) mismatches.Add($"Dimension expected {expected.Dimension} actual {Dimension}");

        if (mismatches.Count > 0)
        {
            throw new InvalidOperationException(
                "Rag eval label provenance mismatch/incompatible: " + string.Join("; ", mismatches) +
                ". Regenerate labels with matching settings or use a compatible label file.");
        }
    }

    static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        WriteIndented = false,
        DefaultIgnoreCondition = JsonIgnoreCondition.Never
    };
}

public sealed record RagEvalLabelCache(
    RagEvalProvenance? Provenance,
    Dictionary<string, Dictionary<string, LabelResult>> Labels);

public static class RagEvalLabels
{
    public static RagEvalLabelCache Load(string path)
    {
        var labels = new Dictionary<string, Dictionary<string, LabelResult>>(StringComparer.Ordinal);
        RagEvalProvenance? provenance = null;
        if (!File.Exists(path))
            return new RagEvalLabelCache(null, labels);

        foreach (var raw in File.ReadAllLines(path))
        {
            var line = raw.TrimEnd('\r');
            if (string.IsNullOrWhiteSpace(line))
                continue;

            if (line.TrimStart().StartsWith("#"))
            {
                if (provenance is null && RagEvalProvenance.TryParseHeader(line, out var parsed))
                    provenance = parsed;
                continue;
            }

            var parts = line.Split('\t');
            if (parts.Length < 4)
                continue;

            var query = parts[0];
            var chunkId = parts[1];
            if (!int.TryParse(parts[2], out var grade))
                continue;
            if (!int.TryParse(parts[3], out var runs))
                runs = 1;

            var stddev = 0d;
            if (parts.Length >= 5)
                double.TryParse(parts[4], NumberStyles.Float, CultureInfo.InvariantCulture, out stddev);

            if (!labels.TryGetValue(query, out var map))
            {
                map = new Dictionary<string, LabelResult>(StringComparer.Ordinal);
                labels[query] = map;
            }

            map[chunkId] = new LabelResult(grade, runs, stddev);
        }

        return new RagEvalLabelCache(provenance, labels);
    }

    public static void Save(string path, RagEvalLabelCache cache)
    {
        ArgumentNullException.ThrowIfNull(cache);
        ArgumentNullException.ThrowIfNull(cache.Labels);

        var directory = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(directory))
            Directory.CreateDirectory(directory);

        var lines = new List<string>();
        if (cache.Provenance is not null)
            lines.Add(cache.Provenance.ToHeaderLine());

        foreach (var query in cache.Labels.Keys.OrderBy(q => q, StringComparer.Ordinal))
        {
            foreach (var chunk in cache.Labels[query].Keys.OrderBy(c => c, StringComparer.Ordinal))
            {
                var r = cache.Labels[query][chunk];
                lines.Add(string.Join("\t",
                    query,
                    chunk,
                    r.Grade,
                    r.Runs,
                    r.StdDev.ToString("0.0000", CultureInfo.InvariantCulture)));
            }
        }

        File.WriteAllText(path, string.Join("\n", lines) + (lines.Count > 0 ? "\n" : string.Empty), new UTF8Encoding(false));
    }

    public static void Save(string path, IReadOnlyDictionary<string, Dictionary<string, LabelResult>> labels, RagEvalProvenance? provenance = null)
    {
        ArgumentNullException.ThrowIfNull(labels);
        var dict = labels as Dictionary<string, Dictionary<string, LabelResult>>
            ?? labels.ToDictionary(k => k.Key, v => v.Value, StringComparer.Ordinal);
        Save(path, new RagEvalLabelCache(provenance, dict));
    }
}
