using Microsoft.Extensions.AI;
using System.Text;
using System.Text.Json;

namespace Nivara.Samples.Chat.Helpers;

/// <summary>
/// LLM-as-judge grading using an IChatClient (Ollama or other provider).
/// Deterministic by default: stable batch ordering, explicit seed/temperature, bounded retry, and no fabricated zero grades on failure.
/// </summary>
public static class RagEvalJudge
{
    public const string PromptVersion = "rag-eval-judge-v1";
    const int BatchSize = 8;
    const int DefaultMaxAttempts = 3;

    public sealed record GradeBatchResult(IReadOnlyDictionary<string, int> Grades, int Attempts, int ParseFailures, int TransportFailures);
    public sealed record RagEvalJudgeRunStats(int Calls, int Batches, int Retries, int ParseFailures, int TransportFailures);
    public sealed record RagEvalGradeReport(IReadOnlyDictionary<string, LabelResult> Grades, RagEvalJudgeRunStats Stats);

    public static async Task<RagEvalGradeReport> GradeChunksAsync(
        IChatClient client,
        string query,
        IReadOnlyList<(string ChunkId, string Text)> passages,
        int runs,
        double temperature,
        long? seed = null,
        int maxAttempts = DefaultMaxAttempts,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(client);
        ArgumentException.ThrowIfNullOrWhiteSpace(query);
        ArgumentNullException.ThrowIfNull(passages);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxAttempts);

        runs = Math.Max(1, runs);
        var ordered = passages
            .OrderBy(p => p.ChunkId, StringComparer.Ordinal)
            .ToList();

        var results = ordered.ToDictionary(p => p.ChunkId, _ => new List<int>(), StringComparer.Ordinal);
        var totalCalls = 0;
        var totalBatches = 0;
        var totalRetries = 0;
        var totalParseFailures = 0;
        var totalTransportFailures = 0;

        for (var run = 0; run < runs; run++)
        {
            var runSeed = seed is null ? null : seed + run;
            for (var start = 0; start < ordered.Count; start += BatchSize)
            {
                var batch = ordered.Skip(start).Take(BatchSize).ToList();
                var graded = await GradeBatchWithRetryAsync(client, query, batch, temperature, runSeed, maxAttempts, ct);

                totalBatches++;
                totalCalls += graded.Attempts;
                totalRetries += Math.Max(0, graded.Attempts - 1);
                totalParseFailures += graded.ParseFailures;
                totalTransportFailures += graded.TransportFailures;

                foreach (var (chunkId, grade) in graded.Grades)
                {
                    if (results.TryGetValue(chunkId, out var list))
                        list.Add(Math.Clamp(grade, 0, 2));
                }
            }
        }

        var output = new Dictionary<string, LabelResult>(StringComparer.Ordinal);
        foreach (var (chunkId, grades) in results)
        {
            if (grades.Count == 0)
                throw new InvalidOperationException($"Judge produced no grades for chunk '{chunkId}' in query '{query}'.");

            var majority = grades.GroupBy(g => g).OrderByDescending(g => g.Count()).ThenBy(g => g.Key).First().Key;
            var mean = grades.Average();
            var variance = grades.Sum(g => (g - mean) * (g - mean)) / grades.Count;
            var stddev = Math.Sqrt(variance);

            output[chunkId] = new LabelResult(majority, grades.Count, stddev);
        }

        return new RagEvalGradeReport(
            output,
            new RagEvalJudgeRunStats(totalCalls, totalBatches, totalRetries, totalParseFailures, totalTransportFailures));
    }

    internal static async Task<GradeBatchResult> GradeBatchWithRetryAsync(
        IChatClient client,
        string query,
        IReadOnlyList<(string ChunkId, string Text)> batch,
        double temperature,
        long? seed,
        int maxAttempts,
        CancellationToken ct)
    {
        Exception? lastError = null;
        var parseFailures = 0;
        var transportFailures = 0;

        for (var attempt = 1; attempt <= maxAttempts; attempt++)
        {
            ct.ThrowIfCancellationRequested();
            try
            {
                var grades = await GradeBatchAsync(client, query, batch, temperature, seed, ct);
                return new GradeBatchResult(grades, attempt, parseFailures, transportFailures);
            }
            catch (OperationCanceledException)
            {
                throw;
            }
            catch (Exception ex) when (ex is JsonException or FormatException or InvalidOperationException)
            {
                parseFailures++;
                lastError = ex;
            }
            catch (Exception ex)
            {
                transportFailures++;
                lastError = ex;
            }

            if (attempt < maxAttempts)
                await Task.Delay(TimeSpan.FromMilliseconds(200 * attempt), ct);
        }

        throw new InvalidOperationException(
            $"Judge failed after {maxAttempts} attempts for query '{query}' batch starting at '{batch[0].ChunkId}' ({batch.Count} passages). " +
            $"Transport failures: {transportFailures}, parse failures: {parseFailures}. " +
            $"Last error: {lastError?.Message}",
            lastError);
    }

    static async Task<IReadOnlyDictionary<string, int>> GradeBatchAsync(
        IChatClient client,
        string query,
        IReadOnlyList<(string ChunkId, string Text)> batch,
        double temperature,
        long? seed,
        CancellationToken ct)
    {
        var sb = new StringBuilder();
        sb.AppendLine("You are a relevance judge for retrieval.");
        sb.AppendLine("Query:");
        sb.AppendLine(query);
        sb.AppendLine();
        sb.AppendLine("Grade each passage for relevance to the query: 0 = irrelevant, 1 = partially relevant, 2 = highly relevant.");
        sb.AppendLine("Return ONLY a JSON array of integers, one per passage, in the same order.");
        sb.AppendLine();
        for (var i = 0; i < batch.Count; i++)
        {
            sb.AppendLine($"Passage {i + 1}:");
            sb.AppendLine(batch[i].Text);
            sb.AppendLine();
        }

        var options = new ChatOptions
        {
            Temperature = (float)temperature,
            Seed = seed,
            ResponseFormat = ChatResponseFormat.Json
        };

        var response = await client.GetResponseAsync(sb.ToString(), options, ct);
        var text = response.Text ?? string.Empty;
        var grades = ParseGrades(text, batch.Count);

        var output = new Dictionary<string, int>(StringComparer.Ordinal);
        for (var i = 0; i < batch.Count; i++)
            output[batch[i].ChunkId] = Math.Clamp(grades[i], 0, 2);

        return output;
    }

    internal static List<int> ParseGrades(string text, int expected)
    {
        ArgumentNullException.ThrowIfNull(text);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(expected);

        var trimmed = text.Trim();
        var start = trimmed.IndexOf('[');
        var end = trimmed.LastIndexOf(']');
        if (start < 0 || end <= start)
            throw new FormatException($"Judge response did not contain a JSON array: '{Truncate(trimmed, 120)}'");

        var json = trimmed[start..(end + 1)];
        using var doc = JsonDocument.Parse(json);
        if (doc.RootElement.ValueKind != JsonValueKind.Array)
            throw new FormatException("Judge response root was not a JSON array.");

        var result = new List<int>(expected);
        foreach (var element in doc.RootElement.EnumerateArray())
        {
            if (element.ValueKind == JsonValueKind.Number && element.TryGetInt32(out var value))
                result.Add(Math.Clamp(value, 0, 2));
            else if (element.ValueKind == JsonValueKind.String && int.TryParse(element.GetString(), out var parsed))
                result.Add(Math.Clamp(parsed, 0, 2));
            else
                throw new FormatException($"Judge response contained non-integer grade element: {element}");
        }

        if (result.Count != expected)
            throw new FormatException($"Judge response grade count {result.Count} did not match expected {expected}.");

        return result;
    }

    static string Truncate(string value, int max) =>
        value.Length <= max ? value : value[..max] + "...";
}
