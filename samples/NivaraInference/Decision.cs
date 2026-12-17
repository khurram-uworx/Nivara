using Microsoft.Extensions.AI;
using OllamaSharp;
using System.Diagnostics;
using System.Text.Json;

namespace NivaraInference;

/// <summary>
/// MEAI decision demo against a Laya-backed engine. The local in-process engine implements
/// <see cref="IDecisionClient"/> (MEAI001). Remote Ollaya/Ollama SystemOne endpoints are still
/// supported via HTTP through a small raw client (kept for continuity).
/// </summary>
public static class Decision
{
    private sealed record Engine(string Name, string Url, string Model, bool InProcess = false);

    private static readonly Dictionary<string, Engine> Engines = new(StringComparer.OrdinalIgnoreCase)
    {
        ["ollaya"] = new("ollaya", "http://localhost:11435", "laya:en"),
        ["ollama"] = new("ollama", "http://localhost:11434", "tev1:0.8b"),
        ["nivara"] = new("nivara", "", "convaiinnovations/laya", true),
    };

    private const int DefaultWarmupPasses = 1;
    private const int DefaultTimedPasses = 3;

    public const string DefaultEngine = "ollaya";
    public static bool IsEngine(string name) => Engines.ContainsKey(name);

    private static readonly string[] NewsItems =
    {
        "Laya:en v2.1 released — TypeSafe AI ships updated System One decision model with 15% faster inference and improved calibration on edge cases. Available now via Ollaya local server.",
        "New research paper explores whether System One decision models can replace traditional LLM-based classification pipelines in high-throughput production environments, using Jev as a case study.",
        "Benchmark results: Jev-1.13.0 achieves 94.2% accuracy on the NewsIntent benchmark, outperforming GPT-4o-mini by 3.1 points while running 40x faster on CPU hardware.",
        "Opinion piece: 'The rise of decision models like Laya signals a shift from text generation to structured judgment — but we need better tooling for confidence calibration in production.'",
        "TypeSafe AI announces Jev-1.14.0-beta with support for multi-question batch evaluation, enabling developers to assess 100+ news items in a single API call with parallel execution.",
        "Community discussion: comparing Ollaya (local decision model server) vs. cloud-based TypeSafe API for latency-sensitive applications. Key trade-off: data sovereignty vs. model freshness.",
    };

    public static async Task<int> Run(string engine, string? urlOverride, string? modelOverride, string precision = "native")
    {
        var (target, url, model) = Resolve(engine, urlOverride, modelOverride);

        Console.WriteLine("=== NivaraInference — MEAI Decision News Assessment ===\n");
        if (target.InProcess)
            Console.WriteLine($"Loading {model} in-process (precision {precision})...\n");
        else
            Console.WriteLine($"Connecting to {DisplayName(target)} at {url} (model: {model})...\n");

        using var client = CreateClient(target, url, model, precision);
        if (client is NivaraLayaDecisionClient ts)
        {
            Console.WriteLine($"Device: {ts.DeviceDescription}, precision: {ts.PrecisionLabel}, load: {ts.LoadMilliseconds} ms");
            Console.WriteLine("Note: the first request includes kernel compilation.\n");
        }

        var questions = BuildQuestions();
        Console.WriteLine($"Assessing {NewsItems.Length} AI/ML news items...\n");
        Console.WriteLine(new string('─', 80));

        int failures = 0;
        for (int i = 0; i < NewsItems.Length; i++)
        {
            var item = NewsItems[i];
            Console.WriteLine($"\n[{i + 1}] {item}\n");

            try
            {
                var response = await client.GetDecisionAsync(new DecisionRequest(questions) { State = JsonSerializer.SerializeToElement(item) });
                PrintAnswers(response);
            }
            catch (Exception ex)
            {
                failures++;
                Console.WriteLine($"  [ERROR] {ex.GetType().Name}: {ex.Message}");
            }

            Console.WriteLine(new string('─', 80));
        }

        if (failures == NewsItems.Length)
        {
            Console.Error.WriteLine($"\nAll {failures} assessments failed. Is the {DisplayName(target)} engine running at {url}?");
            return 1;
        }

        Console.WriteLine("\nDone.");
        return 0;
    }

    public static async Task<int> Benchmark(string engine, string? urlOverride, string? modelOverride, int warmup = DefaultWarmupPasses, int iters = DefaultTimedPasses, string precision = "native")
    {
        var (target, url, model) = Resolve(engine, urlOverride, modelOverride);

        Console.WriteLine("=== NivaraInference — MEAI Decision Benchmark ===\n");
        if (target.InProcess)
            Console.WriteLine($"Loading {model} in-process (precision {precision})...\n");
        else
            Console.WriteLine($"Connecting to {DisplayName(target)} at {url} (model: {model})...\n");

        using var client = CreateClient(target, url, model, precision);
        if (client is NivaraLayaDecisionClient ts)
        {
            Console.WriteLine($"Device: {ts.DeviceDescription}, precision: {ts.PrecisionLabel}, load: {ts.LoadMilliseconds} ms");
            Console.WriteLine("Note: the first request includes kernel compilation.\n");
        }

        var questions = BuildQuestions();
        Console.WriteLine($"{warmup} warmup + {iters} timed passes per news item, median reported.");
        Console.WriteLine("Each sample is one full MEAI GetDecisionAsync request (client + transport/inference).\n");
        Console.WriteLine($"  {"item",-6} {"median",10} {"min",10} {"max",10}");

        var medians = new List<double>(NewsItems.Length);
        int failedItems = 0;
        int partialItems = 0;
        long phaseStateText = 0, phaseStateTokenize = 0, phaseQuestionMapping = 0, phasePromptBuild = 0;
        long phaseForward = 0, phaseEncode = 0, phaseHead = 0, phaseDecode = 0;
        long phaseAnswerMapping = 0, phaseAllocations = 0, phaseTotal = 0;
        int phaseCount = 0;

        for (int i = 0; i < NewsItems.Length; i++)
        {
            var item = NewsItems[i];
            var samples = new double[iters];
            int recorded = 0;
            string? error = null;

            try
            {
                for (int pass = 0; pass < warmup; pass++)
                    await client.GetDecisionAsync(new DecisionRequest(questions) { State = JsonSerializer.SerializeToElement(item) });
            }
            catch (Exception ex)
            {
                error = $"{ex.GetType().Name}: {ex.Message}";
            }

            while (error is null && recorded < iters)
            {
                var sw = Stopwatch.StartNew();
                try
                {
                    await client.GetDecisionAsync(new DecisionRequest(questions) { State = JsonSerializer.SerializeToElement(item) });
                }
                catch (Exception ex)
                {
                    error = $"{ex.GetType().Name}: {ex.Message}";
                    break;
                }
                sw.Stop();
                samples[recorded++] = sw.ElapsedMilliseconds;

                if (client is NivaraLayaDecisionClient tsClient && tsClient.LastPhaseTimings is { } pt)
                {
                    phaseStateText += pt.StateTextMs;
                    phaseStateTokenize += pt.StateTokenizeMs;
                    phaseQuestionMapping += pt.QuestionMappingMs;
                    phasePromptBuild += pt.PromptBuildMs;
                    phaseForward += pt.ForwardMs;
                    phaseEncode += pt.EncodeMs;
                    phaseHead += pt.HeadMs;
                    phaseDecode += pt.DecodeMs;
                    phaseAnswerMapping += pt.AnswerMappingMs;
                    phaseAllocations += pt.AllocationsMs;
                    phaseTotal += pt.TotalMs;
                    phaseCount++;
                }
            }

            if (recorded == 0)
            {
                failedItems++;
                Console.WriteLine($"  {i + 1,4}          [ERROR] {error}");
                continue;
            }

            if (error is not null)
                partialItems++;

            Array.Sort(samples, 0, recorded);
            double median = Median(samples, recorded);
            medians.Add(median);
            Console.WriteLine($"  {i + 1,4} {median,7:0.#} ms {samples[0],7} ms {samples[recorded - 1],7} ms" +
                (error is null ? "" : $"  [PARTIAL {recorded}/{iters} timed passes: {error}]"));
        }

        if (medians.Count == 0)
        {
            Console.Error.WriteLine($"\nAll {NewsItems.Length} assessments failed. Is the {DisplayName(target)} engine running at {url}?");
            return 1;
        }

        double[] ordered = [.. medians];
        Array.Sort(ordered);
        double overall = Median(ordered, ordered.Length);
        double totalMs = medians.Sum();
        string throughput = totalMs > 0 ? $"{1000.0 * medians.Count / totalMs:F1} items/s sequential at those medians" : "every median rounds to 0 ms, so no items/s figure";
        var notes = new List<string>(2);
        if (failedItems > 0) notes.Add($"{failedItems} failed, excluded");
        if (partialItems > 0) notes.Add($"{partialItems} partial");
        Console.WriteLine();
        Console.WriteLine($"Overall: median {overall:0.#} ms per assessment across {medians.Count} items{(notes.Count > 0 ? $" ({string.Join(", ", notes)})" : "")}, {throughput}.");

        if (phaseCount > 0)
        {
            Console.WriteLine();
            Console.WriteLine("Phase breakdown (avg ms per assessment):");
            Console.WriteLine($"  state text:        {phaseStateText / (double)phaseCount,7:F1}");
            Console.WriteLine($"  state tokenize:    {phaseStateTokenize / (double)phaseCount,7:F1}");
            Console.WriteLine($"  question mapping:  {phaseQuestionMapping / (double)phaseCount,7:F1}");
            Console.WriteLine($"  prompt build:      {phasePromptBuild / (double)phaseCount,7:F1}");
            Console.WriteLine($"  forward (total):   {phaseForward / (double)phaseCount,7:F1}");
            Console.WriteLine($"    encode:          {phaseEncode / (double)phaseCount,7:F1}");
            Console.WriteLine($"    head:            {phaseHead / (double)phaseCount,7:F1}");
            Console.WriteLine($"  decode:            {phaseDecode / (double)phaseCount,7:F1}");
            Console.WriteLine($"  answer mapping:    {phaseAnswerMapping / (double)phaseCount,7:F1}");
            Console.WriteLine($"  allocations:       {phaseAllocations / (double)phaseCount,7:F1}");
            Console.WriteLine($"  total:             {phaseTotal / (double)phaseCount,7:F1}");
        }

        Console.WriteLine(notes.Count == 0 ? "\nDone." : $"\n{failedItems} of {NewsItems.Length} items failed, {partialItems} partial; see the rows above.");
        return 0;
    }

    /// <summary>
    /// <c>decision nivara verify</c>: compares the in-process client against an HTTP engine
    /// (default Ollaya, overridable with <c>--url</c>) on every news item and question.
    /// </summary>
    public static async Task<int> Verify(string engine, string? urlOverride, string? modelOverride, string precision = "native")
    {
        if (engine != "nivara")
            return 1;

        string httpUrl = urlOverride ?? "http://localhost:11435";
        string httpModel = modelOverride ?? "laya:en";

        using var inProcess = new NivaraLayaDecisionClient(Path.Combine("samples", "data", "laya"), precision);
        using IDecisionClient httpClient = new SystemOneHttpDecisionClient(httpUrl, httpModel);

        var questions = BuildQuestions();
        Console.WriteLine("=== NivaraInference - MEAI decision verify (in-process vs HTTP) ===\n");
        Console.WriteLine($"In-process device: {inProcess.DeviceName}, precision: {inProcess.PrecisionLabel}");
        Console.WriteLine($"HTTP side: {httpUrl} ({httpModel})\n");

        int failures = 0;
        for (int i = 0; i < NewsItems.Length; i++)
        {
            var item = NewsItems[i];
            Console.WriteLine($"[{i + 1}] {item[..Math.Min(80, item.Length)]}...");
            try
            {
                var local = await inProcess.GetDecisionAsync(new DecisionRequest(questions) { State = JsonSerializer.SerializeToElement(item) });
                var remote = await httpClient.GetDecisionAsync(new DecisionRequest(questions) { State = JsonSerializer.SerializeToElement(item) });
                CompareAnswers(local, remote, ref failures);
            }
            catch (Exception ex)
            {
                failures++;
                Console.WriteLine($"  [ERROR] {ex.GetType().Name}: {ex.Message}");
            }
        }

        Console.WriteLine(failures == 0 ? "\nAll answers matched." : $"\n{failures} mismatches/errors.");
        return failures == 0 ? 0 : 1;
    }

    static void CompareAnswers(DecisionResponse local, DecisionResponse remote, ref int failures)
    {
        for (int i = 0; i < local.Answers.Count && i < remote.Answers.Count; i++)
        {
            var l = local.Answers[i];
            var r = remote.Answers[i];
            switch (l, r)
            {
                case (ChoiceDecisionAnswer lc, ChoiceDecisionAnswer rc):
                    if (!string.Equals(lc.SelectedCandidateId, rc.SelectedCandidateId, StringComparison.Ordinal))
                    {
                        failures++;
                        Console.WriteLine($"  MISMATCH {lc.QuestionId}: local={lc.SelectedCandidateId} remote={rc.SelectedCandidateId}");
                    }
                    else Console.WriteLine($"  OK {lc.QuestionId}: {lc.SelectedCandidateId}");
                    break;
                case (BinaryDecisionAnswer lb, BinaryDecisionAnswer rb):
                    if (Math.Abs(lb.TrueProbability - rb.TrueProbability) > 0.15)
                    {
                        failures++;
                        Console.WriteLine($"  MISMATCH {lb.QuestionId}: local={lb.TrueProbability:F3} remote={rb.TrueProbability:F3}");
                    }
                    else Console.WriteLine($"  OK {lb.QuestionId}: {lb.TrueProbability:P0} / {rb.TrueProbability:P0}");
                    break;
                case (ScoreDecisionAnswer ls, ScoreDecisionAnswer rs):
                    var lsv = ls.Score ?? 0d;
                    var rsv = rs.Score ?? 0d;
                    if (Math.Abs(lsv - rsv) > 0.75)
                    {
                        failures++;
                        Console.WriteLine($"  MISMATCH {ls.QuestionId}: local={lsv:F2} remote={rsv:F2}");
                    }
                    else Console.WriteLine($"  OK {ls.QuestionId}: {lsv:F2} / {rsv:F2}");
                    break;
                default:
                    Console.WriteLine($"  SKIP {l.QuestionId}: type mismatch {l.GetType().Name}/{r.GetType().Name}");
                    break;
            }
        }
    }

    static double Median(double[] sorted, int count)
        => count % 2 == 1 ? sorted[count / 2] : (sorted[count / 2 - 1] + sorted[count / 2]) / 2.0;

    private static (Engine Target, string Url, string Model) Resolve(string engine, string? urlOverride, string? modelOverride)
    {
        var target = Engines[engine];
        string url = target.InProcess ? string.Empty : (urlOverride ?? target.Url);
        return (target, url, modelOverride ?? target.Model);
    }

    private static string DisplayName(Engine engine) => char.ToUpperInvariant(engine.Name[0]) + engine.Name[1..];

    private static IDecisionClient CreateClient(Engine engine, string url, string model, string precision)
    {
        if (engine.InProcess)
            return new NivaraLayaDecisionClient(Path.Combine("samples", "data", "laya"), precision);

        if (string.Equals(engine.Name, "ollama", StringComparison.OrdinalIgnoreCase))
            return new OllamaSharpDecisionClient(url, model);

        return new SystemOneHttpDecisionClient(url, model);
    }

    /// <summary>
    /// Owns an <see cref="OllamaApiClient"/> and exposes its MEAI decision client.
    /// <see cref="OllamaDecisionClientExtensions.AsIDecisionClient"/> returns a wrapper that does not
    /// dispose the underlying client, so this type disposes both.
    /// </summary>
    private sealed class OllamaSharpDecisionClient : IDecisionClient
    {
        private readonly OllamaApiClient ollama;
        private readonly IDecisionClient inner;

        public OllamaSharpDecisionClient(string baseUrl, string model)
        {
            ollama = new OllamaApiClient(new Uri(baseUrl));
            inner = ollama.AsIDecisionClient(model);
        }

        public Task<DecisionResponse> GetDecisionAsync(DecisionRequest request, DecisionOptions? options = null, CancellationToken cancellationToken = default)
            => inner.GetDecisionAsync(request, options, cancellationToken);

        public object? GetService(Type serviceType, object? serviceKey = null)
            => inner.GetService(serviceType, serviceKey) ?? (serviceKey is null && serviceType.IsInstanceOfType(this) ? this : null);

        public void Dispose()
        {
            inner.Dispose();
            ollama.Dispose();
        }
    }

    private static IReadOnlyList<DecisionQuestion> BuildQuestions() =>
    [
        new ChoiceDecisionQuestion("category",
        [
            new DecisionCandidate("model-release", "New model or version announcement"),
            new DecisionCandidate("research", "Academic or industry research"),
            new DecisionCandidate("benchmark", "Performance benchmarks and comparisons"),
            new DecisionCandidate("opinion", "Opinion pieces and commentary"),
            new DecisionCandidate("community", "Community discussions and tooling"),
        ], "What topic does this news item cover?"),
        new BinaryDecisionQuestion("is_release", "Does this describe a model release or announcement?", "Explicitly announces a new model or version", "Does not announce a release"),
        new BinaryDecisionQuestion("has_benchmarks", "Does this mention benchmark results or performance numbers?"),
        new ScoreDecisionQuestion("significance",
        [
            new DecisionScoreLevel("minor", "minor"),
            new DecisionScoreLevel("moderate", "moderate"),
            new DecisionScoreLevel("major", "major"),
            new DecisionScoreLevel("breakthrough", "breakthrough"),
        ], "How significant is this development for the AI/ML field?"),
        new ScoreDecisionQuestion("relevance",
        [
            new DecisionScoreLevel("low", "low"),
            new DecisionScoreLevel("medium", "medium"),
            new DecisionScoreLevel("high", "high"),
        ], "How relevant is this to production AI/ML engineering?"),
        new BinaryDecisionQuestion("actionable", "Does this contain actionable technical details engineers can use?"),
    ];

    private static void PrintAnswers(DecisionResponse response)
    {
        foreach (var answer in response.Answers)
        {
            switch (answer)
            {
                case ChoiceDecisionAnswer choice:
                    double confidence = choice.AdditionalProperties is { } ap && ap.TryGetValue("confidence", out double c) ? c : 0d;
                    Console.WriteLine($"  {choice.QuestionId}: {choice.SelectedCandidateId} (confidence: {confidence:P0})");
                    break;
                case ScoreDecisionAnswer score:
                    double sconf = score.AdditionalProperties is { } sap && sap.TryGetValue("confidence", out double sc) ? sc : 0d;
                    Console.WriteLine($"  {score.QuestionId}: {score.Score:F1} (confidence: {sconf:P0})");
                    break;
                case BinaryDecisionAnswer binary:
                    Console.WriteLine($"  {binary.QuestionId}: {binary.TrueProbability:P0}");
                    break;
                case UnansweredDecisionAnswer unanswered:
                    Console.WriteLine($"  {unanswered.QuestionId}: [unanswered: {unanswered.Reason}]");
                    break;
            }
        }
    }
}
